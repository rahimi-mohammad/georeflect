from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field, fields
from types import SimpleNamespace
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn

from georeflect.diagnoser.data import SPLITTERS, FeatureTransform, Split, scene_table
from georeflect.diagnoser.model import MODELS
from georeflect.diagnoser.pair_maps import VIEW_CHANNELS, MapStore
from georeflect.diagnoser.training import SPLITS, row_keys
from georeflect.diagnoser.variants import SIX_CLASS_MLP, diagnoser_of
from georeflect.diagnosis_analysis import KEYS, Thresholds, feature_columns, resolve_thresholds


# New - 2026-11-10
@dataclass(frozen=True)
class DiagnoserMapsConfig:
    errors: str
    evidence: str
    pair_maps: str
    scalar_features: str
    feature_transform: str
    labeler: str
    thresholds: dict
    model: str
    model_params: dict
    consistency_clamp: float
    hflip: bool
    splitter: str
    splitter_params: dict
    class_weighting: str
    optimizer_params: dict
    batch_size: int
    max_epochs: int
    patience: int
    seed: int
    # New - 2026-12-05: the diagnoser variant names targets, loss and scores; configs written before it are six-class
    diagnoser: str = SIX_CLASS_MLP
    diagnoser_params: dict = field(default_factory=dict)

    @classmethod
    def from_json(cls, path: str) -> "DiagnoserMapsConfig":
        with open(path) as f:
            d = json.load(f)
        d.setdefault("diagnoser", SIX_CLASS_MLP)
        d.setdefault("diagnoser_params", {})
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"config keys {sorted(d)} != expected {sorted(names)}"
        return cls(**d)


# New - 2026-11-12
@dataclass
class MapsFold:
    scenes: Split
    thresholds: Thresholds
    transform: FeatureTransform
    idx: Dict[str, torch.Tensor]
    scalars: Dict[str, torch.Tensor]
    y: Dict[str, torch.Tensor]
    rows: Dict[str, pd.DataFrame]


def join_store(store: MapStore, table: pd.DataFrame) -> pd.DataFrame:
    # attach the stored pair index to every row of the error and evidence table
    d = store.pairs.reset_index().rename(columns={"index": "pair_index"}).merge(table, on=KEYS, how="inner",
                                                                                validate="one_to_one")
    if len(d) < len(table):
        print(f"warning: {len(table) - len(d)} of {len(table)} table pairs have no pair maps and are dropped; "
              "rebuild the maps for those scenes", flush=True)
    return d


# New - 2026-11-12
def prepare_maps_fold(d: pd.DataFrame, cfg: DiagnoserMapsConfig, fold: int, device: str) -> MapsFold:
    scenes = SPLITTERS[cfg.splitter](scene_table(d), fold, cfg.splitter_params, cfg.seed)
    assert all(scenes[s] for s in SPLITS), f"empty split in {scenes}"
    train = d[d.scene.isin(scenes["train"])]
    # label thresholds and scalar scaling come from training scenes only
    th = resolve_thresholds(train, [cfg.thresholds])[0]
    feats = feature_columns(d, cfg.scalar_features)
    transform = FeatureTransform(feats, cfg.feature_transform).fit(train[feats].to_numpy(float))
    idx, scalars, y, rows = {}, {}, {}, {}
    variant = diagnoser_of(asdict(cfg))
    for s in SPLITS:
        part = d[d.scene.isin(scenes[s])]
        # New - 2026-12-05: the variant's targets (six classes or one flag per fault), unscorable pairs left out
        labels, keep = variant.targets(part, th)
        part = part[keep]
        idx[s] = torch.from_numpy(part.pair_index.to_numpy(np.int64))
        scalars[s] = transform(part[feats].to_numpy(float)).to(device)
        y[s] = torch.from_numpy(labels).to(device)
        rows[s] = row_keys(part)
    return MapsFold(scenes, th, transform, idx, scalars, y, rows)


@torch.no_grad()
def predict_logits(model: nn.Module, store: MapStore, idx: torch.Tensor, scalars: torch.Tensor, clamp: float,
                   batch_size: int) -> torch.Tensor:
    model.eval()
    out = [model(store.batch(idx[i:i + batch_size], clamp), scalars[i:i + batch_size]) for i in range(0, len(idx), batch_size)]
    return torch.cat(out) if out else torch.zeros(0, model.n_classes, device=scalars.device)


def train_maps_fold(store: MapStore, cfg: DiagnoserMapsConfig, data: MapsFold, fold: int, device: str
                    ) -> Tuple[nn.Module, pd.DataFrame, dict]:
    seed = cfg.seed * 1000 + fold
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    n = len(data.idx["train"])
    assert n > 0 and len(data.idx["val"]) > 0, "empty training or validation split"
    # New - 2026-12-05: loss, outputs and the kept-epoch score come from the diagnoser variant
    variant = diagnoser_of(asdict(cfg))
    variant_loss, _, _, loss_info = variant.loss(SimpleNamespace(y={s: t.cpu() for s, t in data.y.items()}, rows=data.rows), device)
    loss_fn = lambda logits, target: variant_loss(logits, target, None)  # noqa: E731
    model = MODELS[cfg.model](in_channels=len(VIEW_CHANNELS), n_scalars=data.scalars["train"].shape[1],
                              n_classes=len(variant.outputs), **cfg.model_params).to(device)
    opt = torch.optim.AdamW(model.parameters(), **cfg.optimizer_params)
    best, history = {"score": -1.0, "epoch": -1, "state": None}, []
    for epoch in range(cfg.max_epochs):
        # 1. one pass over the training pairs, maps assembled on the device per batch
        model.train()
        perm, total = torch.randperm(n, generator=gen), 0.0
        for i in range(0, n, cfg.batch_size):
            p = perm[i:i + cfg.batch_size]
            maps = store.batch(data.idx["train"][p], cfg.consistency_clamp)
            if cfg.hflip:
                flip = (torch.rand(len(p), generator=gen) < 0.5).to(maps.device)
                maps = torch.where(flip[:, None, None, None, None], maps.flip(-1), maps)
            pd_ = p.to(device)
            loss = loss_fn(model(maps, data.scalars["train"][pd_]), data.y["train"][pd_])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(p)
        # 2. validation on held-out scenes; keep the epoch with the best macro-F1
        logits = predict_logits(model, store, data.idx["val"], data.scalars["val"], cfg.consistency_clamp, cfg.batch_size)
        val_loss = loss_fn(logits, data.y["val"]).item()
        m = variant.validation_scores(data.y["val"].cpu().numpy(), logits)
        history.append({"epoch": epoch, "train_loss": total / n, "val_loss": val_loss, **{f"val_{k}": v for k, v in m.items()}})
        print(json.dumps({"fold": fold, **{k: round(v, 4) if isinstance(v, float) else v for k, v in history[-1].items()}}),
              flush=True)
        if m[variant.selection] > best["score"]:
            best = {"score": m[variant.selection], "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
        elif epoch - best["epoch"] >= cfg.patience:
            break
    model.load_state_dict(best["state"])
    summary = {"best_epoch": best["epoch"], f"best_val_{variant.selection}": best["score"], "epochs_run": len(history), **loss_info}
    return model.eval(), pd.DataFrame(history), summary
