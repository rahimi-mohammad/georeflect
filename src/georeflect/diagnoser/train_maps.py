from __future__ import annotations

import copy
import json
from dataclasses import dataclass, fields
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn

from georeflect.diagnoser.data import CLASSES, LABELERS, SPLITTERS, UNLABELED, FeatureTransform, Split, scene_table
from georeflect.diagnoser.model import MODELS
from georeflect.diagnoser.pair_maps import VIEW_CHANNELS, MapStore
from georeflect.diagnoser.training import CLASS_WEIGHTINGS, SPLITS, classification_metrics, row_keys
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

    @classmethod
    def from_json(cls, path: str) -> "DiagnoserMapsConfig":
        with open(path) as f:
            d = json.load(f)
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
    for s in SPLITS:
        part = d[d.scene.isin(scenes[s])]
        labels = LABELERS[cfg.labeler](part, th)
        keep = labels != UNLABELED
        part = part[keep]
        idx[s] = torch.from_numpy(part.pair_index.to_numpy(np.int64))
        scalars[s] = transform(part[feats].to_numpy(float)).to(device)
        y[s] = torch.from_numpy(labels[keep]).to(device)
        rows[s] = row_keys(part)
    return MapsFold(scenes, th, transform, idx, scalars, y, rows)


@torch.no_grad()
def predict_logits(model: nn.Module, store: MapStore, idx: torch.Tensor, scalars: torch.Tensor, clamp: float,
                   batch_size: int) -> torch.Tensor:
    model.eval()
    out = [model(store.batch(idx[i:i + batch_size], clamp), scalars[i:i + batch_size]) for i in range(0, len(idx), batch_size)]
    return torch.cat(out) if out else torch.zeros(0, len(CLASSES), device=scalars.device)


def train_maps_fold(store: MapStore, cfg: DiagnoserMapsConfig, data: MapsFold, fold: int, device: str
                    ) -> Tuple[nn.Module, pd.DataFrame, dict]:
    seed = cfg.seed * 1000 + fold
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    n = len(data.idx["train"])
    assert n > 0 and len(data.idx["val"]) > 0, "empty training or validation split"
    counts = np.bincount(data.y["train"].cpu().numpy(), minlength=len(CLASSES))
    absent = [CLASSES[k] for k in range(len(CLASSES)) if counts[k] == 0]
    if absent:
        print(f"warning: no training pairs for classes {absent}; they cannot be learned in this fold", flush=True)
    weights = torch.tensor(CLASS_WEIGHTINGS[cfg.class_weighting](counts), dtype=torch.float32, device=device)
    model = MODELS[cfg.model](in_channels=len(VIEW_CHANNELS), n_scalars=data.scalars["train"].shape[1],
                              n_classes=len(CLASSES), **cfg.model_params).to(device)
    opt = torch.optim.AdamW(model.parameters(), **cfg.optimizer_params)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    best, history = {"macro_f1": -1.0, "epoch": -1, "state": None}, []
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
        m = classification_metrics(data.y["val"].cpu().numpy(), logits.argmax(1).cpu().numpy())
        history.append({"epoch": epoch, "train_loss": total / n, "val_loss": val_loss, "val_macro_f1": m["macro_f1"],
                        "val_balanced_accuracy": m["balanced_accuracy"]})
        print(json.dumps({"fold": fold, **{k: round(v, 4) if isinstance(v, float) else v for k, v in history[-1].items()}}),
              flush=True)
        if m["macro_f1"] > best["macro_f1"]:
            best = {"macro_f1": m["macro_f1"], "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
        elif epoch - best["epoch"] >= cfg.patience:
            break
    model.load_state_dict(best["state"])
    summary = {"best_epoch": best["epoch"], "best_val_macro_f1": best["macro_f1"], "epochs_run": len(history),
               "train_class_counts": {CLASSES[k]: int(c) for k, c in enumerate(counts)},
               "class_weights": {CLASSES[k]: float(w) for k, w in enumerate(weights.cpu())}}
    return model.eval(), pd.DataFrame(history), summary
