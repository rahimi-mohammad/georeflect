from __future__ import annotations

import copy
import json
import os
import time
from dataclasses import MISSING, asdict, dataclass, field, fields
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from georeflect.diagnoser.data import SPLITTERS, Split
from georeflect.diagnosis_analysis import VARIABLES
from georeflect.data.locate import find_files
from georeflect.trained_correctors.inputs import PAIR_KEYS, VIEW_ROW_KEYS, InputStore
from georeflect.trained_correctors.pipeline import NEEDS_DIAGNOSIS, SWITCHES, DiagnosisSpec
from georeflect.trained_correctors.variants import ALL, PAIR, TRAINED, VIEW, TrainedCorrector, build

CHECKPOINT_FORMAT_VERSION = 1
SPLITS = ["train", "val", "test"]


# New - 2026-11-21
@dataclass(frozen=True)
class TrainedCorrectorConfig:
    variable: str
    corrector: str
    corrector_params: dict
    inputs: str
    thresholds: dict
    injection: dict
    splitter: str
    splitter_params: dict
    optimizer_params: dict
    grad_clip_norm: float
    batch_size: int
    max_epochs: int
    patience: int
    seed: int
    # New - 2026-11-22: what switches the corrector on for its training rows (absent = the true labels), the diagnosis it
    # may read, and the corrector config whose rounds it starts from (absent = from scratch)
    switch: str = "true_labels"
    diagnosis: dict = field(default_factory=dict)
    init_from: str = ""

    def __post_init__(self):
        assert self.variable in VARIABLES, f"unknown variable '{self.variable}'; known: {VARIABLES}"
        assert self.corrector in TRAINED[self.variable], \
            f"unknown {self.variable} corrector '{self.corrector}'; known: {TRAINED[self.variable].names()}"
        assert self.splitter in SPLITTERS, f"unknown splitter '{self.splitter}'; known: {SPLITTERS.names()}"
        assert self.batch_size > 0 and self.max_epochs > 0 and self.patience > 0 and self.grad_clip_norm > 0, self
        assert self.switch in SWITCHES, f"unknown switch '{self.switch}'; known: {SWITCHES.names()}"
        reads = bool(self.corrector_params.get("diagnosis_inputs", False))
        assert self.diagnosis or not (reads or self.switch in NEEDS_DIAGNOSIS), \
            f"switch '{self.switch}' with diagnosis_inputs={reads} needs a 'diagnosis' (diagnoser, view_reduction, view_flag_at)"
        if self.diagnosis:
            DiagnosisSpec.from_dict(self.diagnosis)
        assert not (self.injection and self.switch in NEEDS_DIAGNOSIS), \
            "injected faults have no diagnosis; leave 'injection' empty when the diagnoser's flags switch the corrector"

    @classmethod
    def from_json(cls, path: str) -> "TrainedCorrectorConfig":
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        required = {f.name for f in fields(cls) if f.default is MISSING and f.default_factory is MISSING}
        assert required <= set(d) <= names, (f"config {path}: missing keys {sorted(required - set(d))}, "
                                             f"unknown keys {sorted(set(d) - names)}")
        return cls(**d)

    def spec(self) -> DiagnosisSpec:
        return DiagnosisSpec.from_dict(self.diagnosis)

    def level(self) -> str:
        return TRAINED[self.variable][self.corrector].level


def make_corrector(cfg: TrainedCorrectorConfig, store: InputStore) -> TrainedCorrector:
    return build(cfg.variable, cfg.corrector, cfg.corrector_params, cfg.thresholds, store.meta, cfg.injection)


def level_table(store: InputStore, level: str) -> pd.DataFrame:
    return store.pairs if level == PAIR else store.views


def row_keys(store: InputStore, level: str, idx: np.ndarray) -> pd.DataFrame:
    return level_table(store, level).iloc[idx][PAIR_KEYS if level == PAIR else VIEW_ROW_KEYS].reset_index(drop=True)


def round_scenes(store: InputStore, cfg: TrainedCorrectorConfig, fold: int, splitter_params: Optional[dict] = None) -> Split:
    params = cfg.splitter_params if splitter_params is None else splitter_params
    scenes = SPLITTERS[cfg.splitter](store.scene_table(), fold, params, cfg.seed)
    assert all(scenes[s] for s in SPLITS), f"empty split in {scenes}"
    return scenes


# New - 2026-11-27: validation scenes without a row to learn from (over the cutoff, unless the corrector learns from every row)
# leave a round no epoch to keep, so that round alone draws more of them; the reference labels decide, so that both stages of a
# corrector split every round alike
def validated_round_scenes(store: InputStore, corrector: TrainedCorrector, cfg: TrainedCorrectorConfig, fold: int) -> Split:
    eligible, wrong = corrector.labels(store)
    learnable = eligible if corrector.trains_on == ALL else wrong
    scene = level_table(store, corrector.level).scene.to_numpy()
    configured = scenes = round_scenes(store, cfg, fold)
    assert (learnable & ~np.isin(scene, scenes["test"])).any(), \
        f"round {fold}: no {cfg.variable} row to learn from outside the test scenes {scenes['test']}; this round cannot train"
    params = dict(cfg.splitter_params)
    while not (learnable & np.isin(scene, scenes["val"])).any():
        assert "n_val_scenes" in params, \
            f"round {fold}: no {cfg.variable} row to learn from in the validation scenes {scenes['val']}; choose other ones"
        params["n_val_scenes"] += 1
        scenes = round_scenes(store, cfg, fold, params)
    if scenes != configured:
        print(f"warning: round {fold}: the validation scenes {configured['val']} hold no {cfg.variable} row to learn from, "
              f"so no epoch could be kept; this round validates on {scenes['val']} (n_val_scenes {params['n_val_scenes']}). "
              "Raise n_val_scenes in the config to give every round the same number of validation scenes.", flush=True)
    return scenes


# New - 2026-11-21: per split, the rows a corrector learns from as they are ('natural') and the correct rows that take injected faults ('pool')
@dataclass
class RoundData:
    scenes: Split
    natural: Dict[str, torch.Tensor]
    pool: Dict[str, torch.Tensor]
    test: torch.Tensor


def round_data(store: InputStore, corrector: TrainedCorrector, cfg: TrainedCorrectorConfig, fold: int) -> RoundData:
    # New - 2026-11-27
    scenes = validated_round_scenes(store, corrector, cfg, fold)
    eligible, _ = corrector.labels(store)
    # New - 2026-11-22: 'on' is where the configured switch turns the corrector on
    on = corrector.switched(store, cfg.switch)
    scene = level_table(store, corrector.level).scene.to_numpy()
    natural, pool = {}, {}
    for s in ("train", "val"):
        inside = np.isin(scene, scenes[s])
        learn = eligible if corrector.trains_on == ALL else on
        natural[s] = torch.from_numpy(np.flatnonzero(inside & learn))
        pool[s] = torch.from_numpy(np.flatnonzero(inside & eligible & ~on))
    return RoundData(scenes, natural, pool, torch.from_numpy(np.flatnonzero(np.isin(scene, scenes["test"]) & eligible)))


def _with_injected(natural: torch.Tensor, pool: torch.Tensor, per_natural: float, generator: torch.Generator
                   ) -> Tuple[torch.Tensor, torch.Tensor]:
    n = min(len(pool), int(round(per_natural * len(natural))))
    drawn = pool[torch.randperm(len(pool), generator=generator)[:n]]
    return torch.cat([natural, drawn]), torch.cat([torch.zeros(len(natural), dtype=torch.bool), torch.ones(n, dtype=torch.bool)])


@torch.no_grad()
def validation_loss(corrector: TrainedCorrector, store: InputStore, data: RoundData, batch_size: int, seed: int) -> float:
    # the same injected faults and the same part of the matches at every call
    gen = torch.Generator().manual_seed(seed)
    idx, injected = _with_injected(data.natural["val"], data.pool["val"], corrector.per_natural, gen)
    corrector.eval()
    total = 0.0
    for i in range(0, len(idx), batch_size):
        total += corrector.loss(store, idx[i:i + batch_size], injected[i:i + batch_size], gen).item() * len(idx[i:i + batch_size])
    return total / len(idx)


# New - 2026-11-21
def train_round(store: InputStore, cfg: TrainedCorrectorConfig, corrector: TrainedCorrector, data: RoundData, fold: int,
                max_epochs: Optional[int] = None) -> Tuple[pd.DataFrame, dict]:
    seed = cfg.seed * 1000 + fold
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    assert len(data.natural["train"]) > 0, f"no training rows for the {cfg.variable} corrector in fold {fold}: scenes {data.scenes['train']}"
    assert len(data.natural["val"]) > 0, \
        f"no validation rows for the {cfg.variable} corrector in fold {fold}: scenes {data.scenes['val']}; raise n_val_scenes"
    opt = torch.optim.AdamW(corrector.parameters(), **cfg.optimizer_params)
    epochs = cfg.max_epochs if max_epochs is None else min(cfg.max_epochs, max_epochs)
    best, history, t0 = {"loss": float("inf"), "epoch": -1, "state": None}, [], time.time()
    for epoch in range(epochs):
        # 1. one pass over the natural rows and a fresh draw of injected ones
        corrector.train()
        idx, injected = _with_injected(data.natural["train"], data.pool["train"], corrector.per_natural, gen)
        perm, total = torch.randperm(len(idx), generator=gen), 0.0
        for i in range(0, len(perm), cfg.batch_size):
            p = perm[i:i + cfg.batch_size]
            loss = corrector.loss(store, idx[p], injected[p], gen)
            assert torch.isfinite(loss), f"non-finite loss in fold {fold}, epoch {epoch}; lower optimizer_params['lr']"
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(corrector.parameters(), cfg.grad_clip_norm)
            opt.step()
            total += loss.item() * len(p)
        # 2. validation scenes; keep the epoch with the lowest loss
        val = validation_loss(corrector, store, data, cfg.batch_size, seed + 1)
        assert np.isfinite(val), f"non-finite validation loss in fold {fold}, epoch {epoch}; lower optimizer_params['lr']"
        history.append({"epoch": epoch, "train_loss": total / len(perm), "val_loss": val, "seconds": round(time.time() - t0, 1)})
        print(json.dumps({"variable": cfg.variable, "fold": fold, **{k: round(v, 5) if isinstance(v, float) else v
                                                                      for k, v in history[-1].items()}}), flush=True)
        if val < best["loss"]:
            best = {"loss": val, "epoch": epoch, "state": copy.deepcopy(corrector.state_dict())}
        elif epoch - best["epoch"] >= cfg.patience:
            break
    corrector.load_state_dict(best["state"])
    corrector.eval()
    summary = {"best_epoch": best["epoch"], "best_val_loss": best["loss"], "epochs_run": len(history),
               "seconds": round(time.time() - t0, 1), "max_epochs_used": epochs, "rows": round_rows(data),
               "parameters": sum(p.numel() for p in corrector.parameters()), "kept_start_weights": False}
    return pd.DataFrame(history), summary


def round_rows(data: RoundData) -> dict:
    return {"train_natural": len(data.natural["train"]), "train_pool": len(data.pool["train"]),
            "val_natural": len(data.natural["val"]), "val_pool": len(data.pool["val"]), "test": len(data.test)}


# New - 2026-11-27: a round that starts from another config's weights keeps them when its training or validation scenes hold no
# row it is switched on for, since it could neither learn nor keep an epoch; the summary has the keys of train_round
def keep_start_round(corrector: TrainedCorrector, data: RoundData, fold: int, variable: str) -> Tuple[pd.DataFrame, dict]:
    assert not (len(data.natural["train"]) and len(data.natural["val"])), "this round has rows to train and validate on"
    print(f"warning: round {fold}: the {variable} corrector is switched on for {len(data.natural['train'])} training and "
          f"{len(data.natural['val'])} validation rows, so it keeps the weights it starts from. Switch it on for more rows "
          "(e.g. a lower flag threshold) to train this round.", flush=True)
    corrector.eval()
    summary = {"best_epoch": -1, "best_val_loss": None, "epochs_run": 0, "seconds": 0.0, "max_epochs_used": 0,
               "rows": round_rows(data), "parameters": sum(p.numel() for p in corrector.parameters()), "kept_start_weights": True}
    return pd.DataFrame(columns=["epoch", "train_loss", "val_loss", "seconds"]), summary


# New - 2026-11-22: start a round from the same round of another corrector config; inputs that config did not have start at zero weight
def initialize_from(corrector: TrainedCorrector, roots: List[str], init_from: str, tuples_name: str, fold: int, scenes: Split,
                    device: str) -> dict:
    files = find_files(roots, init_from, tuples_name, fold_dirname(fold, scenes), "checkpoint.pt")
    assert len(files) == 1, (f"expected one checkpoint '{init_from}/{tuples_name}/{fold_dirname(fold, scenes)}/checkpoint.pt' under {roots}, "
                             f"found {files}; train that config's fold {fold} first")
    ck = torch.load(files[0], map_location=device, weights_only=True)
    assert ck["scenes"] == json.loads(json.dumps(scenes)), \
        f"{files[0]} was trained on another split: {ck['scenes']} != {scenes}; the two configs must share splitter and seed"
    grown = corrector.load_grown(ck["state_dict"])
    return {"init_from": init_from, "init_checkpoint": files[0], "init_grown": grown, "init_best_val_loss": ck["summary"]["best_val_loss"]}


def fold_dirname(fold: int, scenes: Split) -> str:
    return f"fold_{fold}__test_{scenes['test_name']}"


def save_checkpoint(path: str, corrector: TrainedCorrector, cfg: TrainedCorrectorConfig, scenes: Split, fold: int, summary: dict,
                    metadata: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # everything but the weights goes through JSON, so the file loads with weights_only=True
    extra = json.loads(json.dumps({"format_version": CHECKPOINT_FORMAT_VERSION, "variable": cfg.variable, "corrector": cfg.corrector,
                                   "init_args": corrector.init_args(), "config": asdict(cfg), "fold": fold, "scenes": scenes,
                                   "summary": summary, "metadata": metadata}))
    torch.save({"state_dict": corrector.state_dict(), **extra}, path)


def load_checkpoint(path: str, device: str) -> Tuple[TrainedCorrector, dict]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"no checkpoint at {path}; run scripts/train_corrector.py for this fold first")
    ck = torch.load(path, map_location=device, weights_only=True)
    assert ck["format_version"] == CHECKPOINT_FORMAT_VERSION, f"{path}: checkpoint format {ck['format_version']}, code reads {CHECKPOINT_FORMAT_VERSION}"
    corrector = build(ck["variable"], ck["corrector"], **ck["init_args"]).to(device)
    res = corrector.load_state_dict(ck["state_dict"], strict=False)
    if res.missing_keys or res.unexpected_keys:
        print(f"warning: checkpoint {path} does not match the corrector: missing {res.missing_keys}, "
              f"unexpected {res.unexpected_keys}. Retrain, or load with the code revision in its metadata.", flush=True)
    return corrector.eval(), ck


def rows_of_scenes(store: InputStore, corrector: TrainedCorrector, scenes: List[str]) -> torch.Tensor:
    eligible, _ = corrector.labels(store)
    scene = level_table(store, corrector.level).scene.to_numpy()
    return torch.from_numpy(np.flatnonzero(np.isin(scene, scenes) & eligible))


# New - 2026-11-21: every scorable row of the given scenes through the corrector, one table row each
@torch.no_grad()
def propose_rows(corrector: TrainedCorrector, store: InputStore, idx: torch.Tensor, batch_size: int) -> pd.DataFrame:
    corrector.eval()
    _, on = corrector.labels(store)
    parts: List[Dict[str, np.ndarray]] = []
    order: List[np.ndarray] = []
    if corrector.level == PAIR:
        for i in range(0, len(idx), batch_size):
            part = idx[i:i + batch_size]
            parts.append({k: v.detach().cpu().numpy() for k, v in corrector.propose(store, part).items()})
            order.append(part.numpy())
    else:
        # the full-resolution depth ratios are read one scene at a time
        scene = store.views.scene.to_numpy()[idx.numpy()]
        within = store.views.scene_view.to_numpy()
        for name in sorted(set(scene)):
            rows = idx[torch.from_numpy(np.flatnonzero(scene == name))]
            full = store.log_ratio(name)
            for i in range(0, len(rows), batch_size):
                part = rows[i:i + batch_size]
                ratio = torch.from_numpy(full[within[part.numpy()]]).to(store.device)
                parts.append({k: v.detach().cpu().numpy() for k, v in corrector.propose(store, part, ratio).items()})
                order.append(part.numpy())
    assert parts, "no rows to score"
    rows = np.concatenate(order)
    out = row_keys(store, corrector.level, rows)
    out["label_on"] = on[rows].astype(int)
    for k in parts[0]:
        out[k] = np.concatenate([p[k] for p in parts])
    return out
