from __future__ import annotations

import copy
import json
import os
from dataclasses import asdict, dataclass, fields
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from torch import nn

from georeflect.diagnoser.data import CLASSES, LABELERS, SPLITTERS, UNLABELED, FeatureTransform, Split, scene_table
from georeflect.diagnoser.model import MODELS
from georeflect.diagnosis_analysis import (KEYS, Thresholds, feature_columns, load_joined, require_columns, resolve_thresholds,
                                           six_way_metrics)
from georeflect.registry import Registry

SPLITS = ["train", "val", "test"]


# New - 2026-11-10
@dataclass(frozen=True)
class DiagnoserConfig:
    errors: str
    evidence: str
    features: str
    feature_transform: str
    labeler: str
    thresholds: dict
    model: str
    model_params: dict
    splitter: str
    splitter_params: dict
    class_weighting: str
    optimizer_params: dict
    batch_size: int
    max_epochs: int
    patience: int
    seed: int

    @classmethod
    def from_json(cls, path: str) -> "DiagnoserConfig":
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"config keys {sorted(d)} != expected {sorted(names)}"
        return cls(**d)


CLASS_WEIGHTINGS: Registry[Callable[[np.ndarray], np.ndarray]] = Registry("class weighting")
CLASS_WEIGHTINGS.register("none")(lambda counts: np.ones(len(counts)))
CLASS_WEIGHTINGS.register("inverse_frequency")(
    lambda counts: np.where(counts > 0, counts.sum() / (np.count_nonzero(counts) * np.maximum(counts, 1)), 0.0))


# New - 2026-11-16: per-pair weights from the labels and each pair's dataset
SAMPLE_WEIGHTINGS: Registry[Callable[[np.ndarray, np.ndarray], np.ndarray]] = Registry("sample weighting")


@SAMPLE_WEIGHTINGS.register("dataset_balanced_inverse_frequency")
def dataset_balanced_inverse_frequency(y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    # inverse class frequency inside each dataset, then every dataset carries the same total weight
    assert y.shape == groups.shape and y.ndim == 1, (y.shape, groups.shape)
    names = np.unique(groups)
    w = np.zeros(len(y))
    for g in names:
        m = groups == g
        counts = np.bincount(y[m], minlength=len(CLASSES))
        w[m] = CLASS_WEIGHTINGS["inverse_frequency"](counts)[y[m]] * (len(y) / len(names)) / m.sum()
    return w


def is_sample_weighting(name: str) -> bool:
    assert name in CLASS_WEIGHTINGS or name in SAMPLE_WEIGHTINGS, (
        f"unknown weighting '{name}'; known: {CLASS_WEIGHTINGS.names() + SAMPLE_WEIGHTINGS.names()}")
    return name in SAMPLE_WEIGHTINGS


# New - 2026-11-12
@dataclass
class FoldData:
    scenes: Split
    thresholds: Thresholds
    transform: FeatureTransform
    X: Dict[str, torch.Tensor]
    y: Dict[str, torch.Tensor]
    rows: Dict[str, pd.DataFrame]


# New - 2026-11-12: the joined tables of several tuple sets, concatenated
def load_pairs(errors_roots: List[str], evidence_roots: List[str], errors: str, evidence: str,
               tuples_names: List[str]) -> pd.DataFrame:
    return load_joined(errors_roots, evidence_roots, errors, evidence, tuples_names)


# New - 2026-11-12
def row_keys(df: pd.DataFrame) -> pd.DataFrame:
    return df[KEYS + ["n_views"] + (["dataset"] if "dataset" in df.columns else [])].reset_index(drop=True)


# New - 2026-11-12
def labeled_arrays(df: pd.DataFrame, th: Thresholds, transform: FeatureTransform, labeler: str
                   ) -> Tuple[torch.Tensor, torch.Tensor, pd.DataFrame]:
    labels = LABELERS[labeler](df, th)
    keep = labels != UNLABELED
    d = df[keep]
    X = d[require_columns(d, transform.features, "the checkpoint's feature scaling")].to_numpy(float)
    return transform(X), torch.from_numpy(labels[keep]), row_keys(d)


# New - 2026-11-12
def prepare_fold(df: pd.DataFrame, cfg: DiagnoserConfig, fold: int) -> FoldData:
    scenes = SPLITTERS[cfg.splitter](scene_table(df), fold, cfg.splitter_params, cfg.seed)
    assert all(scenes[s] for s in SPLITS), f"empty split in {scenes}"
    train = df[df.scene.isin(scenes["train"])]
    # the label thresholds and the feature scaling come from training scenes only
    th = resolve_thresholds(train, [cfg.thresholds])[0]
    features = feature_columns(df, cfg.features)
    transform = FeatureTransform(features, cfg.feature_transform).fit(train[features].to_numpy(float))
    parts = {s: labeled_arrays(df[df.scene.isin(scenes[s])], th, transform, cfg.labeler) for s in SPLITS}
    return FoldData(scenes, th, transform, {s: p[0] for s, p in parts.items()}, {s: p[1] for s, p in parts.items()},
                    {s: p[2] for s, p in parts.items()})


# New - 2026-11-12: one implementation, shared with the six-way analysis
def classification_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    return six_way_metrics(y, pred)


@torch.no_grad()
def predict_proba(model: nn.Module, X: torch.Tensor, device: str, batch_size: int = 65536) -> torch.Tensor:
    model.eval()
    return torch.cat([torch.softmax(model(X[i:i + batch_size].to(device)), 1).cpu() for i in range(0, len(X), batch_size)])


# New - 2026-11-16: class weights in the loss, or one weight per pair (weighted batch mean) for a sample weighting
def weighted_loss(name: str, data: FoldData, counts: np.ndarray, device: str):
    if not is_sample_weighting(name):
        weights = torch.tensor(CLASS_WEIGHTINGS[name](counts), dtype=torch.float32, device=device)
        ce = nn.CrossEntropyLoss(weight=weights)
        return weights, lambda logits, y, w: ce(logits, y), None, None
    for s in ("train", "val"):
        assert "dataset" in data.rows[s].columns, f"'{name}' needs each pair's dataset; the {s} rows have none"
    w = {s: torch.tensor(SAMPLE_WEIGHTINGS[name](data.y[s].numpy(), data.rows[s]["dataset"].to_numpy()),
                         dtype=torch.float32, device=device) for s in ("train", "val")}
    ce = nn.CrossEntropyLoss(reduction="none")
    return (torch.ones(len(CLASSES), device=device), lambda logits, y, wb: (ce(logits, y) * wb).sum() / wb.sum(),
            w["train"], w["val"])


def train_fold(cfg: DiagnoserConfig, data: FoldData, fold: int, device: str) -> Tuple[nn.Module, pd.DataFrame, dict]:
    seed = cfg.seed * 1000 + fold
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    assert len(data.y["train"]) > 0 and len(data.y["val"]) > 0, "empty training or validation split"
    Xtr, ytr = data.X["train"].to(device), data.y["train"].to(device)
    Xva, yva = data.X["val"].to(device), data.y["val"].to(device)
    counts = np.bincount(data.y["train"].numpy(), minlength=len(CLASSES))
    absent = [CLASSES[k] for k in range(len(CLASSES)) if counts[k] == 0]
    if absent:
        print(f"warning: no training pairs for classes {absent}; they cannot be learned in this fold. "
              "Loosen the thresholds or add scenes.", flush=True)
    per_pair = is_sample_weighting(cfg.class_weighting)
    weights, loss_fn, w_tr, w_va = weighted_loss(cfg.class_weighting, data, counts, device)
    model = MODELS[cfg.model](Xtr.shape[1], len(CLASSES), **cfg.model_params).to(device)
    opt = torch.optim.AdamW(model.parameters(), **cfg.optimizer_params)
    best, history = {"macro_f1": -1.0, "epoch": -1, "state": None}, []
    for epoch in range(cfg.max_epochs):
        # 1. one pass over the training pairs
        model.train()
        perm, total = torch.randperm(len(Xtr), generator=shuffle).to(device), 0.0
        for i in range(0, len(perm), cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx], None if w_tr is None else w_tr[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        # 2. validation on held-out scenes; keep the best epoch by macro-F1
        model.eval()
        with torch.no_grad():
            logits = model(Xva)
            val_loss = loss_fn(logits, yva, w_va).item()
        m = classification_metrics(yva.cpu().numpy(), logits.argmax(1).cpu().numpy())
        history.append({"epoch": epoch, "train_loss": total / len(perm), "val_loss": val_loss,
                        "val_macro_f1": m["macro_f1"], "val_balanced_accuracy": m["balanced_accuracy"]})
        if m["macro_f1"] > best["macro_f1"]:
            best = {"macro_f1": m["macro_f1"], "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
        elif epoch - best["epoch"] >= cfg.patience:
            break
    model.load_state_dict(best["state"])
    summary = {"best_epoch": best["epoch"], "best_val_macro_f1": best["macro_f1"], "epochs_run": len(history),
               "train_class_counts": {CLASSES[k]: int(c) for k, c in enumerate(counts)},
               "class_weights": {CLASSES[k]: float(w) for k, w in enumerate(weights.cpu())},
               "pair_weighting": cfg.class_weighting if per_pair else None}
    return model.eval(), pd.DataFrame(history), summary


# New - 2026-11-12: each splitter names its test set; for one scene or the fixed split the name is as before
def fold_dirname(fold: int, scenes: Split) -> str:
    return f"fold_{fold}__test_{scenes['test_name']}"


def save_checkpoint(path: str, model: nn.Module, cfg: DiagnoserConfig, data: FoldData, fold: int, summary: dict,
                    metadata: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # New - 2026-11-10: everything but the weights goes through JSON, so the file loads with weights_only=True
    extra = json.loads(json.dumps({
        "format_version": 1, "model": cfg.model,
        "model_init": model.init_args(),
        "classes": CLASSES, "config": asdict(cfg), "fold": fold, "scenes": data.scenes,
        "thresholds": {"label": data.thresholds.label, **data.thresholds.values()},
        "feature_transform": data.transform.state(), "summary": summary, "metadata": metadata}))
    torch.save({"state_dict": model.state_dict(), **extra}, path)


def load_checkpoint(path: str, device: str) -> Tuple[nn.Module, FeatureTransform, Thresholds, dict]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"no checkpoint at {path}; run scripts/train_diagnoser.py for this fold first")
    ck = torch.load(path, map_location=device, weights_only=True)
    assert ck["classes"] == CLASSES, f"checkpoint classes {ck['classes']} != code classes {CLASSES}"
    model = MODELS[ck["model"]](**ck["model_init"]).to(device)
    res = model.load_state_dict(ck["state_dict"], strict=False)
    if res.missing_keys or res.unexpected_keys:
        print(f"warning: checkpoint {path} does not match the model: missing {res.missing_keys}, "
              f"unexpected {res.unexpected_keys}. Retrain, or load with the code revision in its metadata.", flush=True)
    t = ck["thresholds"]
    th = Thresholds(t["label"], t["depth"], t["rotation"], t["translation"], t["match"])
    return model.eval(), FeatureTransform.from_state(ck["feature_transform"]), th, ck


# New - 2026-11-10
def fold_record(ck: dict, ckpt_path: str, split: str, rows: pd.DataFrame, y: np.ndarray, prob: np.ndarray
                ) -> Tuple[pd.DataFrame, dict, pd.DataFrame]:
    out = rows.assign(fold=ck["fold"], label=y, prediction=prob.argmax(1))
    for k, c in enumerate(CLASSES):
        out[f"p_{c}"] = prob[:, k]
    fold = {"fold": ck["fold"], "scenes": " ".join(ck["scenes"][split]), "best_epoch": ck["summary"]["best_epoch"],
            **classification_metrics(y, prob.argmax(1))}
    history = pd.read_csv(os.path.join(os.path.dirname(ckpt_path), "history.csv")).assign(
        fold=ck["fold"], test_scenes=" ".join(ck["scenes"]["test"]), best_epoch=ck["summary"]["best_epoch"])
    return out, fold, history


# New - 2026-11-12: with several datasets, summary.csv gets a dataset column and one pair of rows per dataset
def write_eval(out_dir: str, model_name: str, preds: List[pd.DataFrame], folds: List[dict],
               histories: List[pd.DataFrame]) -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    preds = pd.concat(preds, ignore_index=True)
    y, yhat = preds.label.to_numpy(), preds.prediction.to_numpy()
    preds.to_csv(os.path.join(out_dir, "predictions.csv"), index=False)
    pd.DataFrame(folds).to_csv(os.path.join(out_dir, "folds.csv"), index=False)
    pd.concat(histories, ignore_index=True).to_csv(os.path.join(out_dir, "histories.csv"), index=False)
    cm = pd.DataFrame(confusion_matrix(y, yhat, labels=list(range(len(CLASSES)))), index=[f"true_{c}" for c in CLASSES],
                      columns=[f"predicted_{c}" for c in CLASSES])
    cm.to_csv(os.path.join(out_dir, "confusion_matrix.csv"))
    subsets = [("all", np.ones(len(y), bool))]
    if "dataset" in preds.columns and preds.dataset.nunique() > 1:
        subsets += [(ds, (preds.dataset == ds).to_numpy()) for ds in sorted(preds.dataset.unique())]
    rows = []
    for ds, m in subsets:
        tag = {"dataset": ds} if len(subsets) > 1 else {}
        majority = np.full(int(m.sum()), np.bincount(y[m]).argmax())
        rows += [{"model": model_name, **tag, **classification_metrics(y[m], yhat[m])},
                 {"model": "always_predict_most_common_class", **tag, **classification_metrics(y[m], majority)}]
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    print(pd.DataFrame(folds).to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    print("\n" + cm.to_string(), flush=True)
    print("\n" + summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    return summary
