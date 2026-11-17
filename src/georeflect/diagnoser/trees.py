from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

from georeflect.diagnoser.data import CLASSES, LABELERS, SPLITTERS, UNLABELED, Split, scene_table
from georeflect.diagnoser.training import SPLITS, classification_metrics, row_keys
from georeflect.diagnosis_analysis import CLASSIFIERS, Thresholds, feature_columns, resolve_thresholds

TREE_FORMAT_VERSION = 1


# New - 2026-11-12
@dataclass(frozen=True)
class TreeDiagnoserConfig:
    errors: str
    evidence: str
    features: str
    labeler: str
    thresholds: dict
    classifier: str
    classifier_params: dict
    splitter: str
    splitter_params: dict
    seed: int

    def __post_init__(self):
        assert self.classifier in CLASSIFIERS, f"unknown classifier '{self.classifier}'; known: {CLASSIFIERS.names()}"
        assert self.labeler in LABELERS and self.splitter in SPLITTERS, (self.labeler, self.splitter)

    @classmethod
    def from_json(cls, path: str) -> "TreeDiagnoserConfig":
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"config keys {sorted(d)} != expected {sorted(names)}"
        return cls(**d)


# New - 2026-11-12
@dataclass
class TreeRound:
    scenes: Split
    thresholds: Thresholds
    features: List[str]
    X: Dict[str, np.ndarray]
    y: Dict[str, np.ndarray]
    rows: Dict[str, pd.DataFrame]


# New - 2026-11-12: same splits, thresholds and labels as the MLP diagnoser; trees take raw features with NaN
def prepare_tree_round(df: pd.DataFrame, cfg: TreeDiagnoserConfig, fold: int) -> TreeRound:
    scenes = SPLITTERS[cfg.splitter](scene_table(df), fold, cfg.splitter_params, cfg.seed)
    assert all(scenes[s] for s in SPLITS), f"empty split in {scenes}"
    th = resolve_thresholds(df[df.scene.isin(scenes["train"])], [cfg.thresholds])[0]
    features = feature_columns(df, cfg.features)
    X, y, rows = {}, {}, {}
    for s in SPLITS:
        part = df[df.scene.isin(scenes[s])]
        labels = LABELERS[cfg.labeler](part, th)
        keep = labels != UNLABELED
        X[s], y[s], rows[s] = part[features].to_numpy(np.float64)[keep], labels[keep], row_keys(part[keep])
    return TreeRound(scenes, th, features, X, y, rows)


# New - 2026-11-12
def predict_six_way(model, X: np.ndarray) -> np.ndarray:
    # classes absent from a round's training pairs get probability 0
    prob = np.zeros((len(X), len(CLASSES)))
    if len(X):
        prob[:, model.classes_.astype(int)] = model.predict_proba(X)
    return prob


# New - 2026-11-12
def fit_tree_round(cfg: TreeDiagnoserConfig, data: TreeRound) -> Tuple[object, dict]:
    assert len(data.y["train"]) and len(data.y["val"]), "empty training or validation split"
    counts = np.bincount(data.y["train"], minlength=len(CLASSES))
    absent = [CLASSES[k] for k in range(len(CLASSES)) if counts[k] == 0]
    if absent:
        print(f"warning: no training pairs for classes {absent}; they cannot be predicted in this round. "
              "Loosen the thresholds or add scenes.", flush=True)
    model = CLASSIFIERS[cfg.classifier](cfg.classifier_params, cfg.seed).fit(data.X["train"], data.y["train"])
    val = classification_metrics(data.y["val"], predict_six_way(model, data.X["val"]).argmax(1))
    summary = {"train_class_counts": {CLASSES[k]: int(c) for k, c in enumerate(counts)},
               "val_macro_f1": val["macro_f1"], "val_balanced_accuracy": val["balanced_accuracy"],
               "n_iter": int(getattr(model, "n_iter_", -1))}
    return model, summary


# New - 2026-11-12
def save_tree_round(path: str, model, cfg: TreeDiagnoserConfig, data: TreeRound, fold: int, summary: dict,
                    metadata: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump({"format_version": TREE_FORMAT_VERSION, "model": model, "classes": CLASSES, "config": asdict(cfg),
                 "fold": fold, "scenes": data.scenes, "features": data.features,
                 "thresholds": {"label": data.thresholds.label, **data.thresholds.values()},
                 "summary": summary, "metadata": metadata}, path)
