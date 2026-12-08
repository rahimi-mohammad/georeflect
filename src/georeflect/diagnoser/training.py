from __future__ import annotations

import copy
import json
import os
from dataclasses import MISSING, asdict, dataclass, field, fields
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch import nn

from georeflect.diagnoser.data import CLASSES, LABELERS, SPLITTERS, UNLABELED, FeatureTransform, Split, scene_table
from georeflect.diagnoser.inputs import EVIDENCE_BLOCK, EVIDENCE_ONLY, INPUTS, DiagnoserInputs, EvidenceBlock
from georeflect.diagnoser.model import MODELS
# New - 2026-11-19: the weightings moved to variants.py and stay importable from here
from georeflect.diagnoser.variants import (CLASS_WEIGHTINGS, DIAGNOSERS, SAMPLE_WEIGHTINGS, SIX_CLASS_MLP,  # noqa: F401
                                           Diagnoser, dataset_balanced_inverse_frequency, diagnoser_of,
                                           is_sample_weighting, weighted_loss, write_six_class_tables)
from georeflect.diagnosis_analysis import KEYS, Thresholds, load_joined, require_columns, resolve_thresholds, six_way_metrics

SPLITS = ["train", "val", "test"]
CHECKPOINT_FORMAT_VERSION = 2


# New - 2026-11-10
@dataclass(frozen=True)
class DiagnoserConfig:
    errors: str
    evidence: Union[str, List[str]]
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
    # New - 2026-11-19: classifier variant and input construction, chosen independently; absent = six-class MLP on evidence only
    diagnoser: str = SIX_CLASS_MLP
    diagnoser_params: dict = field(default_factory=dict)
    inputs: str = EVIDENCE_ONLY
    inputs_params: dict = field(default_factory=dict)

    def __post_init__(self):
        assert self.diagnoser in DIAGNOSERS, f"unknown diagnoser '{self.diagnoser}'; known: {DIAGNOSERS.names()}"
        assert self.inputs in INPUTS, f"unknown diagnoser inputs '{self.inputs}'; known: {INPUTS.names()}"

    @classmethod
    def from_json(cls, path: str) -> "DiagnoserConfig":
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        required = {f.name for f in fields(cls) if f.default is MISSING and f.default_factory is MISSING}
        assert required <= set(d) <= names, (f"config {path}: missing keys {sorted(required - set(d))}, "
                                             f"unknown keys {sorted(set(d) - names)}")
        return cls(**d)


# New - 2026-11-12
@dataclass
class FoldData:
    scenes: Split
    thresholds: Thresholds
    inputs: DiagnoserInputs
    X: Dict[str, torch.Tensor]
    y: Dict[str, torch.Tensor]
    rows: Dict[str, pd.DataFrame]

    @property
    def transform(self) -> FeatureTransform:
        return self.inputs.evidence_transform()


# New - 2026-11-12: the joined tables of several tuple sets, concatenated
def load_pairs(errors_roots: List[str], evidence_roots: List[str], errors: str, evidence: Union[str, List[str]],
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


# New - 2026-11-19: targets from the diagnoser variant, inputs from the input blocks; neither knows the other
def target_arrays(df: pd.DataFrame, th: Thresholds, inputs: DiagnoserInputs, variant: Diagnoser
                  ) -> Tuple[torch.Tensor, torch.Tensor, pd.DataFrame]:
    y, keep = variant.targets(df, th)
    d = df[keep]
    return inputs(d), torch.from_numpy(y), row_keys(d)


# New - 2026-11-12
def prepare_fold(df: pd.DataFrame, cfg: DiagnoserConfig, fold: int) -> FoldData:
    scenes = SPLITTERS[cfg.splitter](scene_table(df), fold, cfg.splitter_params, cfg.seed)
    assert all(scenes[s] for s in SPLITS), f"empty split in {scenes}"
    train = df[df.scene.isin(scenes["train"])]
    # the label thresholds and the feature scaling come from training scenes only
    th = resolve_thresholds(train, [cfg.thresholds])[0]
    # New - 2026-11-19
    config = asdict(cfg)
    variant, inputs = diagnoser_of(config), DiagnoserInputs.from_config(config, df).fit(train)
    parts = {s: target_arrays(df[df.scene.isin(scenes[s])], th, inputs, variant) for s in SPLITS}
    return FoldData(scenes, th, inputs, {s: p[0] for s, p in parts.items()}, {s: p[1] for s, p in parts.items()},
                    {s: p[2] for s, p in parts.items()})


# New - 2026-11-12: one implementation, shared with the six-way analysis
def classification_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    return six_way_metrics(y, pred)


# New - 2026-11-19: softmax over the six classes unless a variant reads the logits its own way
@torch.no_grad()
def predict_proba(model: nn.Module, X: torch.Tensor, device: str, batch_size: int = 65536,
                  variant: Optional[Diagnoser] = None) -> torch.Tensor:
    model.eval()
    read = (lambda logits: torch.softmax(logits, 1)) if variant is None else variant.probabilities
    return torch.cat([read(model(X[i:i + batch_size].to(device))).cpu() for i in range(0, len(X), batch_size)])


def train_fold(cfg: DiagnoserConfig, data: FoldData, fold: int, device: str) -> Tuple[nn.Module, pd.DataFrame, dict]:
    seed = cfg.seed * 1000 + fold
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    assert len(data.y["train"]) > 0 and len(data.y["val"]) > 0, "empty training or validation split"
    Xtr, ytr = data.X["train"].to(device), data.y["train"].to(device)
    Xva, yva = data.X["val"].to(device), data.y["val"].to(device)
    # New - 2026-11-19: the variant gives the loss, the number of logits and the validation score that keeps an epoch
    variant = diagnoser_of(asdict(cfg))
    loss_fn, w_tr, w_va, loss_summary = variant.loss(data, device)
    model = MODELS[cfg.model](Xtr.shape[1], len(variant.outputs), **cfg.model_params).to(device)
    opt = torch.optim.AdamW(model.parameters(), **cfg.optimizer_params)
    y_val = yva.cpu().numpy()
    best, history = {"score": -1.0, "epoch": -1, "state": None}, []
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
        # 2. validation on held-out scenes; keep the best epoch by the variant's selection score
        model.eval()
        with torch.no_grad():
            logits = model(Xva)
            val_loss = loss_fn(logits, yva, w_va).item()
        m = variant.validation_scores(y_val, logits)
        history.append({"epoch": epoch, "train_loss": total / len(perm), "val_loss": val_loss,
                        **{f"val_{k}": v for k, v in m.items()}})
        if m[variant.selection] > best["score"]:
            best = {"score": m[variant.selection], "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
        elif epoch - best["epoch"] >= cfg.patience:
            break
    model.load_state_dict(best["state"])
    summary = {"best_epoch": best["epoch"], f"best_val_{variant.selection}": best["score"], "epochs_run": len(history),
               **loss_summary}
    return model.eval(), pd.DataFrame(history), summary


# New - 2026-11-12: each splitter names its test set; for one scene or the fixed split the name is as before
def fold_dirname(fold: int, scenes: Split) -> str:
    return f"fold_{fold}__test_{scenes['test_name']}"


def save_checkpoint(path: str, model: nn.Module, cfg, data, fold: int, summary: dict, metadata: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # New - 2026-11-19: MLP folds also store their variant fields and input blocks; the map pipeline keeps its old layout
    mlp = isinstance(cfg, DiagnoserConfig)
    # New - 2026-12-05: the map pipeline stores its variant fields as well (a six-class map checkpoint keeps "classes")
    variant_fields = diagnoser_of(asdict(cfg)).checkpoint_fields()
    input_fields = {"inputs": data.inputs.state()} if mlp else {}
    # New - 2026-11-10: everything but the weights goes through JSON, so the file loads with weights_only=True
    extra = json.loads(json.dumps({
        "format_version": CHECKPOINT_FORMAT_VERSION if mlp else 1, "model": cfg.model,
        "model_init": model.init_args(),
        **variant_fields, "config": asdict(cfg), "fold": fold, "scenes": data.scenes,
        "thresholds": {"label": data.thresholds.label, **data.thresholds.values()},
        "feature_transform": data.transform.state(), **input_fields, "summary": summary, "metadata": metadata}))
    torch.save({"state_dict": model.state_dict(), **extra}, path)


def load_checkpoint(path: str, device: str) -> Tuple[nn.Module, FeatureTransform, Thresholds, dict]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"no checkpoint at {path}; run scripts/train_diagnoser.py for this fold first")
    ck = torch.load(path, map_location=device, weights_only=True)
    # New - 2026-11-19: the variant named in the stored config checks its own fields
    variant = checkpoint_diagnoser(ck)
    variant.check_checkpoint(ck)
    model = MODELS[ck["model"]](**ck["model_init"]).to(device)
    assert model.n_classes == len(variant.outputs), (
        f"checkpoint {path} has {model.n_classes} logits but diagnoser '{variant.name}' reads {len(variant.outputs)}")
    res = model.load_state_dict(ck["state_dict"], strict=False)
    if res.missing_keys or res.unexpected_keys:
        print(f"warning: checkpoint {path} does not match the model: missing {res.missing_keys}, "
              f"unexpected {res.unexpected_keys}. Retrain, or load with the code revision in its metadata.", flush=True)
    t = ck["thresholds"]
    th = Thresholds(t["label"], t["depth"], t["rotation"], t["translation"], t["match"])
    return model.eval(), FeatureTransform.from_state(ck["feature_transform"]), th, ck


# New - 2026-11-19: checkpoints written before the variants are the six-class MLP on evidence only
def checkpoint_diagnoser(ck: dict) -> Diagnoser:
    variant = diagnoser_of(ck["config"])
    assert ck.get("diagnoser", SIX_CLASS_MLP) == variant.name, (ck.get("diagnoser"), variant.name)
    return variant


# New - 2026-11-19
def checkpoint_inputs(ck: dict) -> DiagnoserInputs:
    if "inputs" in ck:
        return DiagnoserInputs.from_state(ck["inputs"])
    return DiagnoserInputs(EVIDENCE_ONLY, {EVIDENCE_BLOCK: EvidenceBlock(FeatureTransform.from_state(ck["feature_transform"]))})


# New - 2026-11-10
def fold_record(ck: dict, ckpt_path: str, split: str, rows: pd.DataFrame, y: np.ndarray, prob: np.ndarray
                ) -> Tuple[pd.DataFrame, dict, pd.DataFrame]:
    # New - 2026-11-19: the checkpoint's variant names the prediction columns and the scores
    variant = checkpoint_diagnoser(ck)
    out = variant.prediction_table(rows.assign(fold=ck["fold"]), y, prob)
    fold = {"fold": ck["fold"], "scenes": " ".join(ck["scenes"][split]), "best_epoch": ck["summary"]["best_epoch"],
            **variant.scores(y, prob)}
    history = pd.read_csv(os.path.join(os.path.dirname(ckpt_path), "history.csv")).assign(
        fold=ck["fold"], test_scenes=" ".join(ck["scenes"]["test"]), best_epoch=ck["summary"]["best_epoch"])
    return out, fold, history


# New - 2026-11-12: with several datasets, summary.csv gets a dataset column and one pair of rows per dataset
def write_eval(out_dir: str, model_name: str, preds: List[pd.DataFrame], folds: List[dict],
               histories: List[pd.DataFrame], variant: Optional[Diagnoser] = None) -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    preds = pd.concat(preds, ignore_index=True)
    preds.to_csv(os.path.join(out_dir, "predictions.csv"), index=False)
    pd.DataFrame(folds).to_csv(os.path.join(out_dir, "folds.csv"), index=False)
    pd.concat(histories, ignore_index=True).to_csv(os.path.join(out_dir, "histories.csv"), index=False)
    print(pd.DataFrame(folds).to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    # New - 2026-11-19: the summary tables belong to the variant; without one they are the six-class tables
    if variant is None:
        return write_six_class_tables(out_dir, model_name, preds)
    return variant.write_tables(out_dir, model_name, preds)
