from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional, Tuple, Type

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix
from torch import nn

from georeflect.diagnoser.data import CLASSES, LABELERS, UNLABELED
from georeflect.diagnosis_analysis import Thresholds, fault_flags, six_way_metrics
from georeflect.registry import Registry

SIX_CLASS_MLP, MULTILABEL_MLP = "six_class_mlp", "multilabel_mlp"
FAULT_TARGETS = ["match", "depth", "translation", "rotation"]
MACRO_AVERAGE = "macro_average"
LossFn = Callable[[torch.Tensor, torch.Tensor, Optional[torch.Tensor]], torch.Tensor]

# New - 2026-11-19: moved here from training.py, next to the six-class loss that uses them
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


# New - 2026-11-16: class weights in the loss, or one weight per pair (weighted batch mean) for a sample weighting
def weighted_loss(name: str, data, counts: np.ndarray, device: str):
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


# New - 2026-11-19: a named implementation of the diagnosis block: its targets, its loss, and how its logits are read
class Diagnoser:
    name: str
    outputs: List[str]
    selection: str

    def __init__(self, config: dict):
        self.labeler, self.class_weighting = config["labeler"], config["class_weighting"]
        self.params = dict(config.get("diagnoser_params", {}))

    def targets(self, df: pd.DataFrame, th: Thresholds) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def loss(self, data, device: str) -> Tuple[LossFn, Optional[torch.Tensor], Optional[torch.Tensor], dict]:
        raise NotImplementedError

    def probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def validation_scores(self, y: np.ndarray, logits: torch.Tensor) -> Dict[str, float]:
        raise NotImplementedError

    def scores(self, y: np.ndarray, prob: np.ndarray) -> dict:
        raise NotImplementedError

    def prediction_table(self, rows: pd.DataFrame, y: np.ndarray, prob: np.ndarray) -> pd.DataFrame:
        raise NotImplementedError

    def write_tables(self, out_dir: str, model_name: str, preds: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    def checkpoint_fields(self) -> dict:
        raise NotImplementedError

    def check_checkpoint(self, ck: dict) -> None:
        raise NotImplementedError


DIAGNOSERS: Registry[Type[Diagnoser]] = Registry("diagnoser")


# New - 2026-11-19: configs and checkpoints written before the variants are the six-class MLP
def diagnoser_of(config: dict) -> Diagnoser:
    return DIAGNOSERS[config.get("diagnoser", SIX_CLASS_MLP)](config)


# New - 2026-11-19
def dataset_subsets(preds: pd.DataFrame) -> List[Tuple[str, np.ndarray, dict]]:
    subsets = [("all", np.ones(len(preds), bool))]
    if "dataset" in preds.columns and preds.dataset.nunique() > 1:
        subsets += [(ds, (preds.dataset == ds).to_numpy()) for ds in sorted(preds.dataset.unique())]
    return [(ds, m, {"dataset": ds} if len(subsets) > 1 else {}) for ds, m in subsets]


# New - 2026-11-19: the six-class tables of write_eval; preds has columns label and prediction
def write_six_class_tables(out_dir: str, model_name: str, preds: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    y, yhat = preds.label.to_numpy(), preds.prediction.to_numpy()
    cm = pd.DataFrame(confusion_matrix(y, yhat, labels=list(range(len(CLASSES)))), index=[f"true_{c}" for c in CLASSES],
                      columns=[f"predicted_{c}" for c in CLASSES])
    cm.to_csv(os.path.join(out_dir, f"{prefix}confusion_matrix.csv"))
    rows = []
    for _, m, tag in dataset_subsets(preds):
        majority = np.full(int(m.sum()), np.bincount(y[m]).argmax())
        rows += [{"model": model_name, **tag, **six_way_metrics(y[m], yhat[m])},
                 {"model": "always_predict_most_common_class", **tag, **six_way_metrics(y[m], majority)}]
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out_dir, f"{prefix}summary.csv"), index=False)
    print("\n" + cm.to_string(), flush=True)
    print("\n" + summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    return summary


# New - 2026-11-19
@DIAGNOSERS.register(SIX_CLASS_MLP)
class SixClassMLP(Diagnoser):
    name, outputs, selection = SIX_CLASS_MLP, CLASSES, "macro_f1"

    def __init__(self, config: dict):
        super().__init__(config)
        assert not self.params, f"'{SIX_CLASS_MLP}' takes no diagnoser_params; got {sorted(self.params)}"

    def targets(self, df: pd.DataFrame, th: Thresholds) -> Tuple[np.ndarray, np.ndarray]:
        labels = LABELERS[self.labeler](df, th)
        keep = labels != UNLABELED
        return labels[keep], keep

    def loss(self, data, device: str) -> Tuple[LossFn, Optional[torch.Tensor], Optional[torch.Tensor], dict]:
        counts = np.bincount(data.y["train"].numpy(), minlength=len(CLASSES))
        absent = [CLASSES[k] for k in range(len(CLASSES)) if counts[k] == 0]
        if absent:
            print(f"warning: no training pairs for classes {absent}; they cannot be learned in this fold. "
                  "Loosen the thresholds or add scenes.", flush=True)
        per_pair = is_sample_weighting(self.class_weighting)
        weights, loss_fn, w_tr, w_va = weighted_loss(self.class_weighting, data, counts, device)
        return loss_fn, w_tr, w_va, {"train_class_counts": {CLASSES[k]: int(c) for k, c in enumerate(counts)},
                                     "class_weights": {CLASSES[k]: float(w) for k, w in enumerate(weights.cpu())},
                                     "pair_weighting": self.class_weighting if per_pair else None}

    def probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.softmax(logits, 1)

    def validation_scores(self, y: np.ndarray, logits: torch.Tensor) -> Dict[str, float]:
        m = six_way_metrics(y, logits.argmax(1).cpu().numpy())
        return {"macro_f1": m["macro_f1"], "balanced_accuracy": m["balanced_accuracy"]}

    def scores(self, y: np.ndarray, prob: np.ndarray) -> dict:
        return six_way_metrics(y, prob.argmax(1))

    def prediction_table(self, rows: pd.DataFrame, y: np.ndarray, prob: np.ndarray) -> pd.DataFrame:
        out = rows.assign(label=y, prediction=prob.argmax(1))
        for k, c in enumerate(CLASSES):
            out[f"p_{c}"] = prob[:, k]
        return out

    def write_tables(self, out_dir: str, model_name: str, preds: pd.DataFrame) -> pd.DataFrame:
        return write_six_class_tables(out_dir, model_name, preds)

    def checkpoint_fields(self) -> dict:
        return {"diagnoser": self.name, "classes": CLASSES}

    def check_checkpoint(self, ck: dict) -> None:
        assert ck["classes"] == CLASSES, f"checkpoint classes {ck['classes']} != code classes {CLASSES}"


# New - 2026-11-19: one flag per fault from the same checks the six-class label collapses; unscorable pairs stay out
FAULT_LABELERS: Registry[Callable[[pd.DataFrame, Thresholds], Tuple[np.ndarray, np.ndarray]]] = Registry("fault labeler")


@FAULT_LABELERS.register("fault_flags")
def fault_flag_targets(df: pd.DataFrame, th: Thresholds) -> Tuple[np.ndarray, np.ndarray]:
    flags, known = fault_flags(df, th)
    keep = known.to_numpy()
    return flags[FAULT_TARGETS].to_numpy(np.float32)[keep], keep


# New - 2026-11-19: weight of the positive term of each fault, from its positives among n training pairs
FAULT_WEIGHTINGS: Registry[Callable[[np.ndarray, int], np.ndarray]] = Registry("fault weighting")
FAULT_WEIGHTINGS.register("none")(lambda positives, n: np.ones(len(positives)))
# New - 2026-12-05: class imbalance: each fault's positive term weighs negatives/positives; a fault without positives keeps 1
FAULT_WEIGHTINGS.register("negatives_over_positives")(
    lambda positives, n: np.where(positives > 0, (n - positives) / np.maximum(positives, 1), 1.0))

# New - 2026-12-05: the loss on the fault logits; 'focal' scales each binary term by (1 - p_t) ** gamma
FAULT_LOSSES: Registry[Callable[..., Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]] = Registry("fault loss")


@FAULT_LOSSES.register("bce")
def _bce_loss(pos_weight: torch.Tensor) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    return lambda logits, target: bce(logits, target)


@FAULT_LOSSES.register("focal")
def _focal_loss(pos_weight: torch.Tensor, gamma: float) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    assert gamma >= 0, f"focal gamma must be non-negative; got {gamma}"

    def loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        term = nn.functional.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * target + (1 - p) * (1 - target)
        return ((1 - p_t) ** gamma * term).mean()
    return loss


# New - 2026-11-19: flags in FAULT_TARGETS order -> the class the six-class labeler gives the same flags
def collapse_to_six_classes(flags: np.ndarray) -> np.ndarray:
    assert flags.ndim == 2 and flags.shape[1] == len(FAULT_TARGETS), flags.shape
    flags = flags.astype(bool)
    single = np.array([CLASSES.index(f) for f in FAULT_TARGETS])[flags.argmax(1)]
    n = flags.sum(1)
    return np.where(n == 0, CLASSES.index("clean"), np.where(n == 1, single, CLASSES.index("ambiguous"))).astype(np.int64)


# New - 2026-11-19: scores of one fault; recall, F1 and average precision need a positive pair, precision a raised flag
def binary_scores(y: np.ndarray, flag: np.ndarray, prob: Optional[np.ndarray] = None) -> Dict[str, float]:
    assert y.ndim == 1 and y.shape == flag.shape, (y.shape, flag.shape)
    y, flag = y.astype(bool), flag.astype(bool)
    positives, flagged, hits = int(y.sum()), int(flag.sum()), int((y & flag).sum())
    nan = float("nan")
    out = {"positive_support": positives, "precision": hits / flagged if flagged else nan,
           "recall": hits / positives if positives else nan, "f1": 2 * hits / (positives + flagged) if positives else nan}
    if prob is not None:
        out["average_precision"] = float(average_precision_score(y, prob)) if positives else nan
    return out


def _mean_defined(values: List[float]) -> float:
    defined = [v for v in values if np.isfinite(v)]
    return float(np.mean(defined)) if defined else float("nan")


# New - 2026-11-19
@DIAGNOSERS.register(MULTILABEL_MLP)
class MultilabelMLP(Diagnoser):
    name, outputs, selection = MULTILABEL_MLP, FAULT_TARGETS, "fault_macro_f1"

    def __init__(self, config: dict):
        super().__init__(config)
        assert self.labeler in FAULT_LABELERS, (
            f"'{MULTILABEL_MLP}' needs a fault labeler, one of {FAULT_LABELERS.names()}; got labeler '{self.labeler}'")
        assert self.class_weighting in FAULT_WEIGHTINGS, (
            f"'{MULTILABEL_MLP}' needs a fault weighting, one of {FAULT_WEIGHTINGS.names()}; "
            f"got class_weighting '{self.class_weighting}'")
        # New - 2026-12-05: optional 'loss' ({"kind": ..., plus its parameters}); bce when absent
        assert "decision_thresholds" in self.params and set(self.params) <= {"decision_thresholds", "loss"}, (
            f"'{MULTILABEL_MLP}' takes diagnoser_params ['decision_thresholds', optional 'loss']; got {sorted(self.params)}")
        self.loss_config = dict(self.params.get("loss", {"kind": "bce"}))
        assert self.loss_config.get("kind") in FAULT_LOSSES, (
            f"unknown fault loss {self.loss_config.get('kind')!r}; known: {FAULT_LOSSES.names()}")
        t = self.params["decision_thresholds"]
        assert set(t) == set(FAULT_TARGETS), f"decision_thresholds needs one value per fault {FAULT_TARGETS}; got {sorted(t)}"
        self.decision_thresholds = np.array([float(t[f]) for f in FAULT_TARGETS])
        assert ((self.decision_thresholds > 0) & (self.decision_thresholds < 1)).all(), (
            f"decision thresholds are probabilities strictly between 0 and 1; got {t}")

    def targets(self, df: pd.DataFrame, th: Thresholds) -> Tuple[np.ndarray, np.ndarray]:
        return FAULT_LABELERS[self.labeler](df, th)

    def loss(self, data, device: str) -> Tuple[LossFn, Optional[torch.Tensor], Optional[torch.Tensor], dict]:
        y = data.y["train"].numpy()
        assert y.ndim == 2 and y.shape[1] == len(FAULT_TARGETS), y.shape
        positives = y.sum(0).astype(np.int64)
        fixed = [f for f, p in zip(FAULT_TARGETS, positives) if p in (0, len(y))]
        if fixed:
            print(f"warning: the training pairs are all positive or all negative for {fixed}; these faults cannot be "
                  "learned in this fold. Loosen the thresholds or add scenes.", flush=True)
        pos_weight = FAULT_WEIGHTINGS[self.class_weighting](positives, len(y))
        # New - 2026-12-05: the loss kind comes from diagnoser_params
        params = {k: v for k, v in self.loss_config.items() if k != "kind"}
        fn = FAULT_LOSSES[self.loss_config["kind"]](torch.tensor(pos_weight, dtype=torch.float32, device=device), **params)
        return (lambda logits, target, w: fn(logits, target)), None, None, {
            "train_pairs": int(len(y)), "train_positive_counts": {f: int(p) for f, p in zip(FAULT_TARGETS, positives)},
            "positive_weights": {f: float(w) for f, w in zip(FAULT_TARGETS, pos_weight)},
            "fault_weighting": self.class_weighting, "fault_loss": self.loss_config}

    def probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(logits)

    def decisions(self, prob: np.ndarray) -> np.ndarray:
        assert prob.ndim == 2 and prob.shape[1] == len(FAULT_TARGETS), prob.shape
        return (prob >= self.decision_thresholds).astype(np.int64)

    def validation_scores(self, y: np.ndarray, logits: torch.Tensor) -> Dict[str, float]:
        flags = self.decisions(torch.sigmoid(logits).cpu().numpy())
        f1 = {f: binary_scores(y[:, k], flags[:, k])["f1"] for k, f in enumerate(FAULT_TARGETS)}
        macro = _mean_defined(list(f1.values()))
        assert np.isfinite(macro), ("the validation pairs have no positive target for any fault, so the kept epoch cannot "
                                    "be chosen; use other validation scenes")
        return {"fault_macro_f1": macro, **{f"f1_{f}": v for f, v in f1.items()}}

    def scores(self, y: np.ndarray, prob: np.ndarray) -> dict:
        flags = self.decisions(prob)
        per = {f: binary_scores(y[:, k], flags[:, k], prob[:, k]) for k, f in enumerate(FAULT_TARGETS)}
        out = {"pairs": int(len(y)), "fault_macro_f1": _mean_defined([s["f1"] for s in per.values()])}
        for f, s in per.items():
            out.update({f"{name}_{f}": v for name, v in s.items()})
        return out

    def prediction_table(self, rows: pd.DataFrame, y: np.ndarray, prob: np.ndarray) -> pd.DataFrame:
        flags = self.decisions(prob)
        columns = {**{f"target_{f}": y[:, k].astype(np.int64) for k, f in enumerate(FAULT_TARGETS)},
                   **{f"p_{f}": prob[:, k] for k, f in enumerate(FAULT_TARGETS)},
                   **{f"flag_{f}": flags[:, k] for k, f in enumerate(FAULT_TARGETS)}}
        return rows.assign(**columns)

    def write_tables(self, out_dir: str, model_name: str, preds: pd.DataFrame) -> pd.DataFrame:
        y, prob, flags = (preds[[f"{kind}_{f}" for f in FAULT_TARGETS]].to_numpy() for kind in ("target", "p", "flag"))
        rows = []
        for _, m, tag in dataset_subsets(preds):
            per = []
            for k, f in enumerate(FAULT_TARGETS):
                s = binary_scores(y[m, k], flags[m, k], prob[m, k])
                rate = s["positive_support"] / int(m.sum())
                per.append({"model": model_name, **tag, "fault": f, "pairs": int(m.sum()), **s, "positive_rate": rate,
                            "f1_if_every_pair_flagged": 2 * rate / (1 + rate),
                            "decision_threshold": float(self.decision_thresholds[k])})
            macro = {name: _mean_defined([s[name] for s in per]) for name in ("precision", "recall", "f1", "average_precision")}
            rows += per + [{"model": model_name, **tag, "fault": MACRO_AVERAGE, "pairs": int(m.sum()), **macro}]
        summary = pd.DataFrame(rows)
        summary.to_csv(os.path.join(out_dir, "fault_summary.csv"), index=False)
        print("\nper-fault scores of the four flags (binary, one row per fault; macro_average is their mean):", flush=True)
        print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
        # the six-class task rebuilt from the flags, for a like-for-like row next to the six-class diagnoser
        print("\nsix classes rebuilt from the four flags:", flush=True)
        collapsed = preds.assign(label=collapse_to_six_classes(y), prediction=collapse_to_six_classes(flags))
        write_six_class_tables(out_dir, model_name, collapsed, prefix="six_class_from_flags__")
        return summary

    def checkpoint_fields(self) -> dict:
        return {"diagnoser": self.name, "targets": FAULT_TARGETS,
                "decision_thresholds": {f: float(t) for f, t in zip(FAULT_TARGETS, self.decision_thresholds)}}

    def check_checkpoint(self, ck: dict) -> None:
        assert ck["targets"] == FAULT_TARGETS, f"checkpoint targets {ck['targets']} != code targets {FAULT_TARGETS}"
