from __future__ import annotations

import json
from dataclasses import dataclass, fields
from typing import Callable, Dict, List

import numpy as np
import pandas as pd

from georeflect.data.locate import TEXT_COLUMNS, find_files
from georeflect.registry import Registry

# the diagnoser's faults, in the order of its outputs
FAULTS = ["match", "depth", "translation", "rotation"]
PAIR = ["scene", "tuple_name", "view_i", "view_j"]
VIEW = ["scene", "tuple_name", "view"]
VIEW_DIAGNOSIS = ["depth", "pose", "match"]
FLAG = "diagnosis_flag"


def p_column(fault: str) -> str:
    return f"diagnosis_p_{fault}"


# New - 2026-11-22: how a view's depth probability is read from the pairs it is in; a pair's depth flag means either of its views
VIEW_REDUCTIONS: Registry[str] = Registry("view reduction")
for _name in ("median", "min", "mean"):
    VIEW_REDUCTIONS.register(_name)(_name)


# New - 2026-11-22: which diagnoser's held-out predictions are the diagnosis, and how they become per-view values
@dataclass(frozen=True)
class DiagnosisSpec:
    diagnoser: str
    view_reduction: str
    view_flag_at: float

    def __post_init__(self):
        assert self.diagnoser, "name the diagnoser config whose predictions are read"
        assert self.view_reduction in VIEW_REDUCTIONS, f"unknown view reduction '{self.view_reduction}'; known: {VIEW_REDUCTIONS.names()}"
        assert 0 < self.view_flag_at < 1, self

    @classmethod
    def from_dict(cls, d: dict) -> "DiagnosisSpec":
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"diagnosis keys {sorted(d)} != expected {sorted(names)}"
        return cls(**d)


# New - 2026-11-22: the held-out predictions of scripts/eval_diagnoser.py for a tuple set, one row per pair
def load_diagnosis(roots: List[str], spec: DiagnosisSpec, tuples_name: str) -> pd.DataFrame:
    files = find_files(roots, spec.diagnoser, tuples_name, "test", "predictions.csv")
    assert len(files) == 1, (f"expected one '{spec.diagnoser}/{tuples_name}/test/predictions.csv' under {roots}, found {files}; "
                             "run scripts/eval_diagnoser.py for this diagnoser and tuple set")
    d = pd.read_csv(files[0], dtype=TEXT_COLUMNS)
    need = PAIR + [f"p_{f}" for f in FAULTS] + [f"flag_{f}" for f in FAULTS]
    missing = [c for c in need if c not in d.columns]
    assert not missing, f"{files[0]} has no columns {missing}; the diagnosis needs a four-flag diagnoser (multilabel_mlp)"
    assert not d.duplicated(PAIR).any(), f"{files[0]} lists a pair twice"
    out = d[PAIR].copy()
    for f in FAULTS:
        out[p_column(f)] = d[f"p_{f}"].to_numpy(float)
        out[f"{FLAG}_{f}"] = d[f"flag_{f}"].to_numpy(int)
    return out


# New - 2026-11-22: per view of every tuple: the depth probability reduced over its pairs, and its mean pose and match probabilities
def view_diagnosis(pairs: pd.DataFrame, spec: DiagnosisSpec) -> pd.DataFrame:
    pose = np.maximum(pairs[p_column("rotation")], pairs[p_column("translation")])
    cols = {"depth": pairs[p_column("depth")], "pose": pose, "match": pairs[p_column("match")]}
    long = pd.concat([pd.DataFrame({"scene": pairs.scene, "tuple_name": pairs.tuple_name, "view": pairs[side], **cols})
                      for side in ("view_i", "view_j")], ignore_index=True)
    g = long.groupby(VIEW, sort=False)
    out = g.agg(depth=("depth", spec.view_reduction), pose=("pose", "mean"), match=("match", "mean")).reset_index()
    out = out.rename(columns={k: p_column(k) for k in VIEW_DIAGNOSIS})
    out[f"{FLAG}_depth"] = (out[p_column("depth")] >= spec.view_flag_at).astype(int)
    return out


# New - 2026-11-22: a corrector's table with the diagnosis of every row: its probabilities and the flag of the corrector's own variable
def attach_diagnosis(examples: pd.DataFrame, pairs: pd.DataFrame, variable: str, spec: DiagnosisSpec) -> pd.DataFrame:
    if "view" in examples.columns:
        assert variable == "depth", f"a per-view table belongs to the depth corrector, not to '{variable}'"
        d = view_diagnosis(pairs, spec)
        out = examples.merge(d, on=VIEW, how="left", validate="many_to_one")
    else:
        d = pairs[PAIR + [p_column(f) for f in FAULTS] + [f"{FLAG}_{variable}"]]
        out = examples.merge(d, on=PAIR, how="left", validate="many_to_one")
    out[FLAG] = out.pop(f"{FLAG}_{variable}").fillna(0).astype(int)
    return out


def diagnosis_columns(examples: pd.DataFrame) -> List[str]:
    return [c for c in examples.columns if c.startswith("diagnosis_p_")]


# New - 2026-11-22: which rows a corrector is switched on for; every function returns 0/1 per row
SWITCHES: Registry[Callable[[pd.DataFrame], np.ndarray]] = Registry("corrector switch")
SWITCHES.register("true_labels")(lambda d: (d.label_on.to_numpy() == 1).astype(int))
SWITCHES.register("everywhere")(lambda d: np.ones(len(d), int))


@SWITCHES.register("diagnoser_flags")
def diagnoser_flags(d: pd.DataFrame) -> np.ndarray:
    assert FLAG in d.columns, "the diagnoser's flags are not in the table; give the pipeline a diagnosis"
    return (d[FLAG].to_numpy() == 1).astype(int)


NEEDS_DIAGNOSIS = {"diagnoser_flags"}
GATE_INPUTS = {"evidence": False, "evidence_and_diagnosis": True}


# New - 2026-11-22: one way of running the correctors: what switches them on, what their gates read
@dataclass(frozen=True)
class PipelineConfig:
    gate: str
    switch: str
    gate_inputs: str
    diagnosis: dict

    def __post_init__(self):
        assert self.switch in SWITCHES, f"unknown switch '{self.switch}'; known: {SWITCHES.names()}"
        assert self.gate_inputs in GATE_INPUTS, f"unknown gate inputs '{self.gate_inputs}'; known: {sorted(GATE_INPUTS)}"
        if self.switch in NEEDS_DIAGNOSIS or GATE_INPUTS[self.gate_inputs]:
            assert self.diagnosis, f"switch '{self.switch}' with gate inputs '{self.gate_inputs}' needs a diagnosis"
        if self.diagnosis:
            DiagnosisSpec.from_dict(self.diagnosis)

    @classmethod
    def from_json(cls, path: str) -> "PipelineConfig":
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"config {path}: keys {sorted(d)} != expected {sorted(names)}"
        return cls(**d)

    def spec(self) -> DiagnosisSpec:
        assert self.diagnosis, "this pipeline has no diagnosis"
        return DiagnosisSpec.from_dict(self.diagnosis)

    def gate_reads_diagnosis(self) -> bool:
        return GATE_INPUTS[self.gate_inputs]


def switch_rows(examples: pd.DataFrame, switch: str) -> np.ndarray:
    return SWITCHES[switch](examples)


def diagnosis_quality(examples: pd.DataFrame) -> Dict[str, float]:
    # how the flags of a corrector's variable compare with its true labels
    y, f = examples.label_on.to_numpy() == 1, examples[FLAG].to_numpy() == 1
    both = float((y & f).sum())
    return {"rows": int(len(y)), "wrong_frac": float(y.mean()), "flagged_frac": float(f.mean()),
            "recall": both / max(float(y.sum()), 1.0), "precision": both / max(float(f.sum()), 1.0)}
