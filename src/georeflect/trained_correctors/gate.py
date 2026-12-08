from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass, fields
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn

GATE_PREFIX = "gate_"


# New - 2026-11-21
@dataclass(frozen=True)
class GateConfig:
    hidden: int
    optimizer_params: dict
    epochs: int
    # share of the held-out scenes used to rescale the score and to choose the threshold; the rest fit the gate
    calibration_scene_frac: float
    # the threshold is the lowest score at which at most this share of the accepted edits made the error worse
    max_risk: float
    min_accepted: int
    min_fit_rows: int
    seed: int

    def __post_init__(self):
        assert self.hidden > 0 and self.epochs > 0 and 0 < self.calibration_scene_frac < 1, self
        assert 0 <= self.max_risk < 1 and self.min_accepted > 0 and self.min_fit_rows > 0, self

    @classmethod
    def from_json(cls, path: str) -> "GateConfig":
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"config {path}: keys {sorted(d)} != expected {sorted(names)}"
        return cls(**d)


def gate_features(df: pd.DataFrame) -> List[str]:
    return sorted(c for c in df.columns if c.startswith(GATE_PREFIX) and c not in ("gate_score", "gate_threshold"))


class GateMLP(nn.Module):
    def __init__(self, n_features: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)[:, 0]


# New - 2026-11-21: a fitted gate: feature scaling, the small network, and the rescaling that makes its score a frequency
@dataclass
class Gate:
    features: List[str]
    mean: np.ndarray
    std: np.ndarray
    model: nn.Module
    scale: float
    offset: float
    base_rate: float
    fitted: bool

    def _inputs(self, df: pd.DataFrame) -> torch.Tensor:
        X = df[self.features].to_numpy(float)
        Z = (np.sign(X) * np.log1p(np.abs(X)) - self.mean) / self.std
        # a missing feature takes the value it has on average
        return torch.from_numpy(np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)).float()

    @torch.no_grad()
    def logits(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted or len(df) == 0:
            return np.full(len(df), _logit(self.base_rate))
        return self.model(self._inputs(df)).numpy().astype(float)

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return _sigmoid(self.scale * self.logits(df) + self.offset)

    def parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def reduced(df: pd.DataFrame) -> np.ndarray:
    return (df.error_after.to_numpy(float) < df.error_before.to_numpy(float)).astype(float)


def worsened(df: pd.DataFrame) -> np.ndarray:
    return (df.error_after.to_numpy(float) > df.error_before.to_numpy(float)).astype(float)


# New - 2026-11-21: 'fit' rows train the network; 'cal' rows rescale its score (a slope and an offset on the logit)
def fit_gate(fit: pd.DataFrame, cal: pd.DataFrame, features: List[str], cfg: GateConfig, seed: int) -> Gate:
    y = reduced(fit)
    base = float(np.concatenate([y, reduced(cal)]).mean()) if len(fit) + len(cal) else 0.0
    X = fit[features].to_numpy(float) if len(fit) else np.zeros((0, len(features)))
    Z = np.sign(X) * np.log1p(np.abs(X))
    with warnings.catch_warnings():
        # a feature that is missing in every row has no mean; it is left at zero
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nan_to_num(np.nanmean(Z, 0), nan=0.0) if len(Z) else np.zeros(len(features))
        std = np.nan_to_num(np.nanstd(Z, 0), nan=1.0) if len(Z) else np.ones(len(features))
    torch.manual_seed(seed)
    gate = Gate(features, mean, np.where(std < 1e-8, 1.0, std), GateMLP(len(features), cfg.hidden), 1.0, 0.0, base, False)
    if len(fit) < cfg.min_fit_rows or y.min() == y.max():
        print(f"warning: gate left at the base rate {base:.3f}: {len(fit)} rows to fit on, outcomes "
              f"{'all equal' if len(fit) else 'missing'}; it needs {cfg.min_fit_rows} rows with both outcomes", flush=True)
        return gate
    x, target = gate._inputs(fit), torch.from_numpy(y).float()
    opt = torch.optim.AdamW(gate.model.parameters(), **cfg.optimizer_params)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(cfg.epochs):
        opt.zero_grad()
        loss_fn(gate.model(x), target).backward()
        opt.step()
    gate.model.eval()
    gate.fitted = True
    yc = reduced(cal)
    if len(cal) >= cfg.min_accepted and yc.min() != yc.max():
        gate.scale, gate.offset = _rescale(gate.logits(cal), yc)
    return gate


def _rescale(z: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    # slope and offset that minimize the log loss of sigmoid(a z + b) on the calibration rows
    zt, yt = torch.from_numpy(z).double(), torch.from_numpy(y).double()
    ab = torch.tensor([1.0, 0.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([ab], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(ab[0] * zt + ab[1], yt)
        loss.backward()
        return loss

    opt.step(closure)
    a, b = float(ab[0]), float(ab[1])
    return (a, b) if math.isfinite(a) and math.isfinite(b) and a > 0 else (1.0, 0.0)


# New - 2026-11-21: the lowest threshold whose accepted edits made the error worse at most max_risk of the time
def choose_threshold(score: np.ndarray, worse: np.ndarray, max_risk: float, min_accepted: int) -> float:
    order = np.argsort(-score, kind="stable")
    s, w = score[order], worse[order]
    risk = np.cumsum(w) / np.arange(1, len(s) + 1)
    # a threshold sits at the end of a run of equal scores
    last = np.r_[s[1:] != s[:-1], True] if len(s) else np.zeros(0, bool)
    ok = last & (risk <= max_risk) & (np.arange(1, len(s) + 1) >= min_accepted)
    return float(s[np.flatnonzero(ok)[-1]]) if ok.any() else float("inf")


def risk_coverage(score: np.ndarray, before: np.ndarray, after: np.ndarray, cutoff: float, thresholds: np.ndarray) -> pd.DataFrame:
    rows = []
    for th in thresholds:
        a = score >= th
        kept = np.where(a, after, before)
        rows.append({"threshold": float(th), "rows": int(len(score)), "accepted": int(a.sum()),
                     "coverage": float(a.mean()) if len(a) else float("nan"),
                     "risk": float((after[a] > before[a]).mean()) if a.any() else float("nan"),
                     "reduced_among_accepted": float((after[a] < before[a]).mean()) if a.any() else float("nan"),
                     "fixed_frac": float((kept <= cutoff).mean()) if len(a) else float("nan"),
                     "better_frac": float((kept < before).mean()) if len(a) else float("nan"),
                     "worse_frac": float((kept > before).mean()) if len(a) else float("nan")})
    return pd.DataFrame(rows)


# New - 2026-11-21: score against the observed share of edits that reduced the error, in equal-width bins
def calibration_table(score: np.ndarray, y: np.ndarray, bins: int = 10) -> Tuple[pd.DataFrame, float]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    which = np.clip(np.digitize(score, edges[1:-1]), 0, bins - 1)
    rows, ece = [], 0.0
    for k in range(bins):
        m = which == k
        if m.any():
            gap = abs(float(score[m].mean()) - float(y[m].mean()))
            ece += gap * m.mean()
            rows.append({"bin_low": float(edges[k]), "bin_high": float(edges[k + 1]), "rows": int(m.sum()),
                         "mean_score": float(score[m].mean()), "reduced_frac": float(y[m].mean())})
    return pd.DataFrame(rows), float(ece)


def usable_rows(df: pd.DataFrame) -> np.ndarray:
    return ((df.proposed.to_numpy() == 1) & np.isfinite(df.error_before.to_numpy(float))
            & np.isfinite(df.error_after.to_numpy(float)))


# New - 2026-11-21: every round's gate is fit on the rows of the other rounds, whose correctors had not trained on those rows' scenes
def cross_fit(df: pd.DataFrame, cfg: GateConfig, switch: str = "label_on", extra_features: Sequence[str] = (),
              fit_column: Optional[str] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # New - 2026-12-05: with fit_column, only rows marked 1 there fit and calibrate the gates (a transfer scores the others)
    # New - 2026-11-22: 'switch' names the 0/1 column of the rows the corrector is switched on for; a gate is fit on those rows
    assert {"fold", "scene", "label_on", "proposed", "error_before", "error_after", switch} <= set(df.columns), sorted(df.columns)
    features = gate_features(df) + [c for c in extra_features if c not in gate_features(df)]
    assert features, "no gate features in the table (columns starting with 'gate_')"
    missing = [c for c in features if c not in df.columns]
    assert not missing, f"gate inputs {missing} are not in the table"
    usable = usable_rows(df)
    out = df.copy()
    out["gate_score"], out["gate_threshold"], out["accepted"] = np.nan, np.nan, 0
    gates = []
    for fold in sorted(df.fold.unique()):
        test = (df.fold == fold).to_numpy()
        fit_rows = df[fit_column].to_numpy() == 1 if fit_column else np.ones(len(df), bool)
        pool = df[~test & usable & (df[switch].to_numpy() == 1) & fit_rows]
        scenes = sorted(pool.scene.unique())
        order = np.random.default_rng([cfg.seed, int(fold)]).permutation(len(scenes))
        n_cal = min(max(1, int(round(cfg.calibration_scene_frac * len(scenes)))), max(len(scenes) - 1, 0))
        cal_scenes = {scenes[i] for i in order[:n_cal]}
        is_cal = pool.scene.isin(cal_scenes).to_numpy()
        fit, cal = pool[~is_cal], pool[is_cal]
        gate = fit_gate(fit, cal, features, cfg, cfg.seed * 1000 + int(fold))
        threshold = choose_threshold(gate.score(cal), worsened(cal), cfg.max_risk, cfg.min_accepted) if len(cal) else float("inf")
        rows = test & usable
        score = gate.score(df[rows])
        out.loc[rows, "gate_score"] = score
        out.loc[test, "gate_threshold"] = threshold
        out.loc[rows, "accepted"] = (score >= threshold).astype(int)
        cal_accept = gate.score(cal) >= threshold if len(cal) else np.zeros(0, bool)
        gates.append({"fold": int(fold), "fit_rows": len(fit), "calibration_rows": len(cal), "fit_scenes": len(scenes) - len(cal_scenes),
                      "calibration_scenes": len(cal_scenes), "fitted": int(gate.fitted), "parameters": gate.parameters(),
                      "base_rate": gate.base_rate, "scale": gate.scale, "offset": gate.offset, "threshold": threshold,
                      "calibration_coverage": float(cal_accept.mean()) if len(cal) else float("nan"),
                      "calibration_risk": float(worsened(cal)[cal_accept].mean()) if cal_accept.any() else float("nan")})
    table = pd.DataFrame(gates)
    table.attrs["features"] = features
    return out, table
