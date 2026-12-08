from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from georeflect import geometry
from georeflect.diagnosis_analysis import ERRORS, THRESHOLD_KINDS, VARIABLES
from georeflect.registry import Registry
from georeflect.trained_correctors import solver
from georeflect.trained_correctors.inputs import (NO_LOG_RATIO, InputStore, PairBatch, ViewBatch, edge_aware_smoothness,
                                                  others_consistency, photometric_error)
from georeflect.trained_correctors.nets import DepthUNet, MatchSetNet
from georeflect.trained_correctors.pipeline import FAULTS, FLAG, SWITCHES, VIEW_DIAGNOSIS

PAIR, VIEW = "pair", "view"
WRONG, ALL = "wrong", "all"
N_MATCH_FEATURES = 24
EQUAL_WEIGHTS = "equal_weights"
NAN = float("nan")

# the logs of the dampings and of a surface direction's weight stay inside these ranges
LOG_DAMPING = (-7.0, 12.0)
LOG_DIRECTION_WEIGHT = (-10.0, 10.0)

TRAINED: Dict[str, Registry] = {v: Registry(f"trained {v} corrector") for v in VARIABLES}


# New - 2026-11-21: exp of a value kept inside (low, high); the ends are approached, never reached, so the gradient never vanishes
def soft_exp(raw: torch.Tensor, low: float, high: float) -> torch.Tensor:
    return torch.exp(low + (high - low) * torch.sigmoid(raw))


def soft_exp_raw(log_value: float, low: float, high: float) -> float:
    p = (log_value - low) / (high - low)
    assert 0 < p < 1, f"log value {log_value} outside ({low}, {high})"
    return math.log(p / (1 - p))


# New - 2026-11-21: each match against the pose (R, t) and the depth at its two ends; float32, pixels and log units
def pair_residuals(b: PairBatch, R: torch.Tensor, t: torch.Tensor) -> Dict[str, torch.Tensor]:
    xi, xj = solver.homogeneous(b.x_i), solver.homogeneous(b.x_j)
    f = b.focal[:, None]
    d_i, d_j = torch.nan_to_num(b.depth_i, nan=1.0), torch.nan_to_num(b.depth_j, nan=1.0)
    # view i's match lifted with D_i and moved by the pose, against the match in view j; and the other way round
    X_j = (d_i[..., None] * xi) @ R.transpose(1, 2) + t[:, None]
    z_j = X_j[..., 2]
    ok_ij = torch.isfinite(b.depth_i) & (z_j > 1e-6) & b.mask
    X_i = (d_j[..., None] * xj - t[:, None]) @ R
    z_i = X_i[..., 2]
    ok_ji = torch.isfinite(b.depth_j) & (z_i > 1e-6) & b.mask
    return {"sampson": solver.epipolar_distance(xi, xj, R, solver.unit(t)[0]) * f,
            "r_ij": (X_j[..., :2] / z_j.clamp_min(1e-6)[..., None] - b.x_j) * f[..., None], "ok_ij": ok_ij,
            "r_ji": (X_i[..., :2] / z_i.clamp_min(1e-6)[..., None] - b.x_i) * f[..., None], "ok_ji": ok_ji,
            "log_ratio_ij": torch.log(z_j.clamp_min(1e-6) / d_j.clamp_min(1e-6)), "ok_log_ij": ok_ij & torch.isfinite(b.depth_j),
            "log_ratio_ji": torch.log(z_i.clamp_min(1e-6) / d_i.clamp_min(1e-6)), "ok_log_ji": ok_ji & torch.isfinite(b.depth_i)}


def _where(ok: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.where(ok, x, torch.zeros_like(x))


# New - 2026-11-21: (B, M, N_MATCH_FEATURES) what a network knows of each match; padded matches are all zero
def match_features(b: PairBatch, R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    r = pair_residuals(b, R, t)
    one = lambda x: x[..., None]  # noqa: E731
    cols = [b.x_i, b.x_j, torch.stack([b.conf_i, b.conf_j, b.vis_i, b.vis_j], -1), F.one_hot(b.side, 3).float(),
            one(torch.asinh(r["sampson"])),
            torch.asinh(_where(one(r["ok_ij"]), r["r_ij"])), one(r["ok_ij"].float()),
            torch.asinh(_where(one(r["ok_ji"]), r["r_ji"])), one(r["ok_ji"].float()),
            one(_where(r["ok_log_ij"], r["log_ratio_ij"].clamp(-2, 2))), one(r["ok_log_ij"].float()),
            one(_where(r["ok_log_ji"], r["log_ratio_ji"].clamp(-2, 2))), one(r["ok_log_ji"].float()),
            one(torch.log(b.depth_conf_i.clamp_min(1.0)) / 3), one(torch.log(b.depth_conf_j.clamp_min(1.0)) / 3)]
    f = torch.cat(cols, -1) * one(b.mask.float())
    assert f.shape[-1] == N_MATCH_FEATURES, f.shape
    return f


# New - 2026-11-22: the same with the diagnoser's four probabilities of the pair repeated on every match
def match_features_with_diagnosis(b: PairBatch, R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    M = b.mask.shape[1]
    return torch.cat([match_features(b, R, t), b.diagnosis[:, None, :].expand(-1, M, -1) * b.mask[..., None].float()], -1)


def masked_median(x: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    return torch.nanmedian(torch.where(ok, x, torch.full_like(x, NAN)), dim=1).values


def masked_mean(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    total = weight.sum(1)
    return torch.where(total > 0, (x * weight).sum(1) / total.clamp_min(1e-12), torch.full_like(total, NAN))


# New - 2026-11-21: the surface directions of view i paired one-to-one with those of view j, closest first, as the normals evidence does
@dataclass
class DirectionPairs:
    i: torch.Tensor        # (B, S, 3) directions in camera i, zero rows where no pair
    j: torch.Tensor
    matched: torch.Tensor  # (B, S) bool
    gap: torch.Tensor      # (B, S) degrees between R i and j when paired
    support: torch.Tensor  # (B, S) the smaller share of the two


@torch.no_grad()
def match_directions(b: PairBatch, R: torch.Tensor, max_deg: float) -> DirectionPairs:
    B, S, _ = b.modes_i.shape
    c = b.modes_i @ R.transpose(1, 2)
    angle = torch.rad2deg(torch.acos((c @ b.modes_j.transpose(1, 2)).clamp(-1.0, 1.0)))
    present = (b.support_i > 0)[:, :, None] & (b.support_j > 0)[:, None, :]
    angle = torch.where(present & (angle <= max_deg), angle, torch.full_like(angle, float("inf")))
    out = DirectionPairs(torch.zeros_like(b.modes_i), torch.zeros_like(b.modes_j), torch.zeros(B, S, dtype=torch.bool, device=R.device),
                         torch.zeros_like(b.support_i), torch.zeros_like(b.support_i))
    rows = torch.arange(B, device=R.device)
    for k in range(S):
        best, flat = angle.reshape(B, -1).min(1)
        r, col = torch.div(flat, S, rounding_mode="floor"), flat % S
        ok = torch.isfinite(best)
        out.i[:, k] = _where(ok[:, None], b.modes_i[rows, r])
        out.j[:, k] = _where(ok[:, None], b.modes_j[rows, col])
        out.matched[:, k] = ok
        out.gap[:, k] = _where(ok, best)
        out.support[:, k] = _where(ok, torch.minimum(b.support_i[rows, r], b.support_j[rows, col]))
        angle[rows, r, :] = float("inf")
        angle[rows, :, col] = float("inf")
    return out


def direction_gap_deg(d: DirectionPairs, R: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    c = d.i @ R.transpose(1, 2)
    gap = torch.rad2deg(torch.acos((c * d.j).sum(-1).clamp(-1.0, 1.0)))
    return masked_mean(gap, v * d.matched)


# New - 2026-11-21: faults put on correct examples during training
@dataclass(frozen=True)
class AngleInjection:
    min_deg: float
    max_deg: float
    per_natural: float

    def __post_init__(self):
        assert 0 < self.min_deg <= self.max_deg < 90 and self.per_natural >= 0, self


@dataclass(frozen=True)
class DepthInjection:
    min_log_scale: float
    max_log_scale: float
    max_field: float
    field_grid: int
    per_natural: float

    def __post_init__(self):
        assert 0 < self.min_log_scale <= self.max_log_scale and self.max_field >= 0 and self.field_grid >= 2, self
        assert self.per_natural >= 0, self


def _rand(n: int, generator: torch.Generator, device) -> torch.Tensor:
    return torch.rand(n, generator=generator, dtype=torch.float64).to(device)


def _randn(shape: Tuple[int, ...], generator: torch.Generator, device) -> torch.Tensor:
    return torch.randn(*shape, generator=generator, dtype=torch.float64).to(device)


# New - 2026-11-21: one trained corrector per variable; 'level' names the table its examples are rows of
class TrainedCorrector(nn.Module):
    variable: str = ""
    level: str = ""
    trains_on: str = ""
    params_type: Optional[type] = None
    injection_type: Optional[type] = None

    def __init__(self, params: dict, thresholds: dict, inputs_meta: dict, injection: dict):
        super().__init__()
        self.p = self.params_type(**params)
        self.thresholds, self.inputs_meta, self.injection_spec = dict(thresholds), inputs_meta, dict(injection)
        assert thresholds.get("kind") == "absolute", f"thresholds {thresholds}: the cutoffs must be absolute"
        self.cutoff = float(THRESHOLD_KINDS[thresholds["kind"]](None, thresholds).of(self.variable))
        # New - 2026-11-22: a corrector that could take injected faults may also train without them
        assert self.injection_type is not None or not injection, f"the {self.variable} corrector takes no injected faults, got {injection}"
        self.injection = self.injection_type(**injection) if injection else None

    def init_args(self) -> dict:
        return {"params": asdict(self.p), "thresholds": self.thresholds, "inputs_meta": self.inputs_meta,
                "injection": self.injection_spec}

    @property
    def per_natural(self) -> float:
        return self.injection.per_natural if self.injection is not None else 0.0

    # which rows can be scored, and which of them have this variable over its cutoff
    def labels(self, store: InputStore) -> Tuple[np.ndarray, np.ndarray]:
        if self.level == PAIR:
            eligible = store.pairs.labelled.to_numpy() == 1
            error = store.pairs[ERRORS[self.variable]].to_numpy(float)
        else:
            error = store.views.depth_abs_rel.to_numpy(float)
            eligible = np.isfinite(error)
        return eligible, eligible & (error > self.cutoff)

    # New - 2026-11-22: the rows this corrector is switched on for, by the true labels or by the diagnoser's flags
    def switched(self, store: InputStore, switch: str) -> np.ndarray:
        eligible, on = self.labels(store)
        table = store.pairs if self.level == PAIR else store.views
        frame = pd.DataFrame({"label_on": on.astype(int)})
        column = f"{FLAG}_{self.variable}"
        if column in table.columns:
            frame[FLAG] = table[column].to_numpy()
        return eligible & (SWITCHES[switch](frame) == 1)

    @property
    def reads_diagnosis(self) -> bool:
        return bool(getattr(self.p, "diagnosis_inputs", False))

    def check_diagnosis(self, store: InputStore) -> None:
        assert not self.reads_diagnosis or store.has_diagnosis, \
            f"the {self.variable} corrector reads the diagnosis; attach the diagnoser's predictions to the store (--diagnosis-roots)"

    # New - 2026-11-22: weights of a corrector trained without the diagnosis inputs; the new inputs start with zero weight,
    # so the corrector begins as the one it was loaded from
    def load_grown(self, state: Dict[str, torch.Tensor]) -> List[str]:
        own, grown = self.state_dict(), []
        assert set(own) == set(state), f"the two correctors differ: {sorted(set(own) ^ set(state))}"
        for k, old in state.items():
            new = own[k]
            if new.shape == old.shape:
                own[k] = old.to(new.device)
                continue
            assert new.ndim == old.ndim and new.shape[0] == old.shape[0] and new.shape[2:] == old.shape[2:] \
                and new.shape[1] > old.shape[1], f"{k}: cannot grow {tuple(old.shape)} into {tuple(new.shape)}"
            own[k] = torch.zeros_like(new)
            own[k][:, :old.shape[1]] = old.to(new.device)
            grown.append(k)
        self.load_state_dict(own)
        return grown


# New - 2026-11-21
@dataclass(frozen=True)
class KeepProbabilityParams:
    width: int
    blocks: int
    max_matches: int
    keep_threshold: float
    # New - 2026-11-22: the network also reads the diagnoser's probabilities
    diagnosis_inputs: bool = False


# New - 2026-11-21: a keep-probability per match; the matches under the threshold are dropped
@TRAINED["match"].register("keep_probability")
class KeepProbability(TrainedCorrector):
    variable, level, trains_on, params_type = "match", PAIR, ALL, KeepProbabilityParams

    def __init__(self, params: dict, thresholds: dict, inputs_meta: dict, injection: dict):
        super().__init__(params, thresholds, inputs_meta, injection)
        self.outlier_px = float(inputs_meta["errors_config"]["match_outlier_px"])
        self.min_kept = int(inputs_meta["evidence_config"]["min_matches"])
        self.features = match_features_with_diagnosis if self.p.diagnosis_inputs else match_features
        self.net = MatchSetNet(N_MATCH_FEATURES + (len(FAULTS) if self.p.diagnosis_inputs else 0), self.p.width, self.p.blocks)
        self.head = nn.Linear(self.p.width, 1)

    def logits(self, b: PairBatch) -> torch.Tensor:
        per, _ = self.net(self.features(b, b.R.float(), b.t.float()), b.mask)
        return self.head(per)[..., 0]

    def loss(self, store: InputStore, idx: torch.Tensor, injected: torch.Tensor, generator: torch.Generator,
             subsample: bool = True) -> torch.Tensor:
        assert not bool(injected.any()), "the match corrector has no injected faults"
        self.check_diagnosis(store)
        b = store.pair_batch(idx, self.p.max_matches if subsample else None, generator)
        logit = self.logits(b)
        known = b.mask & torch.isfinite(b.epe)
        if not bool(known.any()):
            return logit.sum() * 0
        return F.binary_cross_entropy_with_logits(logit[known], (b.epe[known] <= self.outlier_px).float())

    @torch.no_grad()
    def propose(self, store: InputStore, idx: torch.Tensor) -> Dict[str, torch.Tensor]:
        self.check_diagnosis(store)
        b = store.pair_batch(idx, None, None)
        p = torch.sigmoid(self.logits(b))
        return self.measure(b, (p >= self.p.keep_threshold) & b.mask, p)

    def measure(self, b: PairBatch, keep: torch.Tensor, p: torch.Tensor) -> Dict[str, torch.Tensor]:
        known = b.mask & torch.isfinite(b.epe)
        wrong = known & (b.epe > self.outlier_px)
        n = b.mask.sum(1).float()
        proposed = keep.sum(1) >= self.min_kept
        # without enough kept matches nothing is proposed and every match stays
        keep = torch.where(proposed[:, None], keep, b.mask)
        dropped = b.mask & ~keep
        before = wrong.sum(1).float() / known.sum(1).float()
        after = (keep & wrong).sum(1).float() / (keep & known).sum(1).float()
        r = pair_residuals(b, b.R.float(), b.t.float())
        epipolar, reprojection = r["sampson"].abs(), r["r_ij"].norm(dim=-1)
        conf = torch.minimum(b.conf_i, b.conf_j)
        return {"proposed": proposed.float(), "dropped_frac": dropped.sum(1).float() / n.clamp_min(1),
                "kept": keep.sum(1).float(), "kept_with_reference": (keep & known).sum(1).float(),
                "error_before": before, "error_after": torch.where(proposed, after, before),
                "gate_dropped_frac": dropped.sum(1).float() / n.clamp_min(1), "gate_log_kept": torch.log1p(keep.sum(1).float()),
                "gate_keep_probability_kept": masked_mean(p, keep.float()),
                "gate_keep_probability_dropped": masked_mean(p, dropped.float()),
                "gate_keep_probability_all": masked_mean(p, b.mask.float()),
                "gate_epipolar_median_px_all": masked_median(epipolar, b.mask),
                "gate_epipolar_median_px_kept": masked_median(epipolar, keep),
                "gate_reprojection_median_px_all": masked_median(reprojection, r["ok_ij"]),
                "gate_reprojection_median_px_kept": masked_median(reprojection, r["ok_ij"] & keep),
                "gate_confidence_all": masked_mean(conf, b.mask.float()), "gate_confidence_kept": masked_mean(conf, keep.float())}


# New - 2026-11-21
@dataclass(frozen=True)
class WeightedStepParams:
    width: int
    blocks: int
    max_matches: int
    iterations: int
    bound_deg: float
    # the bound of the other half of the pose, which is solved together with this one and then discarded
    other_bound_deg: float
    # log of the two dampings and of a surface direction's weight before training
    damping_init_log_rotation: float
    damping_init_log_translation: float
    direction_weight_init_log: float
    equal_weights_damping: float
    diagnosis_inputs: bool = False


# New - 2026-11-21: weights for the matches and the surface directions and two dampings; the edit is the weighted pose step
class WeightedStep(TrainedCorrector):
    level, trains_on, params_type, injection_type = PAIR, WRONG, WeightedStepParams, AngleInjection

    def __init__(self, params: dict, thresholds: dict, inputs_meta: dict, injection: dict):
        super().__init__(params, thresholds, inputs_meta, injection)
        evidence = inputs_meta["evidence_config"]
        self.min_matches = int(evidence["min_matches"])
        self.match_max_deg = float(evidence["group_params"]["normals"]["match_max_deg"])
        width = self.p.width
        self.features = match_features_with_diagnosis if self.p.diagnosis_inputs else match_features
        self.net = MatchSetNet(N_MATCH_FEATURES + (len(FAULTS) if self.p.diagnosis_inputs else 0), width, self.p.blocks)
        self.weight_head = nn.Linear(width, 1)
        self.direction_head = nn.Sequential(nn.Linear(2 * width + 3, width), nn.ReLU(), nn.Linear(width, 1))
        self.damping_head = nn.Sequential(nn.Linear(2 * width + 2, width), nn.ReLU(), nn.Linear(width, 2))
        # both start at their configured values whatever the pair
        for head, bias in ((self.direction_head, [soft_exp_raw(self.p.direction_weight_init_log, *LOG_DIRECTION_WEIGHT)]),
                           (self.damping_head, [soft_exp_raw(self.p.damping_init_log_rotation, *LOG_DAMPING),
                                                soft_exp_raw(self.p.damping_init_log_translation, *LOG_DAMPING)])):
            nn.init.zeros_(head[-1].weight)
            with torch.no_grad():
                head[-1].bias.copy_(torch.tensor(bias))

    def bounds(self) -> Tuple[float, float]:
        own, other = math.radians(self.p.bound_deg), math.radians(self.p.other_bound_deg)
        return (own, other) if self.variable == "rotation" else (other, own)

    def learned(self, b: PairBatch, R: torch.Tensor, t: torch.Tensor):
        per, pooled = self.net(self.features(b, R, t), b.mask)
        w = torch.sigmoid(self.weight_head(per)[..., 0]) * b.mask
        d = match_directions(b, R, self.match_max_deg)
        S = d.gap.shape[1]
        d_in = torch.cat([pooled[:, None].expand(-1, S, -1), torch.stack([d.gap / 10, d.support, d.matched.float()], -1)], -1)
        v = soft_exp(self.direction_head(d_in)[..., 0], *LOG_DIRECTION_WEIGHT) * d.matched
        scalars = torch.stack([torch.log1p(b.mask.sum(1).float()) / 5, d.matched.float().mean(1)], -1)
        damping = soft_exp(self.damping_head(torch.cat([pooled, scalars], -1)), *LOG_DAMPING)
        return w, d, v, damping

    def equal(self, b: PairBatch, R: torch.Tensor):
        d = match_directions(b, R, self.match_max_deg)
        return (b.mask.float(), d, torch.zeros_like(d.gap),
                torch.full((len(b.index), 2), self.p.equal_weights_damping, dtype=torch.float32, device=R.device))

    def solve(self, b: PairBatch, R0: torch.Tensor, t0: torch.Tensor, w, d: DirectionPairs, v, damping) -> solver.PoseStep:
        bound_R, bound_t = self.bounds()
        # too few matches leave the epipolar constraints out
        w = w * (b.mask.sum(1) >= self.min_matches)[:, None]
        return solver.weighted_pose_step(solver.homogeneous(b.x_i), solver.homogeneous(b.x_j), w, R0.float(), t0.float(),
                                         d.i, d.j, v, damping[:, 0], damping[:, 1], self.p.iterations, bound_R, bound_t)

    def after(self, R0: torch.Tensor, t0: torch.Tensor, step: solver.PoseStep) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.variable == "rotation":
            return solver.apply_rotation(R0, step.phi), t0
        return R0, solver.apply_translation(t0, step.basis, step.u)

    def error(self, R: torch.Tensor, t: torch.Tensor, b: PairBatch, smooth: bool) -> torch.Tensor:
        if self.variable == "rotation":
            return (solver.rotation_error_deg if smooth else geometry.rotation_error_deg)(R, b.R_ref)
        return (solver.direction_error_deg if smooth else geometry.translation_direction_error_deg)(t, b.t_ref)

    def inject(self, b: PairBatch, injected: torch.Tensor, generator: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
        R0, t0 = b.R.clone(), b.t.clone()
        n = int(injected.sum())
        if n == 0:
            return R0, t0
        device = R0.device
        assert self.injection is not None, f"the {self.variable} corrector was built without injected faults"
        angle = torch.deg2rad(self.injection.min_deg + (self.injection.max_deg - self.injection.min_deg) * _rand(n, generator, device))
        axis = solver.unit(_randn((n, 3), generator, device))[0]
        if self.variable == "rotation":
            R0[injected] = geometry.so3_exp(axis * angle[:, None]) @ R0[injected]
        else:
            t = t0[injected]
            # turned about an axis orthogonal to it, so the angle to the unedited direction is exactly 'angle'
            axis = solver.unit(torch.linalg.cross(solver.unit(t)[0], axis))[0]
            t0[injected] = (geometry.so3_exp(axis * angle[:, None]) @ t[..., None])[..., 0]
        return R0, t0

    def loss(self, store: InputStore, idx: torch.Tensor, injected: torch.Tensor, generator: torch.Generator,
             subsample: bool = True) -> torch.Tensor:
        self.check_diagnosis(store)
        b = store.pair_batch(idx, self.p.max_matches if subsample else None, generator)
        R0, t0 = self.inject(b, injected.to(b.R.device), generator)
        step = self.solve(b, R0, t0, *self.learned(b, R0.float(), t0.float()))
        return torch.log1p(self.error(*self.after(R0, t0, step), b, smooth=True) / self.cutoff).mean()

    @torch.no_grad()
    def propose(self, store: InputStore, idx: torch.Tensor) -> Dict[str, torch.Tensor]:
        self.check_diagnosis(store)
        b = store.pair_batch(idx, None, None)
        out = self.measure(b, *self.learned(b, b.R.float(), b.t.float()), learned=True)
        base = self.measure(b, *self.equal(b, b.R.float()), learned=False)
        return {**out, **{f"{EQUAL_WEIGHTS}__{k}": base[k] for k in ("proposed", "step_deg", "error_after")}}

    def measure(self, b: PairBatch, w, d: DirectionPairs, v, damping, learned: bool) -> Dict[str, torch.Tensor]:
        R0, t0 = b.R, b.t
        n = b.mask.sum(1).float()
        enough = n >= self.min_matches
        w = w * enough[:, None]
        step = self.solve(b, R0, t0, w, d, v, damping)
        R, t = self.after(R0, t0, step)
        turn_R, turn_t = solver.rotation_step_deg(step.phi), solver.translation_step_deg(step.u)
        own, other = (turn_R, turn_t) if self.variable == "rotation" else (turn_t, turn_R)
        proposed = enough | d.matched.any(1) if learned and self.variable == "rotation" else enough
        r0, r1 = pair_residuals(b, R0.float(), t0.float()), pair_residuals(b, R.float(), t.float())
        conf = torch.minimum(b.conf_i, b.conf_j)
        return {"proposed": proposed.float(), "step_deg": own.double(), "error_before": self.error(R0, t0, b, smooth=False),
                "error_after": self.error(R, t, b, smooth=False),
                "gate_step_deg": own, "gate_other_step_deg": other,
                "gate_log_damping_rotation": torch.log(damping[:, 0]), "gate_log_damping_translation": torch.log(damping[:, 1]),
                "gate_weight_sum": w.sum(1), "gate_weight_mean": w.sum(1) / n.clamp_min(1),
                "gate_weight_high_frac": (w > 0.5).sum(1).float() / n.clamp_min(1), "gate_log_matches": torch.log1p(n),
                "gate_log_direction_weight": torch.log1p(v.sum(1)), "gate_directions_matched": d.matched.sum(1).float(),
                "gate_log_precision_rotation": torch.log1p(step.precision_R),
                "gate_log_precision_translation": torch.log1p(step.precision_t),
                "gate_epipolar_weighted_px_before": masked_mean(r0["sampson"].abs(), w),
                "gate_epipolar_weighted_px_after": masked_mean(r1["sampson"].abs(), w),
                "gate_epipolar_median_px_before": masked_median(r0["sampson"].abs(), b.mask),
                "gate_epipolar_median_px_after": masked_median(r1["sampson"].abs(), b.mask),
                "gate_direction_gap_deg_before": direction_gap_deg(d, R0.float(), v),
                "gate_direction_gap_deg_after": direction_gap_deg(d, R.float(), v),
                "gate_reprojection_median_px_before": masked_median(r0["r_ij"].norm(dim=-1), r0["ok_ij"]),
                "gate_reprojection_median_px_after": masked_median(r1["r_ij"].norm(dim=-1), r1["ok_ij"]),
                "gate_confidence": masked_mean(conf, b.mask.float())}


@TRAINED["rotation"].register("weighted_step")
class RotationWeightedStep(WeightedStep):
    variable = "rotation"


@TRAINED["translation"].register("weighted_step")
class TranslationWeightedStep(WeightedStep):
    variable = "translation"


# New - 2026-11-21
@dataclass(frozen=True)
class ResidualUNetParams:
    channels: List[int]
    bound: float
    consistency_clamp: float
    diagnosis_inputs: bool = False


# New - 2026-11-21: a bounded log-depth correction per pixel of one view, read from the view and the other views of its tuple
@TRAINED["depth"].register("residual_unet")
class ResidualUNet(TrainedCorrector):
    variable, level, trains_on, params_type, injection_type = "depth", VIEW, WRONG, ResidualUNetParams, DepthInjection
    IN_CHANNELS = 9

    def __init__(self, params: dict, thresholds: dict, inputs_meta: dict, injection: dict):
        super().__init__(params, thresholds, inputs_meta, injection)
        assert 0 < self.p.bound < 1 and self.p.consistency_clamp > 0, self.p
        self.step = float(inputs_meta["config"]["log_ratio_step"])
        self.net = DepthUNet(self.IN_CHANNELS + (len(VIEW_DIAGNOSIS) if self.p.diagnosis_inputs else 0), self.p.channels)

    def shift(self, vb: ViewBatch, injected: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        # log factor put on the depth of the injected views: one scale per view plus a smooth field
        B, h, w = vb.depth.shape
        out = torch.zeros(B, h, w, device=vb.depth.device)
        n = int(injected.sum())
        if n == 0:
            return out
        assert self.injection is not None, "the depth corrector was built without injected faults"
        j, device = self.injection, vb.depth.device
        sign = 1.0 - 2.0 * (_rand(n, generator, device) < 0.5).double()
        scale = sign * (j.min_log_scale + (j.max_log_scale - j.min_log_scale) * _rand(n, generator, device))
        field = F.interpolate(_randn((n, 1, j.field_grid, j.field_grid), generator, device), size=(h, w), mode="bicubic",
                              align_corners=False)[:, 0]
        field = field / field.abs().amax((1, 2), keepdim=True).clamp_min(1e-6) * (j.max_field * _rand(n, generator, device))[:, None, None]
        out[injected] = (scale[:, None, None] + field).float()
        return out

    def delta(self, vb: ViewBatch, shift: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        depth = vb.depth * torch.exp(shift)
        with torch.no_grad():
            channels, stats = others_consistency(depth, vb, self.p.consistency_clamp)
        x = torch.cat([vb.rgb, ((vb.log_depth_rel + shift).clamp(-3, 3) / 3)[:, None], (vb.log_conf / 3)[:, None], channels], 1)
        if self.p.diagnosis_inputs:
            # the view's depth, pose and match probabilities as constant maps
            x = torch.cat([x, vb.diagnosis[:, :, None, None].expand(-1, -1, *x.shape[-2:])], 1)
        return self.p.bound * torch.tanh(self.net(x)), stats

    def loss(self, store: InputStore, idx: torch.Tensor, injected: torch.Tensor, generator: torch.Generator,
             subsample: bool = True) -> torch.Tensor:
        self.check_diagnosis(store)
        vb = store.view_batch(idx)
        shift = self.shift(vb, injected.to(vb.depth.device), generator)
        delta, _ = self.delta(vb, shift)
        # mean relative depth error after the edit, over the cells that have a reference
        after = (vb.weight * torch.expm1(delta - (vb.target - shift)).abs()).sum((1, 2)) / vb.weight.sum((1, 2)).clamp_min(1e-6)
        return torch.log1p(after / self.cutoff).mean()

    @torch.no_grad()
    def propose(self, store: InputStore, idx: torch.Tensor, log_ratio: torch.Tensor) -> Dict[str, torch.Tensor]:
        self.check_diagnosis(store)
        vb = store.view_batch(idx)
        B, H, W = log_ratio.shape
        assert B == len(idx) and log_ratio.dtype == torch.int16, (log_ratio.shape, log_ratio.dtype)
        delta, before_stats = self.delta(vb, torch.zeros_like(vb.depth))
        _, after_stats = others_consistency(vb.depth * torch.exp(delta), vb, self.p.consistency_clamp)
        # the edit at the full resolution, against log(D_ref / (s D)) of every pixel with a reference
        up = F.interpolate(delta[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0].double()
        valid = log_ratio != NO_LOG_RATIO
        L = log_ratio.double() * self.step
        n = valid.sum((1, 2)).double()
        rel = lambda e: torch.where(n > 0, (torch.expm1(e).abs() * valid).sum((1, 2)) / n.clamp_min(1), torch.full_like(n, NAN))  # noqa: E731
        size = delta.abs().mean((1, 2))
        # the stored ratios are rounded, so the change they show is added to the view's error as the errors table has it
        exact, rounded = store.view_abs_rel[vb.index], rel(-L)
        return {"proposed": torch.ones(B, device=delta.device), "mean_abs_log_step": size.double(),
                "error_before": exact, "error_after": exact + (rel(up - L) - rounded), "error_before_rounded": rounded,
                "gate_mean_abs_log_step": size, "gate_mean_log_step": delta.mean((1, 2)),
                "gate_max_abs_log_step": delta.abs().amax((1, 2)), "gate_std_log_step": delta.std((1, 2)),
                "gate_consistency_abs_before": before_stats["consistency_abs"],
                "gate_consistency_abs_after": after_stats["consistency_abs"],
                "gate_consistency_mean_before": before_stats["consistency_mean"],
                "gate_consistency_mean_after": after_stats["consistency_mean"],
                "gate_consistency_covered_frac": before_stats["consistency_covered_frac"],
                "gate_log_confidence": vb.log_conf.mean((1, 2)), "gate_other_views": before_stats["other_views"]}


# New - 2026-12-05
@dataclass(frozen=True)
class PhotometricUNetParams:
    channels: List[int]
    bound: float
    consistency_clamp: float
    ssim_weight: float
    smoothness_weight: float
    size_weight: float
    diagnosis_inputs: bool = False


# New - 2026-12-05: the same network and edit as residual_unet, trained without the reference and without injected faults: the
# edited depth must carry the other views of the tuple onto the view's own image (photometric self-supervision), with an
# edge-aware smoothness term and a penalty on the size of the edit; it learns from every view, and the validation scenes choose
# the epoch by the same loss, so no reference depth enters the training
@TRAINED["depth"].register("photometric_unet")
class PhotometricUNet(ResidualUNet):
    variable, level, trains_on, params_type, injection_type = "depth", VIEW, ALL, PhotometricUNetParams, None

    def __init__(self, params: dict, thresholds: dict, inputs_meta: dict, injection: dict):
        super().__init__(params, thresholds, inputs_meta, injection)
        assert 0 <= self.p.ssim_weight <= 1 and self.p.smoothness_weight >= 0 and self.p.size_weight >= 0, self.p

    def photometric_terms(self, vb: ViewBatch, delta: torch.Tensor) -> Dict[str, torch.Tensor]:
        error, seen = photometric_error(vb.depth * torch.exp(delta), vb, self.p.ssim_weight)
        photo = (error * seen).sum((1, 2)) / seen.sum((1, 2)).clamp_min(1)
        return {"photometric": photo, "smoothness": edge_aware_smoothness(delta, vb.rgb), "size": delta.abs().mean((1, 2)),
                "seen_frac": seen.float().mean((1, 2))}

    def loss(self, store: InputStore, idx: torch.Tensor, injected: torch.Tensor, generator: torch.Generator,
             subsample: bool = True) -> torch.Tensor:
        self.check_diagnosis(store)
        assert not bool(injected.any()), "the photometric depth corrector trains without injected faults"
        vb = store.view_batch(idx)
        delta, _ = self.delta(vb, torch.zeros_like(vb.depth))
        t = self.photometric_terms(vb, delta)
        return (t["photometric"] + self.p.smoothness_weight * t["smoothness"] + self.p.size_weight * t["size"]).mean()

    @torch.no_grad()
    def propose(self, store: InputStore, idx: torch.Tensor, log_ratio: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = super().propose(store, idx, log_ratio)
        # New - 2026-12-05: the photometric error before and after the edit, reference-free, for the gate
        vb = store.view_batch(idx)
        delta, _ = self.delta(vb, torch.zeros_like(vb.depth))
        before, after = self.photometric_terms(vb, torch.zeros_like(delta)), self.photometric_terms(vb, delta)
        return {**out, "gate_photometric_before": before["photometric"], "gate_photometric_after": after["photometric"],
                "gate_photometric_seen_frac": before["seen_frac"]}


def build(variable: str, name: str, params: dict, thresholds: dict, inputs_meta: dict, injection: dict) -> TrainedCorrector:
    assert variable in TRAINED, f"unknown variable '{variable}'; known: {sorted(TRAINED)}"
    return TRAINED[variable][name](params, thresholds, inputs_meta, injection)
