from __future__ import annotations

import dataclasses
import itertools
import json
from dataclasses import dataclass, fields
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from georeflect.diagnosis_analysis import ERRORS, THRESHOLD_KINDS, VARIABLES, Thresholds
from georeflect.estimates import ESTIMATE_INTRINSICS, InitialEstimate
from georeflect.evidence import (EvidenceConfig, MatchGeometry, NormalsParams, _angle_deg, _dir_angle_deg, _normalized,
                                 _triangulate, _triangulated_depth_log_ratio, match_geometry, normals_alignment, view_modes)
from georeflect.geometry import relative_pose, rotation_error_deg, translation_direction_error_deg
from georeflect.reference_errors import (ErrorConfig, depth_scale, pair_match_errors, pair_pose_errors, reference_tracks,
                                         view_depth_errors)
from georeflect.registry import Registry

NAN = float("nan")


# New - 2026-11-21
@dataclass(frozen=True)
class CorrectionConfig:
    errors: str
    evidence: str
    thresholds: dict
    switches: str
    order: List[str]
    # per variable, the correctors to measure; the first one feeds the variables later in 'order'
    correctors: Dict[str, List[str]]

    def __post_init__(self):
        assert sorted(self.order) == sorted(VARIABLES), f"order {self.order} must name each of {VARIABLES} once"
        assert set(self.correctors) == set(VARIABLES), f"correctors keys {sorted(self.correctors)} != {sorted(VARIABLES)}"
        for v, names in self.correctors.items():
            unknown = [n for n in names if n not in CORRECTORS[v]]
            assert names and not unknown and len(set(names)) == len(names), \
                f"{v} correctors {names}: unknown {unknown}; known: {CORRECTORS[v].names()}"
        assert self.switches in SWITCHES, f"unknown switches '{self.switches}'; known: {SWITCHES.names()}"
        assert self.thresholds.get("kind") == "absolute", \
            f"thresholds {self.thresholds}: the cutoffs must be absolute, e.g. {{'kind': 'absolute', 'rotation_deg': 2.0, ...}}"

    @classmethod
    def from_json(cls, path: str) -> "CorrectionConfig":
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"config keys {sorted(d)} != expected {sorted(names)}"
        return cls(**d)

    def cutoffs(self) -> Thresholds:
        return THRESHOLD_KINDS[self.thresholds["kind"]](None, self.thresholds)


# New - 2026-11-21: what a corrector may read; R and t are T_ij after the correctors that ran before it
@dataclass
class PairProblem:
    est: InitialEstimate            # est.K holds the configured intrinsics
    evidence: EvidenceConfig
    i: int
    j: int
    uv_i: np.ndarray                # (M, 2) float64, matches in view i
    uv_j: np.ndarray                # (M, 2) float64, the same matches in view j
    geom: Optional[MatchGeometry]   # relative pose from the matches alone
    R: np.ndarray                   # (3, 3) float64
    t: np.ndarray                   # (3,) float64
    shared: dict                    # one dict per tuple, for what is computed once per view

    def __post_init__(self):
        assert self.uv_i.shape == self.uv_j.shape and self.uv_i.shape[1:] == (2,), (self.uv_i.shape, self.uv_j.shape)
        assert self.R.shape == (3, 3) and self.t.shape == (3,), (self.R.shape, self.t.shape)

    def fit(self) -> Optional[MatchGeometry]:
        # the match-only pose, when the matches have the parallax to fix it
        g = self.geom
        return g if g is not None and g.parallax_deg >= self.evidence.min_parallax_deg else None

    def translation_norm(self) -> float:
        n = float(np.linalg.norm(self.t))
        return n if n > 0 else 1.0


# New - 2026-11-21: the reference a proposal is measured against
@dataclass
class PairReference:
    R: np.ndarray           # (3, 3) reference rotation of T_ij
    t: np.ndarray           # (3,) reference translation of T_ij
    epe: np.ndarray         # (M,) px; NaN where the reference does not see the match in both views
    decidable: np.ndarray   # (M,) bool
    outlier_px: float
    ratio_i: np.ndarray     # s D_i / D_i_ref over the valid pixels, with the tuple scale s of the unedited estimate
    ratio_j: np.ndarray


Corrector = Callable[[PairProblem], Optional[np.ndarray]]
CORRECTORS: Dict[str, Registry[Corrector]] = {v: Registry(f"{v} corrector") for v in VARIABLES}


# New - 2026-11-21: (M,) bool, the matches that agree with the pose fitted from the matches
@CORRECTORS["match"].register("fitted_pose_inliers")
def match_fitted_pose_inliers(p: PairProblem) -> Optional[np.ndarray]:
    return None if p.geom is None else p.geom.inliers.copy()


# New - 2026-11-21: (3, 3), the rotation of the pose fitted from the matches
@CORRECTORS["rotation"].register("fitted_from_matches")
def rotation_fitted_from_matches(p: PairProblem) -> Optional[np.ndarray]:
    g = p.fit()
    return None if g is None else g.R.copy()


# New - 2026-11-21: (3, 3), the rotation that turns view i's surface directions onto view j's; no matches
@CORRECTORS["rotation"].register("surface_directions")
def rotation_from_surface_directions(p: PairProblem) -> Optional[np.ndarray]:
    assert "normals" in p.evidence.group_params, \
        "the surface_directions corrector reads group_params['normals']; name an evidence config that has the normals group"
    n = NormalsParams.from_dict(p.evidence.group_params["normals"])
    Q = normals_alignment(view_modes(p.est, p.i, n, p.shared), view_modes(p.est, p.j, n, p.shared), p.R, n)[1]
    return None if Q is None else Q @ p.R


# New - 2026-11-21: (3,), the direction that best satisfies the epipolar constraint of the kept matches for the rotation as it stands
@CORRECTORS["translation"].register("fitted_given_rotation")
def translation_fitted_given_rotation(p: PairProblem) -> Optional[np.ndarray]:
    g = p.fit()
    if g is None:
        return None
    x_i, x_j = _normalized(p.uv_i[g.inliers], p.est.K[p.i]), _normalized(p.uv_j[g.inliers], p.est.K[p.j])
    # x_j . (t x R x_i) = 0, so t is orthogonal to every (R x_i) x x_j
    normals = np.cross(np.c_[x_i, np.ones(len(x_i))] @ p.R.T, np.c_[x_j, np.ones(len(x_j))])
    length = np.linalg.norm(normals, axis=1)
    keep = length > 1e-12
    if keep.sum() < 3:
        return None
    t = np.linalg.svd(normals[keep] / length[keep, None], full_matrices=False)[2][-1]
    # the sign that puts more of the matches in front of both cameras
    front = []
    for sign in (1.0, -1.0):
        X, z_j = _triangulate(x_i, x_j, p.R, sign * t)
        front.append(int(((X[:, 2] > 0) & (z_j > 0)).sum()))
    return (t if front[0] >= front[1] else -t) * p.translation_norm()


# New - 2026-11-21: (3,), the direction of the pose fitted from the matches, rotation and translation together
@CORRECTORS["translation"].register("fitted_with_rotation")
def translation_fitted_with_rotation(p: PairProblem) -> Optional[np.ndarray]:
    g = p.fit()
    return None if g is None else g.t / np.linalg.norm(g.t) * p.translation_norm()


# New - 2026-11-21: (2,), one depth scale for view i and one for view j, from the kept matches triangulated with the pose as it stands
@CORRECTORS["depth"].register("view_scale_from_matches")
def depth_view_scale_from_matches(p: PairProblem) -> Optional[np.ndarray]:
    g = p.fit()
    if g is None:
        return None
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = p.R, p.t
    r_i, r_j = _triangulated_depth_log_ratio(p.uv_i[g.inliers], p.uv_j[g.inliers], p.est.depth[p.i], p.est.depth[p.j],
                                             p.est.K[p.i], p.est.K[p.j], T)
    return np.exp(-np.array([r_i, r_j])) if np.isfinite(r_i) and np.isfinite(r_j) else None


# New - 2026-11-21: per variable, the proposal's size and the error it leaves; without a proposal the error stays
def _measure_match(p: PairProblem, kept: Optional[np.ndarray], ref: PairReference, errors: Dict[str, float]) -> Dict[str, float]:
    k = np.ones(len(p.uv_i), bool) if kept is None else kept
    assert k.shape == ref.epe.shape and k.dtype == bool, (k.shape, k.dtype, ref.epe.shape)
    with_ref, decidable = k & np.isfinite(ref.epe), k & ref.decidable
    return {"proposed": int(kept is not None), "dropped_frac": float(1 - k.mean()) if len(k) else NAN,
            "kept_with_reference": int(with_ref.sum()),
            "false_visible_frac_after": float(np.mean(~np.isfinite(ref.epe[decidable]))) if decidable.any() else NAN,
            "error_after": float(np.mean(ref.epe[with_ref] > ref.outlier_px)) if with_ref.any() else NAN}


def _measure_rotation(p: PairProblem, R: Optional[np.ndarray], ref: PairReference, errors: Dict[str, float]) -> Dict[str, float]:
    if R is None:
        return {"proposed": 0, "step_deg": NAN, "error_after": errors[ERRORS["rotation"]]}
    return {"proposed": 1, "step_deg": _angle_deg(R @ p.R.T),
            "error_after": float(rotation_error_deg(torch.from_numpy(R), torch.from_numpy(ref.R)))}


def _measure_translation(p: PairProblem, t: Optional[np.ndarray], ref: PairReference, errors: Dict[str, float]) -> Dict[str, float]:
    if t is None:
        return {"proposed": 0, "step_deg": NAN, "error_after": errors[ERRORS["translation"]]}
    return {"proposed": 1, "step_deg": _dir_angle_deg(t, p.t),
            "error_after": float(translation_direction_error_deg(torch.from_numpy(t), torch.from_numpy(ref.t)))}


def _measure_depth(p: PairProblem, scales: Optional[np.ndarray], ref: PairReference, errors: Dict[str, float]) -> Dict[str, float]:
    if scales is None:
        return {"proposed": 0, "log_step_i": NAN, "log_step_j": NAN, "abs_rel_i_after": errors["depth_abs_rel_i"],
                "abs_rel_j_after": errors["depth_abs_rel_j"], "error_after": errors[ERRORS["depth"]]}
    assert scales.shape == (2,) and (scales > 0).all(), scales
    after = [float(np.mean(np.abs(s * r - 1))) if r.size else NAN for s, r in zip(scales, (ref.ratio_i, ref.ratio_j))]
    return {"proposed": 1, "log_step_i": float(np.log(scales[0])), "log_step_j": float(np.log(scales[1])),
            "abs_rel_i_after": after[0], "abs_rel_j_after": after[1], "error_after": _pair_depth_error(*after)}


MEASURES: Dict[str, Callable[[PairProblem, Optional[np.ndarray], PairReference, Dict[str, float]], Dict[str, float]]] = {
    "match": _measure_match, "rotation": _measure_rotation, "translation": _measure_translation, "depth": _measure_depth}


def _set_rotation(p: PairProblem, R: np.ndarray) -> None:
    p.R = R


def _set_translation(p: PairProblem, t: np.ndarray) -> None:
    p.t = t


def _nothing_downstream(p: PairProblem, proposal: np.ndarray) -> None:
    # the later correctors always work on the matches that agree with the fitted pose, and none of them reads the depth scale
    return None


CARRY: Dict[str, Callable[[PairProblem, np.ndarray], None]] = {
    "match": _nothing_downstream, "rotation": _set_rotation, "translation": _set_translation, "depth": _nothing_downstream}


def _pair_depth_error(a: float, b: float) -> float:
    return max(a, b) if np.isfinite(a) and np.isfinite(b) else NAN


# New - 2026-11-21: which correctors are switched on for a pair
SWITCHES: Registry[Callable[[Dict[str, float], Thresholds], Dict[str, bool]]] = Registry("corrector switches")


@SWITCHES.register("true_labels")
def true_labels(errors: Dict[str, float], th: Thresholds) -> Dict[str, bool]:
    # on when the measured error of the variable is over its cutoff; an unmeasured error leaves it off
    return {v: bool(errors[ERRORS[v]] > th.of(v)) for v in VARIABLES}


# New - 2026-11-21
def tuple_corrections(est: InitialEstimate, ref_depth: np.ndarray, ref_T: np.ndarray, cfg: CorrectionConfig,
                      ecfg: ErrorConfig, vcfg: EvidenceConfig) -> List[dict]:
    assert ref_depth.shape == est.depth.shape, (ref_depth.shape, est.depth.shape)
    assert ecfg.tau_vis == vcfg.tau_vis, f"errors tau_vis {ecfg.tau_vis} != evidence tau_vis {vcfg.tau_vis}: the two would see different matches"
    est = dataclasses.replace(est, K=ESTIMATE_INTRINSICS[vcfg.intrinsics](est))
    th = cfg.cutoffs()
    # 1. the errors of the unedited estimate, as scripts/measure_errors.py measures them
    s = depth_scale(est.depth, ref_depth)
    views = view_depth_errors(est.depth, ref_depth, s, ecfg.depth_ratio_threshold)
    uv_ref, visible, decidable = reference_tracks(est, ref_depth, ref_T, est.K, ecfg.ref_depth_rel_tol)
    ratios = []
    for k in range(est.n_views):
        m = (ref_depth[k] > 0) & (est.depth[k] > 0) & np.isfinite(est.depth[k])
        ratios.append(s * est.depth[k][m].astype(np.float64) / ref_depth[k][m].astype(np.float64))
    shared: dict = {}
    rows = []
    for i, j in itertools.combinations(range(est.n_views), 2):
        rot, tdir = pair_pose_errors(est.T, ref_T, i, j)
        errors = {"rotation_error_deg": rot, "translation_direction_error_deg": tdir,
                  "depth_abs_rel_i": views[i]["depth_abs_rel"], "depth_abs_rel_j": views[j]["depth_abs_rel"],
                  **pair_match_errors(est, uv_ref, visible, decidable, i, j, ecfg)}
        errors[ERRORS["depth"]] = _pair_depth_error(errors["depth_abs_rel_i"], errors["depth_abs_rel_j"])
        uv_i, uv_j, _, idx = est.pair_matches(i, j, vcfg.tau_vis)
        both = visible[idx, i] & visible[idx, j]
        epe = np.maximum(np.linalg.norm(uv_i - uv_ref[idx, i], axis=-1), np.linalg.norm(uv_j - uv_ref[idx, j], axis=-1))
        T_ij = relative_pose(torch.from_numpy(est.T[i]), torch.from_numpy(est.T[j])).numpy()
        G_ij = relative_pose(torch.from_numpy(ref_T[i]), torch.from_numpy(ref_T[j])).numpy()
        ref = PairReference(G_ij[:3, :3], G_ij[:3, 3], np.where(both, epe, np.nan), decidable[idx], ecfg.match_outlier_px,
                            ratios[i], ratios[j])
        geom = match_geometry(uv_i, uv_j, est.K[i], est.K[j], vcfg)
        p = PairProblem(est, vcfg, i, j, uv_i, uv_j, geom, T_ij[:3, :3].copy(), T_ij[:3, 3].copy(), shared)
        on = SWITCHES[cfg.switches](errors, th)
        row = {"view_i": i, "view_j": j, **errors, "labelled": int(all(np.isfinite(errors[ERRORS[v]]) for v in VARIABLES)),
               **{f"switch_{v}": int(on[v]) for v in VARIABLES}, "fit_available": int(geom is not None),
               "fit_parallax_deg": geom.parallax_deg if geom is not None else NAN,
               "fit_inlier_frac": float(geom.inliers.mean()) if geom is not None else NAN}
        # 2. every corrector proposes for every pair; a variable that is switched on carries its first proposal to the later ones
        for v in cfg.order:
            first = None
            for k, name in enumerate(cfg.correctors[v]):
                proposal = CORRECTORS[v][name](p)
                row.update({f"{v}__{name}__{key}": value for key, value in MEASURES[v](p, proposal, ref, errors).items()})
                if k == 0:
                    first = proposal
            if on[v] and first is not None:
                CARRY[v](p, first)
        rows.append(row)
    return rows


# New - 2026-11-21: per corrector and switch state, over the pairs whose four errors are all measured
def summarize(df: pd.DataFrame, cfg: CorrectionConfig) -> pd.DataFrame:
    th, d = cfg.cutoffs(), df[df.labelled == 1]
    rows = []
    for v in cfg.order:
        before, cut = d[ERRORS[v]], th.of(v)
        for name in cfg.correctors[v]:
            after, proposed = d[f"{v}__{name}__error_after"], d[f"{v}__{name}__proposed"] == 1
            for state, m in (("on", d[f"switch_{v}"] == 1), ("off", d[f"switch_{v}"] == 0)):
                b, a = before[m], after[m]
                rows.append({"variable": v, "corrector": name, "switch": state, "pairs": int(m.sum()),
                             "proposed_frac": float(proposed[m].mean()) if m.any() else NAN,
                             "error_before_median": float(b.median()), "error_after_median": float(a.median()),
                             "better_frac": float((a < b).mean()) if m.any() else NAN,
                             "worse_frac": float((a > b).mean()) if m.any() else NAN,
                             "fixed_frac": float((a <= cut).mean()) if m.any() and state == "on" else NAN,
                             "broken_frac": float((a > cut).mean()) if m.any() and state == "off" else NAN})
    return pd.DataFrame(rows)
