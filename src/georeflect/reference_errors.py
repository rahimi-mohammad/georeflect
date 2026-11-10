from __future__ import annotations

import json
from dataclasses import dataclass, fields
from typing import List, Tuple

import numpy as np
import torch

from georeflect.estimates import InitialEstimate
from georeflect.geometry import relative_pose, reproject, rotation_error_deg, translation_direction_error_deg


# New - 2026-11-09
@dataclass(frozen=True)
class ErrorConfig:
    backbone: str
    tau_vis: float
    ref_depth_rel_tol: float
    match_outlier_px: float
    depth_ratio_threshold: float

    @classmethod
    def from_json(cls, path: str) -> "ErrorConfig":
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"config keys {sorted(d)} != expected {sorted(names)}"
        return cls(**d)


def depth_scale(pred: np.ndarray, ref: np.ndarray) -> float:
    # one scale per tuple, from the unedited estimate (docs/conventions.md)
    m = (ref > 0) & (pred > 0) & np.isfinite(pred)
    return float(np.median(ref[m] / pred[m])) if m.any() else float("nan")


def view_depth_errors(pred: np.ndarray, ref: np.ndarray, s: float, ratio_threshold: float) -> List[dict]:
    rows = []
    for k in range(pred.shape[0]):
        m = (ref[k] > 0) & (pred[k] > 0) & np.isfinite(pred[k])
        d, r = s * pred[k][m], ref[k][m]
        ratio = np.maximum(d / r, r / d)
        rows.append({"view": k, "depth_valid_px": int(m.sum()),
                     "depth_abs_rel": float(np.mean(np.abs(d - r) / r)) if m.any() else float("nan"),
                     "depth_within_ratio_frac": float(np.mean(ratio < ratio_threshold)) if m.any() else float("nan")})
    return rows


def pair_pose_errors(T_pred: np.ndarray, T_ref: np.ndarray, i: int, j: int) -> Tuple[float, float]:
    P = relative_pose(torch.from_numpy(T_pred[i]), torch.from_numpy(T_pred[j]))
    G = relative_pose(torch.from_numpy(T_ref[i]), torch.from_numpy(T_ref[j]))
    return (float(rotation_error_deg(P[:3, :3], G[:3, :3])),
            float(translation_direction_error_deg(P[:3, 3], G[:3, 3])))


def reference_tracks(est: InitialEstimate, ref_depth: np.ndarray, ref_T: np.ndarray, K: np.ndarray,
                     tol: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # where each track's query pixel really lands in every view, and whether it is visible there
    Q, N = est.tracks_vis.shape
    H, W = ref_depth.shape[1:]
    uv_ref = np.full((Q, N, 2), np.nan)
    visible = np.zeros((Q, N), bool)
    q_view = est.tracks_query_view
    q_uv = est.tracks_uv[np.arange(Q), q_view]
    qu, qv = np.round(q_uv[:, 0]).astype(int), np.round(q_uv[:, 1]).astype(int)
    inb = (qu >= 0) & (qu < W) & (qv >= 0) & (qv < H)
    q_depth = np.zeros(Q)
    q_depth[inb] = ref_depth[q_view[inb], qv[inb], qu[inb]]
    decidable = q_depth > 0
    for k in np.unique(q_view):
        rows = np.flatnonzero((q_view == k) & decidable)
        if rows.size == 0:
            continue
        for j in range(N):
            T_kj = relative_pose(torch.from_numpy(ref_T[k]), torch.from_numpy(ref_T[j]))
            uv, z = reproject(torch.from_numpy(q_uv[rows]), torch.from_numpy(q_depth[rows]),
                              torch.from_numpy(K[k]), torch.from_numpy(K[j]), T_kj)
            uv, z = uv.numpy(), z.numpy()
            u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
            ok = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            dj = np.zeros(rows.size)
            dj[ok] = ref_depth[j, v[ok], u[ok]]
            uv_ref[rows, j] = uv
            visible[rows, j] = ok & (dj > 0) & (np.abs(z - dj) <= tol * dj)
    return uv_ref, visible, decidable


def pair_match_errors(est: InitialEstimate, uv_ref: np.ndarray, visible: np.ndarray, decidable: np.ndarray,
                      i: int, j: int, cfg: ErrorConfig) -> dict:
    uv_i, uv_j, _, idx = est.pair_matches(i, j, cfg.tau_vis)
    both = visible[idx, i] & visible[idx, j]
    epe = np.maximum(np.linalg.norm(uv_i - uv_ref[idx, i], axis=-1), np.linalg.norm(uv_j - uv_ref[idx, j], axis=-1))[both]
    dec = decidable[idx]
    return {"matches": int(idx.size), "matches_with_reference": int(both.sum()),
            "match_epe_median_px": float(np.median(epe)) if epe.size else float("nan"),
            "match_outlier_frac": float(np.mean(epe > cfg.match_outlier_px)) if epe.size else float("nan"),
            "match_false_visible_frac": float(np.mean(~both[dec])) if dec.any() else float("nan")}


def tuple_errors(est: InitialEstimate, ref_depth: np.ndarray, ref_T: np.ndarray, cfg: ErrorConfig
                 ) -> Tuple[List[dict], List[dict]]:
    assert ref_depth.shape == est.depth.shape, (ref_depth.shape, est.depth.shape)
    s = depth_scale(est.depth, ref_depth)
    views = view_depth_errors(est.depth, ref_depth, s, cfg.depth_ratio_threshold)
    uv_ref, visible, decidable = reference_tracks(est, ref_depth, ref_T, est.K, cfg.ref_depth_rel_tol)
    pairs = []
    for i in range(est.n_views):
        for j in range(i + 1, est.n_views):
            rot, tdir = pair_pose_errors(est.T, ref_T, i, j)
            pairs.append({"view_i": i, "view_j": j, "rotation_error_deg": rot, "translation_direction_error_deg": tdir,
                          "depth_abs_rel_i": views[i]["depth_abs_rel"], "depth_abs_rel_j": views[j]["depth_abs_rel"],
                          **pair_match_errors(est, uv_ref, visible, decidable, i, j, cfg)})
    for v in views:
        v["depth_scale"] = s
    return pairs, views
