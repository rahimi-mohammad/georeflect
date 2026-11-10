from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from georeflect.backbones.base import grid_queries
from georeflect.estimates import InitialEstimate
from georeflect.geometry import relative_pose, reproject
from georeflect.reference_errors import ErrorConfig, tuple_errors

H, W = 48, 64
K = np.array([[100.0, 0, 31.5], [0, 100.0, 23.5], [0, 0, 1]])
CENTRES = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.0, 1.0, 0.5]])
CFG = ErrorConfig(backbone="test", tau_vis=0.5, ref_depth_rel_tol=0.05, match_outlier_px=3.0, depth_ratio_threshold=1.25)


# New - 2026-11-09
def _pose(C, R=np.eye(3)):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, -R @ C
    return T


def _scene(scale=0.5):
    ref_T = np.stack([_pose(c) for c in CENTRES])
    ref_depth = np.stack([np.full((H, W), 10.0 - c[2]) for c in CENTRES])
    N = len(CENTRES)
    uv, vis, qv = [], [], []
    for k in range(N):
        q = grid_queries(H, W, 16, np.random.default_rng(0)).astype(np.float64)
        d = ref_depth[k, np.round(q[:, 1]).astype(int), np.round(q[:, 0]).astype(int)]
        per_view = []
        for j in range(N):
            p, _ = reproject(torch.from_numpy(q), torch.from_numpy(d), torch.from_numpy(K), torch.from_numpy(K),
                             relative_pose(torch.from_numpy(ref_T[k]), torch.from_numpy(ref_T[j])))
            per_view.append(p.numpy())
        t = np.stack(per_view, 1)
        uv.append(t)
        vis.append(((t[..., 0] > -0.5) & (t[..., 0] < W - 0.5) & (t[..., 1] > -0.5) & (t[..., 1] < H - 0.5)).astype(np.float32))
        qv.append(np.full(len(q), k))
    est = InitialEstimate("plane__n3__f_0_1_2", np.arange(N), (scale * ref_depth).astype(np.float32),
                          np.ones((N, H, W), np.float32), np.stack([_pose(scale * c) for c in CENTRES]),
                          np.stack([K] * N), np.stack([K] * N), np.concatenate(uv), np.concatenate(vis),
                          np.ones_like(np.concatenate(vis)), np.concatenate(qv))
    return est, ref_depth, ref_T


def test_exact_estimate_has_zero_error():
    est, ref_depth, ref_T = _scene()
    pairs, views = tuple_errors(est, ref_depth, ref_T, CFG)
    assert len(pairs) == 3 and len(views) == 3
    for v in views:
        assert v["depth_abs_rel"] == pytest.approx(0, abs=1e-6) and v["depth_scale"] == pytest.approx(2.0)
    for p in pairs:
        assert p["rotation_error_deg"] == pytest.approx(0, abs=1e-6)
        assert p["translation_direction_error_deg"] == pytest.approx(0, abs=1e-4)
        assert p["matches_with_reference"] > 0 and p["match_epe_median_px"] == pytest.approx(0, abs=1e-6)
        assert p["match_false_visible_frac"] == 0


def test_rotation_fault_shows_only_in_pairs_with_that_view():
    est, ref_depth, ref_T = _scene()
    a = math.radians(2.0)
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    est.T[1] = np.block([[Ry, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]) @ est.T[1]
    pairs, _ = tuple_errors(est, ref_depth, ref_T, CFG)
    err = {(p["view_i"], p["view_j"]): p["rotation_error_deg"] for p in pairs}
    assert err[(0, 1)] == pytest.approx(2.0, abs=1e-6) and err[(1, 2)] == pytest.approx(2.0, abs=1e-6)
    assert err[(0, 2)] == pytest.approx(0, abs=1e-6)


def test_depth_fault_in_one_view():
    est, ref_depth, ref_T = _scene()
    est.depth[2] *= 1.1
    _, views = tuple_errors(est, ref_depth, ref_T, CFG)
    assert views[0]["depth_abs_rel"] == pytest.approx(0, abs=1e-6)
    assert views[2]["depth_abs_rel"] == pytest.approx(0.1, abs=1e-5)


def test_moved_track_is_a_match_error():
    est, ref_depth, ref_T = _scene()
    est.tracks_uv[est.tracks_query_view == 0, 1] += np.array([5.0, 0.0])
    pairs, _ = tuple_errors(est, ref_depth, ref_T, CFG)
    p01 = next(p for p in pairs if (p["view_i"], p["view_j"]) == (0, 1))
    assert p01["match_outlier_frac"] > 0.3
