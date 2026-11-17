from __future__ import annotations

import math

import numpy as np
import pytest

from georeflect.pointmap import PointmapConfig, nearest_distance, pointmap_metrics, umeyama, world_points

def _cfg(**kw):
    base = dict(backbone="test", intrinsics="predicted", alignment="umeyama", prediction_mask="reference_valid",
                drop_lowest_confidence_frac=0.0, max_points=0, seed=0)
    return PointmapConfig(**{**base, **kw})


CFG = _cfg()
H, W = 24, 32
K = np.array([[40.0, 0, 15.5], [0, 40.0, 11.5], [0, 0, 1]])


# New - 2026-11-10
def _rot(a, b, c):
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(c), -math.sin(c)], [0, math.sin(c), math.cos(c)]])
    return Rz @ Ry @ Rx


def _pose(R, C):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, -R @ np.asarray(C, float)
    return T


def test_umeyama_recovers_a_similarity():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(200, 3))
    R, t, s = _rot(0.3, -0.5, 1.1), np.array([1.0, -2.0, 0.5]), 2.5
    s2, R2, t2 = umeyama(src, s * src @ R.T + t)
    assert s2 == pytest.approx(s) and np.allclose(R2, R) and np.allclose(t2, t)


def test_world_points_invert_the_camera():
    rng = np.random.default_rng(1)
    depth = rng.uniform(2, 5, (2, H, W))
    T = np.stack([_pose(np.eye(3), [0, 0, 0]), _pose(_rot(0.1, 0.2, -0.1), [0.5, 0.1, -0.2])])
    X = world_points(depth, T, np.stack([K, K]))
    Xc = X[1] @ T[1, :3, :3].T + T[1, :3, 3]
    assert np.allclose(Xc[..., 2], depth[1])
    uv = (Xc @ K.T)[..., :2] / Xc[..., 2:]
    assert np.allclose(uv[5, 7], [7, 5])


def _record(scale=0.4, depth_gain=1.0):
    rng = np.random.default_rng(2)
    ref_depth = rng.uniform(2, 5, (3, H, W)).astype(np.float32)
    ref_depth[0, :3] = 0
    gt_T = np.stack([_pose(_rot(0.1 * k, 0.05 * k, 0), [0.3 * k, 0, 0.1 * k]) for k in range(3)])
    # prediction in another frame and scale: world = camera 0, lengths times `scale`
    pred_T = np.stack([T @ np.linalg.inv(gt_T[0]) for T in gt_T])
    pred_T[:, :3, 3] *= scale
    pred_depth = np.where(ref_depth > 0, ref_depth, 3.0) * scale
    pred_depth[1] *= depth_gain
    Ks = np.stack([K] * 3)
    conf = np.where(ref_depth > 0, 5.0, 1.0)
    return {"pred_depth": pred_depth, "pred_depth_conf": conf, "pred_T": pred_T, "pred_K": Ks, "K": Ks,
            "gt_T": gt_T}, ref_depth


def test_exact_prediction_in_another_gauge_scores_zero():
    rec, ref_depth = _record()
    m = pointmap_metrics(rec, ref_depth, CFG, np.random.default_rng(0))
    assert m["predicted_points"] == m["reference_points"] == int((ref_depth > 0).sum())
    assert m["accuracy"] < 1e-5 and m["completeness"] < 1e-5 and m["overall"] < 1e-5
    assert m["alignment_scale"] == pytest.approx(1 / 0.4, rel=1e-5)


def test_depth_error_raises_the_score():
    rec, ref_depth = _record(depth_gain=1.3)
    m = pointmap_metrics(rec, ref_depth, CFG, np.random.default_rng(0))
    assert m["overall"] > 0.05 and m["same_pixel_distance_mean"] >= m["accuracy"]


def test_nearest_distance():
    a = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    b = np.array([[0.0, 0, 0.5], [5.0, 0, 0]])
    assert np.allclose(nearest_distance(a, b), [0.5, math.sqrt(1.25)])


# New - 2026-11-10
def test_scoring_all_pixels_raises_accuracy_only():
    rec, ref_depth = _record()
    m = pointmap_metrics(rec, ref_depth, _cfg(prediction_mask="all"), np.random.default_rng(0))
    assert m["predicted_points"] == ref_depth.size and m["reference_points"] == int((ref_depth > 0).sum())
    assert m["accuracy"] > 1e-3 and m["completeness"] < 1e-5


def test_dropping_low_confidence_removes_the_unsupported_points():
    rec, ref_depth = _record()
    frac_without_reference = float((ref_depth == 0).mean())
    cfg = _cfg(prediction_mask="all", drop_lowest_confidence_frac=frac_without_reference + 0.01)
    m = pointmap_metrics(rec, ref_depth, cfg, np.random.default_rng(0))
    assert m["predicted_points"] == int((ref_depth > 0).sum())
    assert m["accuracy"] < 1e-5 and m["completeness"] < 1e-5
