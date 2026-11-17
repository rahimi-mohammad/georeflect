from __future__ import annotations

import math

import numpy as np
import pytest

from georeflect.backbones.base import grid_queries
from georeflect.evidence import EvidenceConfig, tuple_evidence
from georeflect.reference import reference_estimate
from georeflect.sampling import sample_depth

H, W = 120, 160
K = np.array([[110.0, 0, 79.5], [0, 110.0, 59.5], [0, 0, 1]])
# New - 2026-11-12
CFG = EvidenceConfig(backbone="test", intrinsics="known", tau_vis=0.5, min_matches=15, reproj_inlier_px=1.0, ransac_method="usac_accurate",
                     ransac_threshold_px=1.0, ransac_confidence=0.999, min_parallax_deg=1.0, vis_depth_rel_tol=0.05,
                     reference_depth_rel_tol=0.01, seed=0, extra_groups=[], group_params={})


# New - 2026-11-09
def _rot(yaw_deg, pitch_deg):
    a, b = math.radians(yaw_deg), math.radians(pitch_deg)
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    return Rx @ Ry


def _box_depth(R, C, half=(3.0, 2.0, 6.0)):
    v, u = np.meshgrid(np.arange(H, dtype=float), np.arange(W, dtype=float), indexing="ij")
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) @ R  # world directions
    hit = np.full((H, W), np.inf)
    for a in range(3):
        for s in (-half[a], half[a]):
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (s - C[a]) / rays[..., a]
            hit = np.where((t > 0) & (t < hit), t, hit)
    return hit  # rays have camera z = 1, so the ray parameter is the z-depth


def _room():
    # a shallow room, so every view sees several walls and the scene is not one plane
    cams = [(_rot(0, 0), [0.0, 0, 1.0]), (_rot(15, -5), [1.0, 0.2, 1.3]), (_rot(-12, 6), [-0.8, -0.3, 1.5]),
            (_rot(5, 10), [0.3, 0.6, 0.6])]
    T = np.stack([np.block([[R, (-R @ np.array(C))[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]) for R, C in cams])
    D = np.stack([_box_depth(R, np.array(C)) for R, C in cams])
    queries = [grid_queries(H, W, 300, None).astype(np.float64) for _ in cams]
    return reference_estimate("room__n4__f_0_1_2_3", np.arange(4), D, T, np.stack([K] * 4), queries, tol=0.01)


def _by_pair(rows):
    return {(r["view_i"], r["view_j"]): r for r in rows}


def test_sample_depth_is_exact_on_a_slanted_plane():
    v, u = np.meshgrid(np.arange(H, dtype=float), np.arange(W, dtype=float), indexing="ij")
    inv = 0.1 + 0.001 * u + 0.002 * v  # a plane has affine inverse depth
    uv = np.array([[10.3, 20.7], [100.5, 50.25]])
    assert np.allclose(sample_depth(1 / inv, uv), 1 / (0.1 + 0.001 * uv[:, 0] + 0.002 * uv[:, 1]))


def test_reference_geometry_has_zero_evidence():
    rows = tuple_evidence(_room(), CFG)
    assert len(rows) == 6
    for r in rows:
        assert r["valid_reproj"] and r["valid_epi"] and r["valid_pose"] and r["valid_scale"] and r["valid_cycle"]
        assert r["reproj_median_px"] < 1e-6 and r["reproj_inlier_frac"] > 0.95
        assert r["epi_sampson_median_px"] < 1e-3
        assert r["pose_rotation_gap_deg"] < 1e-3 and r["pose_direction_gap_deg"] < 1e-3
        assert abs(r["scale_log_ratio_i"]) < 1e-6 and abs(r["scale_log_ratio_j"]) < 1e-6
        assert r["cycle_rotation_median_deg"] < 1e-3
        assert r["vis_violation_frac"] < 0.05


def test_rotation_fault_moves_pose_but_not_epipolar_evidence():
    est = _room()
    est.T[1] = np.block([[_rot(1.0, 0), np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]) @ est.T[1]
    p = _by_pair(tuple_evidence(est, CFG))
    assert p[(0, 1)]["pose_rotation_gap_deg"] == pytest.approx(1.0, abs=0.01)
    assert p[(0, 2)]["pose_rotation_gap_deg"] < 1e-3
    assert p[(0, 1)]["epi_sampson_median_px"] < 1e-3
    assert p[(0, 1)]["reproj_median_px"] > 1.0 and p[(0, 2)]["reproj_median_px"] < 1e-6


def test_depth_fault_moves_reprojection_and_scale_but_not_pose():
    est = _room()
    est.depth[2] *= 1.2
    p = _by_pair(tuple_evidence(est, CFG))
    assert p[(0, 2)]["reproj_median_px"] > 1.0 and p[(0, 1)]["reproj_median_px"] < 1e-6
    assert p[(0, 2)]["scale_log_ratio_j"] == pytest.approx(math.log(1.2), abs=1e-3)
    assert abs(p[(0, 2)]["scale_log_ratio_i"]) < 1e-6
    assert p[(0, 2)]["pose_rotation_gap_deg"] < 1e-3 and p[(0, 2)]["epi_sampson_median_px"] < 1e-3


def test_wrong_matches_show_in_epipolar_evidence():
    est = _room()
    rows = np.flatnonzero(est.tracks_query_view == 0)
    rng = np.random.default_rng(0)
    swap = rng.choice(rows, size=len(rows) // 3, replace=False)
    est.tracks_uv[swap, 1] = est.tracks_uv[rng.permutation(swap), 1]
    p = _by_pair(tuple_evidence(est, CFG))
    # a third of the view-0 tracks is about a tenth of all (0, 1) matches
    assert p[(0, 1)]["epi_inlier_frac"] < 0.95 and p[(0, 2)]["epi_inlier_frac"] > 0.99
    assert p[(0, 1)]["reproj_inlier_frac"] < 0.95 and p[(0, 1)]["pose_rotation_gap_deg"] < 0.5
