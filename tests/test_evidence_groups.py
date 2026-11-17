from __future__ import annotations

import dataclasses
import math
import os

import numpy as np
import pytest

from georeflect.evidence import EVIDENCE_GROUPS, IMAGE_GROUPS, EvidenceConfig, tuple_evidence

from test_evidence import CFG, H, K, W, _by_pair, _rot, _room

CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "evidence",
                      "vggt_1b__fp16__grid_256__track_iters_4__known_intrinsics__tau_vis_0.5__usac_accurate_1px"
                      "__parallax_1deg__plus_shape_pnp_dense_photo.json")
SHIPPED = EvidenceConfig.from_json(CONFIG)
CFG_ALL = dataclasses.replace(CFG, extra_groups=SHIPPED.extra_groups, group_params=SHIPPED.group_params)
GEOMETRIC = [g for g in SHIPPED.extra_groups if g not in IMAGE_GROUPS]
CFG_GEOM = dataclasses.replace(CFG, extra_groups=GEOMETRIC, group_params={g: SHIPPED.group_params[g] for g in GEOMETRIC})
DIRECTIONS = ("ij", "ji")


# New - 2026-11-12
def _texture(X: np.ndarray) -> np.ndarray:
    x, y, z = X[..., 0], X[..., 1], X[..., 2]
    waves = (np.sin(2 * np.pi * x / 0.8) + np.sin(2 * np.pi * y / 0.7 + 1.0) + np.sin(2 * np.pi * z / 0.9 + 2.0)
             + np.sin(2 * np.pi * (x + y - z) / 1.1 + 0.5))
    return 0.5 + 0.1 * waves


def _render(est) -> np.ndarray:
    # a gray texture fixed to the world, read where the ray through each pixel centre hits the room
    v, u = np.meshgrid(np.arange(H, dtype=float), np.arange(W, dtype=float), indexing="ij")
    rays = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(K).T
    views = []
    for D, T in zip(est.depth.astype(np.float64), est.T):
        X = (rays * D[..., None] - T[:3, 3]) @ T[:3, :3]
        views.append(np.repeat(np.round(255 * _texture(X))[..., None], 3, -1).astype(np.uint8))
    return np.stack(views)


def _same(a, b) -> bool:
    return a == b or (a != a and b != b)


def test_config_checks_groups_params_and_images():
    assert SHIPPED.extra_groups and all(g in EVIDENCE_GROUPS for g in SHIPPED.extra_groups) and IMAGE_GROUPS
    with pytest.raises(AssertionError):
        dataclasses.replace(CFG, extra_groups=["nosuchgroup"], group_params={"nosuchgroup": {}})
    with pytest.raises(AssertionError):
        dataclasses.replace(CFG, extra_groups=GEOMETRIC, group_params={})
    est = _room()
    with pytest.raises(AssertionError):
        tuple_evidence(est, dataclasses.replace(CFG_GEOM, group_params={**CFG_GEOM.group_params, GEOMETRIC[0]: {}}))
    with pytest.raises(AssertionError, match="images"):
        tuple_evidence(est, CFG_ALL)
    with pytest.raises(AssertionError, match="images"):
        tuple_evidence(est, CFG_ALL, _render(est)[:, :-1])


def test_reference_geometry_has_zero_evidence_in_every_new_group():
    est = _room()
    base = tuple_evidence(est, CFG)
    rows = tuple_evidence(est, CFG_ALL, _render(est))
    assert len(rows) == len(base) == 6
    for b, r in zip(base, rows):
        assert list(r)[:len(b)] == list(b) and all(_same(r[k], b[k]) for k in b)
        assert r["valid_shape"] and r["valid_pnp"] and r["valid_dense"] and r["valid_photo"]
        assert r["shape_log_mad_i"] < 1e-3 and r["shape_log_mad_j"] < 1e-3 and r["shape_scale_gap"] < 1e-3
        assert r["shape_off_frac_i"] < 0.05 and r["shape_off_frac_j"] < 0.05
        for s in DIRECTIONS:
            assert r[f"pnp_rotation_gap_deg_{s}"] < 0.05 and r[f"pnp_essential_rotation_gap_deg_{s}"] < 0.05
            assert r[f"pnp_direction_gap_deg_{s}"] < 0.2 and abs(r[f"pnp_scale_log_ratio_{s}"]) < 5e-3
            assert r[f"pnp_inlier_frac_{s}"] > 0.95
            assert r[f"dense_abs_log_median_{s}"] < 1e-4 and abs(r[f"dense_log_median_{s}"]) < 1e-4
            assert r[f"dense_roundtrip_px_median_{s}"] < 1e-3
            assert r[f"dense_consistent_frac_{s}"] > 0.95 and r[f"dense_front_frac_{s}"] < 0.02
            assert r[f"dense_inside_frac_{s}"] > 0.2
            assert r[f"photo_ncc_median_{s}"] > 0.95 and r[f"photo_low_ncc_frac_{s}"] < 0.05
            assert r[f"photo_valid_frac_{s}"] > 0.1


def test_depth_scale_fault_moves_shape_gap_but_not_shape_spread():
    est = _room()
    est.depth[2] *= 1.3
    p = _by_pair(tuple_evidence(est, CFG_GEOM))
    for pair in ((0, 2), (1, 2), (2, 3)):
        assert p[pair]["valid_shape"] and p[pair]["shape_scale_gap"] == pytest.approx(math.log(1.3), abs=1e-3)
        assert p[pair]["shape_log_mad_i"] < 1e-3 and p[pair]["shape_log_mad_j"] < 1e-3
    for pair in ((0, 1), (0, 3), (1, 3)):
        assert p[pair]["shape_scale_gap"] < 1e-3
    r = p[(0, 2)]
    assert r["dense_log_median_ij"] == pytest.approx(-math.log(1.3), abs=1e-3) and r["dense_front_frac_ij"] > 0.95
    assert r["pnp_scale_log_ratio_ji"] == pytest.approx(math.log(1.3), abs=5e-3)
    assert abs(r["pnp_scale_log_ratio_ij"]) < 5e-3 and r["pnp_rotation_gap_deg_ji"] < 0.05


def test_nonuniform_depth_warp_spreads_the_shape_of_that_view_only():
    est = _room()
    est.depth[1] *= (1 + 0.4 * np.arange(W) / (W - 1))[None, :]
    p = _by_pair(tuple_evidence(est, CFG_GEOM))
    assert p[(0, 1)]["shape_log_mad_j"] > 0.02 and p[(0, 1)]["shape_log_mad_i"] < 1e-3
    assert p[(1, 3)]["shape_log_mad_i"] > 0.02 and p[(1, 3)]["shape_log_mad_j"] < 1e-3
    for pair in ((0, 2), (0, 3), (2, 3)):
        assert p[pair]["shape_log_mad_i"] < 1e-3 and p[pair]["shape_log_mad_j"] < 1e-3


def test_rotation_fault_moves_pnp_but_not_shape():
    est = _room()
    est.T[1] = np.block([[_rot(3.0, 0), np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]) @ est.T[1]
    p = _by_pair(tuple_evidence(est, CFG_GEOM))
    r = p[(0, 1)]
    for s in DIRECTIONS:
        assert r[f"pnp_rotation_gap_deg_{s}"] == pytest.approx(3.0, abs=0.05)
        assert r[f"pnp_essential_rotation_gap_deg_{s}"] < 0.05
    assert r["shape_log_mad_i"] < 1e-3 and r["shape_log_mad_j"] < 1e-3 and r["shape_scale_gap"] < 1e-3
    assert p[(0, 2)]["pnp_rotation_gap_deg_ij"] < 0.05 and p[(0, 2)]["pnp_rotation_gap_deg_ji"] < 0.05
