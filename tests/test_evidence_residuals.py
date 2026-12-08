from __future__ import annotations

import dataclasses
import math
import os

import numpy as np
import pytest
from test_evidence import CFG, _by_pair, _rot, _room

from georeflect import evidence
from georeflect.evidence import EvidenceConfig, ResidualsParams, tuple_evidence

CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "evidence",
                      "vggt_1b__fp16__grid_256__track_iters_4__known_intrinsics__tau_vis_0.5__usac_accurate_1px"
                      "__parallax_1deg__plus_residuals.json")
SHIPPED = EvidenceConfig.from_json(CONFIG)
PARAMS = SHIPPED.group_params["residuals"]
CFG_RESIDUALS = dataclasses.replace(CFG, extra_groups=["residuals"], group_params={"residuals": PARAMS})
COLUMNS = {"valid_residuals", "residuals_epipolar_median_px", "residuals_epipolar_p90_px", "residuals_along_median_px",
           "residuals_along_p90_px", "residuals_across_median_px", "residuals_across_p90_px", "residuals_depth_log_ratio_median",
           "residuals_depth_log_ratio_p90", "residuals_across_frac_median", "residuals_rotation_only_median_px",
           "residuals_baseline_depth_ratio", "residuals_outside_frac"}
LINES = ["residuals_epipolar_median_px", "residuals_along_median_px", "residuals_across_median_px"]


# New - 2026-11-21
def _turn(est, view: int, yaw_deg: float, pitch_deg: float) -> None:
    # the camera of one view turned about its own centre
    est.T[view] = np.block([[_rot(yaw_deg, pitch_deg), np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]) @ est.T[view]


def _move(est, view: int, shift) -> None:
    # the camera centre of one view moved in the world, its rotation kept
    R = est.T[view, :3, :3].copy()
    est.T[view, :3, 3] = -R @ (-R.T @ est.T[view, :3, 3] + np.asarray(shift, float))


def _rows(est):
    return _by_pair(tuple_evidence(est, CFG_RESIDUALS))


# New - 2026-11-21
def test_shipped_config_and_params_are_checked():
    assert SHIPPED.extra_groups == ["residuals"] and "residuals" in evidence.EVIDENCE_GROUPS
    assert "residuals" not in evidence.IMAGE_GROUPS
    with pytest.raises(AssertionError):
        ResidualsParams.from_dict({**PARAMS, "min_baseline_depth_ratio": 0.0})
    with pytest.raises(AssertionError):
        ResidualsParams.from_dict({k: v for k, v in PARAMS.items() if k != "min_split_error_px"})


# New - 2026-11-21
def test_reference_geometry_has_zero_residuals():
    rows = tuple_evidence(_room(), CFG_RESIDUALS)
    assert len(rows) == 6
    for r in rows:
        assert COLUMNS <= set(r) and r["valid_residuals"] == 1
        assert all(r[c] < 1e-6 for c in LINES) and r["residuals_depth_log_ratio_median"] < 1e-6
        assert r["residuals_epipolar_p90_px"] < 1e-6 and r["residuals_across_p90_px"] < 1e-6
        # the cameras moved, so undoing the rotation alone leaves the parallax
        assert r["residuals_rotation_only_median_px"] > 1.0 and 0.05 < r["residuals_baseline_depth_ratio"] < 2.0
        assert r["residuals_outside_frac"] < 0.01


# New - 2026-11-21
def test_depth_fault_moves_the_error_along_the_epipolar_line_only():
    est = _room()
    est.depth[2] *= 1.2
    p = _rows(est)
    for pair in ((0, 2), (1, 2), (2, 3)):
        r = p[pair]
        assert r["valid_residuals"] == 1 and r["residuals_along_p90_px"] > 1.0 and r["residuals_along_median_px"] > 0.2
        assert r["residuals_across_p90_px"] < 1e-6 and r["residuals_epipolar_p90_px"] < 1e-6
        assert r["residuals_across_frac_median"] < 1e-3
        assert 0.1 < r["residuals_depth_log_ratio_median"] < 0.3
    for pair in ((0, 1), (0, 3), (1, 3)):
        assert p[pair]["residuals_along_median_px"] < 1e-6 and p[pair]["residuals_depth_log_ratio_median"] < 1e-6


# New - 2026-11-21
def test_rotation_fault_moves_the_error_across_the_epipolar_line():
    est = _room()
    _turn(est, 1, 0.0, 1.0)
    p = _rows(est)
    for pair in ((0, 1), (1, 2)):
        r = p[pair]
        assert r["valid_residuals"] == 1 and r["residuals_epipolar_median_px"] > 0.5 and r["residuals_across_median_px"] > 0.5
        assert r["residuals_across_frac_median"] > 0.4
    for pair in ((0, 2), (0, 3), (2, 3)):
        assert all(p[pair][c] < 1e-6 for c in LINES)


# New - 2026-11-21
def test_translation_fault_moves_the_matches_off_the_epipolar_lines():
    est = _room()
    _move(est, 1, [0.0, 0.3, 0.0])
    p = _rows(est)
    assert p[(0, 1)]["residuals_epipolar_median_px"] > 1.0 and p[(0, 1)]["residuals_across_median_px"] > 0.5
    # the rotation is untouched, so the rotation-only residual of the pair does not change
    clean = _rows(_room())
    assert p[(0, 1)]["residuals_rotation_only_median_px"] == pytest.approx(clean[(0, 1)]["residuals_rotation_only_median_px"], abs=1e-9)
    for pair in ((0, 2), (0, 3), (2, 3)):
        assert all(p[pair][c] < 1e-6 for c in LINES)


# New - 2026-11-21
def test_a_common_scale_of_depth_and_translation_changes_nothing():
    def faulty(scale: float):
        est = _room()
        est.depth[2] *= 1.2
        _turn(est, 1, 0.0, 1.0)
        est.depth[:] *= scale
        est.T[:, :3, 3] *= scale
        return _rows(est)

    a, b = faulty(1.0), faulty(2.7)
    for pair in a:
        for c in COLUMNS:
            x, y = a[pair][c], b[pair][c]
            assert (math.isnan(x) and math.isnan(y)) or abs(x - y) <= 1e-6 * max(1.0, abs(x)), (pair, c, x, y)


# New - 2026-11-21
def test_without_a_baseline_the_line_features_are_missing():
    est = _room()
    est.T[1] = est.T[0].copy()
    p = _rows(est)
    r = p[(0, 1)]
    assert r["valid_residuals"] == 0 and all(math.isnan(r[c]) for c in LINES) and math.isnan(r["residuals_across_frac_median"])
    assert r["residuals_baseline_depth_ratio"] < 1e-9 and math.isfinite(r["residuals_rotation_only_median_px"])
    assert math.isfinite(r["residuals_depth_log_ratio_median"])
    assert p[(1, 2)]["valid_residuals"] == 1 and p[(2, 3)]["valid_residuals"] == 1
