from __future__ import annotations

import dataclasses
import math
import os

import numpy as np
import pandas as pd
import pytest
from test_evidence import CFG, _by_pair, _room
from test_evidence_normals import PARAMS as NORMALS
from test_evidence_normals import _level_room, _turned
from test_evidence_residuals import _move, _turn

from georeflect.correctors import CORRECTORS, SWITCHES, CorrectionConfig, summarize, tuple_corrections
from georeflect.reference_errors import ErrorConfig

CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "corrections",
                      "vggt_1b__known_intrinsics__absolute_depth_0.05_rot_2_tdir_5_match_0.2__true_labels"
                      "__match_rotation_translation_depth.json")
SHIPPED = CorrectionConfig.from_json(CONFIG)
ERR = ErrorConfig(backbone="test", tau_vis=0.5, ref_depth_rel_tol=0.01, match_outlier_px=4.0, depth_ratio_threshold=1.25)
# the test images are 160 px wide, so the surface directions use the finer grid of the normals tests
EVIDENCE = dataclasses.replace(CFG, extra_groups=["normals"], group_params={"normals": NORMALS})
MATCH, DEPTH = "match__fitted_pose_inliers", "depth__view_scale_from_matches"
ROT, ROT_SURFACE = "rotation__fitted_from_matches", "rotation__surface_directions"
TRA, TRA_JOINT = "translation__fitted_given_rotation", "translation__fitted_with_rotation"
VARIABLES = ("match", "rotation", "translation", "depth")


# New - 2026-11-21
def _table(est, scene=_room):
    # the estimate against the exact geometry of the scene it was made from
    ref = scene()
    return tuple_corrections(est, ref.depth.copy(), ref.T.copy(), SHIPPED, ERR, EVIDENCE)


def _rows(est, scene=_room):
    return _by_pair(_table(est, scene))


# New - 2026-11-21
def test_config_is_checked():
    assert SHIPPED.order == ["match", "rotation", "translation", "depth"] and SHIPPED.switches in SWITCHES
    assert all(n in CORRECTORS[v] for v, names in SHIPPED.correctors.items() for n in names)
    with pytest.raises(AssertionError):
        dataclasses.replace(SHIPPED, order=["match", "rotation", "translation"])
    with pytest.raises(AssertionError):
        dataclasses.replace(SHIPPED, correctors={**SHIPPED.correctors, "rotation": ["no_such_corrector"]})
    with pytest.raises(AssertionError):
        dataclasses.replace(SHIPPED, switches="no_such_switches")
    with pytest.raises(AssertionError):
        dataclasses.replace(SHIPPED, thresholds={"kind": "quantile", "q": 0.9})


# New - 2026-11-21
def test_exact_geometry_is_left_alone():
    p = _rows(_room())
    assert len(p) == 6
    for r in p.values():
        assert r["labelled"] == 1 and r["fit_available"] == 1 and not any(r[f"switch_{v}"] for v in VARIABLES)
        assert r[f"{MATCH}__proposed"] == 1 and r[f"{MATCH}__dropped_frac"] < 0.05 and r[f"{MATCH}__error_after"] == 0.0
        assert r[f"{ROT}__proposed"] == 1 and r[f"{ROT}__step_deg"] < 0.01 and r[f"{ROT}__error_after"] < 0.01
        for c in (TRA, TRA_JOINT):
            assert r[f"{c}__proposed"] == 1 and r[f"{c}__step_deg"] < 0.01 and r[f"{c}__error_after"] < 0.01
        assert r[f"{DEPTH}__proposed"] == 1 and r[f"{DEPTH}__error_after"] < 1e-3
        assert abs(r[f"{DEPTH}__log_step_i"]) < 1e-4 and abs(r[f"{DEPTH}__log_step_j"]) < 1e-4


# New - 2026-11-21
def test_rotation_fault_is_repaired_and_the_translation_is_solved_with_the_repaired_rotation():
    est = _room()
    _turn(est, 1, 0.0, 3.0)
    p = _rows(est)
    for pair in ((0, 1), (1, 2), (1, 3)):
        r = p[pair]
        assert r["rotation_error_deg"] == pytest.approx(3.0, abs=1e-6) and r["switch_rotation"] == 1
        assert r[f"{ROT}__step_deg"] == pytest.approx(3.0, abs=0.02) and r[f"{ROT}__error_after"] < 0.02
        assert r[f"{TRA}__error_after"] < 0.02
    for pair in ((0, 2), (0, 3), (2, 3)):
        assert p[pair]["switch_rotation"] == 0 and p[pair][f"{ROT}__error_after"] < 0.01


# New - 2026-11-21
def test_surface_directions_repair_a_rotation_without_matches():
    turn = np.array([1.0, 2.0, 0.5]) / math.sqrt(5.25) * 6.0
    p = _rows(_turned(_level_room(), 1, turn), _level_room)
    for pair in ((0, 1), (1, 2), (1, 3)):
        r = p[pair]
        assert r["rotation_error_deg"] == pytest.approx(6.0, abs=1e-6) and r[f"{ROT_SURFACE}__proposed"] == 1
        assert abs(r[f"{ROT_SURFACE}__step_deg"] - 6.0) < 0.5 and r[f"{ROT_SURFACE}__error_after"] < 1.5
    for r in _rows(_level_room(), _level_room).values():
        assert r[f"{ROT_SURFACE}__proposed"] == 1 and r[f"{ROT_SURFACE}__error_after"] < 1.0


# New - 2026-11-21
def test_translation_fault_is_repaired_with_the_rotation_held_fixed():
    est = _room()
    _move(est, 1, [0.0, 0.3, 0.0])
    p = _rows(est)
    for pair in ((0, 1), (1, 2), (1, 3)):
        r = p[pair]
        assert r["translation_direction_error_deg"] > 5.0 and r["switch_translation"] == 1 and r["switch_rotation"] == 0
        for c in (TRA, TRA_JOINT):
            assert r[f"{c}__error_after"] < 0.05
            assert r[f"{c}__step_deg"] == pytest.approx(r["translation_direction_error_deg"], abs=0.05)
    assert p[(0, 2)]["switch_translation"] == 0 and p[(0, 2)][f"{TRA}__error_after"] < 0.01


# New - 2026-11-21
def test_depth_scale_fault_is_repaired_in_the_faulty_view_only():
    est = _room()
    est.depth[2] *= 1.2
    p = _rows(est)
    for pair, faulty, other in (((0, 2), "j", "i"), ((1, 2), "j", "i"), ((2, 3), "i", "j")):
        r = p[pair]
        assert r["switch_depth"] == 1 and r[f"depth_abs_rel_{faulty}"] == pytest.approx(0.2, abs=1e-3)
        assert r[f"{DEPTH}__log_step_{faulty}"] == pytest.approx(-math.log(1.2), abs=1e-3)
        assert abs(r[f"{DEPTH}__log_step_{other}"]) < 1e-3 and r[f"{DEPTH}__error_after"] < 2e-3
    assert p[(0, 1)]["switch_depth"] == 0 and p[(0, 1)][f"{DEPTH}__error_after"] < 1e-3


# New - 2026-11-21
def test_wrong_matches_are_dropped():
    est = _room()
    rows = np.flatnonzero(np.isin(est.tracks_query_view, (0, 2)))
    est.tracks_uv[rows, 1] = est.tracks_uv[np.random.default_rng(0).permutation(rows), 1]
    p = _rows(est)
    r = p[(0, 1)]
    assert r["match_outlier_frac"] > 0.2 and r["switch_match"] == 1
    assert r[f"{MATCH}__proposed"] == 1 and 0.2 < r[f"{MATCH}__dropped_frac"] < 0.8
    assert r[f"{MATCH}__error_after"] < 0.1 and r[f"{MATCH}__kept_with_reference"] > 50
    assert p[(0, 2)]["switch_match"] == 0 and p[(0, 2)][f"{MATCH}__error_after"] == 0.0


# New - 2026-11-21
def test_without_matches_nothing_is_proposed_from_them():
    est = _room()
    est.tracks_vis[:, 3] = 0
    p = _rows(est)
    r = p[(0, 3)]
    assert r["matches"] == 0 and r["fit_available"] == 0 and r["labelled"] == 0
    assert all(r[f"{c}__proposed"] == 0 for c in (MATCH, ROT, TRA, TRA_JOINT, DEPTH))
    assert r[f"{ROT}__error_after"] == r["rotation_error_deg"] and r[f"{DEPTH}__error_after"] == r["depth_abs_rel_max"]
    assert math.isnan(r[f"{MATCH}__error_after"]) and math.isnan(r[f"{ROT}__step_deg"])
    assert p[(0, 1)]["fit_available"] == 1 and p[(0, 1)]["labelled"] == 1


# New - 2026-11-21
def test_summary_counts_fixed_and_broken_pairs():
    est = _room()
    _turn(est, 1, 0.0, 3.0)
    s = summarize(pd.DataFrame(_table(est)), SHIPPED).set_index(["variable", "corrector", "switch"])
    assert len(s) == 2 * sum(len(names) for names in SHIPPED.correctors.values())
    on, off = s.loc[("rotation", "fitted_from_matches", "on")], s.loc[("rotation", "fitted_from_matches", "off")]
    assert on.pairs == 3 and on.fixed_frac == 1.0 and on.better_frac == 1.0 and on.error_after_median < 0.02
    assert on.error_before_median == pytest.approx(3.0, abs=1e-6)
    assert off.pairs == 3 and off.broken_frac == 0.0 and math.isnan(off.fixed_frac)
