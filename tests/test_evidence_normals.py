from __future__ import annotations

import dataclasses
import math
import os

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_evidence import CFG, H, K, W, _box_depth, _by_pair, _room, _rot

from georeflect import evidence
from georeflect.backbones.base import grid_queries
from georeflect.evidence import EvidenceConfig, NormalsParams, depth_normals, normal_modes, tuple_evidence
from georeflect.reference import reference_estimate

CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "evidence",
                      "vggt_1b__fp16__grid_256__track_iters_4__known_intrinsics__tau_vis_0.5__usac_accurate_1px"
                      "__parallax_1deg__plus_normals.json")
SHIPPED = EvidenceConfig.from_json(CONFIG)
# the test images are 160 px wide, so the grid is finer than for the 518 px backbone images
PARAMS = {**SHIPPED.group_params["normals"], "stride": 2, "min_mode_frac": 0.03, "max_modes": 5}
P = NormalsParams.from_dict(PARAMS)
CFG_NORMALS = dataclasses.replace(CFG, extra_groups=["normals"], group_params={"normals": PARAMS})
COLUMNS = {"valid_normals", "normals_modes_i", "normals_modes_j", "normals_matched", "normals_gap_max_deg",
           "normals_gap_main_deg", "normals_rotation_gap_deg", "normals_fit_residual_deg", "normals_support_frac"}


# New - 2026-11-19
def _turned(est, view: int, rotvec_deg) -> object:
    # the pose of one view turned in its own camera frame; its depth stays, as for a rotation fault
    T = est.T.copy()
    T[view, :3, :3] = Rotation.from_rotvec(np.radians(rotvec_deg)).as_matrix() @ T[view, :3, :3]
    return dataclasses.replace(est, T=T)


def _views(name: str, cams, half):
    T = np.stack([np.block([[R, (-R @ C)[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]) for R, C in cams])
    D = np.stack([_box_depth(R, C, half) for R, C in cams])
    queries = [grid_queries(H, W, 300, None).astype(np.float64) for _ in cams]
    return reference_estimate(name, np.arange(len(cams)), D, T, np.stack([K] * len(cams)), queries, tol=0.01)


def _level_room():
    # four level views of the box room: each sees the far wall, the floor and the ceiling
    cams = [(_rot(0, 0), np.array([0.0, 0, 1.0])), (_rot(10, 0), np.array([0.5, 0, 1.2])),
            (_rot(-8, 0), np.array([-0.4, 0, 0.8])), (_rot(4, 0), np.array([0.2, 0, 1.4]))]
    return _views("room__n4__f_0_1_2_3", cams, (3.0, 2.0, 6.0))


def _wall():
    # two views that see one plane only, the wall z = 6
    cams = [(_rot(0, 0), np.array([0.0, 0, 1.0])), (_rot(15, -5), np.array([1.0, 0.2, 1.3]))]
    return _views("wall__n2__f_0_1", cams, (1e6, 1e6, 6.0))


# New - 2026-11-19
def test_shipped_config_and_params_are_checked():
    assert SHIPPED.extra_groups == ["normals"] and "normals" in evidence.EVIDENCE_GROUPS
    assert "normals" not in evidence.IMAGE_GROUPS
    with pytest.raises(AssertionError):
        NormalsParams.from_dict({**PARAMS, "suppress_cone_deg": PARAMS["mode_cone_deg"]})
    with pytest.raises(AssertionError):
        NormalsParams.from_dict({**PARAMS, "refine_cone_deg": 2 * PARAMS["mode_cone_deg"]})
    with pytest.raises(AssertionError):
        NormalsParams.from_dict({k: v for k, v in PARAMS.items() if k != "stride"})


# New - 2026-11-19
def test_normals_of_a_room_are_its_wall_directions():
    est = _room()
    N = depth_normals(est.depth[0], est.K[0], P)
    # view 0 is aligned with the room: the kept normals are its axes, but for a few that lean at a wall junction
    assert len(N) > 2000 and np.allclose(np.linalg.norm(N, axis=1), 1.0) and (np.abs(N).max(1) > 0.999).mean() > 0.9
    modes, support, n = normal_modes(est.depth[0], est.K[0], P)
    assert n == len(N) and 3 <= len(modes) <= P.max_modes and support.sum() <= n and (support >= P.min_mode_frac * n).all()
    assert (np.abs(modes).max(1) > 0.9999).all() and modes[0] @ np.array([0.0, 0, -1]) > 0.9999
    # the same walls in a turned view: its directions are the room axes turned by its rotation
    turned = normal_modes(est.depth[1], est.K[1], P)[0] @ est.T[1, :3, :3]
    assert len(turned) >= 2 and (np.abs(turned).max(1) > 0.9999).all()
    empty = normal_modes(np.zeros((H, W)), est.K[0], P)
    assert empty[0].shape == (0, 3) and empty[2] == 0


# New - 2026-11-19
def test_true_geometry_has_no_gap_and_a_turned_view_shows_its_angle():
    est = _level_room()
    rows = tuple_evidence(est, CFG_NORMALS)
    assert len(rows) == 6
    for r in rows:
        assert COLUMNS <= set(r) and r["valid_normals"] == 1 and r["normals_matched"] >= 3
        assert r["normals_gap_max_deg"] < 1.0 and r["normals_rotation_gap_deg"] < 1.0 and r["normals_fit_residual_deg"] < 1.0
        assert 0 < r["normals_support_frac"] <= 1
    by = _by_pair(tuple_evidence(_turned(est, 1, np.array([1.0, 2.0, 0.5]) / math.sqrt(5.25) * 6.0), CFG_NORMALS))
    for pair in ((0, 1), (1, 2), (1, 3)):
        assert abs(by[pair]["normals_rotation_gap_deg"] - 6.0) < 0.5 and by[pair]["normals_fit_residual_deg"] < 0.5
        assert 1.0 < by[pair]["normals_gap_max_deg"] < 6.5
    for pair in ((0, 2), (0, 3), (2, 3)):
        assert by[pair]["normals_rotation_gap_deg"] < 0.5
    # a turn about the vertical too large to match the walls: floor and ceiling still agree, and they alone fix no rotation
    far = _by_pair(tuple_evidence(_turned(est, 1, np.array([0.0, 45.0, 0.0])), CFG_NORMALS))[(0, 1)]
    assert far["normals_matched"] == 2 and far["normals_gap_max_deg"] < 0.5 and math.isnan(far["normals_rotation_gap_deg"])


# New - 2026-11-19
def test_one_shared_direction_bounds_the_turn_and_is_blind_to_a_turn_about_itself():
    est = _wall()
    r = tuple_evidence(est, CFG_NORMALS)[0]
    assert r["normals_modes_i"] == r["normals_modes_j"] == r["normals_matched"] == 1 and r["valid_normals"] == 1
    assert r["normals_gap_max_deg"] < 0.5 and r["normals_gap_main_deg"] < 0.5 and math.isnan(r["normals_rotation_gap_deg"])
    b = normal_modes(est.depth[1], est.K[1], P)[0][0]
    turn = np.array([6.0, 0.0, 0.0])
    moved = math.degrees(math.acos(float(np.clip(Rotation.from_rotvec(np.radians(turn)).apply(b) @ b, -1, 1))))
    seen = tuple_evidence(_turned(est, 1, turn), CFG_NORMALS)[0]
    assert 5.0 < moved < 6.0 and abs(seen["normals_gap_max_deg"] - moved) < 0.5
    assert tuple_evidence(_turned(est, 1, 6.0 * b), CFG_NORMALS)[0]["normals_gap_max_deg"] < 0.5


# New - 2026-11-19
def test_each_view_is_analysed_once_per_tuple(monkeypatch):
    calls, real = [], evidence.normal_modes
    monkeypatch.setattr(evidence, "normal_modes", lambda D, K_, p: calls.append(1) or real(D, K_, p))
    assert len(tuple_evidence(_room(), CFG_NORMALS)) == 6 and len(calls) == 4
