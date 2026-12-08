from __future__ import annotations

import dataclasses
import glob
import itertools
import math
import os
from typing import List, Optional

import numpy as np
import pytest
import torch
from test_correctors import ERR, EVIDENCE
from test_evidence import H, K, W, _room
from test_evidence_residuals import _move, _turn

from georeflect.trained_correctors.inputs import (NO_LOG_RATIO, CorrectorInputsConfig, InputStore, others_consistency, save_scene,
                                                  scene_arrays, tuple_inputs)

# the test images are 160 px wide; 24 x 32 keeps the 5 x 5 pixel cells of the shipped 88 x 128
INPUTS = CorrectorInputsConfig(errors="test", evidence="test", height=24, width=32, log_ratio_step=1e-4)
META = {"config": dataclasses.asdict(INPUTS), "errors_config": dataclasses.asdict(ERR),
        "evidence_config": dataclasses.asdict(EVIDENCE)}
RGB = np.random.default_rng(0).integers(0, 255, (4, H, W, 3), dtype=np.uint8)
PAIRS = list(itertools.combinations(range(4), 2))


def _turned(view: int, yaw: float, pitch: float):
    est = _room()
    _turn(est, view, yaw, pitch)
    return est


def _moved(view: int, shift):
    est = _room()
    _move(est, view, shift)
    return est


def _scaled(view: int, factor: float):
    est = _room()
    est.depth[view] *= factor
    return est


def _swapped():
    # the tracks queried in views 0 and 2 land on each other's places in view 1
    est = _room()
    rows = np.flatnonzero(np.isin(est.tracks_query_view, (0, 2)))
    est.tracks_uv[rows, 1] = est.tracks_uv[np.random.default_rng(0).permutation(rows), 1]
    return est


# New - 2026-11-21: one four-view tuple per scene, each with one kind of fault
SCENES = {"clean": _room, "turned": lambda: _turned(1, 0.0, 3.0), "turned_b": lambda: _turned(2, 4.0, 0.0),
          "turned_c": lambda: _turned(3, 0.0, -3.5), "moved": lambda: _moved(1, [0.0, 0.3, 0.0]),
          "moved_b": lambda: _moved(2, [0.3, 0.0, 0.0]), "moved_c": lambda: _moved(3, [0.0, 0.0, 0.3]),
          "deep": lambda: _scaled(2, 1.2), "deep_b": lambda: _scaled(1, 0.85), "deep_c": lambda: _scaled(3, 1.15),
          "swapped": _swapped}


def _inputs(est) -> dict:
    ref = _room()
    return tuple_inputs(est, ref.depth.copy(), ref.T.copy(), RGB, INPUTS, ERR, EVIDENCE)


def build_store(root: str, names: Optional[List[str]] = None, maps: bool = True) -> InputStore:
    for name in names or sorted(SCENES):
        arrays, log_ratio = scene_arrays([(f"{name}__n4__f_0_1_2_3", _inputs(SCENES[name]()))])
        save_scene(root, name, "synthetic", arrays, log_ratio, META)
    return InputStore(sorted(glob.glob(os.path.join(root, "*.npz"))), "cpu", maps=maps)


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    return build_store(str(tmp_path_factory.mktemp("inputs")), ["clean", "deep"])


# New - 2026-11-21
def test_config_is_checked():
    with pytest.raises(AssertionError):
        dataclasses.replace(INPUTS, log_ratio_step=0.01)
    with pytest.raises(AssertionError):
        dataclasses.replace(INPUTS, height=0)
    shipped = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "corrector_inputs")
    files = glob.glob(os.path.join(shipped, "*.json"))
    assert files and all(CorrectorInputsConfig.from_json(f).height % 4 == 0 for f in files)


# New - 2026-11-21
def test_exact_geometry_has_zero_targets_and_errors():
    t = _inputs(_room())
    assert t["rgb"].shape == (4, 24, 32, 3) and t["rgb"].dtype == np.uint8 and t["depth"].shape == (4, 24, 32)
    assert t["log_ratio"].shape == (4, H, W) and t["log_ratio"].dtype == np.int16 and (t["log_ratio"] == 0).all()
    assert np.abs(t["target"].astype(float)).max() == 0 and (t["weight"] == 1).all() and t["depth_scale"] == pytest.approx(1.0, abs=1e-6)
    assert t["pairs"] == PAIRS and np.abs(t["abs_rel"]).max() < 1e-6
    est = _room()
    for (i, j), m, e in zip(t["pairs"], t["matches"], t["errors"]):
        n = len(est.pair_matches(i, j, 0.5)[3])
        assert len(m["epe"]) == n == e["matches"] and m["uv_i"].shape == (n, 2) and n >= 50
        assert e["rotation_error_deg"] < 1e-5 and e["translation_direction_error_deg"] < 1e-4 and e["match_outlier_frac"] == 0.0
        assert np.nanmax(m["epe"]) < 1e-4 and np.isfinite(m["depth_i"]).mean() > 0.9 and set(np.unique(m["side"])) <= {0, 1, 2}
    found = t["mode_support"][0] > 0
    assert found.sum() >= 3 and np.allclose(np.linalg.norm(t["modes"][0][found], axis=1), 1.0, atol=1e-5)
    assert np.abs(t["modes"][0][~found]).max(initial=0.0) == 0


# New - 2026-11-21
def test_a_depth_fault_gives_the_log_ratio_that_undoes_it():
    t = _inputs(_scaled(2, 1.2))
    step, q = INPUTS.log_ratio_step, t["log_ratio"]
    assert t["abs_rel"][2] == pytest.approx(0.2, abs=1e-5) and np.abs(t["abs_rel"][[0, 1, 3]]).max() < 1e-6
    assert (q != NO_LOG_RATIO).all() and (q[[0, 1, 3]] == 0).all()
    assert np.abs(q[2] * step + math.log(1.2)).max() <= step
    assert np.abs(t["target"][2].astype(float) + math.log(1.2)).max() < 1e-3 and np.abs(t["target"][0].astype(float)).max() == 0
    # the rounded ratios give the view's error back
    assert np.mean(np.abs(np.expm1(-q[2] * step))) == pytest.approx(0.2, abs=1e-4)


# New - 2026-11-21
def test_the_store_gives_pairs_matches_and_poses_back(store):
    assert len(store.pairs) == 12 and len(store.views) == 8 and int(store.pairs.labelled.sum()) == 12
    assert sorted(store.scene_table().scene) == ["clean", "deep"] and set(store.scene_table().dataset) == {"synthetic"}
    assert store.full_hw == (H, W) and store.log_ratio_step == INPUTS.log_ratio_step
    est = _room()
    n = [len(est.pair_matches(i, j, 0.5)[3]) for i, j in PAIRS]
    b = store.pair_batch(torch.arange(6), None, None)
    assert b.mask.sum(1).tolist() == n and b.x_i.shape == (6, max(n), 2) and b.focal.tolist() == pytest.approx([110.0] * 6)
    T = est.T[1] @ np.linalg.inv(est.T[0])
    assert np.allclose(b.R[0].numpy(), T[:3, :3], atol=1e-12) and np.allclose(b.t[0].numpy(), T[:3, 3], atol=1e-12)
    assert np.allclose(b.R_ref.numpy(), b.R.numpy(), atol=1e-12) and np.allclose(b.t_ref.numpy(), b.t.numpy(), atol=1e-12)
    uv = est.pair_matches(0, 1, 0.5)[0]
    x = (np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T)[:, :2]
    assert np.allclose(b.x_i[0, :n[0]].numpy(), x, atol=1e-5)
    assert float(b.epe[b.mask & torch.isfinite(b.epe)].max()) < 1e-4 and not bool(torch.isnan(b.epe[~b.mask]).any())
    assert b.modes_i.shape == (6, EVIDENCE.group_params["normals"]["max_modes"], 3) and bool((b.support_i > 0).any(1).all())
    # a random part of the matches, the same for the same seed
    small = store.pair_batch(torch.arange(6), 50, torch.Generator().manual_seed(0))
    again = store.pair_batch(torch.arange(6), 50, torch.Generator().manual_seed(0))
    assert small.x_i.shape == (6, 50, 2) and bool(small.mask.all()) and torch.equal(small.x_i, again.x_i)
    assert float((small.x_i[0][:, None] - b.x_i[0, :n[0]][None]).abs().sum(-1).min(1).values.max()) == 0
    with pytest.raises(AssertionError):
        store.pair_batch(torch.arange(6), 50, None)


# New - 2026-11-21
def test_the_store_gives_views_and_their_other_views_back(store):
    vb = store.view_batch(torch.arange(8))
    assert vb.rgb.shape == (8, 3, 24, 32) and vb.other_depth.shape == (8, 3, 24, 32) and bool(vb.other_present.all())
    assert store.view_others[0].tolist() == [1, 2, 3] and store.view_others[5].tolist() == [4, 6, 7]
    assert store.log_ratio("deep").shape == (4, H, W) and store.log_ratio("deep").dtype == np.int16
    assert float(vb.target[:4].abs().max()) == 0 and float((vb.target[6] + math.log(1.2)).abs().max()) < 1e-3
    assert store.view_abs_rel[6].item() == pytest.approx(0.2, abs=1e-5) and float(vb.weight.min()) == 1.0
    channels, stats = others_consistency(vb.depth, vb, 1.0)
    assert channels.shape == (8, 4, 24, 32) and bool(torch.isfinite(channels).all())
    assert stats["other_views"].tolist() == [3.0] * 8 and float(stats["consistency_covered_frac"].min()) > 0.3
    # exact depth agrees across views; the view that is 20% too deep lies behind what the others see, and they lie in front of it
    assert float(stats["consistency_abs"][:4].max()) < 0.05
    assert float(stats["consistency_mean"][6]) > 0.05 and float(stats["consistency_mean"][4]) < -0.02
    no_maps = InputStore(list(store.log_ratio_files.values()) + [f.replace("__depth_log_ratio", "") for f in store.log_ratio_files.values()],
                         "cpu", maps=False)
    assert len(no_maps.pairs) == 12 and not hasattr(no_maps, "rgb")
    with pytest.raises(AssertionError):
        no_maps.view_batch(torch.arange(2))
