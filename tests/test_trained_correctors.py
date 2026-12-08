from __future__ import annotations

import dataclasses
import glob
import os

import numpy as np
import pytest
import torch
from torch import nn
from test_trained_inputs import build_store

from georeflect.trained_correctors.training import (TrainedCorrectorConfig, keep_start_round, load_checkpoint, make_corrector,
                                                    propose_rows, round_data, round_scenes, rows_of_scenes, save_checkpoint,
                                                    train_round)
from georeflect.trained_correctors.variants import EQUAL_WEIGHTS, N_MATCH_FEATURES, PAIR, match_directions, match_features

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THRESHOLDS = {"kind": "absolute", "depth_abs_rel": 0.05, "rotation_deg": 2.0, "translation_direction_deg": 5.0,
              "match_outlier_frac": 0.2}
SET_NET = {"width": 16, "blocks": 2, "max_matches": 64}
STEP = {**SET_NET, "iterations": 5, "other_bound_deg": 30.0, "damping_init_log_rotation": 4.0, "damping_init_log_translation": 0.5,
        "direction_weight_init_log": 3.0, "equal_weights_damping": 1e-6}
NAMES = {"match": "keep_probability", "rotation": "weighted_step", "translation": "weighted_step", "depth": "residual_unet"}
PARAMS = {"match": {**SET_NET, "keep_threshold": 0.5}, "rotation": {**STEP, "bound_deg": 10.0}, "translation": {**STEP, "bound_deg": 30.0},
          "depth": {"channels": [8, 8, 16], "bound": 0.15, "consistency_clamp": 1.0}}
INJECTION = {"match": {}, "rotation": {"min_deg": 2.0, "max_deg": 7.0, "per_natural": 1.0},
             "translation": {"min_deg": 5.0, "max_deg": 20.0, "per_natural": 1.0},
             "depth": {"min_log_scale": 0.05, "max_log_scale": 0.15, "max_field": 0.05, "field_grid": 4, "per_natural": 1.0}}
# validation and test scenes per variable; every other scene trains
HELD_OUT = {"match": (["turned_c"], ["swapped"]), "rotation": (["turned_c"], ["turned"]), "translation": (["moved_c"], ["moved"]),
            "depth": (["deep_c"], ["deep"])}


def _config(variable: str, max_epochs: int = 2, lr: float = 3e-3) -> TrainedCorrectorConfig:
    val, test = HELD_OUT[variable]
    return TrainedCorrectorConfig(variable=variable, corrector=NAMES[variable], corrector_params=PARAMS[variable], inputs="test",
                                  thresholds=THRESHOLDS, injection=INJECTION[variable], splitter="fixed",
                                  splitter_params={"val_scenes": val, "test_scenes": test},
                                  optimizer_params={"lr": lr, "weight_decay": 1e-4}, grad_clip_norm=1.0, batch_size=8,
                                  max_epochs=max_epochs, patience=50, seed=0)


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    return build_store(str(tmp_path_factory.mktemp("inputs")))


def _corrector(variable: str, store):
    torch.manual_seed(0)
    return make_corrector(_config(variable), store)


def _wrong(variable: str, store):
    c = _corrector(variable, store)
    eligible, on = c.labels(store)
    return eligible, (store.pairs if c.level == PAIR else store.views)[on]


# New - 2026-11-21
def test_configs_are_checked(store):
    with pytest.raises(AssertionError):
        dataclasses.replace(_config("rotation"), variable="scale")
    with pytest.raises(AssertionError):
        dataclasses.replace(_config("rotation"), corrector="no_such_corrector")
    with pytest.raises(AssertionError):
        make_corrector(dataclasses.replace(_config("match"), injection=INJECTION["rotation"]), store)
    # a corrector that can take injected faults also trains without them
    assert make_corrector(dataclasses.replace(_config("rotation"), injection={}), store).per_natural == 0.0
    with pytest.raises(AssertionError):
        make_corrector(dataclasses.replace(_config("rotation"), thresholds={"kind": "quantile", "q": 0.8}), store)
    shipped = glob.glob(os.path.join(REPO, "configs", "trained_correctors", "*.json"))
    assert shipped
    for path in shipped:
        cfg = TrainedCorrectorConfig.from_json(path)
        assert f"__{cfg.variable}__" in os.path.basename(path) and f"seed_{cfg.seed}" in path and cfg.thresholds == THRESHOLDS


# New - 2026-11-21
def test_labels_follow_the_cutoffs(store):
    eligible, rotation = _wrong("rotation", store)
    assert eligible.all() and len(eligible) == len(store.pairs) == 66
    assert set(rotation.scene) == {"turned", "turned_b", "turned_c"} and len(rotation) == 9
    _, translation = _wrong("translation", store)
    assert set(translation.scene) == {"moved", "moved_b", "moved_c"} and len(translation) >= 6
    eligible, depth = _wrong("depth", store)
    assert eligible.all() and sorted(zip(depth.scene, depth.view)) == [("deep", 2), ("deep_b", 1), ("deep_c", 3)]
    _, match = _wrong("match", store)
    assert set(match.scene) == {"swapped"} and ("swapped", 0, 1) in set(zip(match.scene, match.view_i, match.view_j))
    assert bool(((match.view_i == 1) | (match.view_j == 1)).all())


# New - 2026-11-21
def test_match_features_are_finite_and_vanish_on_exact_geometry(store):
    b = store.pair_batch(torch.arange(len(store.pairs)), None, None)
    f = match_features(b, b.R.float(), b.t.float())
    assert f.shape == (*b.mask.shape, N_MATCH_FEATURES) and bool(torch.isfinite(f).all()) and float(f[~b.mask].abs().max()) == 0
    clean = store.pair_batch(torch.from_numpy(np.flatnonzero(store.pairs.scene.to_numpy() == "clean")), None, None)
    f = match_features(clean, clean.R.float(), clean.t.float())[clean.mask]
    # no distance from the epipolar lines, no reprojection residual, no depth disagreement
    assert float(f[:, 11].abs().max()) < 1e-2 and float(f[:, 12:14].abs().median()) < 1e-3 and float(f[:, 18].abs().median()) < 1e-3
    assert float(f[:, 14].mean()) > 0.9 and float(f[:, 4:8].min()) > 0.5
    d = match_directions(clean, clean.R.float(), 30.0)
    assert bool(d.matched.any(1).all()) and float(d.gap[d.matched].max()) < 3.0
    assert torch.allclose(d.i[d.matched].norm(dim=-1), torch.ones(int(d.matched.sum())), atol=1e-4)
    assert not bool((~d.matched).any()) or float(d.i[~d.matched].abs().max()) == 0


# New - 2026-11-21
def test_equal_weights_repair_pose_faults_and_the_untrained_weights_stay_inside_the_bound(store):
    p, idx, eq = store.pairs, torch.arange(len(store.pairs)), f"{EQUAL_WEIGHTS}__"
    out = {k: v.numpy() for k, v in _corrector("rotation", store).propose(store, idx).items()}
    assert np.allclose(out["error_before"], p.rotation_error_deg.to_numpy(), atol=1e-4)
    assert (out["proposed"] == 1).all() and (out["step_deg"] <= 10.0 + 1e-4).all() and np.isfinite(out["error_after"]).all()
    turned = ((p.scene == "turned") & ((p.view_i == 1) | (p.view_j == 1))).to_numpy()
    assert (out[eq + "error_after"][turned] < 0.05).all() and np.allclose(out[eq + "step_deg"][turned], 3.0, atol=0.1)
    exact = p.scene.isin(["clean", "deep", "deep_b", "deep_c"]).to_numpy()
    assert (out[eq + "error_after"][exact] < 0.05).all()
    # the untrained weights already move a turned camera towards its matches and surface directions
    assert (out["error_after"][turned] < out["error_before"][turned]).all()
    assert all(np.isfinite(v[turned]).all() for k, v in out.items() if k.startswith("gate_") and "direction_gap" not in k)
    out = {k: v.numpy() for k, v in _corrector("translation", store).propose(store, idx).items()}
    moved = ((p.scene == "moved") & ((p.view_i == 1) | (p.view_j == 1))).to_numpy()
    assert np.allclose(out["error_before"], p.translation_direction_error_deg.to_numpy(), atol=1e-4)
    assert (out[eq + "error_after"][moved] < 0.1).all() and (out["step_deg"] <= 30.0 + 1e-3).all()
    assert (out[eq + "error_after"][exact] < 0.1).all() and np.isfinite(out["error_after"]).all()


# New - 2026-11-21
def test_dropped_matches_are_measured_against_the_reference(store):
    c, p = _corrector("match", store), store.pairs
    row = int(np.flatnonzero(((p.scene == "swapped") & (p.view_i == 0) & (p.view_j == 1)).to_numpy())[0])
    b = store.pair_batch(torch.tensor([row]), None, None)
    known = b.mask & torch.isfinite(b.epe)
    right = known & (b.epe <= 4.0)
    half = torch.full(b.mask.shape, 0.5)
    out = c.measure(b, right | (b.mask & ~known), half)
    assert float(out["proposed"]) == 1 and float(out["error_after"]) == 0.0 and float(out["error_before"]) > 0.2
    assert float(out["error_before"]) == pytest.approx(p.match_outlier_frac[row], abs=1e-6)
    assert 0.1 < float(out["dropped_frac"]) < 0.8 and float(out["kept_with_reference"]) == float(right.sum())
    nothing = c.measure(b, torch.zeros_like(b.mask), half)
    assert float(nothing["proposed"]) == 0 and float(nothing["dropped_frac"]) == 0
    assert float(nothing["error_after"]) == float(nothing["error_before"])
    table = {k: v.numpy() for k, v in c.propose(store, torch.arange(len(p))).items()}
    assert np.allclose(table["error_before"], p.match_outlier_frac.to_numpy(), atol=1e-6)
    assert ((table["proposed"] == 1) | (table["error_after"] == table["error_before"])).all()


# New - 2026-11-21
def test_the_depth_corrector_starts_at_zero_and_stays_inside_its_bound(store):
    c = _corrector("depth", store)
    views = torch.arange(len(store.views))
    rows = propose_rows(c, store, views, 5)
    assert len(rows) == len(store.views) and (rows.error_after == rows.error_before).all() and (rows.mean_abs_log_step == 0).all()
    deep = rows[(rows.scene == "deep") & (rows.view == 2)].iloc[0]
    assert deep.error_before == pytest.approx(0.2, abs=1e-5) and deep.error_before_rounded == pytest.approx(0.2, abs=1e-4)
    assert deep.label_on == 1 and int(rows.label_on.sum()) == 3
    nn.init.normal_(c.net.head.weight, std=20.0)
    moved = propose_rows(c, store, views, 5)
    assert (moved.gate_max_abs_log_step <= 0.15 + 1e-6).all() and (moved.gate_max_abs_log_step > 0).all()
    assert np.isfinite(moved.error_after).all() and (moved.error_after != moved.error_before).any()


# New - 2026-11-21
def test_injected_depth_faults_are_in_range_and_leave_the_store_alone(store):
    c = _corrector("depth", store)
    clean = torch.from_numpy(np.flatnonzero(store.views.scene.to_numpy() == "clean"))
    g = torch.Generator().manual_seed(0)
    none, every = torch.zeros(4, dtype=torch.bool), torch.ones(4, dtype=torch.bool)
    shift = c.shift(store.view_batch(clean), every, g)
    assert float(shift.abs().max()) <= 0.2 + 1e-6 and float(shift.abs().amax((1, 2)).min()) >= 0.05 - 1e-6
    assert float(c.shift(store.view_batch(clean), none, g).abs().max()) == 0
    assert c.loss(store, clean, none, g).item() < 1e-6 and c.loss(store, clean, every, g).item() > 0.2
    assert c.loss(store, clean, none, g).item() < 1e-6


# New - 2026-11-21
def test_a_rotation_corrector_trains_and_is_restored_from_its_checkpoint(store, tmp_path):
    torch.manual_seed(0)
    cfg = dataclasses.replace(_config("rotation", max_epochs=25, lr=1e-2), batch_size=4)
    c = make_corrector(cfg, store)
    data = round_data(store, c, cfg, 0)
    assert data.scenes["test"] == ["turned"] and data.scenes["val"] == ["turned_c"] and "turned_b" in data.scenes["train"]
    assert len(data.natural["train"]) == 3 and len(data.natural["val"]) == 3 and len(data.test) == 6 and len(data.pool["train"]) == 51
    assert torch.equal(data.test, rows_of_scenes(store, c, ["turned"]))
    history, summary = train_round(store, cfg, c, data, 0)
    assert len(history) == 25 and np.isfinite(history.to_numpy()).all() and history.val_loss.min() < history.val_loss.iloc[0]
    assert summary["best_epoch"] == int(history.val_loss.idxmin()) and summary["rows"]["train_natural"] == 3
    rows = propose_rows(c, store, data.test, 4)
    on = rows[rows.label_on == 1]
    assert len(on) == 3 and (on.error_after < on.error_before).all()
    assert {"scene", "tuple_name", "view_i", "view_j", "label_on", "proposed", "error_before", "error_after", "gate_step_deg",
            f"{EQUAL_WEIGHTS}__error_after"} <= set(rows.columns)
    path = str(tmp_path / "fold_0" / "checkpoint.pt")
    save_checkpoint(path, c, cfg, data.scenes, 0, summary, {"note": "test"})
    again, ck = load_checkpoint(path, "cpu")
    assert ck["fold"] == 0 and ck["scenes"]["test"] == ["turned"] and ck["config"]["variable"] == "rotation"
    restored = propose_rows(again, store, data.test, 4)
    assert list(restored.columns) == list(rows.columns) and np.allclose(restored.error_after, rows.error_after, atol=1e-9)
    with pytest.raises(FileNotFoundError):
        load_checkpoint(str(tmp_path / "missing.pt"), "cpu")


# New - 2026-11-21
@pytest.mark.parametrize("variable", ["match", "translation", "depth"])
def test_the_other_correctors_train(store, variable):
    torch.manual_seed(0)
    cfg = _config(variable, max_epochs=2)
    c = make_corrector(cfg, store)
    data = round_data(store, c, cfg, 0)
    history, summary = train_round(store, cfg, c, data, 0)
    assert len(history) == 2 and np.isfinite(history.to_numpy()).all() and summary["max_epochs_used"] == 2
    capped, capped_summary = train_round(store, cfg, c, data, 0, max_epochs=1)
    assert len(capped) == 1 and capped_summary["max_epochs_used"] == 1
    rows = propose_rows(c, store, data.test, 4)
    assert len(rows) == len(data.test) and int(rows.label_on.sum()) >= 1 and np.isfinite(rows.error_before).all()
    assert any(col.startswith("gate_") for col in rows.columns)


# New - 2026-11-27
def test_a_round_without_wrong_validation_rows_draws_more_validation_scenes(store):
    params = {"test_dataset": "synthetic", "train_datasets": ["synthetic"], "n_val_scenes": 1}
    cfg = dataclasses.replace(_config("rotation"), splitter="leave_one_scene_out_of_dataset", splitter_params=params)
    c = make_corrector(cfg, store)
    _, wrong = c.labels(store)
    scene = store.pairs.scene.to_numpy()
    raised = 0
    for fold in range(len(store.scene_table())):
        configured, data = round_scenes(store, cfg, fold), round_data(store, c, cfg, fold)
        assert data.scenes["test"] == configured["test"] and set(configured["val"]) <= set(data.scenes["val"])
        assert (wrong & np.isin(scene, data.scenes["val"])).any() and len(data.natural["val"]) > 0
        assert not set(data.scenes["val"]) & set(data.scenes["train"]) and configured["test"][0] not in data.scenes["val"]
        if (wrong & np.isin(scene, configured["val"])).any():
            assert data.scenes == configured
        else:
            raised += 1
            assert len(data.scenes["val"]) > len(configured["val"])
    assert raised > 0 and cfg.splitter_params == params


# New - 2026-11-27
def test_a_round_without_switched_on_rows_keeps_its_starting_weights(store):
    torch.manual_seed(0)
    cfg = _config("rotation")
    c = make_corrector(cfg, store)
    data = round_data(store, c, cfg, 0)
    with pytest.raises(AssertionError):
        keep_start_round(c, data, 0, "rotation")
    empty = dataclasses.replace(data, natural={**data.natural, "val": data.natural["val"][:0]})
    before = {k: v.clone() for k, v in c.state_dict().items()}
    history, summary = keep_start_round(c, empty, 0, "rotation")
    _, trained = train_round(store, cfg, make_corrector(cfg, store), data, 0)
    assert history.empty and summary["kept_start_weights"] and not trained["kept_start_weights"] and set(summary) == set(trained)
    assert summary["epochs_run"] == 0 and summary["rows"]["val_natural"] == 0
    assert all(torch.equal(before[k], v) for k, v in c.state_dict().items())
