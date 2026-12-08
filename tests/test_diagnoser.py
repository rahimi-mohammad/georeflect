from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from georeflect.diagnoser.data import CLASSES, LABELERS, SPLITTERS, UNLABELED, FeatureTransform
from georeflect.diagnoser.training import (DiagnoserConfig, classification_metrics, labeled_arrays, load_checkpoint,
                                           predict_proba, prepare_fold, save_checkpoint, train_fold)
from georeflect.diagnosis_analysis import FEATURE_SETS, join_tables, resolve_thresholds
from georeflect.runmeta import run_metadata

ABSOLUTE = {"kind": "absolute", "depth_abs_rel": 0.05, "rotation_deg": 2.0, "translation_direction_deg": 5.0,
            "match_outlier_frac": 0.5}


# New - 2026-11-10
def _cfg(**kw):
    base = dict(errors="e", evidence="r", features="evidence", feature_transform="signed_log1p",
                labeler="single_fault_or_ambiguous", thresholds=ABSOLUTE, model="mlp",
                model_params={"hidden": [32], "dropout": 0.0}, splitter="leave_one_scene_out",
                splitter_params={"n_val_scenes": 1}, class_weighting="inverse_frequency",
                optimizer_params={"lr": 0.01, "weight_decay": 0.0}, batch_size=128, max_epochs=80, patience=20, seed=0)
    return DiagnoserConfig(**{**base, **kw})


# New - 2026-11-19: the error and evidence tables before the join, as the scripts read them from disk
def _tables(n_per_scene=500, scenes=4, seed=0):
    # each fault leaves its trace in one evidence feature
    rng = np.random.default_rng(seed)
    n = n_per_scene * scenes
    depth, rot = rng.choice([0.01, 0.12], n, p=[0.7, 0.3]), rng.choice([0.5, 6.0], n, p=[0.7, 0.3])
    trans, match = rng.choice([1.0, 20.0], n, p=[0.8, 0.2]), rng.choice([0.1, 0.9], n, p=[0.8, 0.2])
    keys = {"scene": np.repeat([f"s{k}" for k in range(scenes)], n_per_scene), "tuple_name": [f"t{k}" for k in range(n)],
            "view_i": 0, "view_j": 1}
    # New - 2026-11-12: measure_errors writes the dataset of every pair
    errors = pd.DataFrame({"dataset": "eth3d", **keys, "n_views": 2, "rotation_error_deg": rot,
                           "translation_direction_error_deg": trans, "depth_abs_rel_i": depth, "depth_abs_rel_j": 0.01,
                           "match_outlier_frac": match})
    errors.loc[:9, "match_outlier_frac"] = np.nan
    noise = lambda s=1.0: s * rng.normal(size=n)  # noqa: E731
    evidence = pd.DataFrame({**keys, "matches": 100, "match_conf_median": noise(), "reproj_median_px": noise(),
                             "reproj_inlier_frac": noise(), "vis_violation_frac": noise(), "epi_sampson_median_px": noise(),
                             "epi_inlier_frac": 1 - match + noise(0.05), "match_parallax_deg": 10 + noise(),
                             "pose_rotation_gap_deg": rot + noise(0.3), "pose_direction_gap_deg": trans + noise(0.5),
                             "scale_log_ratio_i": depth + noise(0.01), "scale_log_ratio_j": noise(0.01),
                             "cycle_rotation_median_deg": np.nan, "depth_conf_median_i": noise(), "depth_conf_median_j": noise(),
                             "valid_reproj": 1, "valid_vis": 1, "valid_epi": 1, "valid_pose": 1, "valid_scale": 1, "valid_cycle": 0})
    return errors, evidence


def _pairs(n_per_scene=500, scenes=4, seed=0):
    return join_tables(*_tables(n_per_scene, scenes, seed))


def test_labels_are_actions():
    df = _pairs()
    th = resolve_thresholds(df, [ABSOLUTE])[0]
    y = LABELERS["single_fault_or_ambiguous"](df, th)
    assert (y[:10] == UNLABELED).all() and set(np.unique(y[10:])) == set(range(len(CLASSES)))
    d = df.iloc[10:]
    wrong = np.stack([d.depth_abs_rel_max > 0.05, d.rotation_error_deg > 2, d.translation_direction_error_deg > 5,
                      d.match_outlier_frac > 0.5], 1)
    assert ((y[10:] == 0) == (wrong.sum(1) == 0)).all()
    assert ((y[10:] == CLASSES.index("rotation")) == (wrong[:, 1] & (wrong.sum(1) == 1))).all()
    assert ((y[10:] == CLASSES.index("ambiguous")) == (wrong.sum(1) > 1)).all()


def test_feature_transform_handles_missing_values_and_restores():
    X = np.array([[1.0, np.nan], [3.0, 10.0], [5.0, 1000.0]])
    t = FeatureTransform(["a", "b"], "signed_log1p").fit(X)
    Z = t(X)
    assert Z.dtype == torch.float32 and torch.isfinite(Z).all() and Z[0, 1] == 0
    assert torch.allclose(Z[:, 0].mean(), torch.tensor(0.0), atol=1e-6)
    assert torch.equal(FeatureTransform.from_state(t.state())(torch.from_numpy(X)), Z)


# New - 2026-11-12: splitters take a scene table
def test_leave_one_scene_out_is_scene_disjoint_and_seeded():
    table = pd.DataFrame({"scene": [f"s{k}" for k in range(6)], "dataset": "eth3d"})
    a = SPLITTERS["leave_one_scene_out"](table, 2, {"n_val_scenes": 2}, 0)
    assert a == SPLITTERS["leave_one_scene_out"](table.iloc[::-1], 2, {"n_val_scenes": 2}, 0)
    assert a["test"] == ["s2"] and a["test_name"] == "s2" and len(a["val"]) == 2 and len(a["train"]) == 3
    assert not set(a["train"]) & set(a["val"]) and "s2" not in a["train"] + a["val"]


# New - 2026-11-12
def test_training_learns_the_planted_faults_and_checkpoints_roundtrip(tmp_path):
    df, cfg = _pairs(), _cfg()
    data = prepare_fold(df, cfg, 0)
    assert data.scenes["test"] == ["s0"] and len(data.y["train"]) + len(data.y["val"]) + len(data.y["test"]) == len(df) - 10
    model, history, summary = train_fold(cfg, data, 0, "cpu")
    assert len(history) == summary["epochs_run"] and summary["best_val_macro_f1"] > 0.9
    prob = predict_proba(model, data.X["test"], "cpu")
    m = classification_metrics(data.y["test"].numpy(), prob.argmax(1).numpy())
    assert m["macro_f1"] > 0.9 and torch.allclose(prob.sum(1), torch.ones(len(prob)), atol=1e-5)
    path = str(tmp_path / "fold_0__test_s0" / "checkpoint.pt")
    save_checkpoint(path, model, cfg, data, 0, summary, run_metadata("config.json", {"a": 1}, 0))
    model2, transform2, th2, ck = load_checkpoint(path, "cpu")
    X, y, rows = labeled_arrays(df[df.scene.isin(ck["scenes"]["test"])], th2, transform2, ck["config"]["labeler"])
    assert torch.equal(y, data.y["test"]) and torch.allclose(predict_proba(model2, X, "cpu"), prob)
    assert ck["config"]["model_params"] == {"hidden": [32], "dropout": 0.0} and list(rows.columns)[:2] == ["scene", "tuple_name"]
    assert (rows.dataset == "eth3d").all() and ck["scenes"]["test_name"] == "s0"


def test_training_is_deterministic():
    df, cfg = _pairs(n_per_scene=200), _cfg(max_epochs=5)
    runs = [train_fold(cfg, prepare_fold(df, cfg, 1), 1, "cpu")[1] for _ in range(2)]
    assert runs[0].equals(runs[1])


def test_noise_features_do_not_learn():
    df, cfg = _pairs(), _cfg(features="confidence", max_epochs=15)
    data = prepare_fold(df, cfg, 0)
    model, _, _ = train_fold(cfg, data, 0, "cpu")
    pred = predict_proba(model, data.X["test"], "cpu").argmax(1).numpy()
    assert classification_metrics(data.y["test"].numpy(), pred)["balanced_accuracy"] < 0.35


def test_missing_checkpoint_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_diagnoser"):
        load_checkpoint(str(tmp_path / "nope.pt"), "cpu")


# New - 2026-12-05: class-imbalance weighting and focal loss of the multilabel diagnoser, and the feature-ablation sets
def test_positive_weight_is_negatives_over_positives():
    from georeflect.diagnoser.variants import FAULT_WEIGHTINGS
    w = FAULT_WEIGHTINGS["negatives_over_positives"](np.array([10, 0, 50]), 100)
    assert np.allclose(w, [9.0, 1.0, 1.0])


def test_focal_loss_reduces_to_bce_and_downweights_easy_pairs():
    from georeflect.diagnoser.variants import FAULT_LOSSES
    logits, target = torch.tensor([[3.0, -2.0], [0.2, 0.1]]), torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    ones = torch.ones(2)
    bce = FAULT_LOSSES["bce"](ones)(logits, target)
    assert torch.isclose(FAULT_LOSSES["focal"](ones, gamma=0.0)(logits, target), bce)
    assert FAULT_LOSSES["focal"](ones, gamma=2.0)(logits, target) < bce


def test_ablation_sets_drop_one_group_and_its_context():
    full = set(FEATURE_SETS["evidence_v2_context"])
    for g in ("evidence", "shape", "pnp", "dense", "photo"):
        part = set(FEATURE_SETS[f"evidence_v2_context_minus_{g}"])
        assert part < full and not any(c.startswith(f"valid_{g}") for c in part if g != "evidence")
    assert "pose_rotation_gap_deg" not in FEATURE_SETS["evidence_v2_context_minus_evidence"]
    assert "ctx_tuple_pose_rotation_gap_deg_median" not in FEATURE_SETS["evidence_v2_context_minus_evidence"]
    assert "pose_rotation_gap_deg" in FEATURE_SETS["evidence_v2_context_minus_shape"]
