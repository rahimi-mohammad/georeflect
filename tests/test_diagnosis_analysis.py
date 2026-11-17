from __future__ import annotations

import numpy as np
import pandas as pd

from georeflect.diagnosis_analysis import (FEATURE_SETS, AnalysisConfig, auroc_table, cooccurrence, error_summary,
                                           join_tables, resolve_thresholds, single_fault_table, six_way_table,
                                           spearman_table, univariate_auroc_table)

ABSOLUTE = {"kind": "absolute", "depth_abs_rel": 0.05, "rotation_deg": 2.0, "translation_direction_deg": 5.0,
            "match_outlier_frac": 0.2}
TH = resolve_thresholds(None, [ABSOLUTE])[0]


# New - 2026-11-10
def _tables(n_per_scene=400, scenes=4, seed=0):
    rng = np.random.default_rng(seed)
    n = n_per_scene * scenes
    depth = rng.choice([0.01, 0.12], n)
    rot = rng.choice([0.5, 6.0], n)
    keys = {"scene": np.repeat([f"s{k}" for k in range(scenes)], n_per_scene), "tuple_name": [f"t{k}" for k in range(n)],
            "view_i": 0, "view_j": 1}
    # New - 2026-11-12: the first half of the scenes is one dataset, the rest another
    dataset = np.repeat(["eth3d" if k < scenes // 2 else "scannetpp" for k in range(scenes)], n_per_scene)
    errors = pd.DataFrame({"dataset": dataset, **keys, "n_views": 2, "rotation_error_deg": rot,
                           "translation_direction_error_deg": 1.0, "depth_abs_rel_i": depth, "depth_abs_rel_j": 0.01,
                           "match_outlier_frac": 0.0})
    noise = lambda: rng.normal(size=n)  # noqa: E731
    evidence = pd.DataFrame({**keys, "matches": 100, "match_conf_median": noise(), "reproj_median_px": depth * 50 + rot + noise(),
                             "reproj_inlier_frac": noise(), "vis_violation_frac": noise(), "epi_sampson_median_px": noise(),
                             "epi_inlier_frac": noise(), "match_parallax_deg": 10 + noise(),
                             "pose_rotation_gap_deg": rot + 0.3 * noise(), "pose_direction_gap_deg": noise(),
                             "scale_log_ratio_i": depth + 0.01 * noise(), "scale_log_ratio_j": 0.01 * noise(),
                             "cycle_rotation_median_deg": np.nan, "depth_conf_median_i": noise(), "depth_conf_median_j": noise(),
                             "valid_reproj": 1, "valid_vis": 1, "valid_epi": 1, "valid_pose": 1, "valid_scale": 1, "valid_cycle": 0})
    return errors, evidence


def test_join_keeps_one_row_per_pair_and_adds_symmetric_columns():
    errors, evidence = _tables()
    df = join_tables(errors, evidence.sample(frac=1.0, random_state=0))
    assert len(df) == len(errors)
    assert (df.depth_abs_rel_max == df[["depth_abs_rel_i", "depth_abs_rel_j"]].max(axis=1)).all()
    assert (df.scale_abs_log_ratio_max >= df.scale_abs_log_ratio_min).all()


def test_error_rates_and_cooccurrence_follow_the_planted_faults():
    df = join_tables(*_tables())
    s = error_summary(df, TH).iloc[0]
    assert abs(s.depth_wrong_frac - 0.5) < 0.05 and abs(s.rotation_wrong_frac - 0.5) < 0.05 and s.match_wrong_frac == 0
    table, stats = cooccurrence(df, TH)
    assert table.pairs.sum() == len(df) and abs(stats["faulty_frac"] - 0.75) < 0.05
    assert abs(stats["exactly_one_wrong_frac_of_faulty"] - 2 / 3) < 0.05
    assert stats["depth_wrong_pose_right"] + stats["pose_wrong_depth_right"] + stats["depth_and_pose_wrong"] == stats["faulty_pairs"]


def test_spearman_points_each_feature_at_its_error():
    rho = spearman_table(join_tables(*_tables()), FEATURE_SETS["evidence"]).set_index("feature")
    assert rho.loc["pose_rotation_gap_deg", "rotation"] > 0.7 and abs(rho.loc["pose_rotation_gap_deg", "depth"]) < 0.1
    assert rho.loc["scale_abs_log_ratio_max", "depth"] > 0.7 and abs(rho.loc["scale_abs_log_ratio_max", "rotation"]) < 0.1


def _cfg(**kw):
    base = dict(errors="e", evidence="r", thresholds=[ABSOLUTE], classifier="hist_gradient_boosting",
                classifier_params={"max_iter": 50}, feature_sets=["evidence", "confidence"],
                targets=["pose_vs_depth", "match_wrong"], min_class_count=30, seed=0)
    return AnalysisConfig(**{**base, **kw})


def test_evidence_separates_pose_from_depth_and_noise_does_not():
    df = join_tables(*_tables())
    t = auroc_table(df, _cfg(), [TH]).set_index(["target", "features"])
    assert t.loc[("pose_vs_depth", "evidence"), "auroc_pooled"] > 0.95
    assert 0.4 < t.loc[("pose_vs_depth", "confidence"), "auroc_pooled"] < 0.6
    assert t.loc[("pose_vs_depth", "evidence"), "scenes_scored"] == 4
    assert np.isnan(t.loc[("match_wrong", "evidence"), "auroc_pooled"])


def test_quantile_thresholds_follow_the_data():
    df = join_tables(*_tables())
    th = resolve_thresholds(df, [{"kind": "quantile", "q": 0.75}])[0]
    assert th.name() == "quantile_0.75" and th.rotation_deg == 6.0 and th.depth_abs_rel == 0.12
    assert th.values()["match"] == 0.0


def test_single_fault_classes_are_named_from_evidence():
    errors, evidence = _tables()
    rng = np.random.default_rng(3)
    bad_match = rng.random(len(errors)) < 0.3
    errors["match_outlier_frac"] = np.where(bad_match, 0.6, 0.0)
    evidence["epi_inlier_frac"] = np.where(bad_match, 0.5, 0.95) + 0.02 * rng.normal(size=len(errors))
    t = single_fault_table(join_tables(errors, evidence), _cfg(), [TH]).set_index("features")
    assert t.loc["evidence", "pairs"] == t.loc["evidence", ["depth_only_pairs", "pose_only_pairs", "match_only_pairs"]].sum()
    assert t.loc["evidence", "balanced_accuracy"] > 0.9 and t.loc["evidence", "macro_f1"] > 0.9
    assert t.loc["confidence", "balanced_accuracy"] < 0.5


# New - 2026-11-12
def test_six_way_classification_names_the_planted_faults_pooled_and_per_dataset():
    df = join_tables(*_tables())
    t = six_way_table(df, _cfg(classifier_params={"max_iter": 50, "class_weight": "balanced"}), [TH])
    assert sorted(t.dataset.unique()) == ["all", "eth3d", "scannetpp"]
    t = t.set_index(["features", "dataset"])
    ev, conf = t.loc[("evidence", "all")], t.loc[("confidence", "all")]
    assert ev.pairs == ev.labeled_pairs == len(df) and ev.scenes_scored == 4
    assert ev[["clean_pairs", "depth_pairs", "rotation_pairs", "ambiguous_pairs"]].min() > 300
    assert ev.translation_pairs == ev.match_pairs == 0 and np.isnan(ev.recall_translation) and np.isnan(ev.recall_match)
    assert ev.macro_f1 > 0.9 and ev.balanced_accuracy > 0.9 and conf.balanced_accuracy < 0.4
    assert t.loc[("evidence", "eth3d"), "pairs"] + t.loc[("evidence", "scannetpp"), "pairs"] == ev.pairs
    assert t.loc[("evidence", "eth3d"), "scenes_scored"] == t.loc[("evidence", "scannetpp"), "scenes_scored"] == 2


# New - 2026-11-12
def test_univariate_auroc_reports_strength_and_direction():
    errors, evidence = _tables()
    evidence["epi_inlier_frac"] = -errors.rotation_error_deg + 0.3 * np.random.default_rng(1).normal(size=len(errors))
    df = join_tables(errors, evidence)
    t = univariate_auroc_table(df, _cfg(targets=["rotation_wrong", "match_wrong"]), [TH])
    assert not t.duplicated(["thresholds", "target", "feature"]).any()
    assert set(t.feature) == set(FEATURE_SETS["evidence"]) | set(FEATURE_SETS["confidence"])
    t = t.set_index(["target", "feature"])
    up, down = t.loc[("rotation_wrong", "pose_rotation_gap_deg")], t.loc[("rotation_wrong", "epi_inlier_frac")]
    assert up.auroc > 0.95 and up.positive_when == "higher" and up.pairs == len(df)
    assert down.auroc > 0.95 and down.positive_when == "lower"
    assert 0.5 <= t.loc[("rotation_wrong", "match_conf_median"), "auroc"] < 0.6
    assert t.loc[("rotation_wrong", "cycle_rotation_median_deg"), "pairs"] == 0
    assert np.isnan(t.loc[("rotation_wrong", "cycle_rotation_median_deg"), "auroc"])
    assert np.isnan(t.loc[("match_wrong", "pose_rotation_gap_deg"), "auroc"])
