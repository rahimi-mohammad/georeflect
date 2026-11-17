from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd
import pytest

from georeflect.diagnoser.data import CLASSES, LABELERS, SPLITTERS, UNLABELED, n_folds, scene_table
from georeflect.diagnoser.training import (SAMPLE_WEIGHTINGS, SPLITS, DiagnoserConfig, fold_dirname, prepare_fold,
                                          train_fold)
from georeflect.diagnosis_analysis import (CONTEXT_PAIR_BASES, CONTEXT_VIEW_BASES, EXTRA_GROUPS, FEATURE_SETS,
                                           SIDE_TRANSFORMS, VARIABLES, concat_tables, context_columns, fault_flags,
                                           feature_columns, join_tables, load_joined, resolve_thresholds,
                                           six_way_labels, tuple_context, tuple_sets_name)

# New - 2026-11-12
ABSOLUTE = {"kind": "absolute", "depth_abs_rel": 0.05, "rotation_deg": 2.0, "translation_direction_deg": 5.0,
            "match_outlier_frac": 0.2}
ETH3D = ["courtyard", "delivery_area", "electro", "facade", "kicker", "meadow", "office", "pipes", "playground", "relief",
         "relief_2", "terrace", "terrains"]
OLD_EVIDENCE = ["matches", "match_conf_median", "valid_reproj", "reproj_median_px", "reproj_inlier_frac", "valid_vis",
                "vis_violation_frac", "valid_epi", "epi_sampson_median_px", "epi_inlier_frac", "match_parallax_deg",
                "valid_pose", "pose_rotation_gap_deg", "pose_direction_gap_deg", "valid_scale", "scale_log_ratio_i",
                "scale_log_ratio_j", "valid_cycle", "cycle_rotation_median_deg", "depth_conf_median_i", "depth_conf_median_j"]
DIRECTED = {"pnp": ["rotation_gap_deg", "direction_gap_deg", "scale_log_ratio", "inlier_frac", "essential_rotation_gap_deg"],
            "dense": ["inside_frac", "consistent_frac", "front_frac", "abs_log_median", "log_median", "roundtrip_px_median"],
            "photo": ["ncc_median", "low_ncc_frac", "valid_frac"]}
GROUP_EVIDENCE = {"shape": ["valid_shape", "shape_points", "shape_log_mad_i", "shape_log_mad_j", "shape_off_frac_i",
                            "shape_off_frac_j", "shape_scale_gap"],
                  **{g: [f"valid_{g}"] + [f"{g}_{c}_{d}" for c in cols for d in ("ij", "ji")] for g, cols in DIRECTED.items()}}


# New - 2026-11-12
def _tables(tuples, groups=False, seed=0):
    # tuples: (dataset, scene, tuple name, N); rows are every pair i < j of each tuple, in that order
    rng = np.random.default_rng(seed)
    keys = pd.DataFrame([(ds, s, t, n, i, j) for ds, s, t, n in tuples for i, j in itertools.combinations(range(n), 2)],
                        columns=["dataset", "scene", "tuple_name", "n_views", "view_i", "view_j"])
    P = len(keys)
    errors = keys.assign(frame_i=keys.view_i, frame_j=keys.view_j, rotation_error_deg=rng.gamma(1.0, 2.0, P),
                         translation_direction_error_deg=rng.gamma(1.0, 5.0, P), depth_abs_rel_i=rng.gamma(1.0, 0.05, P),
                         depth_abs_rel_j=rng.gamma(1.0, 0.05, P), matches=100, match_outlier_frac=0.4 * rng.random(P))
    columns = OLD_EVIDENCE + ([c for g in EXTRA_GROUPS for c in GROUP_EVIDENCE[g]] if groups else [])
    values = rng.normal(size=(P, len(columns)))
    values[rng.random(values.shape) < 0.1] = np.nan
    evidence = pd.concat([keys.drop(columns="dataset"), pd.DataFrame(values, columns=columns)], axis=1)
    for c in [c for c in columns if c.startswith("valid_")]:
        evidence[c] = (rng.random(P) < 0.9).astype(int)
    return errors, evidence


# New - 2026-11-12
def _many_tuples(n, scenes=4, seed=0):
    sizes = np.random.default_rng(seed).choice([2, 4, 8], n)
    return [("eth3d", f"s{k % scenes}", f"s{k % scenes}__n{int(m)}__t{k}", int(m)) for k, m in enumerate(sizes)]


# New - 2026-11-12
def test_context_on_a_hand_made_three_view_tuple():
    errors, evidence = _tables([("eth3d", "s0", "s0__n3__a", 3), ("eth3d", "s0", "s0__n2__b", 2)])
    # rows: pairs (0, 1), (0, 2), (1, 2) of tuple a, then (0, 1) of tuple b
    evidence["reproj_median_px"] = [1.0, 3.0, 10.0, 7.0]
    evidence["scale_log_ratio_i"] = [-0.2, 0.4, np.nan, 0.6]
    evidence["scale_log_ratio_j"] = [0.1, -0.3, 0.5, -0.2]
    evidence["depth_conf_median_i"] = [1.0, 1.0, 2.0, 5.0]
    evidence["depth_conf_median_j"] = [2.0, 4.0, 4.0, 3.0]
    df = join_tables(errors, evidence)
    a, b = df[df.tuple_name == "s0__n3__a"], df[df.tuple_name == "s0__n2__b"]
    # reproj by view: v0 median{1, 3} = 2, v1 median{1, 10} = 5.5, v2 median{3, 10} = 6.5
    assert a.ctx_view_reproj_median_px_max.tolist() == [5.5, 6.5, 6.5]
    assert a.ctx_view_reproj_median_px_min.tolist() == [2.0, 2.0, 5.5]
    assert a.ctx_tuple_reproj_median_px_median.tolist() == [3.0] * 3
    # |scale| on each view's own side, NaN ignored: v0 {0.2, 0.4}, v1 {0.1, NaN}, v2 {0.3, 0.5}
    np.testing.assert_allclose(a.ctx_view_scale_abs_log_ratio_max, [0.3, 0.4, 0.4])
    np.testing.assert_allclose(a.ctx_view_scale_abs_log_ratio_min, [0.1, 0.3, 0.1])
    np.testing.assert_allclose(a.ctx_tuple_scale_abs_log_ratio_median, [0.3] * 3)
    # confidence of views 0, 1, 2 is 1, 2, 4; the tuple median runs over both sides of every pair
    assert a.ctx_view_depth_conf_median_max.tolist() == [2.0, 4.0, 4.0]
    assert a.ctx_view_depth_conf_median_min.tolist() == [1.0, 1.0, 2.0]
    assert a.ctx_tuple_depth_conf_median_median.tolist() == [2.0] * 3
    # the two-view tuple sees only itself
    assert b.ctx_view_reproj_median_px_max.tolist() == b.ctx_view_reproj_median_px_min.tolist() == [7.0]
    np.testing.assert_allclose(b[context_columns(["scale_abs_log_ratio"])].to_numpy()[0], [0.6, 0.2, 0.4])
    assert b[context_columns(["depth_conf_median"])].to_numpy()[0].tolist() == [5.0, 3.0, 4.0]


# New - 2026-11-12
def test_two_view_tuples_give_the_pair_value():
    df = join_tables(*_tables([("eth3d", f"s{k % 3}", f"s{k % 3}__n2__t{k}", 2) for k in range(30)], groups=True))
    for b in CONTEXT_PAIR_BASES:
        for c in context_columns([b]):
            np.testing.assert_array_equal(df[c].to_numpy(), df[b].to_numpy(), err_msg=c)


# New - 2026-11-12
def _median(values):
    v = [x for x in values if np.isfinite(x)]
    return float(np.median(v)) if v else np.nan


# New - 2026-11-12
def _reference_context(df, side_i, side_j, f, pair_base):
    cols = list(dict.fromkeys(["tuple_name", "view_i", "view_j", side_i, side_j]))
    by_tuple = {t: list(g.itertuples(index=False)) for t, g in df[cols].groupby("tuple_name")}

    def side_values(rows, v):
        return [f(getattr(p, side_i)) if p.view_i == v else f(getattr(p, side_j)) for p in rows if v in (p.view_i, p.view_j)]

    out = []
    for r in df[cols].itertuples(index=False):
        rows = by_tuple[r.tuple_name]
        a_i, a_j = _median(side_values(rows, r.view_i)), _median(side_values(rows, r.view_j))
        tuple_values = [f(getattr(p, side_i)) for p in rows] + ([] if pair_base else [f(getattr(p, side_j)) for p in rows])
        out.append((np.fmax(a_i, a_j), np.fmin(a_i, a_j), _median(tuple_values)))
    return np.array(out)


# New - 2026-11-12
def test_context_matches_a_loop_over_pairs():
    df = join_tables(*_tables(_many_tuples(40, seed=4), groups=True, seed=4))
    sources = {**{b: (b, b, "identity", True) for b in CONTEXT_PAIR_BASES},
               **{b: (sides[0], sides[1], t, False) for b, (sides, t, _) in CONTEXT_VIEW_BASES.items()}}
    for b, (side_i, side_j, t, pair_base) in sources.items():
        expected = _reference_context(df, side_i, side_j, SIDE_TRANSFORMS[t], pair_base)
        np.testing.assert_allclose(df[context_columns([b])].to_numpy(), expected, err_msg=b)


# New - 2026-11-12
def test_context_of_200k_pairs_takes_seconds():
    pairs, n_tuples = np.array(list(itertools.combinations(range(8), 2))), 7200
    sources = sorted(set(CONTEXT_PAIR_BASES) | {c for sides, _, _ in CONTEXT_VIEW_BASES.values() for c in sides})
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(n_tuples * len(pairs), len(sources))), columns=sources)
    df["tuple_name"] = np.repeat([f"s{k % 50}__n8__t{k}" for k in range(n_tuples)], len(pairs))
    df["view_i"], df["view_j"] = np.tile(pairs[:, 0], n_tuples), np.tile(pairs[:, 1], n_tuples)
    start = time.perf_counter()
    out = tuple_context(df)
    seconds = time.perf_counter() - start
    assert len(df) > 200_000 and len(out) == 3 * (len(CONTEXT_PAIR_BASES) + len(CONTEXT_VIEW_BASES))
    assert seconds < 20, f"tuple context took {seconds:.1f} s for {len(df)} pairs"


# New - 2026-11-12
def test_group_columns_are_derived_only_when_present():
    errors, evidence = _tables(_many_tuples(6, seed=1), groups=True, seed=1)
    errors.loc[0, "depth_abs_rel_j"] = np.nan
    df, e = join_tables(errors, evidence), evidence
    assert np.isnan(df.depth_abs_rel_max[0])
    np.testing.assert_allclose(df.pnp_scale_abs_log_ratio_max, np.fmax(e.pnp_scale_log_ratio_ij.abs(), e.pnp_scale_log_ratio_ji.abs()))
    np.testing.assert_allclose(df.pnp_scale_abs_log_ratio_min, np.fmin(e.pnp_scale_log_ratio_ij.abs(), e.pnp_scale_log_ratio_ji.abs()))
    np.testing.assert_allclose(df.dense_abs_log_scale_max, np.fmax(e.dense_log_median_ij.abs(), e.dense_log_median_ji.abs()))
    np.testing.assert_allclose(df.dense_inside_frac_min, np.fmin(e.dense_inside_frac_ij, e.dense_inside_frac_ji))
    np.testing.assert_allclose(df.photo_valid_frac_min, np.fmin(e.photo_valid_frac_ij, e.photo_valid_frac_ji))
    np.testing.assert_allclose(df.shape_off_frac_max, np.fmax(e.shape_off_frac_i, e.shape_off_frac_j))
    assert "photo_valid_frac_max" not in df and "dense_abs_log_scale_min" not in df
    old = join_tables(*_tables(_many_tuples(6, seed=1), seed=1))
    assert not [c for c in old.columns if c.startswith(("shape_", "pnp_", "dense_", "photo_"))]
    assert "ctx_view_reproj_median_px_max" in old and "ctx_view_depth_conf_median_min" in old
    assert "ctx_view_shape_log_mad_max" not in old and "ctx_tuple_pnp_rotation_gap_deg_max_median" not in old


# New - 2026-11-12
def test_feature_sets_resolve_on_new_tables_and_name_missing_columns_on_old_ones():
    new = join_tables(*_tables(_many_tuples(6, seed=2), groups=True, seed=2))
    old = join_tables(*_tables(_many_tuples(6, seed=2), seed=2))
    for name in FEATURE_SETS.names():
        cols = feature_columns(new, name)
        assert len(cols) == len(set(cols)), name
    for name in ("evidence", "confidence", "evidence_and_confidence", "evidence_context"):
        feature_columns(old, name)
    with pytest.raises(ValueError, match=r"extra_groups .*__plus_shape_pnp_dense_photo"):
        feature_columns(old, "evidence_v2")
    with pytest.raises(ValueError, match="valid_pnp"):
        feature_columns(old, "evidence_plus_pnp")
    assert not [c for c in FEATURE_SETS["evidence_v2_context"] if "depth_conf" in c]
    added = [c for c in FEATURE_SETS["evidence_v2_context_and_confidence"] if c not in FEATURE_SETS["evidence_v2_context"]]
    assert added == ["depth_conf_median_min", "depth_conf_median_max", "match_conf_median",
                     *context_columns(["depth_conf_median"])]
    assert {"shape_scale_gap", "shape_points", "valid_shape", "shape_log_mad_max"} <= set(FEATURE_SETS["evidence_plus_shape"])


# New - 2026-11-12: the labeler as it was in diagnoser.data before it moved
def _old_single_fault_or_ambiguous(df, th):
    flags, known = fault_flags(df, th)
    f = flags[VARIABLES].to_numpy()
    n_wrong = f.sum(1)
    y = np.where(n_wrong == 0, 0, np.where(n_wrong == 1, 1 + f.argmax(1), len(CLASSES) - 1))
    return np.where(known.to_numpy(), y, UNLABELED).astype(np.int64)


# New - 2026-11-12
def test_six_way_labels_equal_the_old_labeler():
    errors, evidence = _tables(_many_tuples(200, seed=3), seed=3)
    errors.loc[::17, "match_outlier_frac"] = np.nan
    df = join_tables(errors, evidence)
    for th in resolve_thresholds(df, [ABSOLUTE, {"kind": "quantile", "q": 0.8}]):
        y = six_way_labels(df, th)
        np.testing.assert_array_equal(y, _old_single_fault_or_ambiguous(df, th))
        np.testing.assert_array_equal(LABELERS["single_fault_or_ambiguous"](df, th), y)
    assert set(np.unique(y)) == set(range(UNLABELED, len(CLASSES)))


# New - 2026-11-12
def _scene_table():
    rng = np.random.default_rng(7)
    hex_ids = sorted({f"{int(x):010x}" for x in rng.integers(0, 16 ** 10, 50)})
    assert len(hex_ids) == 50
    table = pd.DataFrame({"scene": ETH3D + hex_ids, "dataset": ["eth3d"] * len(ETH3D) + ["scannetpp"] * len(hex_ids)})
    return table.sort_values("scene").reset_index(drop=True)


# New - 2026-11-12: the splitters as they were before they took a scene table
def _old_leave_one_scene_out(scenes, fold, params, seed):
    scenes = sorted(scenes)
    assert 0 <= fold < len(scenes)
    n_val = params["n_val_scenes"]
    assert 0 < n_val < len(scenes) - 1
    rest = [s for s in scenes if s != scenes[fold]]
    order = np.random.default_rng([seed, fold]).permutation(len(rest))
    val = sorted(rest[i] for i in order[:n_val])
    return {"train": sorted(set(rest) - set(val)), "val": val, "test": [scenes[fold]]}


# New - 2026-11-12
def _old_fixed(scenes, fold, params, seed):
    assert fold == 0
    val, test = sorted(params["val_scenes"]), sorted(params["test_scenes"])
    return {"train": sorted(set(scenes) - set(val) - set(test)), "val": val, "test": test}


# New - 2026-11-12
def test_old_splitters_choose_the_same_scenes_and_folders_as_before():
    table = _scene_table()
    names = list(table.scene)
    for seed, fold in itertools.product([0, 1, 5], range(len(names))):
        new = SPLITTERS["leave_one_scene_out"](table, fold, {"n_val_scenes": 2}, seed)
        old = _old_leave_one_scene_out(names, fold, {"n_val_scenes": 2}, seed)
        assert {s: new[s] for s in SPLITS} == old
        assert fold_dirname(fold, new) == f"fold_{fold}__test_{'_and_'.join(old['test'])}"
    params = {"val_scenes": ["pipes", "relief"], "test_scenes": ["office", "courtyard"]}
    new = SPLITTERS["fixed"](table, 0, params, 0)
    assert {s: new[s] for s in SPLITS} == _old_fixed(names, 0, params, 0)
    assert fold_dirname(0, new) == "fold_0__test_courtyard_and_office"
    assert n_folds("leave_one_scene_out", table, {"n_val_scenes": 2}) == 63 and n_folds("fixed", table, params) == 1


# New - 2026-11-12
DATASET_SPLITS = [
    ("leave_one_scene_out_of_dataset", {"test_dataset": "scannetpp", "train_datasets": ["eth3d", "scannetpp"], "n_val_scenes": 3}),
    ("leave_one_scene_out_of_dataset", {"test_dataset": "eth3d", "train_datasets": ["scannetpp"], "n_val_scenes": 2}),
    ("scene_groups_of_dataset", {"test_dataset": "scannetpp", "train_datasets": ["eth3d", "scannetpp"], "n_groups": 5,
                                 "n_val_scenes": 3}),
    ("scene_groups_of_dataset", {"test_dataset": "eth3d", "train_datasets": ["eth3d"], "n_groups": 4, "n_val_scenes": 2}),
    ("train_datasets_test_dataset", {"test_dataset": "scannetpp", "train_datasets": ["eth3d"], "n_val_scenes": 2}),
]


# New - 2026-11-12
@pytest.mark.parametrize("name, params", DATASET_SPLITS)
def test_dataset_splitters_test_each_scene_once_and_keep_other_datasets_in_train(name, params):
    table = _scene_table()
    own = set(table.scene[table.dataset == params["test_dataset"]])
    pool = set(table.scene[table.dataset.isin(params["train_datasets"])])
    tested, sizes = [], []
    for fold in range(n_folds(name, table, params)):
        s = SPLITTERS[name](table, fold, params, 0)
        train, val, test = (set(s[k]) for k in SPLITS)
        assert train and val and test and not train & val and not train & test and not val & test
        assert len(val) == params["n_val_scenes"] and test <= own and train == pool - val - test
        if name != "train_datasets_test_dataset":
            assert val <= own
        assert s == SPLITTERS[name](table.sample(frac=1.0, random_state=fold), fold, params, 0)
        tested += s["test"]
        sizes.append(len(test))
    assert sorted(tested) == sorted(own) and max(sizes) - min(sizes) <= 1


# New - 2026-11-12
def test_leave_one_scene_out_of_one_dataset_equals_leave_one_scene_out_on_its_scenes():
    table = _scene_table()
    own = table[table.dataset == "scannetpp"].reset_index(drop=True)
    params = {"test_dataset": "scannetpp", "train_datasets": ["scannetpp"], "n_val_scenes": 4}
    assert n_folds("leave_one_scene_out_of_dataset", table, params) == n_folds("leave_one_scene_out", own, {"n_val_scenes": 4}) == 50
    for seed, fold in itertools.product([0, 2], range(50)):
        a = SPLITTERS["leave_one_scene_out_of_dataset"](table, fold, params, seed)
        assert a == SPLITTERS["leave_one_scene_out"](own, fold, {"n_val_scenes": 4}, seed)


# New - 2026-11-12
def test_group_and_whole_dataset_rounds_are_named_after_the_dataset():
    table = _scene_table()
    g = SPLITTERS["scene_groups_of_dataset"](
        table, 2, {"test_dataset": "scannetpp", "train_datasets": ["scannetpp"], "n_groups": 5, "n_val_scenes": 3}, 0)
    w = SPLITTERS["train_datasets_test_dataset"](
        table, 0, {"test_dataset": "scannetpp", "train_datasets": ["eth3d"], "n_val_scenes": 2}, 0)
    assert fold_dirname(2, g) == "fold_2__test_scannetpp_group_2_of_5" and fold_dirname(0, w) == "fold_0__test_scannetpp"
    assert n_folds("scene_groups_of_dataset", table, {"test_dataset": "scannetpp", "train_datasets": ["scannetpp"],
                                                       "n_groups": 5, "n_val_scenes": 3}) == 5
    with pytest.raises(AssertionError, match="held out whole"):
        SPLITTERS["train_datasets_test_dataset"](
            table, 0, {"test_dataset": "eth3d", "train_datasets": ["eth3d", "scannetpp"], "n_val_scenes": 2}, 0)
    with pytest.raises(AssertionError, match="unknown datasets"):
        SPLITTERS["leave_one_scene_out_of_dataset"](
            table, 0, {"test_dataset": "scannet", "train_datasets": ["eth3d"], "n_val_scenes": 2}, 0)


# New - 2026-11-12
def _cfg(**kw):
    base = dict(errors="e", evidence="r", features="evidence_context", feature_transform="signed_log1p",
                labeler="single_fault_or_ambiguous", thresholds=ABSOLUTE, model="mlp",
                model_params={"hidden": [8], "dropout": 0.0}, splitter="leave_one_scene_out_of_dataset",
                splitter_params={"test_dataset": "scannetpp", "train_datasets": ["eth3d", "scannetpp"], "n_val_scenes": 1},
                class_weighting="inverse_frequency", optimizer_params={"lr": 0.01, "weight_decay": 0.0}, batch_size=64,
                max_epochs=2, patience=2, seed=0)
    return DiagnoserConfig(**{**base, **kw})


# New - 2026-11-12
def test_prepare_fold_reads_the_datasets_from_the_joined_table():
    scenes = {"eth3d": ["courtyard", "pipes"], "scannetpp": ["0a1b2c3d4e", "5f6e7d8c9b", "a0b1c2d3e4"]}
    df = join_tables(*_tables([(ds, s, f"{s}__n4__t{k}", 4) for ds, names in scenes.items() for s in names for k in range(3)]))
    assert scene_table(df).scene.tolist() == sorted(scenes["eth3d"] + scenes["scannetpp"])
    data = prepare_fold(df, _cfg(), 1)
    assert data.scenes["test"] == ["5f6e7d8c9b"] and set(data.rows["test"].dataset) == {"scannetpp"}
    assert {"courtyard", "pipes"} <= set(data.scenes["train"]) and set(data.rows["train"].dataset) == {"eth3d", "scannetpp"}
    with pytest.raises(AssertionError, match="measure_errors"):
        prepare_fold(df.drop(columns="dataset"), _cfg(), 0)
    with pytest.raises(ValueError, match="extra_groups"):
        prepare_fold(df, _cfg(features="evidence_v2"), 0)


# New - 2026-11-12
def test_tuple_sets_concatenate_and_report_missing_columns(capsys):
    a = join_tables(*_tables([("eth3d", "courtyard", "courtyard__n2__t0", 2)], groups=True))
    b = join_tables(*_tables([("scannetpp", "0a1b2c3d4e", "0a1b2c3d4e__n2__t0", 2)]))
    df = concat_tables({"eth3d_tuples": a, "scannetpp_tuples": b})
    assert len(df) == 2 and np.isnan(df.valid_pnp[1]) and "scannetpp_tuples" in capsys.readouterr().out
    with pytest.raises(AssertionError, match="several tuple sets"):
        concat_tables({"x": a, "y": a})
    assert tuple_sets_name(["eth3d_tuples", "scannetpp_tuples"]) == "eth3d_tuples__and__scannetpp_tuples"


# New - 2026-11-12
def test_all_digit_scene_ids_load_as_text(tmp_path):
    # errors of each scene from its own job, evidence of both from one job: an int64 scene would break the join
    scenes = ["3864514494", "0a1b2c3d4e"]
    errors, evidence = _tables([("scannetpp", s, f"{s}__n2__t0", 2) for s in scenes])
    files = {("job_0", "errors", "tuples"): errors[errors.scene == scenes[0]],
             ("job_1", "errors", "tuples"): errors[errors.scene == scenes[1]],
             ("job_2", "evidence", "backbone", "tuples"): evidence}
    for parts, table in files.items():
        tmp_path.joinpath(*parts).mkdir(parents=True)
        table.to_csv(tmp_path.joinpath(*parts, "pairs.csv"), index=False)
    df = load_joined([str(tmp_path)], [str(tmp_path)], "errors", "evidence", ["tuples"])
    assert len(df) == 2
    assert all(isinstance(s, str) for s in df.scene)
    assert scene_table(df).scene.tolist() == sorted(scenes)


# New - 2026-11-16
def test_dataset_balanced_weights_give_each_dataset_and_each_of_its_classes_equal_mass():
    y = np.array([0, 0, 0, 1, 4, 4, 4, 4, 4, 4, 2])
    g = np.array(["eth3d"] * 4 + ["scannetpp"] * 7)
    w = SAMPLE_WEIGHTINGS["dataset_balanced_inverse_frequency"](y, g)
    assert np.isclose(w.sum(), len(y)) and np.isclose(w[g == "eth3d"].sum(), w[g == "scannetpp"].sum())
    assert np.isclose(w[(g == "eth3d") & (y == 0)].sum(), w[(g == "eth3d") & (y == 1)].sum())
    assert np.isclose(w[(g == "scannetpp") & (y == 4)].sum(), w[(g == "scannetpp") & (y == 2)].sum())
    one = SAMPLE_WEIGHTINGS["dataset_balanced_inverse_frequency"](y[:4], g[:4])
    assert np.allclose(one, [2 / 3] * 3 + [2.0])


# New - 2026-11-16
def test_training_with_dataset_balanced_weights_records_the_weighting():
    scenes = {"eth3d": ["courtyard", "pipes"], "scannetpp": ["0a1b2c3d4e", "5f6e7d8c9b", "a0b1c2d3e4"]}
    df = join_tables(*_tables([(ds, s, f"{s}__n4__t{k}", 4) for ds, names in scenes.items() for s in names for k in range(3)]))
    cfg = _cfg(class_weighting="dataset_balanced_inverse_frequency")
    _, history, summary = train_fold(cfg, prepare_fold(df, cfg, 1), 1, "cpu")
    assert summary["pair_weighting"] == "dataset_balanced_inverse_frequency" and len(history) == 2
    assert np.isfinite(history.train_loss).all() and np.isfinite(history.val_loss).all()
    with pytest.raises(AssertionError, match="unknown weighting"):
        train_fold(_cfg(class_weighting="balanced"), prepare_fold(df, _cfg(), 1), 1, "cpu")
