from __future__ import annotations

import dataclasses
import json
import os
import runpy
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from test_diagnoser import ABSOLUTE, _cfg, _pairs, _tables

from georeflect.diagnoser.data import CLASSES, LABELERS, UNLABELED, FeatureTransform
from georeflect.diagnoser.inputs import EVIDENCE_AND_NORMALS, EVIDENCE_ONLY, DiagnoserInputs, InputBlock, NormalsBlock
from georeflect.diagnoser.training import (DiagnoserConfig, checkpoint_diagnoser, checkpoint_inputs, load_checkpoint,
                                           predict_proba, prepare_fold, save_checkpoint, target_arrays, train_fold)
from georeflect.diagnoser.variants import (FAULT_TARGETS, MACRO_AVERAGE, MULTILABEL_MLP, SIX_CLASS_MLP, binary_scores,
                                           collapse_to_six_classes, diagnoser_of)
from georeflect.diagnosis_analysis import FEATURE_SETS, KEYS, load_joined, resolve_thresholds, six_way_labels
from georeflect.runmeta import run_metadata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TUPLES = "planted_tuples"
FLAG_AT_HALF = {"decision_thresholds": {f: 0.5 for f in FAULT_TARGETS}}
ADDED_KEYS = ["diagnoser", "diagnoser_params", "inputs", "inputs_params"]


# New - 2026-11-19
def _multilabel(**kw):
    return _cfg(**{**dict(diagnoser=MULTILABEL_MLP, diagnoser_params=FLAG_AT_HALF, labeler="fault_flags",
                          class_weighting="none"), **kw})


def _variant(cfg):
    return diagnoser_of(dataclasses.asdict(cfg))


def _run(script, *args):
    argv, sys.argv = sys.argv, [script, *map(str, args)]
    try:
        runpy.run_path(os.path.join(ROOT, "scripts", script), run_name="__main__")
    finally:
        sys.argv = argv


# New - 2026-11-19
def test_fault_targets_keep_the_flags_the_six_class_label_collapses():
    # rows: clean, matches only, rotation + matches, depth + translation, rotation only, match error unknown
    df = pd.DataFrame({"depth_abs_rel_max": [0.01, 0.01, 0.01, 0.2, 0.01, 0.01],
                       "rotation_error_deg": [0.5, 0.5, 6.0, 0.5, 6.0, 0.5],
                       "translation_direction_error_deg": [1.0, 1.0, 1.0, 20.0, 1.0, 1.0],
                       "match_outlier_frac": [0.1, 0.9, 0.9, 0.1, 0.1, np.nan]})
    th = resolve_thresholds(df, [ABSOLUTE])[0]
    y, keep = _variant(_multilabel()).targets(df, th)
    assert FAULT_TARGETS == ["match", "depth", "translation", "rotation"]
    assert keep.tolist() == [True] * 5 + [False] and y.dtype == np.float32
    assert y.tolist() == [[0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 1], [0, 1, 1, 0], [0, 0, 0, 1]]
    six = six_way_labels(df, th)
    assert [CLASSES[k] for k in six[:5]] == ["clean", "match", "ambiguous", "ambiguous", "rotation"] and six[5] == UNLABELED
    assert (collapse_to_six_classes(y) == six[keep]).all()
    # the same holds on every pair of the planted table, with the same pairs left out
    df = _pairs()
    th = resolve_thresholds(df, [ABSOLUTE])[0]
    y, keep = _variant(_multilabel()).targets(df, th)
    six = LABELERS["single_fault_or_ambiguous"](df, th)
    assert (keep == (six != UNLABELED)).all() and (~keep).sum() == 10 and (collapse_to_six_classes(y) == six[keep]).all()
    d = df[keep]
    wrong = [d.match_outlier_frac > 0.5, d.depth_abs_rel_max > 0.05, d.translation_direction_error_deg > 5, d.rotation_error_deg > 2]
    assert y.sum(0).tolist() == [int(w.sum()) for w in wrong]


# New - 2026-11-19
def test_binary_scores_leave_undefined_scores_empty():
    y, flag, prob = np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]), np.array([0.9, 0.2, 0.6, 0.1])
    s = binary_scores(y, flag, prob)
    assert s["positive_support"] == 2 and s["precision"] == 0.5 and s["recall"] == 0.5 and s["f1"] == 0.5
    assert np.isclose(s["average_precision"], 1.0 * 0.5 + (2 / 3) * 0.5)
    none = binary_scores(np.zeros(4), np.zeros(4), prob)
    assert none["positive_support"] == 0 and all(np.isnan(none[k]) for k in ("precision", "recall", "f1", "average_precision"))
    assert binary_scores(y, np.zeros(4))["f1"] == 0 and np.isnan(binary_scores(y, np.zeros(4))["precision"])


# New - 2026-11-19
def test_the_inputs_do_not_depend_on_the_diagnoser_variant():
    df = _pairs(n_per_scene=200)
    six, multi = prepare_fold(df, _cfg(), 1), prepare_fold(df, _multilabel(), 1)
    assert six.scenes == multi.scenes and six.inputs.name == multi.inputs.name == EVIDENCE_ONLY
    for s in ("train", "val", "test"):
        assert torch.equal(six.X[s], multi.X[s]) and six.rows[s].equals(multi.rows[s])
        assert six.y[s].ndim == 1 and tuple(multi.y[s].shape) == (len(six.y[s]), len(FAULT_TARGETS))
        assert (torch.from_numpy(collapse_to_six_classes(multi.y[s].numpy())) == six.y[s]).all()


# New - 2026-11-19
def test_evidence_only_inputs_are_the_scaled_evidence_columns_and_a_block_can_be_appended():
    df, columns = _pairs(n_per_scene=100), FEATURE_SETS["evidence"]
    inputs = DiagnoserInputs.from_config(dataclasses.asdict(_cfg()), df).fit(df)
    reference = FeatureTransform(columns, "signed_log1p").fit(df[columns].to_numpy(float))
    assert torch.equal(inputs(df), reference(df[columns].to_numpy(float)))
    assert inputs.layout() == {"evidence": len(columns)} and inputs.n_features == len(columns)
    restored = DiagnoserInputs.from_state(json.loads(json.dumps(inputs.state())))
    assert restored.name == EVIDENCE_ONLY and torch.equal(restored(df), inputs(df))

    class Constant(InputBlock):
        size = 3

        def fit(self, train):
            return self

        def __call__(self, rows):
            return torch.full((len(rows), 3), 2.0)

    two = DiagnoserInputs("evidence_and_constant", {**inputs.blocks, "constant": Constant().fit(df)})
    X = two(df.iloc[:7])
    assert tuple(X.shape) == (7, len(columns) + 3) and two.layout() == {"evidence": len(columns), "constant": 3}
    assert torch.equal(X[:, :len(columns)], inputs(df.iloc[:7])) and (X[:, len(columns):] == 2).all()
    with pytest.raises(AssertionError, match="inputs_params"):
        DiagnoserInputs.from_config({**dataclasses.asdict(_cfg()), "inputs_params": {"pooling": "mean"}}, df)


# New - 2026-11-19
def test_multilabel_mlp_learns_the_planted_faults_and_its_checkpoint_roundtrips(tmp_path):
    df, cfg = _pairs(), _multilabel()
    data, variant = prepare_fold(df, cfg, 0), _variant(cfg)
    assert tuple(data.y["train"].shape) == (len(data.X["train"]), 4) and data.y["train"].dtype == torch.float32
    loss_fn, w_train, w_val, loss_summary = variant.loss(data, "cpu")
    logits = torch.randn(32, 4, generator=torch.Generator().manual_seed(0))
    assert w_train is None and w_val is None and loss_summary["fault_weighting"] == "none"
    assert torch.allclose(loss_fn(logits, data.y["train"][:32], None),
                          F.binary_cross_entropy_with_logits(logits, data.y["train"][:32]))
    model, history, summary = train_fold(cfg, data, 0, "cpu")
    assert model.n_classes == 4 and summary["best_val_fault_macro_f1"] > 0.9 and "val_fault_macro_f1" in history.columns
    assert summary["train_positive_counts"] == {f: int(n) for f, n in zip(FAULT_TARGETS, data.y["train"].sum(0))}
    prob = predict_proba(model, data.X["test"], "cpu", variant=variant)
    assert tuple(prob.shape) == (len(data.y["test"]), 4) and (prob >= 0).all() and (prob <= 1).all()
    scores = variant.scores(data.y["test"].numpy(), prob.numpy())
    assert scores["fault_macro_f1"] > 0.9 and all(scores[f"average_precision_{f}"] > 0.9 for f in FAULT_TARGETS)
    assert [scores[f"positive_support_{f}"] for f in FAULT_TARGETS] == data.y["test"].sum(0).int().tolist()
    path = str(tmp_path / "fold_0__test_s0" / "checkpoint.pt")
    save_checkpoint(path, model, cfg, data, 0, summary, run_metadata("config.json", {"a": 1}, 0))
    model2, _, th2, ck = load_checkpoint(path, "cpu")
    assert ck["diagnoser"] == MULTILABEL_MLP and ck["targets"] == FAULT_TARGETS and ck["format_version"] == 2
    assert ck["decision_thresholds"] == FLAG_AT_HALF["decision_thresholds"] and ck["inputs"]["name"] == EVIDENCE_ONLY
    variant2, inputs2 = checkpoint_diagnoser(ck), checkpoint_inputs(ck)
    X, y, _ = target_arrays(df[df.scene.isin(ck["scenes"]["test"])], th2, inputs2, variant2)
    assert torch.equal(X, data.X["test"]) and torch.equal(y, data.y["test"])
    assert torch.allclose(predict_proba(model2, X, "cpu", variant=variant2), prob)
    flags = variant2.decisions(prob.numpy())
    assert (flags == (prob.numpy() >= 0.5)).all()
    strict = _variant(_multilabel(diagnoser_params={"decision_thresholds": {**FLAG_AT_HALF["decision_thresholds"], "depth": 0.99}}))
    assert strict.decisions(prob.numpy())[:, 1].sum() <= flags[:, 1].sum() and (strict.decisions(prob.numpy())[:, 0] == flags[:, 0]).all()


# New - 2026-11-19
def test_configs_and_checkpoints_written_before_the_variants_still_work(tmp_path):
    old = {k: v for k, v in dataclasses.asdict(_cfg(max_epochs=3)).items() if k not in ADDED_KEYS}
    (tmp_path / "old.json").write_text(json.dumps(old))
    cfg = DiagnoserConfig.from_json(str(tmp_path / "old.json"))
    assert cfg.diagnoser == SIX_CLASS_MLP and cfg.inputs == EVIDENCE_ONLY and cfg.diagnoser_params == {}
    (tmp_path / "typo.json").write_text(json.dumps({**old, "diagnozer": MULTILABEL_MLP}))
    with pytest.raises(AssertionError, match="unknown keys"):
        DiagnoserConfig.from_json(str(tmp_path / "typo.json"))
    (tmp_path / "short.json").write_text(json.dumps({k: v for k, v in old.items() if k != "labeler"}))
    with pytest.raises(AssertionError, match="missing keys"):
        DiagnoserConfig.from_json(str(tmp_path / "short.json"))
    df = _pairs(n_per_scene=200)
    data = prepare_fold(df, cfg, 0)
    model, _, summary = train_fold(cfg, data, 0, "cpu")
    path = str(tmp_path / "fold_0__test_s0" / "checkpoint.pt")
    save_checkpoint(path, model, cfg, data, 0, summary, run_metadata("config.json", {"a": 1}, 0))
    # the layout before 2026-11-19: no variant, no input blocks, a config without the added keys
    ck = torch.load(path, weights_only=True)
    assert ck["diagnoser"] == SIX_CLASS_MLP and ck["classes"] == CLASSES
    ck = {k: v for k, v in ck.items() if k not in ("diagnoser", "inputs")}
    ck.update(format_version=1, config={k: v for k, v in ck["config"].items() if k not in ADDED_KEYS})
    torch.save(ck, path)
    model2, transform2, th2, ck2 = load_checkpoint(path, "cpu")
    variant, inputs = checkpoint_diagnoser(ck2), checkpoint_inputs(ck2)
    assert variant.name == SIX_CLASS_MLP and inputs.name == EVIDENCE_ONLY and transform2.features == FEATURE_SETS["evidence"]
    X, y, _ = target_arrays(df[df.scene.isin(ck2["scenes"]["test"])], th2, inputs, variant)
    assert torch.equal(X, data.X["test"]) and torch.equal(y, data.y["test"])
    assert torch.allclose(predict_proba(model2, X, "cpu", variant=variant), predict_proba(model, data.X["test"], "cpu"))


# New - 2026-11-19
def test_variant_settings_are_checked():
    with pytest.raises(AssertionError, match="unknown diagnoser 'multilabel'"):
        _cfg(diagnoser="multilabel")
    with pytest.raises(AssertionError, match="unknown diagnoser inputs"):
        _cfg(inputs="evidence_and_images")
    with pytest.raises(AssertionError, match="fault labeler"):
        _variant(_multilabel(labeler="single_fault_or_ambiguous"))
    with pytest.raises(AssertionError, match="fault weighting"):
        _variant(_multilabel(class_weighting="inverse_frequency"))
    with pytest.raises(AssertionError, match="one value per fault"):
        _variant(_multilabel(diagnoser_params={"decision_thresholds": {"match": 0.5}}))
    with pytest.raises(AssertionError, match="between 0 and 1"):
        _variant(_multilabel(diagnoser_params={"decision_thresholds": {**FLAG_AT_HALF["decision_thresholds"], "rotation": 1.0}}))
    with pytest.raises(AssertionError, match="takes no diagnoser_params"):
        _variant(_cfg(diagnoser_params=FLAG_AT_HALF))


# New - 2026-11-19: train and evaluate both variants with the scripts; follow one rotation + matches pair to the tables
def test_both_diagnosers_run_through_the_entry_points_on_the_same_splits(tmp_path):
    errors, evidence = _tables(n_per_scene=400)
    tables = tmp_path / "tables"
    for parts, table in {("errors_table", TUPLES): errors, ("evidence_table", "backbone", TUPLES): evidence}.items():
        tables.joinpath(*parts).mkdir(parents=True)
        table.to_csv(tables.joinpath(*parts, "pairs.csv"), index=False)
    shared = dict(errors="errors_table", evidence="evidence_table", max_epochs=60, patience=15)
    six_class = {k: v for k, v in dataclasses.asdict(_cfg(**shared)).items() if k not in ADDED_KEYS}
    configs, out = {"planted__six_class": six_class, "planted__multilabel": dataclasses.asdict(_multilabel(**shared))}, {}
    for name, config in configs.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(config))
        common = ["--config", tmp_path / f"{name}.json", "--tuples", f"{TUPLES}.json", "--errors-roots", tables,
                  "--evidence-roots", tables, "--device", "cpu"]
        _run("train_diagnoser.py", *common, "--out-root", tmp_path / "runs", "--fold", 0, 1, 2, 3)
        _run("eval_diagnoser.py", *common, "--run-root", tmp_path, "--out-root", tmp_path / "eval", "--split", "test")
        out[name] = tmp_path / "eval" / name / TUPLES / "test"
    six = pd.read_csv(out["planted__six_class"] / "predictions.csv", dtype={"scene": str, "tuple_name": str})
    multi = pd.read_csv(out["planted__multilabel"] / "predictions.csv", dtype={"scene": str, "tuple_name": str})
    # 1. the same pairs, held out in the same rounds
    keys = ["scene", "tuple_name", "view_i", "view_j", "fold"]
    assert six[keys].equals(multi[keys]) and len(multi) == len(errors) - 10
    folds = {name: pd.read_csv(path / "folds.csv") for name, path in out.items()}
    assert folds["planted__six_class"].scenes.tolist() == folds["planted__multilabel"].scenes.tolist() == ["s0", "s1", "s2", "s3"]
    # 2. one rotation + matches pair: flags from the error table, four targets, an ambiguous six-class label
    e = errors.set_index("tuple_name")
    wrong = pd.DataFrame({"match": e.match_outlier_frac > 0.5, "depth": e[["depth_abs_rel_i", "depth_abs_rel_j"]].max(axis=1) > 0.05,
                          "translation": e.translation_direction_error_deg > 5, "rotation": e.rotation_error_deg > 2})
    labelled = e.match_outlier_frac.notna()
    mixed = wrong.index[labelled & wrong.match & wrong.rotation & ~wrong.depth & ~wrong.translation]
    assert len(mixed) > 0
    row = multi.set_index("tuple_name").loc[mixed[0]]
    assert [int(row[f"target_{f}"]) for f in FAULT_TARGETS] == [1, 0, 0, 1]
    assert [int(row[f"flag_{f}"]) for f in FAULT_TARGETS] == [int(row[f"p_{f}"] >= 0.5) for f in FAULT_TARGETS]
    assert all(0 <= row[f"p_{f}"] <= 1 for f in FAULT_TARGETS)
    assert CLASSES[int(six.set_index("tuple_name").loc[mixed[0]].label)] == "ambiguous"
    targets, flags = (multi[[f"{kind}_{f}" for f in FAULT_TARGETS]].to_numpy() for kind in ("target", "flag"))
    assert (targets == flags).all(1)[multi.tuple_name.isin(mixed).to_numpy()].mean() > 0.7
    assert (collapse_to_six_classes(targets) == six.label.to_numpy()).all()
    # 3. per-fault table: support from the error table, the four scores, the macro row
    summary = pd.read_csv(out["planted__multilabel"] / "fault_summary.csv").set_index("fault")
    assert summary.index.tolist() == FAULT_TARGETS + [MACRO_AVERAGE] and (summary.pairs == int(labelled.sum())).all()
    assert summary.loc[FAULT_TARGETS, "positive_support"].astype(int).tolist() == [int(wrong.loc[labelled, f].sum()) for f in FAULT_TARGETS]
    assert np.isfinite(summary.loc[FAULT_TARGETS, ["precision", "recall", "f1", "average_precision"]].to_numpy()).all()
    assert np.isclose(summary.loc[MACRO_AVERAGE, "f1"], summary.loc[FAULT_TARGETS, "f1"].mean()) and summary.loc[MACRO_AVERAGE, "f1"] > 0.85
    assert (summary.loc[FAULT_TARGETS, "decision_threshold"] == 0.5).all()
    # 4. each run sits in its own folder and names its variant, target order, thresholds and input blocks
    run = tmp_path / "runs" / "planted__multilabel" / TUPLES
    assert sorted(p.name for p in run.iterdir()) == [f"fold_{k}__test_s{k}" for k in range(4)]
    blocks = {"evidence": len(FEATURE_SETS["evidence"])}
    trained = json.loads((run / "fold_0__test_s0" / "train_summary.json").read_text())
    scored = json.loads((out["planted__multilabel"] / "meta.json").read_text())
    for info in (trained, scored):
        assert info["diagnoser"] == MULTILABEL_MLP and info["targets"] == FAULT_TARGETS
        assert info["decision_thresholds"] == FLAG_AT_HALF["decision_thresholds"]
    assert trained["input_blocks"] == blocks and scored["input_blocks"] == {"inputs": EVIDENCE_ONLY, **blocks}
    assert "best_val_fault_macro_f1" in trained and "f1_rotation" in folds["planted__multilabel"].columns
    # 5. the six-class run keeps its tables; the flags rebuilt as six classes get the same kind of table
    assert {"label", "prediction", "p_clean", "p_ambiguous"} <= set(six.columns)
    old = json.loads((tmp_path / "runs" / "planted__six_class" / TUPLES / "fold_0__test_s0" / "train_summary.json").read_text())
    assert old["diagnoser"] == SIX_CLASS_MLP and old["classes"] == CLASSES and "best_val_macro_f1" in old
    for path in (out["planted__six_class"] / "summary.csv", out["planted__multilabel"] / "six_class_from_flags__summary.csv"):
        table = pd.read_csv(path)
        assert table.model.tolist()[1] == "always_predict_most_common_class" and table.pairs[0] == len(multi)
        assert {"macro_f1", "balanced_accuracy", "accuracy"} <= set(table.columns)
    assert (out["planted__six_class"] / "confusion_matrix.csv").exists()
    assert (out["planted__multilabel"] / "six_class_from_flags__confusion_matrix.csv").exists()


# New - 2026-11-20: the rotation check as a second evidence table; its gap follows the true error and a third of the fits are missing
def _normals_table(errors: pd.DataFrame, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(errors)
    gap = np.abs(errors.rotation_error_deg.to_numpy() + 0.2 * rng.normal(size=n))
    fit = np.where(rng.random(n) < 0.67, gap, np.nan)
    return errors[KEYS + ["n_views"]].assign(
        valid_normals=1, normals_matched=np.where(np.isfinite(fit), 2, 1), normals_modes_i=rng.integers(1, 5, n),
        normals_modes_j=rng.integers(1, 5, n), normals_gap_max_deg=0.9 * gap, normals_gap_main_deg=0.8 * gap,
        normals_rotation_gap_deg=fit, normals_fit_residual_deg=np.where(np.isfinite(fit), 0.3, np.nan),
        normals_support_frac=rng.random(n))


def _write_tables(root, errors, evidence, normals) -> None:
    for parts, table in {("errors_table", TUPLES): errors, ("evidence_table", "backbone", TUPLES): evidence,
                         ("normals_table", "backbone", TUPLES): normals}.items():
        root.joinpath(*parts).mkdir(parents=True)
        table.to_csv(root.joinpath(*parts, "pairs.csv"), index=False)


# New - 2026-11-20
def test_several_evidence_tables_are_joined_on_the_pair_keys(tmp_path):
    errors, evidence = _tables(n_per_scene=50)
    normals = _normals_table(errors)
    _write_tables(tmp_path / "all", errors, evidence, normals)
    roots = [str(tmp_path / "all")]
    one = load_joined(roots, roots, "errors_table", "evidence_table", [TUPLES])
    two = load_joined(roots, roots, "errors_table", ["evidence_table", "normals_table"], [TUPLES])
    assert len(one) == len(two) == len(errors) and not set(NormalsBlock.RAW) & set(one.columns)
    assert set(NormalsBlock.RAW) <= set(two.columns) and two[list(one.columns)].equals(one)
    back = two.set_index("tuple_name").normals_gap_max_deg.reindex(normals.tuple_name).to_numpy()
    assert np.allclose(back, normals.normals_gap_max_deg.to_numpy())
    _write_tables(tmp_path / "short", errors, evidence, normals.iloc[5:])
    with pytest.raises(AssertionError, match="not in the second"):
        load_joined([str(tmp_path / "short")], [str(tmp_path / "short")], "errors_table", ["evidence_table", "normals_table"], [TUPLES])


# New - 2026-11-20
def test_normals_block_is_appended_after_the_evidence_block_and_flags_a_missing_fit(tmp_path):
    errors, evidence = _tables(n_per_scene=200)
    _write_tables(tmp_path, errors, evidence, _normals_table(errors))
    df = load_joined([str(tmp_path)], [str(tmp_path)], "errors_table", ["evidence_table", "normals_table"], [TUPLES])
    cfg = _multilabel(inputs=EVIDENCE_AND_NORMALS, max_epochs=3)
    data, plain = prepare_fold(df, cfg, 0), prepare_fold(df, _multilabel(), 0)
    n_evidence, names = len(FEATURE_SETS["evidence"]), NormalsBlock.FEATURES
    assert data.inputs.name == EVIDENCE_AND_NORMALS and data.inputs.layout() == {"evidence": n_evidence, "normals": len(names)}
    X = data.X["train"]
    assert tuple(X.shape) == (len(plain.X["train"]), n_evidence + len(names)) and torch.equal(X[:, :n_evidence], plain.X["train"])
    rows = data.rows["train"].merge(df[KEYS + ["normals_rotation_gap_deg"]], on=KEYS, validate="one_to_one")
    missing = torch.from_numpy(rows.normals_rotation_gap_deg.isna().to_numpy())
    available, gap = X[:, n_evidence + names.index("normals_fit_available")], X[:, n_evidence + names.index("normals_rotation_gap_deg")]
    assert 0.2 < missing.float().mean() < 0.5 and (gap[missing] == 0).all() and (gap[~missing] != 0).any()
    assert (available[missing] < 0).all() and (available[~missing] > 0).all()
    model, _, summary = train_fold(cfg, data, 0, "cpu")
    assert model.n_features == n_evidence + len(names)
    path = str(tmp_path / "fold_0__test_s0" / "checkpoint.pt")
    save_checkpoint(path, model, cfg, data, 0, summary, run_metadata("config.json", {"a": 1}, 0))
    _, _, th, ck = load_checkpoint(path, "cpu")
    restored = checkpoint_inputs(ck)
    assert restored.layout() == data.inputs.layout() and [b["block"] for b in ck["inputs"]["blocks"]] == ["evidence", "normals"]
    Xt, _, _ = target_arrays(df[df.scene.isin(ck["scenes"]["test"])], th, restored, checkpoint_diagnoser(ck))
    assert torch.equal(Xt, data.X["test"])
    with pytest.raises(ValueError, match="normals"):
        prepare_fold(df.drop(columns=NormalsBlock.RAW), cfg, 0)


# New - 2026-11-20
def test_entry_points_read_two_evidence_tables(tmp_path):
    errors, evidence = _tables(n_per_scene=150)
    _write_tables(tmp_path / "tables", errors, evidence, _normals_table(errors))
    config = dataclasses.asdict(_multilabel(errors="errors_table", evidence=["evidence_table", "normals_table"],
                                            inputs=EVIDENCE_AND_NORMALS, max_epochs=5, patience=5))
    (tmp_path / "planted__normals.json").write_text(json.dumps(config))
    common = ["--config", tmp_path / "planted__normals.json", "--tuples", f"{TUPLES}.json", "--errors-roots", tmp_path / "tables",
              "--evidence-roots", tmp_path / "tables", "--device", "cpu"]
    _run("train_diagnoser.py", *common, "--out-root", tmp_path / "runs", "--fold", 0, 1, 2, 3)
    _run("eval_diagnoser.py", *common, "--run-root", tmp_path / "runs", "--out-root", tmp_path / "eval", "--split", "test")
    out = tmp_path / "eval" / "planted__normals" / TUPLES / "test"
    blocks = {"evidence": len(FEATURE_SETS["evidence"]), "normals": len(NormalsBlock.FEATURES)}
    assert json.loads((out / "meta.json").read_text())["input_blocks"] == {"inputs": EVIDENCE_AND_NORMALS, **blocks}
    summary = pd.read_csv(out / "fault_summary.csv").set_index("fault")
    assert summary.index.tolist() == FAULT_TARGETS + [MACRO_AVERAGE] and (summary.pairs == len(errors) - 10).all()
