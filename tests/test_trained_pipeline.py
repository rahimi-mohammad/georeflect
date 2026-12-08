from __future__ import annotations

import dataclasses
import glob
import os

import numpy as np
import pandas as pd
import pytest
import torch
from test_trained_correctors import INJECTION, PARAMS, REPO, _config
from test_trained_gate import CFG as GATE
from test_trained_gate import _table
from test_trained_inputs import build_store

from georeflect.diagnosis_analysis import Thresholds
from georeflect.trained_correctors.gate import cross_fit
from georeflect.trained_correctors.pipeline import (FAULTS, FLAG, DiagnosisSpec, PipelineConfig, attach_diagnosis,
                                                    diagnosis_columns, diagnosis_quality, load_diagnosis, p_column, switch_rows,
                                                    view_diagnosis)
from georeflect.trained_correctors.tables import chain_table, summarize_pipeline
from georeflect.trained_correctors.training import (fold_dirname, initialize_from, load_checkpoint, make_corrector, propose_rows,
                                                    round_data, save_checkpoint, train_round)

SPEC = {"diagnoser": "four_flags", "view_reduction": "median", "view_flag_at": 0.5}
TUPLES = "synthetic_tuples"
KEYS = ["scene", "tuple_name", "view_i", "view_j"]


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    return build_store(str(tmp_path_factory.mktemp("inputs")))


# New - 2026-11-22: a diagnoser that is right but for one false alarm and one miss of the rotation
def _predictions(store) -> pd.DataFrame:
    p = store.pairs
    truth = {"match": p.match_outlier_frac > 0.2, "depth": np.maximum(p.depth_abs_rel_i, p.depth_abs_rel_j) > 0.05,
             "translation": p.translation_direction_error_deg > 5.0, "rotation": p.rotation_error_deg > 2.0}
    d = p[KEYS + ["n_views", "dataset"]].copy()
    for f in FAULTS:
        d[f"p_{f}"] = np.where(truth[f], 0.9, 0.1)
    alarm = ((p.scene == "clean") & (p.view_i == 0) & (p.view_j == 1)).to_numpy()
    miss = ((p.scene == "turned") & (p.view_i == 0) & (p.view_j == 1)).to_numpy()
    d.loc[alarm, "p_rotation"], d.loc[miss, "p_rotation"] = 0.8, 0.2
    for f in FAULTS:
        d[f"flag_{f}"] = (d[f"p_{f}"] >= 0.5).astype(int)
    return d


def _diagnosis(store, root) -> pd.DataFrame:
    folder = os.path.join(root, SPEC["diagnoser"], TUPLES, "test")
    os.makedirs(folder, exist_ok=True)
    _predictions(store).to_csv(os.path.join(folder, "predictions.csv"), index=False)
    return load_diagnosis([root], DiagnosisSpec.from_dict(SPEC), TUPLES)


def _second_stage(variable: str):
    return dataclasses.replace(_config(variable), corrector_params={**PARAMS[variable], "diagnosis_inputs": True}, injection={},
                               switch="diagnoser_flags", diagnosis=SPEC, init_from="first_stage")


# New - 2026-11-22
def test_configs_are_checked():
    with pytest.raises(AssertionError):
        PipelineConfig(gate="g", switch="diagnoser_flags", gate_inputs="evidence", diagnosis={})
    with pytest.raises(AssertionError):
        PipelineConfig(gate="g", switch="everywhere", gate_inputs="evidence_and_diagnosis", diagnosis={})
    with pytest.raises(AssertionError):
        PipelineConfig(gate="g", switch="sometimes", gate_inputs="evidence", diagnosis={})
    with pytest.raises(AssertionError):
        DiagnosisSpec.from_dict({**SPEC, "view_reduction": "mode"})
    with pytest.raises(AssertionError):
        dataclasses.replace(_second_stage("rotation"), diagnosis={})
    with pytest.raises(AssertionError):
        dataclasses.replace(_second_stage("rotation"), injection=INJECTION["rotation"])
    assert PipelineConfig(gate="g", switch="true_labels", gate_inputs="evidence", diagnosis={}).gate_reads_diagnosis() is False
    shipped = glob.glob(os.path.join(REPO, "configs", "pipelines", "*.json"))
    assert shipped
    for path in shipped:
        cfg = PipelineConfig.from_json(path)
        assert os.path.basename(path).startswith(f"{cfg.switch}__gate_reads_{cfg.gate_inputs}__gate_{cfg.gate}")
        assert os.path.exists(os.path.join(REPO, "configs", "gates", f"{cfg.gate}.json"))
        assert not cfg.diagnosis or os.path.exists(os.path.join(REPO, "configs", "diagnoser", f"{cfg.spec().diagnoser}.json"))


# New - 2026-11-22
def test_the_diagnosis_is_read_per_pair_and_reduced_per_view(store, tmp_path):
    d = _diagnosis(store, str(tmp_path))
    assert len(d) == len(store.pairs) and {p_column(f) for f in FAULTS} <= set(d.columns)
    with pytest.raises(AssertionError):
        load_diagnosis([str(tmp_path)], DiagnosisSpec.from_dict({**SPEC, "diagnoser": "missing"}), TUPLES)
    v = view_diagnosis(d, DiagnosisSpec.from_dict(SPEC)).set_index(["scene", "view"])
    # in 'deep' only view 2 is wrong, so every pair with view 2 is flagged and only view 2 has a high median
    assert v.loc[("deep", 2), p_column("depth")] == 0.9 and v.loc[("deep", 2), f"{FLAG}_depth"] == 1
    assert v.loc[("deep", 0), p_column("depth")] == 0.1 and v.loc[("deep", 0), f"{FLAG}_depth"] == 0
    assert int(v[f"{FLAG}_depth"].sum()) == 3 and v.loc[("turned", 1), p_column("pose")] > 0.5 > v.loc[("clean", 2), p_column("pose")]
    low = view_diagnosis(d, DiagnosisSpec.from_dict({**SPEC, "view_reduction": "mean"})).set_index(["scene", "view"])
    assert 0.1 < low.loc[("deep", 0), p_column("depth")] < 0.5


# New - 2026-11-22
def test_tables_take_the_diagnosis_and_a_switch(store, tmp_path):
    d = _diagnosis(store, str(tmp_path))
    spec = DiagnosisSpec.from_dict(SPEC)
    c = make_corrector(_config("rotation"), store)
    rows = propose_rows(c, store, torch.arange(len(store.pairs)), 16).assign(fold=0)
    rows = attach_diagnosis(rows, d, "rotation", spec)
    assert diagnosis_columns(rows) == [p_column(f) for f in FAULTS] and FLAG in rows.columns
    q = diagnosis_quality(rows)
    assert q["rows"] == 66 and q["recall"] == pytest.approx(8 / 9) and q["precision"] == pytest.approx(8 / 9)
    assert switch_rows(rows, "true_labels").sum() == 9 and switch_rows(rows, "diagnoser_flags").sum() == 9
    assert switch_rows(rows, "everywhere").sum() == 66 and (switch_rows(rows, "true_labels") != switch_rows(rows, "diagnoser_flags")).sum() == 2
    views = propose_rows(make_corrector(_config("depth"), store), store, torch.arange(len(store.views)), 8)
    views = attach_diagnosis(views, d, "depth", spec)
    assert int(views[FLAG].sum()) == 3 and (views[FLAG] == views.label_on).all() and len(diagnosis_columns(views)) == 3
    with pytest.raises(AssertionError):
        attach_diagnosis(views, d, "rotation", spec)
    with pytest.raises(AssertionError):
        switch_rows(views.drop(columns=FLAG), "diagnoser_flags")


# New - 2026-11-22
def test_pipeline_summary_counts_what_the_switch_and_the_gate_let_through():
    rows = pd.DataFrame({"label_on": [1, 1, 0, 0], "switch_on": [1, 0, 1, 0], "proposed": 1, "accepted": [1, 1, 0, 1],
                         "error_before": [3.0, 3.0, 1.0, 1.0], "error_after": [1.0, 1.0, 2.5, 2.5]})
    s = summarize_pipeline(rows, "rotation", "weighted_step", 2.0, "switch_on").set_index("gate")
    # without the gate: the flagged wrong row is fixed, the missed one stays, the false alarm is broken
    assert s.loc["none", ["edited_frac", "wrong_fixed_frac", "correct_broken_frac", "edited_worse_frac"]].tolist() == [0.5, 0.5, 0.5, 0.5]
    assert s.loc["none", ["wrong_before_frac", "wrong_after_frac"]].tolist() == [0.5, 0.5]
    # the gate vetoes the false alarm
    assert s.loc["gate", ["edited_frac", "wrong_fixed_frac", "correct_broken_frac", "edited_worse_frac"]].tolist() == [0.25, 0.5, 0.0, 0.0]
    assert s.loc["gate", "wrong_after_frac"] == 0.25 and s.loc["gate", "correct_edited_frac"] == 0.0


# New - 2026-11-22
def test_gates_follow_the_switch_and_may_read_the_diagnosis():
    df = _table()
    rng = np.random.default_rng(1)
    helped = (df.error_after < df.error_before).to_numpy()
    df["diagnosis_p_rotation"] = np.where(helped, 0.8, 0.2) + 0.05 * rng.normal(size=len(df))
    df["gate_a"] = rng.normal(size=len(df))
    df["switch_on"] = (np.arange(len(df)) % 2 == 0).astype(int)
    blind, _ = cross_fit(df, GATE, "switch_on")
    informed, gates = cross_fit(df, GATE, "switch_on", ["diagnosis_p_rotation"])
    assert gates.attrs["features"] == ["gate_a", "gate_b", "diagnosis_p_rotation"] and (gates.fit_rows < 300).all()
    gap = lambda t: t.gate_score[helped].mean() - t.gate_score[~helped].mean()  # noqa: E731
    assert gap(informed) > 0.6 > 0.2 > abs(gap(blind))
    with pytest.raises(AssertionError):
        cross_fit(df, GATE, "switch_on", ["diagnosis_p_depth"])
    quiet = pd.DataFrame({"dataset": "d", "scene": "s", "n_views": 2, "tuple_name": ["t0", "t1"], "view_i": 0, "view_j": 1, "label_on": 0,
                          "switch_on": 0, "proposed": 1, "accepted": 1, "error_before": 0.1, "error_after": 0.1})
    rotation = quiet.assign(label_on=[1, 1], switch_on=[1, 0], error_before=3.0, error_after=1.0)
    views = pd.DataFrame({"dataset": "d", "scene": "s", "n_views": 2, "tuple_name": ["t0", "t0", "t1", "t1"], "view": [0, 1, 0, 1],
                          "label_on": 0, "switch_on": 0, "proposed": 1, "accepted": 1, "error_before": 0.01, "error_after": 0.01})
    chain = chain_table({"match": quiet, "rotation": rotation, "translation": quiet, "depth": views}, Thresholds("t", 0.05, 2.0, 5.0, 0.2),
                        "switch_on").set_index("mode")
    assert chain.loc["unedited", "fault_free_frac"] == 0.0 and chain.loc["correctors", "fault_free_frac"] == 0.5


# New - 2026-11-22
def test_the_store_and_the_correctors_carry_the_diagnosis(store, tmp_path):
    d = _diagnosis(store, str(tmp_path))
    spec = DiagnosisSpec.from_dict(SPEC)
    torch.manual_seed(0)
    first = {v: make_corrector(_config(v), store) for v in ("rotation", "depth")}
    before = {"rotation": propose_rows(first["rotation"], store, torch.arange(len(store.pairs)), 16),
              "depth": propose_rows(first["depth"], store, torch.arange(len(store.views)), 8)}
    with pytest.raises(AssertionError):
        propose_rows(make_corrector(_second_stage("rotation"), store), store, torch.arange(4), 4)
    store.attach_diagnosis(d, spec)
    assert store.has_diagnosis and tuple(store.pair_diagnosis.shape) == (66, 4) and tuple(store.view_diagnosis.shape) == (44, 3)
    assert int(store.pairs[f"{FLAG}_rotation"].sum()) == 9 and int(store.views[f"{FLAG}_depth"].sum()) == 3
    b = store.pair_batch(torch.arange(6), None, None)
    assert b.diagnosis.shape == (6, 4) and b.diagnosis[0].tolist() == pytest.approx([0.1, 0.1, 0.1, 0.8])
    assert store.view_batch(torch.arange(4)).diagnosis.shape == (4, 3)
    for v, level_rows in (("rotation", len(store.pairs)), ("depth", len(store.views))):
        cfg = _second_stage(v)
        second = make_corrector(cfg, store)
        # 1. switched on where the diagnoser flags, 2. grown from the first-stage weights it behaves as before
        flagged = second.switched(store, "diagnoser_flags")
        assert flagged.sum() == (9 if v == "rotation" else 3)
        data = round_data(store, second, cfg, 0)
        table = store.pairs if v == "rotation" else store.views
        assert len(data.natural["train"]) > 0 and flagged[data.natural["train"].numpy()].all()
        assert not table.scene.iloc[data.natural["train"].numpy()].isin(data.scenes["val"] + data.scenes["test"]).any()
        grown = second.load_grown(first[v].state_dict())
        assert grown == (["net.embed.weight"] if v == "rotation" else ["net.enc1.0.0.weight"])
        after = propose_rows(second, store, torch.arange(level_rows), 16 if v == "rotation" else 8)
        assert np.allclose(after.error_after, before[v].error_after, atol=1e-4)
    assert not (store.pairs[f"{FLAG}_rotation"].to_numpy() == (store.pairs.rotation_error_deg > 2.0).to_numpy()).all()


# New - 2026-11-22
def test_a_second_stage_round_starts_from_the_first_stage_checkpoint_and_trains(store, tmp_path):
    spec = DiagnosisSpec.from_dict(SPEC)
    if not store.has_diagnosis:
        store.attach_diagnosis(_diagnosis(store, str(tmp_path)), spec)
    torch.manual_seed(0)
    cfg1, cfg2 = _config("rotation"), dataclasses.replace(_second_stage("rotation"), max_epochs=2)
    c1 = make_corrector(cfg1, store)
    data1 = round_data(store, c1, cfg1, 0)
    path = os.path.join(str(tmp_path), "runs", "first_stage", TUPLES, fold_dirname(0, data1.scenes), "checkpoint.pt")
    save_checkpoint(path, c1, cfg1, data1.scenes, 0, {"best_val_loss": 0.5}, {"note": "test"})
    c2 = make_corrector(cfg2, store)
    data2 = round_data(store, c2, cfg2, 0)
    assert data2.scenes == data1.scenes
    start = initialize_from(c2, [os.path.join(str(tmp_path), "runs")], cfg2.init_from, TUPLES, 0, data2.scenes, "cpu")
    assert start["init_grown"] == ["net.embed.weight"] and start["init_best_val_loss"] == 0.5 and start["init_from"] == "first_stage"
    a = propose_rows(c1, store, data1.test, 8)
    b = propose_rows(c2, store, data2.test, 8)
    assert np.allclose(a.error_after, b.error_after, atol=1e-4)
    with pytest.raises(AssertionError):
        initialize_from(c2, [os.path.join(str(tmp_path), "runs")], "no_such_config", TUPLES, 0, data2.scenes, "cpu")
    history, summary = train_round(store, cfg2, c2, data2, 0)
    assert len(history) == 2 and np.isfinite(history.to_numpy()).all() and summary["rows"]["train_pool"] > 0
    assert float(c2.net.embed.weight[:, -4:].abs().sum()) > 0


# New - 2026-11-22: the other three correctors go through the same second stage: start, train, save, reload, score
@pytest.mark.parametrize("variable", ["match", "translation", "depth"])
def test_every_second_stage_corrector_trains_and_reloads(store, tmp_path, variable):
    if not store.has_diagnosis:
        store.attach_diagnosis(_diagnosis(store, str(tmp_path)), DiagnosisSpec.from_dict(SPEC))
    torch.manual_seed(0)
    cfg1, cfg2 = _config(variable), dataclasses.replace(_second_stage(variable), max_epochs=2)
    c1 = make_corrector(cfg1, store)
    data1 = round_data(store, c1, cfg1, 0)
    runs = os.path.join(str(tmp_path), "runs")
    save_checkpoint(os.path.join(runs, "first_stage", TUPLES, fold_dirname(0, data1.scenes), "checkpoint.pt"), c1, cfg1, data1.scenes, 0,
                    {"best_val_loss": 0.5}, {"note": "test"})
    c2 = make_corrector(cfg2, store)
    data2 = round_data(store, c2, cfg2, 0)
    start = initialize_from(c2, [runs], cfg2.init_from, TUPLES, 0, data2.scenes, "cpu")
    assert len(start["init_grown"]) == 1
    history, summary = train_round(store, cfg2, c2, data2, 0)
    assert len(history) == 2 and np.isfinite(history.to_numpy()).all()
    path = os.path.join(runs, "second_stage", TUPLES, fold_dirname(0, data2.scenes), "checkpoint.pt")
    save_checkpoint(path, c2, cfg2, data2.scenes, 0, summary, {"note": "test"})
    loaded, ck = load_checkpoint(path, "cpu")
    assert loaded.reads_diagnosis and ck["config"]["switch"] == "diagnoser_flags" and ck["config"]["init_from"] == "first_stage"
    a, b = propose_rows(c2, store, data2.test, 8), propose_rows(loaded, store, data2.test, 8)
    assert len(b) == len(data2.test) and np.allclose(a.error_after, b.error_after, atol=1e-6, equal_nan=True)
