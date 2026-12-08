from __future__ import annotations

import dataclasses
import glob
import math
import os

import numpy as np
import pandas as pd
import pytest

from georeflect.diagnosis_analysis import Thresholds
from georeflect.trained_correctors.gate import (GateConfig, calibration_table, choose_threshold, cross_fit, gate_features,
                                                risk_coverage)
from georeflect.trained_correctors.tables import chain_table, summarize_examples

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = GateConfig(hidden=16, optimizer_params={"lr": 0.01, "weight_decay": 0.001}, epochs=300, calibration_scene_frac=0.25,
                 max_risk=0.1, min_accepted=20, min_fit_rows=50, seed=0)


# New - 2026-11-21: edits that reduce the error when feature a is positive, up to some noise; feature b says nothing
def _table(n: int = 900, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=n), rng.normal(size=n)
    helped = a + 0.3 * rng.normal(size=n) > 0
    fold = np.repeat(np.arange(3), n // 3)
    scene = np.array([f"scene_{f}_{k}" for f, k in zip(fold, rng.integers(0, 4, n))])
    return pd.DataFrame({"fold": fold, "scene": scene, "label_on": 1, "proposed": 1, "error_before": 3.0,
                         "error_after": np.where(helped, 1.0, 4.0), "gate_a": a, "gate_b": b})


# New - 2026-11-21
def test_config_is_checked():
    with pytest.raises(AssertionError):
        dataclasses.replace(CFG, max_risk=1.0)
    with pytest.raises(AssertionError):
        dataclasses.replace(CFG, calibration_scene_frac=0.0)
    shipped = glob.glob(os.path.join(REPO, "configs", "gates", "*.json"))
    assert shipped and all(GateConfig.from_json(f).hidden > 0 for f in shipped)


# New - 2026-11-21
def test_threshold_is_the_lowest_one_within_the_risk():
    score, worse = np.array([0.9, 0.8, 0.7, 0.6]), np.array([0.0, 0.0, 1.0, 0.0])
    # the share that got worse among the accepted is 0, 0, 1/3, 1/4 as the threshold goes down
    assert choose_threshold(score, worse, 0.34, 1) == 0.6 and choose_threshold(score, worse, 0.3, 1) == 0.6
    assert choose_threshold(score, worse, 0.1, 1) == 0.8 and choose_threshold(score, worse, 0.1, 3) == math.inf
    assert choose_threshold(np.array([0.8, 0.9, 0.8]), np.array([1.0, 0.0, 0.0]), 0.4, 1) == 0.8
    assert choose_threshold(np.array([0.8, 0.9, 0.8]), np.array([1.0, 0.0, 0.0]), 0.2, 1) == 0.9
    assert choose_threshold(np.zeros(0), np.zeros(0), 0.5, 1) == math.inf


# New - 2026-11-21
def test_cross_fitted_gate_separates_the_edits_that_help():
    df = _table()
    assert gate_features(df) == ["gate_a", "gate_b"]
    out, gates = cross_fit(df, CFG)
    assert len(gates) == 3 and (gates.fitted == 1).all() and (gates.parameters < 10_000).all() and np.isfinite(out.gate_score).all()
    assert (gates.calibration_scenes == 2).all() and (gates.fit_scenes == 6).all()
    helped = (out.error_after < out.error_before).to_numpy()
    assert out.gate_score[helped].mean() - out.gate_score[~helped].mean() > 0.4
    accepted = (out.accepted == 1).to_numpy()
    assert 0.2 < accepted.mean() < 0.7 and (~helped)[accepted].mean() < 0.2
    assert ((out.gate_score >= out.gate_threshold) == accepted).all() and (gates.calibration_risk <= CFG.max_risk).all()
    # rows without a proposal are never accepted and carry no score; rows with the label off are scored all the same
    df.loc[:9, "proposed"] = 0
    df.loc[10:19, "label_on"] = 0
    out, _ = cross_fit(df, CFG)
    assert out.gate_score[:10].isna().all() and (out.accepted[:10] == 0).all() and out.gate_score[10:20].notna().all()
    table, ece = calibration_table(out.gate_score[10:].to_numpy(), helped[10:].astype(float))
    assert ece < 0.1 and table.rows.sum() == len(df) - 10


# New - 2026-11-21
def test_too_few_rows_leave_the_gate_at_the_base_rate():
    df = _table(n=90)
    out, gates = cross_fit(df, CFG)
    assert (gates.fitted == 0).all() and (out.accepted == 0).all() and (gates.threshold == math.inf).all()
    assert out.groupby("fold").gate_score.nunique().max() == 1 and out.gate_score.between(0, 1).all()


# New - 2026-11-21
def test_calibration_table_and_risk_coverage():
    rng = np.random.default_rng(0)
    s = rng.uniform(size=20000)
    y = (rng.uniform(size=20000) < s).astype(float)
    table, ece = calibration_table(s, y)
    assert len(table) == 10 and table.rows.sum() == 20000 and ece < 0.03 and calibration_table(s, 1 - y)[1] > 0.2
    score, before, after = np.array([0.9, 0.8, 0.3, 0.2]), np.full(4, 3.0), np.array([1.0, 4.0, 1.0, 2.5])
    t = risk_coverage(score, before, after, 2.0, np.array([0.0, 0.5, 1.0])).set_index("threshold")
    assert t.loc[0.0, ["coverage", "risk", "fixed_frac", "better_frac", "worse_frac"]].tolist() == [1.0, 0.25, 0.5, 0.75, 0.25]
    assert t.loc[0.5, ["coverage", "risk", "fixed_frac", "better_frac", "worse_frac"]].tolist() == [0.5, 0.5, 0.25, 0.25, 0.25]
    assert t.loc[1.0, "coverage"] == 0 and math.isnan(t.loc[1.0, "risk"]) and t.loc[1.0, "fixed_frac"] == 0


def _pairs(before, after, label_on, accepted) -> pd.DataFrame:
    return pd.DataFrame({"dataset": "d", "scene": "s", "n_views": 2, "tuple_name": ["t0", "t1", "t2", "t3"], "view_i": 0, "view_j": 1,
                         "label_on": label_on, "proposed": 1, "error_before": before, "error_after": after, "accepted": accepted})


# New - 2026-11-21
def test_summary_and_chain_tables():
    rotation = _pairs([3.0, 3.0, 1.0, 1.0], [1.0, 1.5, 1.5, 2.5], [1, 1, 0, 0], [1, 0, 1, 1])
    s = summarize_examples(rotation, "rotation", "weighted_step", 2.0).set_index(["gate", "switch"])
    on, off, gated = s.loc[("none", "on")], s.loc[("none", "off")], s.loc[("gate", "on")]
    assert on.rows == 2 and on.fixed_frac == 1.0 and on.better_frac == 1.0 and on.worse_frac == 0.0 and math.isnan(on.broken_frac)
    assert off.rows == 2 and off.broken_frac == 0.5 and off.worse_frac == 1.0 and math.isnan(off.fixed_frac)
    assert gated.fixed_frac == 0.5 and gated.accepted_frac == 0.5 and gated.worse_among_accepted == 0.0
    assert s.loc[("gate", "off")].broken_frac == 0.5 and s.loc[("gate", "off")].worse_among_accepted == 1.0
    quiet = lambda value: _pairs([value] * 4, [value] * 4, [0] * 4, [0] * 4)  # noqa: E731
    views = pd.DataFrame({"dataset": "d", "scene": "s", "n_views": 2, "tuple_name": np.repeat(["t0", "t1", "t2", "t3"], 2),
                          "view": [0, 1] * 4, "label_on": [0, 0, 0, 0, 1, 0, 0, 0], "proposed": 1,
                          "error_before": [0.01, 0.01, 0.01, 0.01, 0.08, 0.01, 0.01, 0.01],
                          "error_after": [0.01, 0.01, 0.01, 0.01, 0.03, 0.01, 0.01, 0.01], "accepted": [0, 0, 0, 0, 1, 0, 0, 0]})
    chain = chain_table({"match": quiet(0.1), "rotation": rotation, "translation": quiet(1.0), "depth": views},
                        Thresholds("test", 0.05, 2.0, 5.0, 0.2)).set_index("mode")
    # unedited: two pairs have a wrong rotation and one a wrong depth; the gate keeps one rotation edit out
    assert chain.loc["unedited", "fault_free_frac"] == 0.25 and chain.loc["unedited", "rotation_wrong_frac"] == 0.5
    assert chain.loc["correctors", "fault_free_frac"] == 1.0 and chain.loc["correctors_and_gates", "fault_free_frac"] == 0.75
    assert chain.loc["unedited", "depth_wrong_frac"] == 0.25 and chain.loc["correctors_and_gates", "depth_wrong_frac"] == 0.0
    assert (chain.pairs == 4).all() and (chain.measured == 4).all()


# New - 2026-12-05: transfer: rows marked as fit rows alone fit and calibrate the gates; the other rows are only scored
def test_transfer_rows_get_the_gates_fit_on_the_fit_rows():
    df = _table()
    alone, gates_alone = cross_fit(df, CFG)
    foreign = _table(n=300, seed=1).assign(scene=lambda t: "foreign_" + t.scene, error_after=10.0)
    both = pd.concat([df.assign(fit_row=1), foreign.assign(fit_row=0)], ignore_index=True)
    out, gates = cross_fit(both, CFG, fit_column="fit_row")
    assert np.allclose(gates.threshold, gates_alone.threshold) and (gates.fit_scenes == gates_alone.fit_scenes).all()
    assert np.allclose(out.gate_score[: len(df)], alone.gate_score)
    assert out.gate_score[len(df):].notna().all()


# New - 2026-12-05
def test_scenes_of_another_dataset_are_dealt_out_once_each():
    from georeflect.diagnoser.data import deal_out_scenes, fold_of_dir
    dealt = deal_out_scenes(["t3", "t1", "t2", "t1"], [12, 0, 5])
    assert dealt == {0: ["t1"], 5: ["t2"], 12: ["t3"]}
    assert sorted(s for v in deal_out_scenes([f"s{i}" for i in range(30)], range(13)).values() for s in v) == sorted(f"s{i}" for i in range(30))
    assert fold_of_dir("/runs/cfg/tuples/fold_7/checkpoint.pt") == 7
    assert fold_of_dir("/runs/cfg/tuples/fold_12__test_relief_2/checkpoint.pt") == 12
