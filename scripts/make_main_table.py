from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np
import pandas as pd

from georeflect.data.locate import TEXT_COLUMNS, config_name, find_files
from georeflect.diagnosis_analysis import THRESHOLD_KINDS, VARIABLES, Thresholds
from georeflect.registry import Registry
from georeflect.runmeta import run_metadata
from georeflect.trained_correctors.pipeline import p_column
from georeflect.trained_correctors.tables import chain_table

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SWITCH = "main_table_switch"
UNEDITED, CORRECTORS, GATED = "unedited", "correctors", "correctors_and_gates"
COLUMNS = ["fault_free_frac", "match_wrong_frac", "rotation_wrong_frac", "translation_wrong_frac", "depth_wrong_frac"]
ROW_KEYS = {"name", "label", "group", "run", "rule", "rule_params"}
CUT_COLUMNS = ["variable", "fold", "test_name", "cut"]
Tables = Dict[str, pd.DataFrame]


# New - 2026-12-04: which rows of each corrector's table get the edit, and which row of chain_table reports the result
@dataclass(frozen=True)
class Selection:
    switch: Dict[str, np.ndarray]
    mode: str
    cuts: pd.DataFrame


def _none(tables: Tables) -> Dict[str, np.ndarray]:
    return {v: np.zeros(len(t), int) for v, t in tables.items()}


def _no_cuts() -> pd.DataFrame:
    return pd.DataFrame(columns=CUT_COLUMNS)


def _edited_error(t: pd.DataFrame, on: np.ndarray) -> np.ndarray:
    return np.where(on & (t.proposed.to_numpy() == 1), t.error_after.to_numpy(float), t.error_before.to_numpy(float))


def _probability(t: pd.DataFrame, variable: str) -> np.ndarray:
    col = p_column(variable)
    assert col in t.columns, f"the {variable} table has no '{col}'; use a pipeline run that attached a diagnosis"
    return t[col].to_numpy(float)


RULES: Registry[Callable[[Tables, Thresholds, dict, np.ndarray], Selection]] = Registry("selection rule")


@RULES.register("unedited")
def unedited(tables: Tables, th: Thresholds, params: dict, grid: np.ndarray) -> Selection:
    return Selection(_none(tables), UNEDITED, _no_cuts())


@RULES.register("true_labels")
def true_labels(tables: Tables, th: Thresholds, params: dict, grid: np.ndarray) -> Selection:
    return Selection({v: (t.label_on.to_numpy() == 1).astype(int) for v, t in tables.items()}, CORRECTORS, _no_cuts())


@RULES.register("gates")
def gates(tables: Tables, th: Thresholds, params: dict, grid: np.ndarray) -> Selection:
    return Selection({v: np.ones(len(t), int) for v, t in tables.items()}, GATED, _no_cuts())


# variables that 'cut' does not name are never edited
@RULES.register("fixed_cut")
def fixed_cut(tables: Tables, th: Thresholds, params: dict, grid: np.ndarray) -> Selection:
    cut = params["cut"]
    assert set(cut) <= set(tables), f"cuts for unknown variables {sorted(set(cut) - set(tables))}"
    switch = _none(tables)
    for v, c in cut.items():
        switch[v] = (_probability(tables[v], v) >= float(c)).astype(int)
    return Selection(switch, CORRECTORS, _no_cuts())


# per round and variable: the cut that leaves the fewest wrong items on the held-out rows of the other rounds; ties go to the highest cut
@RULES.register("chosen_cut")
def chosen_cut(tables: Tables, th: Thresholds, params: dict, grid: np.ndarray) -> Selection:
    switch, cuts = _none(tables), []
    for v, t in tables.items():
        p, fold = _probability(t, v), t.fold.to_numpy()
        assert len(set(fold)) > 1, f"the {v} table holds one round; a cut is chosen on the other rounds"
        wrong = np.stack([~(_edited_error(t, p >= c) <= th.of(v)) for c in grid])
        for f in sorted(set(fold)):
            test = fold == f
            rate = wrong[:, ~test].mean(1)
            best = len(grid) - 1 - int(np.argmin(rate[::-1]))
            switch[v][test] = (p[test] >= grid[best]).astype(int)
            cuts.append({"variable": v, "fold": int(f), "test_name": str(t.test_name.to_numpy()[test][0]), "cut": float(grid[best])})
    return Selection(switch, CORRECTORS, pd.DataFrame(cuts))


# 1. the per-row tables that scripts/fit_gates.py wrote for one pipeline config and tuple set, one per corrector
def load_run(results_root: str, run: dict, tuples: str) -> tuple:
    assert set(run) == {"kaggle_output", "pipeline"}, f"run keys {sorted(run)}"
    root = os.path.join(results_root, run["kaggle_output"])
    metas = find_files([root], "corrector_gates", run["pipeline"], tuples, "meta.json")
    assert len(metas) == 1, (f"expected one 'corrector_gates/{run['pipeline']}/{tuples}/meta.json' under {root}, found {metas}; "
                             "download the output of the Kaggle job, or run scripts/fit_gates.py for this pipeline config")
    with open(metas[0]) as f:
        meta = json.load(f)
    tables, thresholds = {}, None
    for cname in meta["config"]["corrector_configs"]:
        with open(os.path.join(REPO, "configs", "trained_correctors", f"{cname}.json")) as f:
            ccfg = json.load(f)
        th = THRESHOLD_KINDS[ccfg["thresholds"]["kind"]](None, ccfg["thresholds"])
        assert thresholds is None or thresholds.values() == th.values(), "the corrector configs use different cutoffs"
        thresholds = th
        path = os.path.join(os.path.dirname(metas[0]), cname, "examples.csv")
        tables[ccfg["variable"]] = pd.read_csv(path, dtype=TEXT_COLUMNS)
    assert set(tables) == set(VARIABLES), f"{metas[0]} lists correctors for {sorted(tables)}, need {VARIABLES}"
    return tables, thresholds, {"meta": os.path.relpath(metas[0], REPO), "code_revision": meta["code_revision"], "date": meta["date"]}


def grid_of(spec: dict) -> np.ndarray:
    assert set(spec) == {"start", "stop", "step"}, spec
    return np.round(np.arange(spec["start"], spec["stop"] + spec["step"] / 2, spec["step"]), 6)


def latex_rows(table: pd.DataFrame, datasets: List[str]) -> str:
    lines = []
    for label, g in table.groupby("label", sort=False):
        g = g.set_index("dataset")
        cells = [f"{100 * g.loc[d, c]:.1f}" for d in datasets for c in COLUMNS]
        lines.append(" & ".join([label] + cells) + r" \\")
    return "\n".join(lines) + "\n"


# New - 2026-12-04: the main table of the final report, recomputed from the stored per-row results of the pipeline runs
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--results-root", required=True,
                   help="holds one folder per Kaggle job output; each is searched for corrector_gates/<pipeline config>/<tuples>/")
    p.add_argument("--out-root", required=True)
    a = p.parse_args()
    with open(a.config) as f:
        cfg = json.load(f)
    assert set(cfg) == {"cut_grid", "datasets", "rows"}, f"config {a.config}: keys {sorted(cfg)}"
    name, grid = config_name(a.config), grid_of(cfg["cut_grid"])
    print(json.dumps({"main_table": name, "cut_grid": [float(c) for c in grid]}), flush=True)
    rows, cuts, sources = [], [], {}
    for ds in cfg["datasets"]:
        runs = {k: load_run(a.results_root, r, ds["tuples"]) for k, r in ds["runs"].items()}
        sources[ds["name"]] = {k: r[2] for k, r in runs.items()}
        for row in cfg["rows"]:
            assert set(row) == ROW_KEYS, f"row {row.get('name')}: keys {sorted(row)} != expected {sorted(ROW_KEYS)}"
            tables, th, _ = runs[row["run"]]
            # 2. the rows each corrector edits, 3. the four edits combined per pair
            sel = RULES[row["rule"]](tables, th, row["rule_params"], grid)
            chain = chain_table({v: t.assign(**{SWITCH: sel.switch[v]}) for v, t in tables.items()}, th, SWITCH)
            assert sel.mode in set(chain["mode"]), f"rule '{row['rule']}' needs gates, and the run '{row['run']}' has no 'accepted' column"
            r = chain[chain["mode"] == sel.mode].iloc[0]
            rows.append({"dataset": ds["name"], "row": row["name"], "label": row["label"], "group": row["group"], "run": row["run"],
                         "rule": row["rule"], "pairs": int(r.pairs), "measured": int(r.measured), **{c: float(r[c]) for c in COLUMNS}})
            cuts.append(sel.cuts.assign(dataset=ds["name"], row=row["name"]))
    table = pd.DataFrame(rows)
    # 4. the table as fractions, the chosen cuts per round, and the LaTeX rows in percent
    os.makedirs(a.out_root, exist_ok=True)
    base = os.path.join(a.out_root, f"main_table__{name}")
    table.to_csv(f"{base}.csv", index=False)
    chosen = [c for c in cuts if len(c)]
    chosen = pd.concat(chosen, ignore_index=True) if chosen else _no_cuts().assign(dataset=[], row=[])
    chosen[["dataset", "row"] + CUT_COLUMNS].to_csv(f"{base}__chosen_cuts.csv", index=False)
    datasets = [ds["name"] for ds in cfg["datasets"]]
    for group, g in table.groupby("group", sort=False):
        with open(f"{base}__rows__{group}.tex", "w") as f:
            f.write(latex_rows(g, datasets))
    with open(f"{base}__meta.json", "w") as f:
        json.dump(run_metadata(a.config, {**cfg, "sources": sources, "columns": COLUMNS,
                                          "units": "the CSV holds fractions of the labelled pairs; the LaTeX rows hold percentages"}, None), f, indent=1)
    shown = table.assign(**{c: 100 * table[c] for c in COLUMNS})
    print(shown[["dataset", "label", "pairs", "measured"] + COLUMNS].to_string(index=False, float_format=lambda x: f"{x:.1f}"), flush=True)


if __name__ == "__main__":
    main()
