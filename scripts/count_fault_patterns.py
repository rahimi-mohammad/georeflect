from __future__ import annotations

import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd

from georeflect.data.locate import config_name
from georeflect.diagnosis_analysis import VARIABLES
from georeflect.runmeta import run_metadata
from georeflect.trained_correctors.inputs import PAIR_KEYS, VIEW_ROW_KEYS
from make_main_table import load_run

RUN = "reference_trained"
TUPLE_KEYS = [k for k in VIEW_ROW_KEYS if k != "view"]


# New - 2026-12-05: VGGT's error of every variable for every labeled pair; the depth error of a pair is the larger one of its two images
def pair_errors(tables: dict) -> pd.DataFrame:
    pairs = None
    for v in ("match", "rotation", "translation"):
        t = tables[v][PAIR_KEYS].assign(**{v: tables[v].error_before.to_numpy(float)})
        assert not t.duplicated(PAIR_KEYS).any(), f"the {v} table has repeated pairs"
        pairs = t if pairs is None else pairs.merge(t, on=PAIR_KEYS, how="inner", validate="one_to_one")
    views = tables["depth"][VIEW_ROW_KEYS].assign(depth=tables["depth"].error_before.to_numpy(float))
    assert not views.duplicated(VIEW_ROW_KEYS).any(), "the depth table has repeated images"
    for side in "ij":
        pairs = pairs.merge(views.rename(columns={"view": f"view_{side}", "depth": f"depth_{side}"}),
                            on=TUPLE_KEYS + [f"view_{side}"], how="left", validate="many_to_one")
    pairs["depth"] = pairs[["depth_i", "depth_j"]].max(axis=1, skipna=False)
    measured = np.isfinite(pairs[VARIABLES].to_numpy(float)).all(1)
    return pairs.loc[measured, PAIR_KEYS + VARIABLES].reset_index(drop=True)


# New - 2026-12-05: the share of the labeled pairs for each of the 16 combinations of wrong variables
def fault_patterns(errors: pd.DataFrame, thresholds) -> pd.DataFrame:
    wrong = pd.DataFrame({v: errors[v].to_numpy(float) > thresholds.of(v) for v in VARIABLES})
    rows = []
    for combo in itertools.product([False, True], repeat=len(VARIABLES)):
        n = int((wrong.to_numpy() == np.array(combo)).all(1).sum())
        rows.append({**{v: str(c) for v, c in zip(VARIABLES, combo)}, "pairs": n, "frac": n / len(wrong)})
    table = pd.DataFrame(rows)
    assert table.pairs.sum() == len(errors), (table.pairs.sum(), len(errors))
    return table


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="a main-table config; its first-stage runs hold VGGT's error of every item")
    p.add_argument("--results-root", required=True)
    p.add_argument("--out-root", required=True)
    a = p.parse_args()
    with open(a.config) as f:
        cfg = json.load(f)
    name = config_name(a.config)
    os.makedirs(a.out_root, exist_ok=True)
    sources = {}
    for ds in cfg["datasets"]:
        # 1. errors of every labeled pair, 2. counts of every combination of wrong variables
        tables, thresholds, source = load_run(a.results_root, ds["runs"][RUN], ds["tuples"])
        table = fault_patterns(pair_errors(tables), thresholds)
        table.to_csv(os.path.join(a.out_root, f"fault_patterns__{name}__{ds['name']}.csv"), index=False)
        sources[ds["name"]] = source
        n = table[[v for v in VARIABLES]].eq("True").sum(1)
        print(json.dumps({"dataset": ds["name"], "pairs": int(table.pairs.sum()),
                          "no_fault_pct": round(100 * float(table.frac[n == 0].sum()), 2),
                          "two_or_more_wrong_pct": round(100 * float(table.frac[n >= 2].sum()), 2)}), flush=True)
    with open(os.path.join(a.out_root, f"fault_patterns__{name}__meta.json"), "w") as f:
        json.dump(run_metadata(a.config, {**cfg, "run": RUN, "sources": sources, "columns": VARIABLES + ["pairs", "frac"],
                                          "units": "frac is the fraction of the labeled pairs"}, None), f, indent=1)


if __name__ == "__main__":
    main()
