from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from georeflect.diagnosis_analysis import Thresholds
from georeflect.trained_correctors.inputs import PAIR_KEYS, VIEW_ROW_KEYS
from georeflect.trained_correctors.variants import EQUAL_WEIGHTS

NAN = float("nan")
NO_GATE, WITH_GATE = "none", "gate"
PAIR_VARIABLES = ["match", "rotation", "translation"]


def _frac(x: np.ndarray) -> float:
    return float(np.mean(x)) if len(x) else NAN


def _median(x: np.ndarray) -> float:
    return float(np.nanmedian(x)) if np.isfinite(x).any() else NAN


# New - 2026-11-21: one row per switch state; 'after' already holds the unedited error where the edit was not applied
def _states(variable: str, corrector: str, gate: str, on: np.ndarray, proposed: np.ndarray, before: np.ndarray,
            after: np.ndarray, cutoff: float, accepted: Optional[np.ndarray]) -> List[dict]:
    rows = []
    for state, m in (("on", on), ("off", ~on)):
        b, a = before[m], after[m]
        acc = accepted[m] if accepted is not None else None
        rows.append({"variable": variable, "corrector": corrector, "gate": gate, "switch": state, "rows": int(m.sum()),
                     "proposed_frac": _frac(proposed[m]), "accepted_frac": _frac(acc) if acc is not None else NAN,
                     "error_before_median": _median(b), "error_after_median": _median(a),
                     "better_frac": _frac(a < b), "worse_frac": _frac(a > b),
                     "fixed_frac": _frac(a <= cutoff) if state == "on" else NAN,
                     "broken_frac": _frac(a > cutoff) if state == "off" else NAN,
                     "worse_among_accepted": _frac((a > b)[acc]) if acc is not None and acc.any() else NAN})
    return rows


# New - 2026-11-21: a corrector's table as fixed, better, worse and broken shares, without and with its gate
def summarize_examples(df: pd.DataFrame, variable: str, corrector: str, cutoff: float) -> pd.DataFrame:
    on = df.label_on.to_numpy() == 1
    proposed = df.proposed.to_numpy(float)
    before, after = df.error_before.to_numpy(float), df.error_after.to_numpy(float)
    rows = _states(variable, corrector, NO_GATE, on, proposed, before, after, cutoff, None)
    if "accepted" in df.columns:
        accepted = df.accepted.to_numpy() == 1
        rows += _states(variable, corrector, WITH_GATE, on, proposed, before, np.where(accepted, after, before), cutoff, accepted)
    base = f"{EQUAL_WEIGHTS}__error_after"
    if base in df.columns:
        rows += _states(variable, EQUAL_WEIGHTS, NO_GATE, on, df[f"{EQUAL_WEIGHTS}__proposed"].to_numpy(float), before,
                        df[base].to_numpy(float), cutoff, None)
    return pd.DataFrame(rows)


def edited_rows(df: pd.DataFrame, gated: bool, switch: str = "label_on") -> np.ndarray:
    # New - 2026-11-22: the rows that end up edited: switched on, with a proposal, and accepted when the gate decides
    use = (df[switch].to_numpy() == 1) & (df.proposed.to_numpy() == 1)
    return use & (df.accepted.to_numpy() == 1) if gated else use


def _applied(df: pd.DataFrame, gated: bool, switch: str = "label_on") -> np.ndarray:
    # the error a row ends with when its corrector runs only where it is switched on, and its gate may veto
    return np.where(edited_rows(df, gated, switch), df.error_after.to_numpy(float), df.error_before.to_numpy(float))


# New - 2026-11-22: what a switch and a gate do to the rows whose variable is truly wrong and to those where it is truly correct
def summarize_pipeline(df: pd.DataFrame, variable: str, corrector: str, cutoff: float, switch: str) -> pd.DataFrame:
    wrong = df.label_on.to_numpy() == 1
    before = df.error_before.to_numpy(float)
    rows = []
    for gate, gated in ((NO_GATE, False), (WITH_GATE, True)):
        if gated and "accepted" not in df.columns:
            continue
        edited, after = edited_rows(df, gated, switch), _applied(df, gated, switch)
        rows.append({"variable": variable, "corrector": corrector, "gate": gate, "rows": int(len(df)), "wrong_rows": int(wrong.sum()),
                     "edited_frac": _frac(edited), "wrong_edited_frac": _frac(edited[wrong]), "correct_edited_frac": _frac(edited[~wrong]),
                     "wrong_fixed_frac": _frac(after[wrong] <= cutoff), "wrong_better_frac": _frac(after[wrong] < before[wrong]),
                     "wrong_worse_frac": _frac(after[wrong] > before[wrong]), "correct_broken_frac": _frac(after[~wrong] > cutoff),
                     "correct_worse_frac": _frac(after[~wrong] > before[~wrong]),
                     "edited_worse_frac": _frac((after > before)[edited]) if edited.any() else NAN,
                     "wrong_before_frac": _frac(~(before <= cutoff)), "wrong_after_frac": _frac(~(after <= cutoff))})
    return pd.DataFrame(rows)


# New - 2026-11-21: all four correctors together under the true labels: the share of pairs with no fault before and after
def chain_table(tables: Dict[str, pd.DataFrame], th: Thresholds, switch: str = "label_on") -> pd.DataFrame:
    assert set(tables) == set(PAIR_VARIABLES) | {"depth"}, f"the chain needs one table per variable, got {sorted(tables)}"
    views = tables["depth"]
    out = []
    for mode, gated, edited in (("unedited", False, False), ("correctors", False, True), ("correctors_and_gates", True, True)):
        if gated and not all("accepted" in t.columns for t in tables.values()):
            continue
        pairs = None
        for v in PAIR_VARIABLES:
            t = tables[v]
            col = pd.DataFrame({**{k: t[k] for k in PAIR_KEYS}, v: _applied(t, gated, switch) if edited else t.error_before.to_numpy(float)})
            pairs = col if pairs is None else pairs.merge(col, on=PAIR_KEYS, how="inner", validate="one_to_one")
        depth = pd.DataFrame({**{k: views[k] for k in VIEW_ROW_KEYS},
                              "depth": _applied(views, gated, switch) if edited else views.error_before.to_numpy(float)})
        for side in ("i", "j"):
            d = depth.rename(columns={"view": f"view_{side}", "depth": f"depth_{side}"})
            pairs = pairs.merge(d, on=["dataset", "scene", "n_views", "tuple_name", f"view_{side}"], how="left", validate="many_to_one")
        pairs["depth"] = pairs[["depth_i", "depth_j"]].max(axis=1, skipna=False)
        wrong = {v: pairs[v].to_numpy(float) > th.of(v) for v in PAIR_VARIABLES + ["depth"]}
        measured = np.isfinite(pairs[PAIR_VARIABLES + ["depth"]].to_numpy(float)).all(1)
        out.append({"mode": mode, "pairs": int(len(pairs)), "measured": int(measured.sum()),
                    "fault_free_frac": _frac(~np.any(np.stack(list(wrong.values())), 0)[measured]),
                    **{f"{v}_wrong_frac": _frac(w[measured]) for v, w in wrong.items()}})
    return pd.DataFrame(out)
