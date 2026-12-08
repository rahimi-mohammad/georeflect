from __future__ import annotations

import itertools
import json
import os
from dataclasses import dataclass, fields
from typing import Callable, Dict, List, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from georeflect.data.locate import find_files
from georeflect.registry import Registry

KEYS = ["scene", "tuple_name", "view_i", "view_j"]
VARIABLES = ["depth", "rotation", "translation", "match"]
ERRORS = {"depth": "depth_abs_rel_max", "rotation": "rotation_error_deg",
          "translation": "translation_direction_error_deg", "match": "match_outlier_frac"}


# New - 2026-11-10
@dataclass(frozen=True)
class Thresholds:
    label: str
    depth_abs_rel: float
    rotation_deg: float
    translation_direction_deg: float
    match_outlier_frac: float

    def name(self) -> str:
        return self.label

    def of(self, variable: str) -> float:
        return {"depth": self.depth_abs_rel, "rotation": self.rotation_deg,
                "translation": self.translation_direction_deg, "match": self.match_outlier_frac}[variable]

    def values(self) -> dict:
        return {v: float(self.of(v)) for v in VARIABLES}


def _absolute(df: pd.DataFrame, spec: dict) -> Thresholds:
    v = {k: spec[k] for k in ("depth_abs_rel", "rotation_deg", "translation_direction_deg", "match_outlier_frac")}
    label = (f"depth_{v['depth_abs_rel']:g}__rot_{v['rotation_deg']:g}__tdir_{v['translation_direction_deg']:g}"
             f"__match_{v['match_outlier_frac']:g}")
    return Thresholds(label, **v)


def _quantile(df: pd.DataFrame, spec: dict) -> Thresholds:
    # "wrong" = among the worst (1 - q) of all pairs for that variable
    q = spec["q"]
    return Thresholds(f"quantile_{q:g}", float(df[ERRORS["depth"]].quantile(q)), float(df[ERRORS["rotation"]].quantile(q)),
                      float(df[ERRORS["translation"]].quantile(q)), float(df[ERRORS["match"]].quantile(q)))


THRESHOLD_KINDS: Registry[Callable[[pd.DataFrame, dict], Thresholds]] = Registry("threshold kind")
THRESHOLD_KINDS.register("absolute")(_absolute)
THRESHOLD_KINDS.register("quantile")(_quantile)


def resolve_thresholds(df: pd.DataFrame, specs: List[dict]) -> List[Thresholds]:
    return [THRESHOLD_KINDS[spec["kind"]](df, spec) for spec in specs]


@dataclass(frozen=True)
class AnalysisConfig:
    errors: str
    evidence: str
    thresholds: List[dict]
    classifier: str
    classifier_params: dict
    feature_sets: List[str]
    targets: List[str]
    min_class_count: int
    seed: int

    @classmethod
    def from_json(cls, path: str) -> "AnalysisConfig":
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"config keys {sorted(d)} != expected {sorted(names)}"
        return cls(**d)


CLASSIFIERS: Registry[Callable[[dict, int], object]] = Registry("classifier")
CLASSIFIERS.register("hist_gradient_boosting")(
    lambda params, seed: HistGradientBoostingClassifier(random_state=seed, **params))
CLASSIFIERS.register("logistic")(
    lambda params, seed: make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                                       LogisticRegression(random_state=seed, **params)))


# New - 2026-11-12
CORE, EVIDENCE, CONFIDENCE = "core", "evidence", "confidence"
SHAPE, PNP, DENSE, PHOTO = "shape", "pnp", "dense", "photo"
EXTRA_GROUPS = [SHAPE, PNP, DENSE, PHOTO]
GROUP_PAIR_SCALARS = {SHAPE: ["shape_scale_gap", "shape_points"], PNP: [], DENSE: [], PHOTO: []}
NO_DATASET = ("the joined table has no 'dataset' column; scripts/measure_errors.py writes it into the errors pairs.csv, "
              "so re-run it for these tuples")
TUPLE_SETS_JOINER = "__and__"

SIDE_TRANSFORMS: Registry[Callable] = Registry("side transform")
SIDE_TRANSFORMS.register("identity")(lambda x: x)
SIDE_TRANSFORMS.register("abs")(np.abs)
SIDE_REDUCTIONS: Registry[Callable[[pd.DataFrame, bool], pd.Series]] = Registry("side reduction")
SIDE_REDUCTIONS.register("max")(lambda x, skipna: x.max(axis=1, skipna=skipna))
SIDE_REDUCTIONS.register("min")(lambda x, skipna: x.min(axis=1, skipna=skipna))


# New - 2026-11-12
@dataclass(frozen=True)
class PairDerivation:
    prefix: str
    sides: Tuple[str, str]
    reductions: Tuple[str, ...]
    group: str
    transform: str = "identity"
    skipna: bool = True

    def outputs(self) -> List[str]:
        return [f"{self.prefix}_{r}" for r in self.reductions]


# New - 2026-11-12
def _views(column: str) -> Tuple[str, str]:
    return f"{column}_i", f"{column}_j"


# New - 2026-11-12
def _directions(column: str) -> Tuple[str, str]:
    return f"{column}_ij", f"{column}_ji"


# New - 2026-11-12
MAX_MIN, MIN_MAX = ("max", "min"), ("min", "max")
PAIR_DERIVATIONS = [
    PairDerivation("depth_abs_rel", _views("depth_abs_rel"), ("max",), CORE, skipna=False),
    PairDerivation("scale_abs_log_ratio", _views("scale_log_ratio"), MAX_MIN, CORE, "abs"),
    PairDerivation("depth_conf_median", _views("depth_conf_median"), MIN_MAX, CORE),
    PairDerivation("shape_log_mad", _views("shape_log_mad"), MAX_MIN, SHAPE),
    PairDerivation("shape_off_frac", _views("shape_off_frac"), MAX_MIN, SHAPE),
    PairDerivation("pnp_rotation_gap_deg", _directions("pnp_rotation_gap_deg"), MAX_MIN, PNP),
    PairDerivation("pnp_direction_gap_deg", _directions("pnp_direction_gap_deg"), MAX_MIN, PNP),
    PairDerivation("pnp_scale_abs_log_ratio", _directions("pnp_scale_log_ratio"), MAX_MIN, PNP, "abs"),
    PairDerivation("pnp_inlier_frac", _directions("pnp_inlier_frac"), MIN_MAX, PNP),
    PairDerivation("pnp_essential_rotation_gap_deg", _directions("pnp_essential_rotation_gap_deg"), MAX_MIN, PNP),
    PairDerivation("dense_inside_frac", _directions("dense_inside_frac"), MIN_MAX, DENSE),
    PairDerivation("dense_consistent_frac", _directions("dense_consistent_frac"), MIN_MAX, DENSE),
    PairDerivation("dense_front_frac", _directions("dense_front_frac"), MAX_MIN, DENSE),
    PairDerivation("dense_abs_log_median", _directions("dense_abs_log_median"), MAX_MIN, DENSE),
    PairDerivation("dense_abs_log_scale", _directions("dense_log_median"), ("max",), DENSE, "abs"),
    PairDerivation("dense_roundtrip_px_median", _directions("dense_roundtrip_px_median"), MAX_MIN, DENSE),
    PairDerivation("photo_ncc_median", _directions("photo_ncc_median"), MIN_MAX, PHOTO),
    PairDerivation("photo_low_ncc_frac", _directions("photo_low_ncc_frac"), MAX_MIN, PHOTO),
    PairDerivation("photo_valid_frac", _directions("photo_valid_frac"), ("min",), PHOTO),
]

# New - 2026-11-12
CONTEXT_PAIR_BASES_BY_GROUP = {
    EVIDENCE: ["reproj_median_px", "reproj_inlier_frac", "vis_violation_frac", "epi_sampson_median_px",
               "pose_rotation_gap_deg", "pose_direction_gap_deg", "scale_abs_log_ratio_max", "cycle_rotation_median_deg"],
    SHAPE: ["shape_scale_gap", "shape_log_mad_max"],
    PNP: ["pnp_rotation_gap_deg_max", "pnp_essential_rotation_gap_deg_max", "pnp_scale_abs_log_ratio_max"],
    DENSE: ["dense_consistent_frac_min", "dense_roundtrip_px_median_max"],
    PHOTO: ["photo_ncc_median_min"]}
CONTEXT_PAIR_BASES = [b for bases in CONTEXT_PAIR_BASES_BY_GROUP.values() for b in bases]
# view base -> (its value on the i and j side of a pair, side transform, feature group)
CONTEXT_VIEW_BASES = {"scale_abs_log_ratio": (_views("scale_log_ratio"), "abs", EVIDENCE),
                      "shape_log_mad": (_views("shape_log_mad"), "identity", SHAPE),
                      "depth_conf_median": (_views("depth_conf_median"), "identity", CONFIDENCE)}


# New - 2026-11-12
def group_columns(group: str) -> List[str]:
    derived = [c for d in PAIR_DERIVATIONS if d.group == group for c in d.outputs()]
    return derived + GROUP_PAIR_SCALARS[group] + [f"valid_{group}"]


# New - 2026-11-12
def context_bases(groups: List[str]) -> List[str]:
    return ([b for g in groups for b in CONTEXT_PAIR_BASES_BY_GROUP.get(g, [])]
            + [b for b, (_, _, g) in CONTEXT_VIEW_BASES.items() if g in groups])


# New - 2026-11-12
def context_columns(bases: List[str]) -> List[str]:
    return [c for b in bases for c in (f"ctx_view_{b}_max", f"ctx_view_{b}_min", f"ctx_tuple_{b}_median")]


VALID = ["valid_reproj", "valid_vis", "valid_epi", "valid_pose", "valid_scale", "valid_cycle"]
FEATURE_SETS: Registry[List[str]] = Registry("feature set")
FEATURE_SETS.register(EVIDENCE)([
    "reproj_median_px", "reproj_inlier_frac", "vis_violation_frac", "epi_sampson_median_px", "epi_inlier_frac",
    "match_parallax_deg", "pose_rotation_gap_deg", "pose_direction_gap_deg", "scale_abs_log_ratio_max",
    "scale_abs_log_ratio_min", "cycle_rotation_median_deg", "matches", *VALID])
FEATURE_SETS.register(CONFIDENCE)(["depth_conf_median_min", "depth_conf_median_max", "match_conf_median", "matches"])
FEATURE_SETS.register("evidence_and_confidence")(
    FEATURE_SETS[EVIDENCE] + [c for c in FEATURE_SETS[CONFIDENCE] if c not in FEATURE_SETS[EVIDENCE]])
# New - 2026-11-12: context built on the VGGT confidence stays out of every evidence-only set
for _g in EXTRA_GROUPS:
    FEATURE_SETS.register(f"evidence_plus_{_g}")(FEATURE_SETS[EVIDENCE] + group_columns(_g))
FEATURE_SETS.register("evidence_v2")(FEATURE_SETS[EVIDENCE] + [c for g in EXTRA_GROUPS for c in group_columns(g)])
FEATURE_SETS.register("evidence_context")(FEATURE_SETS[EVIDENCE] + context_columns(context_bases([EVIDENCE])))
FEATURE_SETS.register("evidence_v2_context")(
    FEATURE_SETS["evidence_v2"] + context_columns(context_bases([EVIDENCE, *EXTRA_GROUPS])))
FEATURE_SETS.register("evidence_v2_context_and_confidence")(
    FEATURE_SETS["evidence_v2_context"] + [c for c in FEATURE_SETS[CONFIDENCE] if c not in FEATURE_SETS["evidence_v2_context"]]
    + context_columns(context_bases([CONFIDENCE])))
# New - 2026-12-05: feature ablation: evidence_v2_context without one group, together with that group's tuple-context columns
for _g in (EVIDENCE, *EXTRA_GROUPS):
    _drop = set(FEATURE_SETS[EVIDENCE] if _g == EVIDENCE else group_columns(_g)) | set(context_columns(context_bases([_g])))
    FEATURE_SETS.register(f"evidence_v2_context_minus_{_g}")([c for c in FEATURE_SETS["evidence_v2_context"] if c not in _drop])


# New - 2026-11-12
def require_columns(df: pd.DataFrame, columns: List[str], what: str) -> List[str]:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{what} needs columns the joined table lacks: {missing}. They come from an evidence config "
                         "with extra_groups (for example the __plus_shape_pnp_dense_photo config); compute the evidence "
                         "with it and name that config as 'evidence'.")
    return list(columns)


# New - 2026-11-12
def feature_columns(df: pd.DataFrame, name: str) -> List[str]:
    return require_columns(df, FEATURE_SETS[name], f"feature set '{name}'")


# New - 2026-11-12
def feature_union(df: pd.DataFrame, names: List[str]) -> List[str]:
    return list(dict.fromkeys(c for n in names for c in feature_columns(df, n)))


# New - 2026-11-12
def pair_columns(df: pd.DataFrame) -> Dict[str, pd.Series]:
    out = {}
    for d in PAIR_DERIVATIONS:
        if not set(d.sides) <= set(df.columns):
            assert d.group in EXTRA_GROUPS, f"the joined table lacks {list(d.sides)}; errors and evidence tables always carry them"
            continue
        sides = SIDE_TRANSFORMS[d.transform](df[list(d.sides)])
        out.update({name: SIDE_REDUCTIONS[r](sides, d.skipna) for name, r in zip(d.outputs(), d.reductions)})
    return out


# New - 2026-11-12
def tuple_context(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    sources = {**{b: ((b, b), "identity") for b in CONTEXT_PAIR_BASES},
               **{b: (sides, t) for b, (sides, t, _) in CONTEXT_VIEW_BASES.items()}}
    bases = [b for b, (sides, _) in sources.items() if set(sides) <= set(df.columns)]
    if not bases:
        return {}
    assert df.tuple_name.notna().all(), "pairs without a tuple name"
    tup = pd.factorize(df.tuple_name)[0].astype(np.int64)
    width = int(max(df.view_i.max(), df.view_j.max())) + 1
    view_i = tup * width + df.view_i.to_numpy(np.int64)
    view_j = tup * width + df.view_j.to_numpy(np.int64)
    # every pair enters once from each of its views; a pair value entered twice leaves each median unchanged
    long = {}
    for b in bases:
        (side_i, side_j), t = sources[b]
        long[b] = np.concatenate([SIDE_TRANSFORMS[t](df[side_i].to_numpy(np.float64)),
                                  SIDE_TRANSFORMS[t](df[side_j].to_numpy(np.float64))])
    long = pd.DataFrame(long)
    per_view = long.groupby(np.concatenate([view_i, view_j])).median()
    a_i, a_j = per_view.reindex(view_i).to_numpy(), per_view.reindex(view_j).to_numpy()
    per_tuple = long.groupby(np.concatenate([tup, tup])).median().reindex(tup).to_numpy()
    out = {}
    for k, b in enumerate(bases):
        view_max, view_min, tuple_median = context_columns([b])
        out[view_max], out[view_min] = np.fmax(a_i[:, k], a_j[:, k]), np.fmin(a_i[:, k], a_j[:, k])
        out[tuple_median] = per_tuple[:, k]
    return out


# New - 2026-11-12
def _with_columns(df: pd.DataFrame, new: Dict[str, object]) -> pd.DataFrame:
    clash = sorted(set(new) & set(df.columns))
    assert not clash, f"derived columns already in the table: {clash}"
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


# New - 2026-11-12: symmetric pair columns from PAIR_DERIVATIONS, then the tuple context built on them
def join_tables(errors: pd.DataFrame, evidence: pd.DataFrame) -> pd.DataFrame:
    assert not errors.duplicated(KEYS).any() and not evidence.duplicated(KEYS).any(), "duplicate pair rows"
    extra = [c for c in evidence.columns if c not in errors.columns or c in KEYS]
    df = errors.merge(evidence[extra], on=KEYS, how="inner", validate="one_to_one")
    assert len(df) == len(errors) == len(evidence), (len(df), len(errors), len(evidence))
    df = _with_columns(df, pair_columns(df))
    return _with_columns(df, tuple_context(df))


# New - 2026-11-12
def tuple_sets_name(names: List[str]) -> str:
    assert names and len(set(names)) == len(names), f"name each tuple set once: {names}"
    return TUPLE_SETS_JOINER.join(names)


# New - 2026-11-12: read as text, else a file holding only all-digit ScanNet++ ids (3864514494) loads scene as int64
TEXT_COLUMNS = ["dataset", "scene", "tuple_name"]


# New - 2026-11-12
def read_tables(roots: List[str], *parts: str) -> pd.DataFrame:
    files = find_files(roots, *parts)
    assert files, f"no '{os.path.join(*parts)}' under {roots}"
    return pd.concat([pd.read_csv(f, dtype=dict.fromkeys(TEXT_COLUMNS, str)) for f in files], ignore_index=True)


# New - 2026-11-12
def concat_tables(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    columns = set().union(*(t.columns for t in tables.values()))
    for name, t in tables.items():
        lacking = sorted(columns - set(t.columns))
        if lacking:
            print(f"warning: tuple set '{name}' lacks {len(lacking)} columns the others have, left NaN: {lacking}. "
                  "Compute its errors and evidence with the same configs as the other tuple sets.", flush=True)
    df = pd.concat(list(tables.values()), ignore_index=True)
    assert not df.duplicated(KEYS).any(), "a view pair appears in several tuple sets"
    return df


# New - 2026-11-20: several evidence tables of the same pairs; the first is the base, a later one adds the columns it alone has
def read_evidence(roots: List[str], names: List[str], tuples: str) -> pd.DataFrame:
    table = read_tables(roots, names[0], "backbone", tuples, "pairs.csv")
    for name in names[1:]:
        more = read_tables(roots, name, "backbone", tuples, "pairs.csv")
        assert not table.duplicated(KEYS).any() and not more.duplicated(KEYS).any(), f"duplicate pair rows in '{names[0]}' or '{name}'"
        added = [c for c in more.columns if c not in table.columns]
        assert added, f"evidence '{name}' adds no column to '{names[0]}'"
        merged = table.merge(more[KEYS + added], on=KEYS, how="left", validate="one_to_one", indicator=True)
        missing = int((merged["_merge"] != "both").sum())
        assert missing == 0 and len(more) == len(table), (
            f"evidence '{name}' has {len(more)} pairs and '{names[0]}' has {len(table)}; {missing} pairs of the first are "
            "not in the second. Compute both for the same tuples.")
        table = merged.drop(columns="_merge")
    return table


# New - 2026-11-12
def load_joined(errors_roots: List[str], evidence_roots: List[str], errors: str, evidence: Union[str, List[str]],
                tuples_names: List[str]) -> pd.DataFrame:
    # New - 2026-11-20: 'evidence' names one evidence table, or several that are joined on the pair keys
    names = [evidence] if isinstance(evidence, str) else list(evidence)
    assert names, "name at least one evidence table"
    return concat_tables({t: join_tables(read_tables(errors_roots, errors, t, "pairs.csv"), read_evidence(evidence_roots, names, t))
                          for t in tuples_names})


def fault_flags(df: pd.DataFrame, th: Thresholds) -> Tuple[pd.DataFrame, pd.Series]:
    known = df[list(ERRORS.values())].notna().all(axis=1)
    flags = pd.DataFrame({v: df[ERRORS[v]] > th.of(v) for v in VARIABLES})
    flags["pose"] = flags.rotation | flags.translation
    return flags, known


# New - 2026-11-12: class index = action: 0 leave alone, 1-4 repair that variable, 5 faulty but no single variable to blame
SIX_WAY_CLASSES = ["clean", *VARIABLES, "ambiguous"]
UNLABELED = -1


# New - 2026-11-12
def six_way_labels(df: pd.DataFrame, th: Thresholds) -> np.ndarray:
    flags, known = fault_flags(df, th)
    f = flags[VARIABLES].to_numpy()
    n_wrong = f.sum(1)
    y = np.where(n_wrong == 0, 0, np.where(n_wrong == 1, 1 + f.argmax(1), len(SIX_WAY_CLASSES) - 1))
    return np.where(known.to_numpy(), y, UNLABELED).astype(np.int64)


# New - 2026-11-12
def six_way_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    present = [k for k in range(len(SIX_WAY_CLASSES)) if (y == k).any()]
    recall = recall_score(y, pred, labels=present, average=None, zero_division=0)
    out = {"pairs": int(len(y)), "macro_f1": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
           "balanced_accuracy": float(recall.mean()), "accuracy": float((y == pred).mean())}
    out.update({f"recall_{SIX_WAY_CLASSES[k]}": float(r) for k, r in zip(present, recall)})
    return out


def error_summary(df: pd.DataFrame, th: Thresholds) -> pd.DataFrame:
    flags, known = fault_flags(df, th)
    rows = []
    for label, m in [("all", known)] + [(f"n_views_{n}", known & (df.n_views == n)) for n in sorted(df.n_views.unique())]:
        row = {"subset": label, "pairs": int(m.sum()), "any_wrong_frac": float(flags.loc[m, VARIABLES].any(axis=1).mean())}
        for v in VARIABLES:
            row.update({f"{v}_wrong_frac": float(flags.loc[m, v].mean()), f"{v}_error_p50": float(df.loc[m, ERRORS[v]].median()),
                        f"{v}_error_p90": float(df.loc[m, ERRORS[v]].quantile(0.9))})
        rows.append(row)
    return pd.DataFrame(rows)


def cooccurrence(df: pd.DataFrame, th: Thresholds) -> Tuple[pd.DataFrame, dict]:
    flags, known = fault_flags(df, th)
    f = flags.loc[known, VARIABLES]
    table = f.value_counts().rename("pairs").reset_index()
    table["wrong_variables"] = table[VARIABLES].sum(axis=1)
    table["frac"] = table.pairs / len(f)
    n_wrong = f.sum(axis=1)
    faulty = int((n_wrong > 0).sum())
    depth_only = int((f.depth & ~f.rotation & ~f.translation).sum())
    pose_only = int((~f.depth & (f.rotation | f.translation)).sum())
    p = f.mean().to_numpy()
    none_ind = float(np.prod(1 - p))
    one_ind = float(sum(p[k] * np.prod(np.delete(1 - p, k)) for k in range(len(p))))
    stats = {"pairs": int(len(f)), "pairs_dropped_for_missing_errors": int((~known).sum()), "faulty_pairs": faulty,
             "faulty_frac": faulty / max(len(f), 1),
             "exactly_one_wrong_frac_of_faulty": float((n_wrong == 1).sum() / faulty) if faulty else float("nan"),
             "exactly_one_wrong_frac_of_faulty_if_independent": one_ind / (1 - none_ind) if none_ind < 1 else float("nan"),
             "depth_wrong_pose_right": depth_only, "pose_wrong_depth_right": pose_only,
             "depth_and_pose_wrong": int((f.depth & (f.rotation | f.translation)).sum())}
    return table.sort_values("pairs", ascending=False), stats


def spearman_table(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    rows = []
    for feat, (var, err) in itertools.product(features, ERRORS.items()):
        m = df[feat].notna() & df[err].notna()
        rho = spearmanr(df.loc[m, feat], df.loc[m, err]).statistic if m.sum() > 2 and df.loc[m, feat].nunique() > 1 else float("nan")
        rows.append({"feature": feat, "error": var, "pairs": int(m.sum()), "spearman": float(rho)})
    return pd.DataFrame(rows).pivot(index="feature", columns="error", values="spearman").loc[features, VARIABLES].reset_index()


Target = Callable[[pd.DataFrame, pd.Series], Tuple[pd.Series, pd.Series]]
TARGETS: Registry[Target] = Registry("target")
for _v in VARIABLES + ["pose"]:
    TARGETS.register(f"{_v}_wrong")(lambda flags, known, v=_v: (known, flags[v]))
TARGETS.register("any_wrong")(lambda flags, known: (known, flags[VARIABLES].any(axis=1)))
# which variable: pairs where exactly one of depth and pose is wrong; label 1 = pose
TARGETS.register("pose_vs_depth")(lambda flags, known: (known & (flags.depth ^ flags.pose), flags.pose))


def leave_one_scene_out_auroc(df: pd.DataFrame, use: pd.Series, y: pd.Series, features: List[str], classifier: str,
                              params: dict, min_class_count: int, seed: int) -> dict:
    d = df.loc[use]
    labels = y.loc[use].astype(int)
    out = {"pairs": int(len(d)), "positives": int(labels.sum()), "auroc_pooled": float("nan"),
           "auroc_scene_mean": float("nan"), "auroc_scene_min": float("nan"), "scenes_scored": 0}
    if min(labels.sum(), len(labels) - labels.sum()) < min_class_count or d.scene.nunique() < 2:
        return out
    X = d[features].to_numpy(float)
    score = pd.Series(np.nan, index=d.index)
    per_scene = []
    for scene in sorted(d.scene.unique()):
        test = (d.scene == scene).to_numpy()
        if labels[~test].nunique() < 2:
            continue
        model = CLASSIFIERS[classifier](params, seed).fit(X[~test], labels[~test])
        score[test] = model.predict_proba(X[test])[:, 1]
        if labels[test].nunique() == 2:
            per_scene.append(roc_auc_score(labels[test], score[test]))
    done = score.notna()
    if labels[done].nunique() == 2:
        out["auroc_pooled"] = float(roc_auc_score(labels[done], score[done]))
    if per_scene:
        out.update({"auroc_scene_mean": float(np.mean(per_scene)), "auroc_scene_min": float(np.min(per_scene)),
                    "scenes_scored": len(per_scene)})
    return out


# New - 2026-11-12
def auroc_table(df: pd.DataFrame, cfg: AnalysisConfig, thresholds: List[Thresholds]) -> pd.DataFrame:
    rows = []
    for th in thresholds:
        flags, known = fault_flags(df, th)
        for target, fs in itertools.product(cfg.targets, cfg.feature_sets):
            use, y = TARGETS[target](flags, known)
            rows.append({"thresholds": th.name(), "target": target, "features": fs,
                         **leave_one_scene_out_auroc(df, use, y, feature_columns(df, fs), cfg.classifier,
                                                     cfg.classifier_params, cfg.min_class_count, cfg.seed)})
    return pd.DataFrame(rows)


# New - 2026-11-12
def univariate_auroc_table(df: pd.DataFrame, cfg: AnalysisConfig, thresholds: List[Thresholds]) -> pd.DataFrame:
    features = feature_union(df, cfg.feature_sets)
    rows = []
    for th in thresholds:
        flags, known = fault_flags(df, th)
        for target in cfg.targets:
            use, y = TARGETS[target](flags, known)
            labels, X = y[use].to_numpy(bool), df.loc[use, features].to_numpy(np.float64)
            for k, feat in enumerate(features):
                m = np.isfinite(X[:, k])
                n, pos = int(m.sum()), int(labels[m].sum())
                row = {"thresholds": th.name(), "target": target, "feature": feat, "pairs": n, "positives": pos,
                       "auroc": float("nan"), "positive_when": None}
                if min(pos, n - pos) >= cfg.min_class_count:
                    auc = float(roc_auc_score(labels[m], X[m, k]))
                    row.update({"auroc": max(auc, 1.0 - auc), "positive_when": "higher" if auc >= 0.5 else "lower"})
                rows.append(row)
    return pd.DataFrame(rows)


# New - 2026-11-12
def leave_one_scene_out_predict(scenes: np.ndarray, X: np.ndarray, y: np.ndarray, cfg: AnalysisConfig,
                                min_train_classes: int) -> np.ndarray:
    assert len(scenes) == len(X) == len(y), (len(scenes), len(X), len(y))
    pred = np.full(len(y), -1)
    for scene in np.unique(scenes):
        test = scenes == scene
        if len(np.unique(y[~test])) >= min_train_classes:
            pred[test] = CLASSIFIERS[cfg.classifier](cfg.classifier_params, cfg.seed).fit(X[~test], y[~test]).predict(X[test])
    return pred


SINGLE_FAULT_CLASSES = ["depth", "pose", "match"]


# New - 2026-11-12
def single_fault_table(df: pd.DataFrame, cfg: AnalysisConfig, thresholds: List[Thresholds]) -> pd.DataFrame:
    # pairs where exactly one of depth, pose, match is wrong: can the features name it? chance is 1/3
    rows = []
    for th, fs in itertools.product(thresholds, cfg.feature_sets):
        features = feature_columns(df, fs)
        flags, known = fault_flags(df, th)
        f = flags[SINGLE_FAULT_CLASSES]
        use = known & (f.sum(axis=1) == 1)
        d, y = df.loc[use], f.loc[use].to_numpy().argmax(1)
        counts = np.bincount(y, minlength=3)
        row = {"thresholds": th.name(), "features": fs, "pairs": int(len(d)),
               **{f"{c}_only_pairs": int(n) for c, n in zip(SINGLE_FAULT_CLASSES, counts)},
               "balanced_accuracy": float("nan"), "macro_f1": float("nan"),
               **{f"{c}_recall": float("nan") for c in SINGLE_FAULT_CLASSES}}
        if counts.min() >= cfg.min_class_count and d.scene.nunique() >= 2:
            pred = leave_one_scene_out_predict(d.scene.to_numpy(), d[features].to_numpy(float), y, cfg, 3)
            done = pred >= 0
            recall = recall_score(y[done], pred[done], labels=[0, 1, 2], average=None, zero_division=0)
            row.update({"balanced_accuracy": float(recall.mean()),
                        "macro_f1": float(f1_score(y[done], pred[done], labels=[0, 1, 2], average="macro", zero_division=0)),
                        **{f"{c}_recall": float(r) for c, r in zip(SINGLE_FAULT_CLASSES, recall)}})
        rows.append(row)
    return pd.DataFrame(rows)


# New - 2026-11-12
def six_way_table(df: pd.DataFrame, cfg: AnalysisConfig, thresholds: List[Thresholds]) -> pd.DataFrame:
    assert "dataset" in df.columns, NO_DATASET
    datasets, nan, rows = sorted(df.dataset.unique()), float("nan"), []
    for th, fs in itertools.product(thresholds, cfg.feature_sets):
        features = feature_columns(df, fs)
        labels = six_way_labels(df, th)
        d, y = df[labels != UNLABELED], labels[labels != UNLABELED]
        pred = np.full(len(y), -1)
        if (np.bincount(y, minlength=len(SIX_WAY_CLASSES)) >= cfg.min_class_count).sum() >= 2 and d.scene.nunique() >= 2:
            pred = leave_one_scene_out_predict(d.scene.to_numpy(), d[features].to_numpy(float), y, cfg, 2)
        subsets = [("all", np.ones(len(y), bool))]
        if len(datasets) > 1:
            subsets += [(ds, (d.dataset == ds).to_numpy()) for ds in datasets]
        for name, m in subsets:
            done = m & (pred >= 0)
            row = {"thresholds": th.name(), "features": fs, "dataset": name, "labeled_pairs": int(m.sum()),
                   **{f"{c}_pairs": int((y[m] == k).sum()) for k, c in enumerate(SIX_WAY_CLASSES)},
                   "scenes_scored": int(pd.unique(d.scene.to_numpy()[done]).size), "pairs": int(done.sum()),
                   "macro_f1": nan, "balanced_accuracy": nan, "accuracy": nan, **{f"recall_{c}": nan for c in SIX_WAY_CLASSES}}
            if done.any():
                row.update(six_way_metrics(y[done], pred[done]))
            rows.append(row)
    return pd.DataFrame(rows)
