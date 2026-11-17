from __future__ import annotations

import argparse
import dataclasses
import json
import os

from georeflect.data.locate import config_name
from georeflect.diagnosis_analysis import (NO_DATASET, AnalysisConfig, auroc_table, cooccurrence, error_summary,
                                           feature_union, load_joined, resolve_thresholds, single_fault_table,
                                           six_way_table, spearman_table, tuple_sets_name, univariate_auroc_table)
from georeflect.runmeta import run_metadata


# New - 2026-11-12: several tuple sets are analysed as one table, written under their names joined with "__and__"
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--tuples", nargs="+", required=True, help="tuples configs; their joined tables are concatenated")
    p.add_argument("--errors-roots", nargs="+", required=True, help="searched recursively for <errors>/<tuples>/pairs.csv")
    p.add_argument("--evidence-roots", nargs="+", required=True, help="searched recursively for <evidence>/backbone/<tuples>/pairs.csv")
    p.add_argument("--out-root", required=True)
    a = p.parse_args()
    cfg = AnalysisConfig.from_json(a.config)
    tuples_names = [config_name(t) for t in a.tuples]
    name, tuples_name = config_name(a.config), tuple_sets_name(tuples_names)
    print(json.dumps({"analysis": name, "tuples": tuples_name, **dataclasses.asdict(cfg)}), flush=True)
    # 1. one row per view pair: true errors next to evidence, every tuple set; fail early on missing feature columns
    df = load_joined(a.errors_roots, a.evidence_roots, cfg.errors, cfg.evidence, tuples_names)
    assert "dataset" in df.columns, NO_DATASET
    features = feature_union(df, cfg.feature_sets)
    out = os.path.join(a.out_root, name, tuples_name)
    os.makedirs(out, exist_ok=True)
    # 2. how often, 3. how separately, 4. what the evidence tracks, 5. whether it tells the variables apart
    thresholds = resolve_thresholds(df, cfg.thresholds)
    headline = {"pairs": int(len(df)), "scenes": int(df.scene.nunique()),
                "datasets": {ds: {"scenes": int(g.scene.nunique()), "pairs": int(len(g))} for ds, g in df.groupby("dataset")},
                "thresholds": {}}
    for th in thresholds:
        summary = error_summary(df, th)
        table, stats = cooccurrence(df, th)
        summary.to_csv(os.path.join(out, f"error_summary__{th.name()}.csv"), index=False)
        table.to_csv(os.path.join(out, f"fault_cooccurrence__{th.name()}.csv"), index=False)
        headline["thresholds"][th.name()] = {"values": th.values(), "error_rates": summary.iloc[0].to_dict(), "cooccurrence": stats}
        print(f"\n[{th.name()}] {json.dumps(th.values())}\n{summary.to_string(index=False, float_format=lambda x: f'{x:.3f}')}\n{json.dumps(stats)}", flush=True)
    rho = spearman_table(df, features)
    rho.to_csv(os.path.join(out, "spearman_feature_vs_error.csv"), index=False)
    print("\n" + rho.to_string(index=False, float_format=lambda x: f"{x:+.2f}"), flush=True)
    univariate = univariate_auroc_table(df, cfg, thresholds)
    univariate.to_csv(os.path.join(out, "univariate_auroc.csv"), index=False)
    print("\n" + univariate.sort_values("auroc", ascending=False).groupby(["thresholds", "target"]).head(5)
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    auroc = auroc_table(df, cfg, thresholds)
    auroc.to_csv(os.path.join(out, "auroc_leave_one_scene_out.csv"), index=False)
    print("\n" + auroc.to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    single = single_fault_table(df, cfg, thresholds)
    single.to_csv(os.path.join(out, "single_fault_classification_leave_one_scene_out.csv"), index=False)
    print("\n" + single.to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    six = six_way_table(df, cfg, thresholds)
    six.to_csv(os.path.join(out, "six_way_leave_one_scene_out.csv"), index=False)
    print("\n" + six.to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    for th in thresholds:
        rows = auroc[(auroc.thresholds == th.name()) & (auroc.target == "pose_vs_depth")]
        headline["thresholds"][th.name()]["pose_vs_depth_auroc"] = dict(zip(rows.features, rows.auroc_pooled))
        rows = single[single.thresholds == th.name()]
        headline["thresholds"][th.name()]["single_fault_balanced_accuracy"] = dict(zip(rows.features, rows.balanced_accuracy))
        rows = six[(six.thresholds == th.name()) & (six.dataset == "all")]
        headline["thresholds"][th.name()]["six_way_macro_f1"] = dict(zip(rows.features, rows.macro_f1))
    with open(os.path.join(out, "headline.json"), "w") as f:
        json.dump(headline, f, indent=1)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(run_metadata(a.config, {**dataclasses.asdict(cfg), "tuples": tuples_name}, cfg.seed), f, indent=1)


if __name__ == "__main__":
    main()
