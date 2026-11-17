from __future__ import annotations

import argparse
import dataclasses
import json
import os

import numpy as np
import pandas as pd

from georeflect.backbones.store import load_group
from georeflect.data.locate import config_name, find_files, scene_paths
from georeflect.data.scene import PreparedScene
from georeflect.data.tuples import TuplesConfig
from georeflect.estimates import InitialEstimate
from georeflect.reference_errors import ErrorConfig, tuple_errors
from georeflect.runmeta import run_metadata


# New - 2026-11-09
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--tuples", required=True, help="tuples config whose backbone outputs are scored")
    p.add_argument("--backbone-roots", nargs="+", required=True, help="searched recursively for <backbone>/<tuples>/*.npz")
    p.add_argument("--data-roots", nargs="+", required=True, help="searched recursively for <prepared>/scenes")
    p.add_argument("--out-root", required=True)
    a = p.parse_args()
    cfg, tcfg = ErrorConfig.from_json(a.config), TuplesConfig.from_json(a.tuples)
    name, tuples_name = config_name(a.config), config_name(a.tuples)
    groups = [f for f in find_files(a.backbone_roots, cfg.backbone, tuples_name, "*.npz") if not f.endswith(".partial.npz")]
    assert groups, f"no backbone outputs '{cfg.backbone}/{tuples_name}/*.npz' under {a.backbone_roots}"
    paths = scene_paths(a.data_roots, tcfg.prepared)
    print(json.dumps({"errors": name, "tuples": tuples_name, "groups": len(groups), **dataclasses.asdict(cfg)}), flush=True)
    scenes, pair_rows, view_rows = {}, [], []
    for path in groups:
        records, meta = load_group(path)
        scene = meta["scene"]
        if scene not in scenes:
            scenes[scene] = PreparedScene.load(paths[scene])
        sc = scenes[scene]
        for tname, rec in sorted(records.items()):
            est = InitialEstimate.from_record(tname, rec)
            idx = est.frame_indices
            pairs, views = tuple_errors(est, sc.gt_depth[idx], sc.gt_T[idx].astype(np.float64), cfg)
            base = {"dataset": sc.dataset, "scene": scene, "n_views": est.n_views, "tuple_name": tname}
            pair_rows += [{**base, "frame_i": int(idx[r["view_i"]]), "frame_j": int(idx[r["view_j"]]), **r} for r in pairs]
            view_rows += [{**base, "frame": int(idx[r["view"]]), **r} for r in views]
        print(f"{os.path.basename(path)}: {len(records)} tuples", flush=True)
    out = os.path.join(a.out_root, name, tuples_name)
    os.makedirs(out, exist_ok=True)
    pairs_df, views_df = pd.DataFrame(pair_rows), pd.DataFrame(view_rows)
    pairs_df.to_csv(os.path.join(out, "pairs.csv"), index=False)
    views_df.to_csv(os.path.join(out, "views.csv"), index=False)
    q = lambda s: s.quantile([0.5, 0.9]).round(3).tolist()  # noqa: E731
    summary = pd.DataFrame([{
        "n_views": n, "pairs": len(g),
        "rotation_error_deg_p50_p90": q(g.rotation_error_deg), "translation_dir_error_deg_p50_p90": q(g.translation_direction_error_deg),
        "match_epe_px_p50_p90": q(g.match_epe_median_px), "match_outlier_frac_p50_p90": q(g.match_outlier_frac),
        "depth_abs_rel_p50_p90": q(views_df[views_df.n_views == n].depth_abs_rel)} for n, g in pairs_df.groupby("n_views")])
    summary.to_csv(os.path.join(out, "summary.csv"), index=False)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(run_metadata(a.config, {**dataclasses.asdict(cfg), "tuples": tuples_name}, seed=None), f, indent=1)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
