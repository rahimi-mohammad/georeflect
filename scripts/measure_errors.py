from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os

import numpy as np
import pandas as pd

from georeflect.backbones.base import BackboneConfig
from georeflect.backbones.store import load_group
from georeflect.data.scene import PreparedScene
from georeflect.estimates import InitialEstimate
from georeflect.reference_errors import ErrorConfig, tuple_errors
from georeflect.runmeta import run_metadata

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# New - 2026-11-09
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--backbone-roots", nargs="+", required=True, help="searched recursively for <backbone>/*.npz")
    p.add_argument("--data-roots", nargs="+", required=True, help="searched recursively for <prepared>/scenes")
    p.add_argument("--out-root", required=True)
    a = p.parse_args()
    cfg = ErrorConfig.from_json(a.config)
    bcfg = BackboneConfig.from_json(os.path.join(REPO, "configs", "backbone", f"{cfg.backbone}.json"))
    name = os.path.splitext(os.path.basename(a.config))[0]
    groups = sorted(f for r in a.backbone_roots for f in glob.glob(os.path.join(r, "**", cfg.backbone, "*.npz"),
                                                                   recursive=True) if not f.endswith(".partial.npz"))
    assert groups, f"no backbone outputs for {cfg.backbone} under {a.backbone_roots}"
    scene_dirs = sorted({d for r in a.data_roots for d in glob.glob(os.path.join(r, "**", bcfg.prepared, "scenes"),
                                                                     recursive=True)})
    print(json.dumps({"errors": name, "groups": len(groups), "scene_dirs": scene_dirs, **dataclasses.asdict(cfg)}),
          flush=True)
    scenes, pair_rows, view_rows = {}, [], []
    for path in groups:
        records, meta = load_group(path)
        scene = meta["scene"]
        if scene not in scenes:
            hits = [os.path.join(d, f"{scene}.npz") for d in scene_dirs if os.path.exists(os.path.join(d, f"{scene}.npz"))]
            assert hits, f"prepared scene {scene} not found"
            scenes[scene] = PreparedScene.load(hits[0])
        sc = scenes[scene]
        for tname, rec in records.items():
            est = InitialEstimate.from_record(tname, rec)
            idx = est.frame_indices
            pairs, views = tuple_errors(est, sc.gt_depth[idx], sc.gt_T[idx].astype(np.float64), cfg)
            base = {"dataset": sc.dataset, "scene": scene, "n_views": est.n_views, "tuple_name": tname}
            pair_rows += [{**base, "frame_i": int(idx[r["view_i"]]), "frame_j": int(idx[r["view_j"]]), **r} for r in pairs]
            view_rows += [{**base, "frame": int(idx[r["view"]]), **r} for r in views]
        print(f"{os.path.basename(path)}: {len(records)} tuples", flush=True)
    out = os.path.join(a.out_root, name)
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
        json.dump(run_metadata(a.config, dataclasses.asdict(cfg), seed=None), f, indent=1)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
