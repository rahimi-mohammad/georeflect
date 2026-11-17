from __future__ import annotations

import argparse
import dataclasses
import json
import os
import zlib

import numpy as np
import pandas as pd

from georeflect.backbones.store import load_group
from georeflect.data.locate import config_name, find_files, scene_paths
from georeflect.data.scene import PreparedScene
from georeflect.data.tuples import TuplesConfig
from georeflect.pointmap import PointmapConfig, pointmap_metrics
from georeflect.runmeta import run_metadata

METRICS = ["accuracy", "completeness", "overall"]


# New - 2026-11-10
def summarize(df: pd.DataFrame) -> pd.DataFrame:
    # draw k of a scene = its k-th tuple; each draw gives one all-scene average, as one run of the paper's protocol
    df = df.sort_values(["scene", "tuple_name"]).assign(draw=lambda d: d.groupby("scene").cumcount())
    per_draw = df.groupby("draw")[METRICS].mean()
    full = per_draw[df.groupby("draw").scene.nunique() == df.scene.nunique()]
    rows = [{"statistic": "mean_over_draws", **full.mean().to_dict()},
            {"statistic": "std_over_draws", **full.std(ddof=1).to_dict()},
            {"statistic": "min_over_draws", **full.min().to_dict()},
            {"statistic": "max_over_draws", **full.max().to_dict()}]
    out = pd.DataFrame(rows)
    out["scenes"], out["draws"] = df.scene.nunique(), len(full)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--tuples", required=True)
    p.add_argument("--backbone-roots", nargs="+", required=True, help="searched recursively for <backbone>/<tuples>/*.npz")
    p.add_argument("--data-roots", nargs="+", required=True, help="searched recursively for <prepared>/scenes")
    p.add_argument("--out-root", required=True)
    a = p.parse_args()
    cfg, tcfg = PointmapConfig.from_json(a.config), TuplesConfig.from_json(a.tuples)
    name, tuples_name = config_name(a.config), config_name(a.tuples)
    groups = [f for f in find_files(a.backbone_roots, cfg.backbone, tuples_name, "*.npz") if not f.endswith(".partial.npz")]
    assert groups, f"no backbone outputs '{cfg.backbone}/{tuples_name}/*.npz' under {a.backbone_roots}"
    paths = scene_paths(a.data_roots, tcfg.prepared)
    print(json.dumps({"pointmap": name, "tuples": tuples_name, "groups": len(groups), **dataclasses.asdict(cfg)}), flush=True)
    scenes, rows = {}, []
    for path in groups:
        records, meta = load_group(path)
        scene = meta["scene"]
        if scene not in scenes:
            scenes[scene] = PreparedScene.load(paths[scene])
        for tname, rec in sorted(records.items()):
            rng = np.random.default_rng([cfg.seed, zlib.crc32(tname.encode())])
            m = pointmap_metrics(rec, scenes[scene].gt_depth[rec["frame_indices"].astype(int)], cfg, rng)
            rows.append({"scene": scene, "n_views": int(meta["n_views"]), "tuple_name": tname, **m})
            print(f"{tname}: acc {m['accuracy']:.3f} comp {m['completeness']:.3f} overall {m['overall']:.3f}", flush=True)
    out = os.path.join(a.out_root, name, tuples_name)
    os.makedirs(out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "tuples.csv"), index=False)
    df.groupby("scene")[METRICS].mean().reset_index().to_csv(os.path.join(out, "scenes.csv"), index=False)
    summary = summarize(df)
    summary.to_csv(os.path.join(out, "summary.csv"), index=False)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(run_metadata(a.config, {**dataclasses.asdict(cfg), "tuples": tuples_name}, cfg.seed), f, indent=1)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)


if __name__ == "__main__":
    main()
