from __future__ import annotations

import argparse
import dataclasses
import json
import os

import numpy as np
import pandas as pd

from georeflect.backbones.store import load_group
from georeflect.correctors import CorrectionConfig, summarize, tuple_corrections
from georeflect.data.locate import config_name, find_files, scene_paths
from georeflect.data.scene import PreparedScene
from georeflect.data.tuples import TuplesConfig
from georeflect.estimates import InitialEstimate
from georeflect.evidence import EvidenceConfig
from georeflect.reference_errors import ErrorConfig
from georeflect.runmeta import run_metadata

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# New - 2026-11-21
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--tuples", required=True, help="tuples config whose backbone outputs are corrected")
    p.add_argument("--backbone-roots", nargs="+", required=True, help="searched recursively for <backbone>/<tuples>/*.npz")
    p.add_argument("--data-roots", nargs="+", required=True, help="searched recursively for <prepared>/scenes")
    p.add_argument("--out-root", required=True)
    p.add_argument("--max-tuples-per-group", type=int, default=0, help="0 = all")
    # shards write the same relative path, so give each its own --out-root
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    a = p.parse_args()
    assert 0 <= a.shard < a.num_shards, (a.shard, a.num_shards)
    cfg, tcfg = CorrectionConfig.from_json(a.config), TuplesConfig.from_json(a.tuples)
    ecfg = ErrorConfig.from_json(os.path.join(REPO, "configs", "errors", f"{cfg.errors}.json"))
    vcfg = EvidenceConfig.from_json(os.path.join(REPO, "configs", "evidence", f"{cfg.evidence}.json"))
    assert ecfg.backbone == vcfg.backbone, f"errors config is for '{ecfg.backbone}', evidence config for '{vcfg.backbone}'"
    name, tuples_name = config_name(a.config), config_name(a.tuples)
    groups = [f for f in find_files(a.backbone_roots, vcfg.backbone, tuples_name, "*.npz") if not f.endswith(".partial.npz")]
    assert groups, f"no backbone outputs '{vcfg.backbone}/{tuples_name}/*.npz' under {a.backbone_roots}"
    paths = scene_paths(a.data_roots, tcfg.prepared)
    print(json.dumps({"corrections": name, "tuples": tuples_name, "groups": len(groups), "shard": a.shard, "num_shards": a.num_shards,
                      **dataclasses.asdict(cfg)}), flush=True)
    scene, sc, rows = None, None, []
    # round-robin over the sorted group files, so each shard sees every scene and N; the files of a scene are adjacent
    for path in groups[a.shard::a.num_shards]:
        records, meta = load_group(path)
        if meta["scene"] != scene:
            scene = meta["scene"]
            sc = PreparedScene.load(paths[scene])
        for k, (tname, rec) in enumerate(sorted(records.items())):
            if a.max_tuples_per_group and k >= a.max_tuples_per_group:
                break
            est = InitialEstimate.from_record(tname, rec)
            idx = est.frame_indices
            base = {"dataset": sc.dataset, "scene": scene, "n_views": est.n_views, "tuple_name": tname}
            rows += [{**base, "frame_i": int(idx[r["view_i"]]), "frame_j": int(idx[r["view_j"]]), **r}
                     for r in tuple_corrections(est, sc.gt_depth[idx], sc.gt_T[idx].astype(np.float64), cfg, ecfg, vcfg)]
        print(f"{os.path.basename(path)}: {len(records)} tuples", flush=True)
    df = pd.DataFrame(rows)
    out = os.path.join(a.out_root, name, tuples_name)
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "pairs.csv"), index=False)
    summary = summarize(df, cfg)
    summary.to_csv(os.path.join(out, "summary.csv"), index=False)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(run_metadata(a.config, {**dataclasses.asdict(cfg), "errors_config": dataclasses.asdict(ecfg),
                                          "evidence_config": dataclasses.asdict(vcfg), "tuples": tuples_name, "shard": a.shard,
                                          "num_shards": a.num_shards}, vcfg.seed), f, indent=1)
    print(f"{len(df)} pairs from {df.tuple_name.nunique()} tuples, {int(df.labelled.sum())} with all four errors measured", flush=True)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3g}"), flush=True)


if __name__ == "__main__":
    main()
