from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from collections import defaultdict

import numpy as np

from georeflect.backbones.store import load_group
from georeflect.data.locate import config_name, find_files, scene_paths
from georeflect.data.scene import PreparedScene
from georeflect.data.tuples import TuplesConfig
from georeflect.estimates import InitialEstimate
from georeflect.evidence import EvidenceConfig
from georeflect.reference_errors import ErrorConfig
from georeflect.runmeta import run_metadata
from georeflect.trained_correctors.inputs import CorrectorInputsConfig, log_ratio_file, save_scene, scene_arrays, scene_file, tuple_inputs

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# New - 2026-11-21
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--tuples", required=True)
    p.add_argument("--backbone-roots", nargs="+", required=True, help="searched recursively for <backbone>/<tuples>/*.npz")
    p.add_argument("--data-roots", nargs="+", required=True, help="searched recursively for <prepared>/scenes")
    p.add_argument("--out-root", required=True)
    p.add_argument("--max-tuples-per-group", type=int, default=0, help="0 = all")
    # shards split the scenes; every shard writes its own scene files, so they may share --out-root
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    a = p.parse_args()
    assert 0 <= a.shard < a.num_shards, (a.shard, a.num_shards)
    cfg, tcfg = CorrectorInputsConfig.from_json(a.config), TuplesConfig.from_json(a.tuples)
    ecfg = ErrorConfig.from_json(os.path.join(REPO, "configs", "errors", f"{cfg.errors}.json"))
    vcfg = EvidenceConfig.from_json(os.path.join(REPO, "configs", "evidence", f"{cfg.evidence}.json"))
    assert ecfg.backbone == vcfg.backbone, f"errors config is for '{ecfg.backbone}', evidence config for '{vcfg.backbone}'"
    name, tuples_name = config_name(a.config), config_name(a.tuples)
    groups = [f for f in find_files(a.backbone_roots, vcfg.backbone, tuples_name, "*.npz") if not f.endswith(".partial.npz")]
    assert groups, f"no backbone outputs '{vcfg.backbone}/{tuples_name}/*.npz' under {a.backbone_roots}"
    by_scene = defaultdict(list)
    for g in groups:
        by_scene[os.path.basename(g).split("__n")[0]].append(g)
    paths = scene_paths(a.data_roots, tcfg.prepared)
    scenes = sorted(by_scene)[a.shard::a.num_shards]
    out = os.path.join(a.out_root, name, tuples_name)
    print(json.dumps({"corrector_inputs": name, "tuples": tuples_name, "scenes": scenes, "shard": a.shard,
                      "num_shards": a.num_shards, **dataclasses.asdict(cfg)}), flush=True)
    for scene in scenes:
        t0 = time.time()
        sc = PreparedScene.load(paths[scene])
        tuples = []
        for g in sorted(by_scene[scene]):
            records, _ = load_group(g)
            for k, (tname, rec) in enumerate(sorted(records.items())):
                if a.max_tuples_per_group and k >= a.max_tuples_per_group:
                    break
                est = InitialEstimate.from_record(tname, rec)
                idx = est.frame_indices
                tuples.append((tname, tuple_inputs(est, sc.gt_depth[idx], sc.gt_T[idx].astype(np.float64), sc.images[idx],
                                                   cfg, ecfg, vcfg)))
        tuples.sort(key=lambda x: x[0])
        arrays, log_ratio = scene_arrays(tuples)
        meta = run_metadata(a.config, dataclasses.asdict(cfg), vcfg.seed)
        save_scene(out, scene, sc.dataset, arrays, log_ratio,
                   {**meta, "errors_config": dataclasses.asdict(ecfg), "evidence_config": dataclasses.asdict(vcfg),
                    "tuples": tuples_name})
        size = (os.path.getsize(scene_file(out, scene)) + os.path.getsize(log_ratio_file(out, scene))) / 1e6
        print(f"{scene}: {len(tuples)} tuples, {len(arrays['view_tuple'])} views, {len(arrays['pair_tuple'])} pairs, "
              f"{len(arrays['match_epe'])} matches, {size:.0f} MB, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
