from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from collections import defaultdict

from georeflect.backbones.store import load_group
from georeflect.data.locate import config_name, find_files, scene_paths
from georeflect.data.scene import PreparedScene
from georeflect.data.tuples import TuplesConfig
from georeflect.diagnoser.pair_maps import PairMapsConfig, save_scene, scene_arrays, tuple_maps
from georeflect.runmeta import run_metadata


# New - 2026-11-10
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--tuples", required=True)
    p.add_argument("--backbone-roots", nargs="+", required=True, help="searched recursively for <backbone>/<tuples>/*.npz")
    p.add_argument("--data-roots", nargs="+", required=True, help="searched recursively for <prepared>/scenes")
    p.add_argument("--out-root", required=True)
    a = p.parse_args()
    cfg, tcfg = PairMapsConfig.from_json(a.config), TuplesConfig.from_json(a.tuples)
    name, tuples_name = config_name(a.config), config_name(a.tuples)
    groups = [f for f in find_files(a.backbone_roots, cfg.backbone, tuples_name, "*.npz") if not f.endswith(".partial.npz")]
    assert groups, f"no backbone outputs '{cfg.backbone}/{tuples_name}/*.npz' under {a.backbone_roots}"
    by_scene = defaultdict(list)
    for g in groups:
        by_scene[os.path.basename(g).split("__n")[0]].append(g)
    paths = scene_paths(a.data_roots, tcfg.prepared)
    print(json.dumps({"pair_maps": name, "tuples": tuples_name, "scenes": sorted(by_scene), **dataclasses.asdict(cfg)}), flush=True)
    for scene in sorted(by_scene):
        t0 = time.time()
        sc = PreparedScene.load(paths[scene])
        # 1. per tuple: low-resolution views and per-match residuals, 2. one file per scene
        tuples = []
        for g in sorted(by_scene[scene]):
            records, _ = load_group(g)
            for tname, rec in sorted(records.items()):
                tuples.append((tname, tuple_maps(rec, sc.images[rec["frame_indices"].astype(int)], cfg)))
        tuples.sort(key=lambda x: x[0])
        arrays = scene_arrays(tuples)
        out = os.path.join(a.out_root, name, tuples_name, f"{scene}.npz")
        save_scene(out, scene, arrays, run_metadata(a.config, {**dataclasses.asdict(cfg), "tuples": tuples_name}, None))
        print(f"{scene}: {len(tuples)} tuples, {len(arrays['pair_i'])} pairs, {len(arrays['match_value'])} match entries, "
              f"{os.path.getsize(out) / 1e6:.0f} MB, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
