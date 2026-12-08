from __future__ import annotations

import argparse
import dataclasses
import json
import os
import zlib

import numpy as np
import pandas as pd

from georeflect.data.locate import TEXT_COLUMNS, config_name, find_files, scene_paths
from georeflect.data.overlap import pair_table
from georeflect.data.scene import PreparedScene
from georeflect.data.tuples import DATASET_SAMPLERS, TUPLE_SAMPLERS, TuplesConfig, overlap_matrix, tuple_rows
from georeflect.runmeta import run_metadata


# New - 2026-12-04: pairwise overlap from reference depth and poses, reused if any root already has it
def scene_pairs(scene: PreparedScene, cfg: TuplesConfig, roots: list, prep_dir: str) -> pd.DataFrame:
    cached = find_files(roots, cfg.prepared, cfg.overlap.dirname(), f"{scene.scene}.csv")
    if cached:
        return pd.read_csv(cached[0], dtype=TEXT_COLUMNS)
    pairs = pair_table(scene, cfg.overlap)
    os.makedirs(os.path.join(prep_dir, cfg.overlap.dirname()), exist_ok=True)
    pairs.to_csv(os.path.join(prep_dir, cfg.overlap.dirname(), f"{scene.scene}.csv"), index=False)
    return pairs


# New - 2026-11-09
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--data-roots", nargs="+", required=True, help="searched recursively for <prepared>/scenes")
    p.add_argument("--out-root", required=True, help="manifest and new pair tables go to <out-root>/<prepared>")
    a = p.parse_args()
    cfg = TuplesConfig.from_json(a.config)
    name = config_name(a.config)
    scenes = scene_paths(a.data_roots, cfg.prepared)
    label = cfg.overlap_label()
    print(json.dumps({"tuples": name, "scenes": len(scenes), **dataclasses.asdict(cfg)}, indent=1), flush=True)

    prep_dir = os.path.join(a.out_root, cfg.prepared)
    roots = a.data_roots + [a.out_root]
    rows = []
    # New - 2026-12-04: a dataset-level sampler sees the overlap of every scene before it draws
    if cfg.sampler in DATASET_SAMPLERS:
        tables, info = {}, {}
        for scene_name in sorted(scenes):
            scene = PreparedScene.load(scenes[scene_name])
            tables[scene_name] = scene_pairs(scene, cfg, roots, prep_dir)
            info[scene_name] = (scene.dataset, scene.frame_names)
            print(f"{scene_name}: {scene.n_frames} frames, {len(tables[scene_name])} pairs", flush=True)
        overlaps = {s: overlap_matrix(tables[s], len(info[s][1])) for s in tables}
        chosen = DATASET_SAMPLERS[cfg.sampler](overlaps, cfg.sampler_config, cfg.seed)
        for s in sorted(chosen):
            rows += tuple_rows(info[s][0], s, info[s][1], tables[s], chosen[s], label)
            print(f"{s}: N=2 -> {len(chosen[s])} pairs", flush=True)
    else:
        sampler = TUPLE_SAMPLERS[cfg.sampler]
        for scene_name in sorted(scenes):
            scene = PreparedScene.load(scenes[scene_name])
            pairs = scene_pairs(scene, cfg, roots, prep_dir)
            O = overlap_matrix(pairs, scene.n_frames)
            # sample tuples for each N with a seed fixed by (seed, scene, N)
            for n in cfg.n_views:
                rng = np.random.default_rng([cfg.seed, zlib.crc32(scene.scene.encode()), n])
                tuples = sampler(O, n, cfg.tuples_per_scene, cfg.sampler_config, rng)
                rows += tuple_rows(scene.dataset, scene.scene, scene.frame_names, pairs, tuples, label)
                print(f"{scene.scene}: N={n} -> {len(tuples)} tuples", flush=True)

    out_dir = os.path.join(prep_dir, "tuples")
    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    counts = df.pivot_table(index="scene", columns=["n_views", "overlap_bin"], values="tuple_name",
                            aggfunc="count", fill_value=0)
    counts.to_csv(os.path.join(out_dir, f"{name}_counts.csv"))
    with open(os.path.join(out_dir, f"{name}_meta.json"), "w") as f:
        json.dump(run_metadata(a.config, dataclasses.asdict(cfg), cfg.seed), f, indent=1)
    print(counts.to_string(), flush=True)


if __name__ == "__main__":
    main()
