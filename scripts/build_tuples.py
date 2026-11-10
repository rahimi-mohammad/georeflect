from __future__ import annotations

import argparse
import dataclasses
import json
import os
import zlib

import numpy as np
import pandas as pd

from georeflect.data.overlap import pair_table
from georeflect.data.scene import PreparedScene
from georeflect.data.tuples import TUPLE_SAMPLERS, TuplesConfig, overlap_matrix, tuple_rows
from georeflect.runmeta import run_metadata


# New - 2026-11-09
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--data-root", required=True)
    a = p.parse_args()
    cfg = TuplesConfig.from_json(a.config)
    name = os.path.splitext(os.path.basename(a.config))[0]
    prep_dir = os.path.join(a.data_root, cfg.prepared)
    scene_files = sorted(f for f in os.listdir(os.path.join(prep_dir, "scenes")) if f.endswith(".npz"))
    assert scene_files, f"no prepared scenes in {prep_dir}/scenes"
    sampler = TUPLE_SAMPLERS[cfg.sampler]
    print(json.dumps({"tuples": name, "scenes": len(scene_files), **dataclasses.asdict(cfg)}, indent=1), flush=True)

    pair_dir = os.path.join(prep_dir, cfg.overlap.dirname())
    os.makedirs(pair_dir, exist_ok=True)
    rows = []
    for fname in scene_files:
        scene = PreparedScene.load(os.path.join(prep_dir, "scenes", fname))
        # 1. pairwise overlap from reference depth and poses, cached per overlap config
        pair_path = os.path.join(pair_dir, f"{scene.scene}.csv")
        if os.path.exists(pair_path):
            pairs = pd.read_csv(pair_path)
        else:
            pairs = pair_table(scene, cfg.overlap)
            pairs.to_csv(pair_path, index=False)
        O = overlap_matrix(pairs, scene.n_frames)
        # 2. sample tuples for each N with a seed fixed by (seed, scene, N)
        for n in cfg.n_views:
            rng = np.random.default_rng([cfg.seed, zlib.crc32(scene.scene.encode()), n])
            tuples = sampler(O, n, cfg.tuples_per_scene, cfg.sampler_config, rng)
            rows += tuple_rows(scene.dataset, scene.scene, scene.frame_names, pairs, tuples,
                               cfg.sampler_config.overlap_bins)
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
