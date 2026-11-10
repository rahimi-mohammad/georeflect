from __future__ import annotations

import argparse
import glob
import os
import time
import zlib
from typing import List

import numpy as np
import pandas as pd
import torch

import georeflect.backbones  # noqa: F401
from georeflect.backbones.base import BACKBONES, BackboneConfig, queries_for_views
from georeflect.backbones.store import save_group
from georeflect.data.scene import PreparedScene
from georeflect.runmeta import run_metadata


# New - 2026-11-09
def prepared_dirs(roots: List[str], prepared: str) -> List[str]:
    dirs = sorted({d for r in roots for d in glob.glob(os.path.join(r, "**", prepared), recursive=True)
                   if os.path.isdir(os.path.join(d, "scenes"))})
    assert dirs, f"no '{prepared}/scenes' under {roots}"
    return dirs


def load_manifest(dirs: List[str], tuples: str) -> pd.DataFrame:
    parts = [pd.read_csv(p) for d in dirs for p in [os.path.join(d, "tuples", f"{tuples}.csv")] if os.path.exists(p)]
    assert parts, f"no tuple manifest '{tuples}.csv' in {dirs}"
    m = pd.concat(parts).drop_duplicates("tuple_name")
    return m.sort_values(["scene", "n_views", "tuple_name"]).reset_index(drop=True)


def scene_file(dirs: List[str], scene: str) -> str:
    hits = [p for d in dirs for p in [os.path.join(d, "scenes", f"{scene}.npz")] if os.path.exists(p)]
    assert hits, f"scene {scene} not found in {dirs}"
    return hits[0]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--data-roots", nargs="+", required=True, help="searched recursively for <prepared>/scenes")
    p.add_argument("--out-root", required=True)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--num-shards", type=int, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-tuples-per-group", type=int, default=0, help="0 = all; >0 for smoke runs")
    a = p.parse_args()
    assert 0 <= a.shard < a.num_shards
    cfg = BackboneConfig.from_json(a.config)
    name = os.path.splitext(os.path.basename(a.config))[0]
    if a.device.startswith("cuda"):
        assert torch.cuda.is_available(), "no CUDA device; pass --device cpu only for a slow local test"
    torch.manual_seed(cfg.seed)
    dirs = prepared_dirs(a.data_roots, cfg.prepared)
    manifest = load_manifest(dirs, cfg.tuples)
    mine = manifest[manifest.index % a.num_shards == a.shard]
    print(f"{name}: {len(mine)} of {len(manifest)} tuples in shard {a.shard}/{a.num_shards} from {dirs}", flush=True)
    model = BACKBONES[cfg.backbone](cfg.checkpoint, cfg.precision, cfg.track_iters, a.device)
    out_dir = os.path.join(a.out_root, name)
    for (scene, n), g in mine.groupby(["scene", "n_views"], sort=True):
        path = os.path.join(out_dir, f"{scene}__n{n}__shard_{a.shard}_of_{a.num_shards}.npz")
        if os.path.exists(path):
            print(f"skip {path}: exists", flush=True)
            continue
        if a.max_tuples_per_group:
            g = g.head(a.max_tuples_per_group)
        sc = PreparedScene.load(scene_file(dirs, scene))
        H, W = sc.images.shape[1:3]
        records, seconds = {}, {}
        if a.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        for row in g.itertuples():
            idx = np.array([int(i) for i in row.frame_indices.split()])
            rng = np.random.default_rng([cfg.seed, zlib.crc32(row.tuple_name.encode())])
            queries = queries_for_views(cfg.query_sampler, n, H, W, cfg.queries_per_view, rng)
            t0 = time.time()
            out = model.predict(sc.images[idx], queries)
            seconds[row.tuple_name] = round(time.time() - t0, 3)
            rec = out.to_record()
            rec.update({"frame_indices": idx.astype(np.int16), "K": sc.K[idx], "gt_T": sc.gt_T[idx]})
            records[row.tuple_name] = rec
        meta = run_metadata(a.config, dict(vars(cfg)), cfg.seed)
        meta.update({"scene": scene, "n_views": int(n), "shard": a.shard, "num_shards": a.num_shards,
                     "prepared_dirs": dirs, "seconds_per_tuple": seconds,
                     "device": torch.cuda.get_device_name() if a.device.startswith("cuda") else a.device,
                     "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if a.device.startswith("cuda") else None})
        save_group(path, records, meta)
        print(f"{scene} N={n}: {len(records)} tuples, {np.mean(list(seconds.values())):.2f} s/tuple, "
              f"peak {meta['peak_memory_gb']} GB", flush=True)


if __name__ == "__main__":
    main()
