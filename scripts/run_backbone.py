from __future__ import annotations

import argparse
import dataclasses
import os
import time
import zlib

import numpy as np
import torch

import georeflect.backbones  # noqa: F401
from georeflect.backbones.base import BACKBONES, BackboneConfig, queries_for_views
from georeflect.backbones.store import save_group
from georeflect.data.locate import config_name, load_manifest, scene_paths
from georeflect.data.scene import PreparedScene
from georeflect.data.tuples import TuplesConfig
from georeflect.runmeta import run_metadata


# New - 2026-11-09
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="backbone config")
    p.add_argument("--tuples", required=True, help="tuples config whose manifest is run")
    p.add_argument("--data-roots", nargs="+", required=True, help="searched recursively for <prepared>/scenes and tuples")
    p.add_argument("--out-root", required=True)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--num-shards", type=int, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-tuples-per-group", type=int, default=0, help="0 = all; >0 for smoke runs")
    # New - 2026-11-25
    p.add_argument("--checkpoint-roots", nargs="*", default=[], help="searched recursively for a local checkpoint file")
    # New - 2026-12-05: whole scenes per job, so that one job holds every tuple of its scenes
    p.add_argument("--scenes", nargs="*", default=None, help="only these scenes of the manifest; default: every scene")
    a = p.parse_args()
    assert 0 <= a.shard < a.num_shards
    cfg, tcfg = BackboneConfig.from_json(a.config), TuplesConfig.from_json(a.tuples)
    name, tuples_name = config_name(a.config), config_name(a.tuples)
    if a.device.startswith("cuda"):
        assert torch.cuda.is_available(), "no CUDA device; pass --device cpu only for a slow local test"
    torch.manual_seed(cfg.seed)
    scenes = scene_paths(a.data_roots, tcfg.prepared)
    manifest = load_manifest(a.data_roots, tcfg.prepared, tuples_name)
    if a.scenes is not None:
        unknown = sorted(set(a.scenes) - set(manifest.scene))
        assert not unknown, f"--scenes not in the manifest: {unknown}"
        manifest = manifest[manifest.scene.isin(a.scenes)]
    missing = sorted(set(manifest.scene) - set(scenes))
    assert not missing, f"manifest scenes without prepared data: {missing}"
    mine = manifest[manifest.index % a.num_shards == a.shard]
    print(f"{name} on {tuples_name}: {len(mine)} of {len(manifest)} tuples in shard {a.shard}/{a.num_shards}", flush=True)
    model = BACKBONES[cfg.backbone](cfg.checkpoint, cfg.precision, cfg.track_iters, a.device,
                                    checkpoint_roots=a.checkpoint_roots)
    out_dir = os.path.join(a.out_root, name, tuples_name)
    for (scene, n), g in mine.groupby(["scene", "n_views"], sort=True):
        path = os.path.join(out_dir, f"{scene}__n{n}__shard_{a.shard}_of_{a.num_shards}.npz")
        if os.path.exists(path):
            print(f"skip {path}: exists", flush=True)
            continue
        if a.max_tuples_per_group:
            g = g.head(a.max_tuples_per_group)
        sc = PreparedScene.load(scenes[scene])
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
        meta = run_metadata(a.config, dataclasses.asdict(cfg), cfg.seed)
        peak = round(torch.cuda.max_memory_allocated() / 1e9, 2) if a.device.startswith("cuda") else None
        meta.update({"tuples": tuples_name, "scene": scene, "n_views": int(n), "shard": a.shard,
                     "num_shards": a.num_shards, "seconds_per_tuple": seconds, "peak_memory_gb": peak,
                     "device": torch.cuda.get_device_name() if a.device.startswith("cuda") else a.device})
        save_group(path, records, meta)
        print(f"{scene} N={n}: {len(records)} tuples, {np.mean(list(seconds.values())):.2f} s/tuple, peak {peak} GB",
              flush=True)


if __name__ == "__main__":
    main()
