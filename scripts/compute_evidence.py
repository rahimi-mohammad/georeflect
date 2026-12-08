from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import os
import zlib
from typing import Iterator, Tuple

import numpy as np
import pandas as pd

from georeflect.backbones.base import BackboneConfig, queries_for_views
from georeflect.backbones.compose import backbone_config
from georeflect.backbones.store import load_group
from georeflect.data.locate import config_name, find_files, load_manifest, scene_paths
from georeflect.data.scene import PreparedScene
from georeflect.data.tuples import TuplesConfig
from georeflect.estimates import InitialEstimate
from georeflect.evidence import EvidenceConfig, needs_images, tuple_evidence
from georeflect.reference import reference_estimate
from georeflect.registry import Registry
from georeflect.runmeta import run_metadata

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ESTIMATE_SOURCES: Registry = Registry("estimate source")
FEATURES = ["reproj_median_px", "reproj_inlier_frac", "vis_violation_frac", "epi_sampson_median_px", "epi_inlier_frac",
            "pose_rotation_gap_deg", "pose_direction_gap_deg", "scale_log_ratio_i", "scale_log_ratio_j",
            "cycle_rotation_median_deg"]


# New - 2026-11-09
@ESTIMATE_SOURCES.register("backbone")
def from_backbone(a, cfg: EvidenceConfig, bcfg: BackboneConfig, tcfg: TuplesConfig) -> Iterator[Tuple[str, InitialEstimate]]:
    tuples_name = config_name(a.tuples)
    groups = [f for f in find_files(a.backbone_roots, cfg.backbone, tuples_name, "*.npz") if not f.endswith(".partial.npz")]
    assert groups, f"no backbone outputs '{cfg.backbone}/{tuples_name}/*.npz' under {a.backbone_roots}"
    # New - 2026-11-12: round-robin over the sorted group files, so each shard sees every scene and N
    for path in groups[a.shard::a.num_shards]:
        records, meta = load_group(path)
        for k, (name, rec) in enumerate(sorted(records.items())):
            if a.max_tuples_per_group and k >= a.max_tuples_per_group:
                break
            yield meta["scene"], InitialEstimate.from_record(name, rec)


# New - 2026-11-12
# groups and manifest rows come sorted by scene, so the two latest scenes are all that is ever reused
@functools.lru_cache(maxsize=2)
def load_scene(roots: Tuple[str, ...], prepared: str, scene: str) -> PreparedScene:
    # each prepared scene is read once per run, for the reference source and for the images
    paths = scene_paths(list(roots), prepared)
    assert scene in paths, f"no prepared scene '{scene}' under {list(roots)}"
    return PreparedScene.load(paths[scene])


# New - 2026-11-12
@ESTIMATE_SOURCES.register("reference")
def from_reference(a, cfg: EvidenceConfig, bcfg: BackboneConfig, tcfg: TuplesConfig) -> Iterator[Tuple[str, InitialEstimate]]:
    # the reference geometry as G^(0), with the backbone's query points: its evidence should be zero
    manifest = load_manifest(a.data_roots, tcfg.prepared, config_name(a.tuples))
    # New - 2026-11-12: round-robin over (scene, N) groups, as for the backbone source
    for k, ((scene, n), g) in enumerate(manifest.groupby(["scene", "n_views"], sort=True)):
        if k % a.num_shards != a.shard:
            continue
        if a.max_tuples_per_group:
            g = g.head(a.max_tuples_per_group)
        sc = load_scene(tuple(a.data_roots), tcfg.prepared, scene)
        H, W = sc.images.shape[1:3]
        for row in g.itertuples():
            idx = np.array([int(i) for i in row.frame_indices.split()])
            rng = np.random.default_rng([bcfg.seed, zlib.crc32(row.tuple_name.encode())])
            q = queries_for_views(bcfg.query_sampler, len(idx), H, W, bcfg.queries_per_view, rng)
            yield scene, reference_estimate(row.tuple_name, idx, sc.gt_depth[idx], sc.gt_T[idx], sc.K[idx],
                                            [x.astype(np.float64) for x in q], cfg.reference_depth_rel_tol)


# New - 2026-11-12
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--tuples", required=True, help="tuples config")
    p.add_argument("--source", required=True, choices=ESTIMATE_SOURCES.names())
    p.add_argument("--backbone-roots", nargs="*", default=[])
    p.add_argument("--data-roots", nargs="+", required=True)
    p.add_argument("--out-root", required=True)
    p.add_argument("--max-tuples-per-group", type=int, default=0, help="0 = all")
    # New - 2026-11-12: shards write the same relative path, so give each its own --out-root
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    a = p.parse_args()
    assert 0 <= a.shard < a.num_shards, (a.shard, a.num_shards)
    cfg = EvidenceConfig.from_json(a.config)
    # New - 2026-11-26: also resolves a tracks-of output such as VGGT-Omega geometry with VGGT-1B tracks
    bcfg = backbone_config(REPO, cfg.backbone)
    tcfg = TuplesConfig.from_json(a.tuples)
    name, tuples_name = config_name(a.config), config_name(a.tuples)
    print(json.dumps({"evidence": name, "source": a.source, "tuples": tuples_name, "shard": a.shard, "num_shards": a.num_shards,
                      **dataclasses.asdict(cfg)}), flush=True)
    use_images = needs_images(cfg)
    rows = []
    for scene, est in ESTIMATE_SOURCES[a.source](a, cfg, bcfg, tcfg):
        idx = est.frame_indices
        images = load_scene(tuple(a.data_roots), tcfg.prepared, scene).images[idx] if use_images else None
        base = {"scene": scene, "n_views": est.n_views, "tuple_name": est.tuple_name}
        rows += [{**base, "frame_i": int(idx[r["view_i"]]), "frame_j": int(idx[r["view_j"]]), **r}
                 for r in tuple_evidence(est, cfg, images)]
    df = pd.DataFrame(rows)
    out = os.path.join(a.out_root, name, a.source, tuples_name)
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "pairs.csv"), index=False)
    # a column's group is the text before its first underscore, and valid_<group> is its validity flag
    features = FEATURES + [c for c in df.columns if c.split("_")[0] in cfg.extra_groups]
    valid = {f: f"valid_{f.split('_')[0]}" for f in features}
    summary = []
    for f in features:
        v = df.loc[df[valid[f]] == 1, f].abs()
        summary.append({"feature": f, "valid_pairs": int(v.notna().sum()), "valid_frac": float((df[valid[f]] == 1).mean()),
                        "median_abs": v.median(), "p90_abs": v.quantile(0.9), "p99_abs": v.quantile(0.99), "max_abs": v.max()})
    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(out, "summary.csv"), index=False)
    with open(os.path.join(out, "meta.json"), "w") as fh:
        json.dump(run_metadata(a.config, {**dataclasses.asdict(cfg), "source": a.source, "tuples": tuples_name,
                                          "shard": a.shard, "num_shards": a.num_shards}, cfg.seed),
                  fh, indent=1)
    print(f"{len(df)} pairs from {df.tuple_name.nunique()} tuples", flush=True)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3g}"), flush=True)


if __name__ == "__main__":
    main()
