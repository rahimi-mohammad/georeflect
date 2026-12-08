from __future__ import annotations

import argparse
import dataclasses
import os

import numpy as np

from georeflect.backbones.compose import SHARED_FIELDS, TRACK_FIELDS, TracksOfConfig, attach_tracks
from georeflect.backbones.store import load_group, save_group
from georeflect.data.locate import config_name, find_files
from georeflect.runmeta import run_metadata


# New - 2026-11-25
def track_records(paths, names):
    out = {}
    for path in paths:
        with np.load(path) as z:
            for name in names:
                if f"{name}/tracks_uv" in z.files:
                    assert name not in out, f"tuple {name} appears twice in the track outputs"
                    out[name] = {k: z[f"{name}/{k}"] for k in TRACK_FIELDS + SHARED_FIELDS}
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="tracks-of config: geometry backbone and tracks backbone")
    p.add_argument("--tuples", required=True)
    p.add_argument("--backbone-roots", nargs="+", required=True, help="searched recursively for <backbone>/<tuples>/*.npz")
    p.add_argument("--out-root", required=True)
    a = p.parse_args()
    cfg = TracksOfConfig.from_json(a.config)
    name, tuples_name = config_name(a.config), config_name(a.tuples)
    complete =lambda fs: [f for f in fs if not f.endswith(".partial.npz")]  # noqa: E731
    groups = complete(find_files(a.backbone_roots, cfg.geometry, tuples_name, "*.npz"))
    assert groups, f"no geometry outputs '{cfg.geometry}/{tuples_name}/*.npz' under {a.backbone_roots}"
    out_dir = os.path.join(a.out_root, name, tuples_name)
    for path in groups:
        records, meta = load_group(path)
        scene, n = meta["scene"], meta["n_views"]
        tracks = track_records(complete(find_files(a.backbone_roots, cfg.tracks, tuples_name, f"{scene}__n{n}__shard_*.npz")),
                               sorted(records))
        missing = sorted(set(records) - set(tracks))
        assert not missing, f"{len(missing)} tuples of {os.path.basename(path)} have no tracks, e.g. {missing[:3]}"
        merged = {t: attach_tracks(rec, tracks[t]) for t, rec in records.items()}
        meta = {**meta, "tracks_of": run_metadata(a.config, dataclasses.asdict(cfg), seed=None)}
        save_group(os.path.join(out_dir, os.path.basename(path)), merged, meta)
        print(f"{os.path.basename(path)}: {len(merged)} tuples with tracks of {cfg.tracks}", flush=True)


if __name__ == "__main__":
    main()
