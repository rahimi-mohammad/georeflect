from __future__ import annotations

import argparse
import os

from georeflect.backbones.compose import SHARED_FIELDS, TRACK_FIELDS
from georeflect.backbones.store import load_group, save_group
from georeflect.data.locate import config_name, find_files


# New - 2026-11-30: the tracks of a backbone without its depth, small enough to move between accounts
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="backbone config")
    p.add_argument("--tuples", required=True)
    p.add_argument("--backbone-roots", nargs="+", required=True, help="searched recursively for <backbone>/<tuples>/*.npz")
    p.add_argument("--out-root", required=True)
    a = p.parse_args()
    name, tuples_name = config_name(a.config), config_name(a.tuples)
    groups = [f for f in find_files(a.backbone_roots, name, tuples_name, "*.npz") if not f.endswith(".partial.npz")]
    assert groups, f"no backbone outputs '{name}/{tuples_name}/*.npz' under {a.backbone_roots}"
    for path in groups:
        records, meta = load_group(path)
        tracks = {t: {k: rec[k] for k in TRACK_FIELDS + SHARED_FIELDS} for t, rec in records.items()}
        save_group(os.path.join(a.out_root, name, tuples_name, os.path.basename(path)), tracks, meta)
        print(f"{os.path.basename(path)}: tracks of {len(tracks)} tuples", flush=True)


if __name__ == "__main__":
    main()
