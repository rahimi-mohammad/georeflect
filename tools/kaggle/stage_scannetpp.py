from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import sys
from typing import List

from kjob import ROOT

sys.path.insert(0, os.path.join(ROOT, "src"))

from georeflect.data.colmap import filter_images_txt, filter_points3d_txt  # noqa: E402
from georeflect.data.datasets import PrepareConfig  # noqa: E402
from georeflect.data.scannetpp import ScanNetPPDSLR, ScanNetPPParams, mask_name, select_frames  # noqa: E402
from georeflect.runmeta import code_revision  # noqa: E402


# New - 2026-11-12
def _link(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        if not os.path.isfile(src) or os.path.lexists(dst):
            raise
        shutil.copy2(src, dst)


# New - 2026-11-12
def _visible_files(folder: str) -> List[str]:
    return sorted(f for f in os.listdir(folder) if not f.startswith("."))


# New - 2026-11-12
def stage_scene(scene_src: str, scene_dst: str, params: ScanNetPPParams) -> int:
    layout = ScanNetPPDSLR
    scene = os.path.basename(scene_dst)
    src_dslr = os.path.join(scene_src, layout.dslr_dir)
    names = select_frames(src_dslr, params)
    if os.path.isdir(scene_dst):
        staged = _visible_files(os.path.join(scene_dst, layout.dslr_dir, layout.image_dir))
        assert staged == names, f"{scene_dst} holds other frames than the config selects; delete it to restage"
        print(f"{scene}: already staged, {len(names)} frames", flush=True)
        return len(names)
    tmp = scene_dst + ".partial"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp_dslr = os.path.join(tmp, layout.dslr_dir)
    # 1. selected images and their anonymization masks
    for name in names:
        _link(os.path.join(src_dslr, layout.image_dir, name), os.path.join(tmp_dslr, layout.image_dir, name))
        _link(os.path.join(src_dslr, layout.mask_dir, mask_name(name)),
              os.path.join(tmp_dslr, layout.mask_dir, mask_name(name)))
    # 2. files kept unchanged
    for rel in (os.path.join(layout.dslr_dir, layout.transforms_file),
                os.path.join(layout.dslr_dir, layout.train_test_file),
                os.path.join(layout.dslr_dir, layout.colmap_dir, "cameras.txt"), layout.mesh_file, layout.mesh_mask_file):
        _link(os.path.join(scene_src, rel), os.path.join(tmp, rel))
    # 3. COLMAP images and points cut to the selected frames
    src_colmap, tmp_colmap = os.path.join(src_dslr, layout.colmap_dir), os.path.join(tmp_dslr, layout.colmap_dir)
    ids = filter_images_txt(os.path.join(src_colmap, "images.txt"), os.path.join(tmp_colmap, "images.txt"), names)
    kept = filter_points3d_txt(os.path.join(src_colmap, "points3D.txt"), os.path.join(tmp_colmap, "points3D.txt"), ids)
    os.rename(tmp, scene_dst)
    print(f"{scene}: {len(names)} frames, {kept} of {len(ids)} observed SfM points", flush=True)
    return len(names)


# New - 2026-11-12
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="prepare config of the scannetpp dataset")
    p.add_argument("--src", required=True, help="folder holding data/<scene>, e.g. datasets/scannetpp")
    p.add_argument("--dir", required=True, help="staging folder; its content becomes the Kaggle dataset")
    a = p.parse_args()
    cfg = PrepareConfig.from_json(a.config)
    assert cfg.dataset == "scannetpp", f"{a.config} prepares '{cfg.dataset}', not scannetpp"
    params = ScanNetPPParams.from_dict(cfg.dataset_params)
    src, dst = os.path.realpath(a.src), os.path.realpath(a.dir)
    assert os.path.commonpath([src, dst]) not in (src, dst), f"--dir {dst} and --src {src} must not contain each other"
    name = os.path.splitext(os.path.basename(a.config))[0]
    print(json.dumps({"stage": name, "src": src, "dir": dst, "scenes": len(cfg.scenes),
                      "dataset_params": cfg.dataset_params}, indent=1), flush=True)
    os.makedirs(dst, exist_ok=True)
    frames = {s: stage_scene(os.path.join(src, "data", s), os.path.join(dst, s), params) for s in cfg.scenes}
    paths = [os.path.join(r, f) for s in cfg.scenes for r, _, fs in os.walk(os.path.join(dst, s)) for f in fs]
    meta = {"prepare_config": name, "dataset_params": cfg.dataset_params, "scenes": cfg.scenes,
            "frames_per_scene": frames, "files": len(paths), "bytes": sum(os.path.getsize(q) for q in paths),
            "date": datetime.datetime.now().isoformat(timespec="seconds"), "code_revision": code_revision()}
    with open(os.path.join(dst, "staging_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"staged {len(frames)} scenes, {meta['files']} files, {meta['bytes'] / 1e9:.2f} GB in {dst}", flush=True)


if __name__ == "__main__":
    main()
