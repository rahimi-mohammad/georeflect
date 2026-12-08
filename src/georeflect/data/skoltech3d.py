from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, fields
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image

from georeflect.data.cameras import corner_to_center_K, scaled_pinhole_corner, vggt_output_hw
from georeflect.data.colmap import read_cameras_txt, read_images_txt
from georeflect.data.datasets import DATASETS, PrepareConfig
from georeflect.data.remote_zip import fetch_members
from georeflect.data.resample import resample_view
from georeflect.data.scene import PreparedScene

# New - 2026-12-04: archives of the Skoltech3D release and the members the reader needs (sk3d_data README and conf.tsv)
CALIBRATION_ARCHIVE = "dataset.all.calibration.zip"
DEPTH_ARCHIVE = "addons.all.proj_depth.{depth}@{camera}.undist.zip"
IMAGE_ARCHIVE = "dataset.{scene}.{camera}.rgb.undistorted.zip"
CAMERAS_MEMBER = "dataset/calibration/{camera}/rgb/cameras.txt"
POSES_MEMBER = "dataset/{scene}/{camera}/rgb/images.txt"
DEPTH_MEMBER = "addons/{scene}/proj_depth/{depth}@{camera}.undist/{position:04d}.png"
IMAGE_MEMBER = "dataset/{scene}/{camera}/rgb/undistorted/{light}/{position:04d}.png"
DOWNLOAD_WORKERS = 16


def unpack_float32(rgba: np.ndarray) -> np.ndarray:
    # (H, W, 4) uint8, little-endian float32 per pixel -> (H, W) float32; the depth maps hold metres, NaN without a surface
    assert rgba.dtype == np.uint8 and rgba.ndim == 3 and rgba.shape[2] == 4, (rgba.dtype, rgba.shape)
    return np.ascontiguousarray(rgba).view("<f4")[..., 0]


# New - 2026-12-04
@dataclass(frozen=True)
class Skoltech3DParams:
    camera: str
    light: str
    depth: str
    positions: int

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Skoltech3DParams":
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"dataset_params keys {sorted(d)} != expected {sorted(names)}"
        p = cls(**d)
        assert 0 < p.positions <= 100, p
        return p

    def members(self, scene: str) -> Dict[str, List[str]]:
        k = dict(scene=scene, camera=self.camera, depth=self.depth, light=self.light)
        return {CALIBRATION_ARCHIVE: [CAMERAS_MEMBER.format(**k), POSES_MEMBER.format(**k)],
                DEPTH_ARCHIVE.format(**k): [DEPTH_MEMBER.format(position=i, **k) for i in range(self.positions)],
                IMAGE_ARCHIVE.format(**k): [IMAGE_MEMBER.format(position=i, **k) for i in range(self.positions)]}


@DATASETS.register("skoltech3d")
class Skoltech3D:
    raw_is_temporary = True
    camera_model = "PINHOLE"

    def fetch(self, scene: str, raw_root: str, cfg: PrepareConfig) -> str:
        assert "{archive}" in cfg.url_template, "skoltech3d needs url_template with {archive}"
        p = Skoltech3DParams.from_dict(cfg.dataset_params)
        folder = os.path.join(raw_root, scene)
        for archive, names in p.members(scene).items():
            n = fetch_members(cfg.url_template.format(archive=archive), names, folder, DOWNLOAD_WORKERS)
            print(f"  {scene}: {len(names)} files from {archive}, {n / 1e6:.0f} MB fetched", flush=True)
        return folder

    def prepare(self, raw_scene_dir: str, scene: str, cfg: PrepareConfig) -> PreparedScene:
        p = Skoltech3DParams.from_dict(cfg.dataset_params)
        k = dict(scene=scene, camera=p.camera, depth=p.depth, light=p.light)
        cams = read_cameras_txt(os.path.join(raw_scene_dir, CAMERAS_MEMBER.format(**k)))
        assert len(cams) == 1, f"expected one camera, got {sorted(cams)}"
        cam = next(iter(cams.values()))
        assert cam.model == self.camera_model, f"expected a {self.camera_model} camera for the undistorted images, got {cam.model}"
        views = {v.name: v for v in read_images_txt(os.path.join(raw_scene_dir, POSES_MEMBER.format(**k)))}
        hw = (cam.height, cam.width)
        dst_hw = vggt_output_hw(hw, cfg.image_width, cfg.size_multiple)
        K_corner = scaled_pinhole_corner(torch.as_tensor(cam.params), hw, dst_hw)
        K = corner_to_center_K(K_corner).numpy()
        names, imgs, deps, Ts, valid = [], [], [], [], []
        for i in range(p.positions):
            v = views[f"{i:04d}.png"]
            rgb = np.asarray(Image.open(os.path.join(raw_scene_dir, IMAGE_MEMBER.format(position=i, **k))).convert("RGB"))
            depth = unpack_float32(np.asarray(Image.open(os.path.join(raw_scene_dir, DEPTH_MEMBER.format(position=i, **k)))))
            assert rgb.shape[:2] == hw and depth.shape == hw, (rgb.shape, depth.shape, hw)
            depth = np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype(np.float32)
            img, dep = resample_view(rgb, depth, self.camera_model, cam.params, K_corner, dst_hw, cfg.footprint)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = v.R, v.t
            names.append(f"{i:04d}"), imgs.append(img), deps.append(dep), Ts.append(T), valid.append(float(np.mean(depth > 0)))
        D = np.stack(deps)
        meta = {"source_hw": list(hw), "camera_model": cam.model, **dataclasses.asdict(p),
                "fx_source_px": float(cam.params[0]), "source_depth_valid_share_median": float(np.median(valid)),
                "object_depth_median_m": float(np.median(D[D > 0])) if (D > 0).any() else None}
        print(f"  {scene}: {p.positions} views, depth valid {np.mean(D > 0):.3f}", flush=True)
        return PreparedScene("skoltech3d", scene, names, np.stack(imgs), np.repeat(K[None], p.positions, 0), D,
                             np.stack(Ts), meta)
