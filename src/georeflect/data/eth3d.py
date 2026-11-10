from __future__ import annotations

import os

import numpy as np
import torch
from PIL import Image

from georeflect.data.cameras import CAMERA_MODELS, corner_to_center_K, scaled_pinhole_corner, vggt_output_hw
from georeflect.data.colmap import read_cameras_txt, read_images_txt, read_points3d_txt
from georeflect.data.datasets import DATASETS, PrepareConfig, download, extract_7z
from georeflect.data.resample import resample_view
from georeflect.data.scene import PreparedScene


# New - 2026-11-09
@DATASETS.register("eth3d")
class ETH3DHighRes:
    calib_dir = "dslr_calibration_jpg"
    image_dir = "images"
    depth_dir = "ground_truth_depth"

    def fetch(self, scene: str, raw_root: str, cfg: PrepareConfig) -> str:
        os.makedirs(raw_root, exist_ok=True)
        for kind, subdir in cfg.archive_subdirs.items():
            if os.path.isdir(os.path.join(raw_root, scene, subdir)):
                continue
            archive = os.path.join(raw_root, f"{scene}_{kind}.7z")
            download(cfg.url_template.format(scene=scene, kind=kind), archive)
            extract_7z(archive, raw_root)
            os.remove(archive)
            assert os.path.isdir(os.path.join(raw_root, scene, subdir)), f"{archive} did not contain {scene}/{subdir}"
        return os.path.join(raw_root, scene)

    def prepare(self, raw_scene_dir: str, scene: str, cfg: PrepareConfig) -> PreparedScene:
        cal = os.path.join(raw_scene_dir, self.calib_dir)
        cams = read_cameras_txt(os.path.join(cal, "cameras.txt"))
        views = sorted(read_images_txt(os.path.join(cal, "images.txt")), key=lambda im: im.name)
        points = read_points3d_txt(os.path.join(cal, "points3D.txt"))
        names, imgs, deps, Ks, Ts, sfm_ratio = [], [], [], [], [], []
        for v in views:
            cam = cams[v.camera_id]
            assert cam.model in CAMERA_MODELS, f"camera model {cam.model} not registered"
            H, W = cam.height, cam.width
            rgb = np.asarray(Image.open(os.path.join(raw_scene_dir, self.image_dir, v.name)).convert("RGB"))
            assert rgb.shape[:2] == (H, W), (v.name, rgb.shape, (H, W))
            raw_depth = np.fromfile(os.path.join(raw_scene_dir, self.depth_dir, v.name), dtype=np.float32)
            assert raw_depth.size == H * W, (v.name, raw_depth.size)
            dst_hw = vggt_output_hw((H, W), cfg.image_width, cfg.size_multiple)
            K_corner = scaled_pinhole_corner(torch.as_tensor(cam.params), (H, W), dst_hw)
            img, dep = resample_view(rgb, raw_depth.reshape(H, W), cam.model, cam.params, K_corner, dst_hw,
                                     cfg.footprint)
            K = corner_to_center_K(K_corner).numpy()
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = v.R, v.t
            sfm_ratio.append(_sfm_depth_ratios(v, points, K, dep))
            names.append(os.path.splitext(os.path.basename(v.name))[0])
            imgs.append(img), deps.append(dep), Ks.append(K), Ts.append(T)
            print(f"  {scene}/{names[-1]}: depth valid {np.mean(dep > 0):.2f}, "
                  f"sfm depth ratio median {np.nanmedian(sfm_ratio[-1]) if sfm_ratio[-1].size else float('nan'):.4f}",
                  flush=True)
        r = np.concatenate(sfm_ratio)
        meta = {"source_hw": [H, W], "camera_model": cam.model, "n_sfm_points_checked": int(r.size),
                "sfm_depth_ratio_median": float(np.median(r)) if r.size else None,
                "sfm_depth_abs_rel_median": float(np.median(np.abs(r - 1))) if r.size else None}
        return PreparedScene("eth3d", scene, names, np.stack(imgs), np.stack(Ks), np.stack(deps), np.stack(Ts), meta)


def _sfm_depth_ratios(view, points: dict, K: np.ndarray, depth: np.ndarray) -> np.ndarray:
    ids = view.points2d[:, 2].astype(np.int64)
    ids = ids[ids >= 0]
    if ids.size == 0:
        return np.zeros(0)
    X = np.stack([points[i] for i in ids if i in points]) @ view.R.T + view.t
    X = X[X[:, 2] > 0]
    uv = (X @ K.T)[:, :2] / X[:, 2:3]
    u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    h, w = depth.shape
    inb = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    d = depth[v[inb], u[inb]]
    z = X[inb, 2]
    return d[d > 0] / z[d > 0]
