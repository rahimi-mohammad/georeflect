from __future__ import annotations

import dataclasses
import os
import tarfile
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from georeflect.data.cameras import corner_to_center_K, scaled_pinhole_corner, vggt_output_hw
from georeflect.data.colmap import quat_to_rot
from georeflect.data.datasets import DATASETS, PrepareConfig, download
from georeflect.data.resample import resample_view
from georeflect.data.scene import PreparedScene

# New - 2026-12-04: colour camera, pixel-centre convention (TUM file_formats page); freiburg3 images are already undistorted
INTRINSICS_CENTRE = {"freiburg3": (535.4, 539.2, 320.1, 247.6)}
# 16-bit depth PNG value per metre; the freiburg3 depth needs no further scale correction
DEPTH_UNITS_PER_M = 5000.0


def read_list(path: str) -> Tuple[np.ndarray, List[str]]:
    # "timestamp path" lines of rgb.txt / depth.txt
    stamps, files = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            t, rel = line.split()[:2]
            stamps.append(float(t)), files.append(rel)
    assert stamps and np.all(np.diff(stamps) > 0), f"{path}: empty or not increasing in time"
    return np.asarray(stamps), files


def read_groundtruth(path: str) -> Tuple[np.ndarray, np.ndarray]:
    # timestamp tx ty tz qx qy qz qw: the colour camera's optical centre in the motion-capture world (camera to world)
    a = np.loadtxt(path, comments="#", ndmin=2)
    assert a.shape[1] == 8, f"{path}: expected 8 columns, got {a.shape}"
    order = np.argsort(a[:, 0], kind="stable")
    return a[order, 0], a[order, 1:]


def nearest(t: float, stamps: np.ndarray, max_gap: float) -> int:
    k = int(np.clip(np.searchsorted(stamps, t), 1, len(stamps) - 1))
    k = k - 1 if abs(stamps[k - 1] - t) <= abs(stamps[k] - t) else k
    return k if abs(stamps[k] - t) <= max_gap else -1


def slerp(q0: np.ndarray, q1: np.ndarray, a: float) -> np.ndarray:
    q0, q1 = q0 / np.linalg.norm(q0), q1 / np.linalg.norm(q1)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    w = np.arccos(d)
    return (np.sin((1 - a) * w) * q0 + np.sin(a * w) * q1) / np.sin(w)


def camera_to_world_at(t: float, stamps: np.ndarray, poses: np.ndarray, max_gap: float) -> Optional[np.ndarray]:
    # (4, 4) pose interpolated between the two ground-truth samples around t, if they are at most max_gap apart
    k = int(np.searchsorted(stamps, t))
    if k == 0 or k == len(stamps):
        return None
    t0, t1 = stamps[k - 1], stamps[k]
    if t1 - t0 > max_gap:
        return None
    a = (t - t0) / (t1 - t0)
    p = (1 - a) * poses[k - 1, :3] + a * poses[k, :3]
    qx, qy, qz, qw = slerp(poses[k - 1, 3:], poses[k, 3:], a)
    T = np.eye(4)
    T[:3, :3] = quat_to_rot(np.array([qw, qx, qy, qz]))
    T[:3, 3] = p
    return T


def safe_extract(archive: str, dst_dir: str) -> None:
    root = os.path.realpath(dst_dir)
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        for m in members:
            target = os.path.realpath(os.path.join(dst_dir, m.name))
            assert target.startswith(root + os.sep), f"{archive}: member {m.name} leaves {dst_dir}"
            assert m.isfile() or m.isdir(), f"{archive}: member {m.name} is neither a file nor a folder"
        tar.extractall(dst_dir, members=members)


# New - 2026-12-04
@dataclass(frozen=True)
class TumParams:
    camera: str
    frame_spacing_s: float
    max_depth_gap_s: float
    max_groundtruth_gap_s: float

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TumParams":
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"dataset_params keys {sorted(d)} != expected {sorted(names)}"
        p = cls(**d)
        assert p.camera in INTRINSICS_CENTRE, f"no intrinsics for camera '{p.camera}'"
        assert p.frame_spacing_s > 0 and p.max_depth_gap_s > 0 and p.max_groundtruth_gap_s > 0, p
        return p


def select_frames(t_rgb: np.ndarray, t_depth: np.ndarray, t_gt: np.ndarray, gt: np.ndarray, p: TumParams
                  ) -> List[Tuple[int, int, np.ndarray]]:
    # (rgb index, depth index, camera-to-world) every frame_spacing_s, for frames with a depth image and a pose
    chosen, last = [], -np.inf
    for k, t in enumerate(t_rgb):
        if t - last < p.frame_spacing_s:
            continue
        d = nearest(t, t_depth, p.max_depth_gap_s)
        pose = camera_to_world_at(t, t_gt, gt, p.max_groundtruth_gap_s)
        if d < 0 or pose is None:
            continue
        chosen.append((k, d, pose))
        last = t
    return chosen


@DATASETS.register("tum_rgbd")
class TumRgbd:
    raw_is_temporary = True
    camera_model = "PINHOLE"

    def fetch(self, scene: str, raw_root: str, cfg: PrepareConfig) -> str:
        folder = os.path.join(raw_root, f"rgbd_dataset_{scene}")
        if not os.path.isfile(os.path.join(folder, "groundtruth.txt")):
            os.makedirs(raw_root, exist_ok=True)
            archive = os.path.join(raw_root, f"rgbd_dataset_{scene}.tgz")
            download(cfg.url_template.format(scene=scene), archive)
            safe_extract(archive, raw_root)
            os.remove(archive)
        assert os.path.isfile(os.path.join(folder, "groundtruth.txt")), f"{folder} has no groundtruth.txt"
        return folder

    def prepare(self, raw_scene_dir: str, scene: str, cfg: PrepareConfig) -> PreparedScene:
        p = TumParams.from_dict(cfg.dataset_params)
        t_rgb, rgb_files = read_list(os.path.join(raw_scene_dir, "rgb.txt"))
        t_depth, depth_files = read_list(os.path.join(raw_scene_dir, "depth.txt"))
        t_gt, gt = read_groundtruth(os.path.join(raw_scene_dir, "groundtruth.txt"))
        chosen = select_frames(t_rgb, t_depth, t_gt, gt, p)
        assert len(chosen) >= 2, f"{scene}: only {len(chosen)} frames have a depth image and a ground-truth pose"
        fx, fy, cx, cy = INTRINSICS_CENTRE[p.camera]
        params = np.array([fx, fy, cx + 0.5, cy + 0.5])
        names, imgs, deps, Ks, Ts, gaps = [], [], [], [], [], []
        for k, d, c2w in chosen:
            rgb = np.asarray(Image.open(os.path.join(raw_scene_dir, rgb_files[k])).convert("RGB"))
            raw = np.asarray(Image.open(os.path.join(raw_scene_dir, depth_files[d])))
            assert raw.shape == rgb.shape[:2], (raw.shape, rgb.shape)
            depth = raw.astype(np.float32) / DEPTH_UNITS_PER_M
            hw = rgb.shape[:2]
            dst_hw = vggt_output_hw(hw, cfg.image_width, cfg.size_multiple)
            K_corner = scaled_pinhole_corner(torch.as_tensor(params), hw, dst_hw)
            img, dep = resample_view(rgb, depth, self.camera_model, params, K_corner, dst_hw, cfg.footprint)
            names.append(os.path.splitext(os.path.basename(rgb_files[k]))[0])
            imgs.append(img), deps.append(dep), Ks.append(corner_to_center_K(K_corner).numpy())
            Ts.append(np.linalg.inv(c2w))
            gaps.append(abs(t_depth[d] - t_rgb[k]))
        centres = np.stack([np.linalg.inv(T)[:3, 3] for T in Ts])
        meta = {"source_hw": list(hw), "camera_model": self.camera_model, **dataclasses.asdict(p),
                "rgb_frames": len(t_rgb), "frames_kept": len(chosen), "seconds_covered": float(t_rgb[chosen[-1][0]] - t_rgb[chosen[0][0]]),
                "groundtruth_span_s": float(t_gt[-1] - t_gt[0]), "depth_gap_median_s": float(np.median(gaps)),
                "frame_step_median_m": float(np.median(np.linalg.norm(np.diff(centres, axis=0), axis=1)))}
        print(f"  {scene}: {len(chosen)} of {len(t_rgb)} frames kept, depth valid {np.mean(np.stack(deps) > 0):.2f}", flush=True)
        return PreparedScene("tum_rgbd", scene, names, np.stack(imgs), np.stack(Ks), np.stack(deps), np.stack(Ts), meta)
