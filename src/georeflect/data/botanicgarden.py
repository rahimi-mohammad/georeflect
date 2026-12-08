from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

from georeflect.data.cameras import corner_to_center_K, scaled_pinhole_corner, vggt_output_hw
from georeflect.data.datasets import DATASETS, PrepareConfig
from georeflect.data.lidar_depth import LidarDepthConfig, Trajectory, drop_disagreement, lidar_depth, points_to_world
from georeflect.data.resample import resample_view
from georeflect.data.scene import PreparedScene

SEQUENCE_FILE = "sequence.json"
POINTS_FILE = "{lidar}_xyz.npy"
TIMES_FILE = "{lidar}_time.npy"


# New - 2026-11-30
def read_opencv_yaml_numbers(text: str, key: str) -> np.ndarray:
    # a scalar "key: 1.5" or the data list of an "!!opencv-matrix" block of that name
    m = re.search(rf"^\s*{re.escape(key)}:\s*([-+0-9.eE]+)\s*$", text, re.M)
    if m:
        return np.array(float(m.group(1)))
    m = re.search(rf"^{re.escape(key)}:\s*!!opencv-matrix.*?data:\s*\[(.*?)\]", text, re.M | re.S)
    assert m, f"no '{key}' in the calibration file"
    return np.array([float(x) for x in m.group(1).replace("\n", " ").split(",")])


# New - 2026-11-30
def camera_params(text: str) -> Tuple[np.ndarray, Tuple[int, int]]:
    # OPENCV model fx fy cx cy k1 k2 p1 p2 with the principal point moved to the pixel-corner convention
    g = lambda k: float(read_opencv_yaml_numbers(text, k))  # noqa: E731
    params = np.array([g("fx"), g("fy"), g("cx") + 0.5, g("cy") + 0.5, g("k1"), g("k2"), g("p1"), g("p2")])
    return params, (int(g("image_height")), int(g("image_width")))


# New - 2026-11-30
def rigid_matrix(text: str, key: str) -> np.ndarray:
    T = read_opencv_yaml_numbers(text, key).reshape(4, 4)
    assert np.allclose(T[3], [0, 0, 0, 1]) and np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-3), key
    U, _, Vt = np.linalg.svd(T[:3, :3])
    T[:3, :3] = U @ Vt
    return T


# New - 2026-11-30
def spaced_frames(times: np.ndarray, traj: Trajectory, spacing_m: float) -> np.ndarray:
    # greedy: the next frame is the first one at least spacing_m away from the last kept frame
    assert np.all(np.diff(times) >= 0)
    _, p = traj.at(times)
    keep, last = [], None
    for i in range(len(times)):
        if last is None or np.linalg.norm(p[i] - p[last]) >= spacing_m:
            keep.append(i)
            last = i
    return np.array(keep, dtype=np.int64)


# New - 2026-11-30
@dataclass(frozen=True)
class BotanicParams:
    frames_per_scene: int
    frame_spacing_m: float
    max_rotation_rate_deg_s: float
    rotation_rate_half_window_s: float
    lidars: List[str]
    lidar_half_window_s: float
    # seconds added to a sensor's time before the trajectory is read
    time_offsets_s: Dict[str, float]
    cross_lidar_rel_tol: float
    lidar_depth: LidarDepthConfig

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BotanicParams":
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"dataset_params keys {sorted(d)} != expected {sorted(names)}"
        p = cls(**{**d, "lidar_depth": LidarDepthConfig(**d["lidar_depth"])})
        assert set(p.time_offsets_s) == {"camera", *p.lidars}, (sorted(p.time_offsets_s), p.lidars)
        return p


# New - 2026-11-30
def scene_frames(info: Dict[str, Any], traj: Trajectory, p: BotanicParams, scene: str) -> np.ndarray:
    # scenes of one sequence are consecutive parts of its slow, evenly spaced frames: "1018_00__part_0"
    part = int(scene.split("__part_")[1])
    times = np.array(info["image_times"]) + p.time_offsets_s["camera"]
    slow = np.flatnonzero(traj.rotation_rate_deg_s(times, p.rotation_rate_half_window_s) <= p.max_rotation_rate_deg_s)
    chosen = slow[spaced_frames(times[slow], traj, p.frame_spacing_m)]
    sel = chosen[part * p.frames_per_scene:(part + 1) * p.frames_per_scene]
    assert len(sel) == p.frames_per_scene, f"{scene}: only {len(sel)} frames left of {len(chosen)} in the sequence"
    return sel


# New - 2026-11-30
def reference_depth(world: Dict[str, np.ndarray], T: np.ndarray, K: np.ndarray, hw: Tuple[int, int],
                    p: BotanicParams) -> Tuple[np.ndarray, dict]:
    # world: the points of every LiDAR; a pixel that two LiDARs see at different depths is dropped
    cam = {k: X.astype(np.float64) @ T[:3, :3].T + T[:3, 3] for k, X in world.items()}
    D, stats = lidar_depth(np.concatenate(list(cam.values())), K, hw, p.lidar_depth)
    if len(cam) > 1:
        D = drop_disagreement(D, [lidar_depth(X, K, hw, p.lidar_depth)[0] for X in cam.values()], p.cross_lidar_rel_tol)
    return D, {"points": sum(len(X) for X in cam.values()), **stats, "agreed_frac": float(np.mean(D > 0))}


# New - 2026-11-30
@DATASETS.register("botanicgarden")
class BotanicGarden:
    raw_is_temporary = False
    camera_model = "OPENCV"

    def fetch(self, scene: str, raw_root: str, cfg: PrepareConfig) -> str:
        assert cfg.url_template == "" and cfg.archive_subdirs == {}, \
            "botanicgarden reads the output of extract_botanicgarden.py; set url_template to \"\" and archive_subdirs to {}"
        sequence = scene.split("__part_")[0]
        found = sorted(glob.glob(os.path.join(glob.escape(raw_root), "**", sequence, SEQUENCE_FILE), recursive=True))
        assert len(found) == 1, f"need exactly one {sequence}/{SEQUENCE_FILE} under {raw_root}; found {found}"
        return os.path.dirname(found[0])

    def prepare(self, raw_scene_dir: str, scene: str, cfg: PrepareConfig) -> PreparedScene:
        p = BotanicParams.from_dict(cfg.dataset_params)
        with open(os.path.join(raw_scene_dir, SEQUENCE_FILE)) as f:
            info = json.load(f)
        z = np.load(os.path.join(raw_scene_dir, "poses.npz"))
        traj = Trajectory(z["times"], z["positions"], z["quats"])
        # 1. camera, frames and poses
        params, (H, W) = np.array(info["camera_params"]), info["camera_hw"]
        dst_hw = vggt_output_hw((H, W), cfg.image_width, cfg.size_multiple)
        K_corner = scaled_pinhole_corner(torch.as_tensor(params), (H, W), dst_hw)
        K = corner_to_center_K(K_corner).numpy()
        T_cam_body = np.array(info["T_camera_body"])
        sel = scene_frames(info, traj, p, scene)
        times = np.array(info["image_times"])[sel] + p.time_offsets_s["camera"]
        R_wb, o_wb = traj.at(times)
        # 2. LiDAR points in their sensor frames, sorted by time
        clouds = {}
        for name in p.lidars:
            xyz = np.load(os.path.join(raw_scene_dir, POINTS_FILE.format(lidar=name)), mmap_mode="r")
            t = np.load(os.path.join(raw_scene_dir, TIMES_FILE.format(lidar=name))).astype(np.float64)
            t += info["time_origin"] + p.time_offsets_s[name]
            assert np.all(np.diff(t) >= 0), f"{name}: points must be sorted by time"
            clouds[name] = (xyz, t, np.array(info["T_body_lidar"][name]))
        names, imgs, deps, Ts, stats = [], [], [], [], []
        for k, i in enumerate(sel):
            name = info["image_names"][i]
            rgb = np.asarray(Image.open(os.path.join(raw_scene_dir, "images", f"{name}.png")).convert("RGB"))
            assert rgb.shape[:2] == (H, W), (name, rgb.shape, (H, W))
            img, _ = resample_view(rgb, None, self.camera_model, params, K_corner, dst_hw, cfg.footprint)
            T_bw = np.eye(4)
            T_bw[:3, :3], T_bw[:3, 3] = R_wb[k].T, -R_wb[k].T @ o_wb[k]
            T = T_cam_body @ T_bw
            world = {}
            for lidar, (xyz, t, T_body_lidar) in clouds.items():
                lo = max(times[k] - p.lidar_half_window_s, traj.times[0])
                hi = min(times[k] + p.lidar_half_window_s, traj.times[-1])
                a, b = np.searchsorted(t, [lo, hi])
                world[lidar] = points_to_world(np.asarray(xyz[a:b]), t[a:b], traj, T_body_lidar)
            dep, st = reference_depth(world, T, K, dst_hw, p)
            names.append(name), imgs.append(img), deps.append(dep), Ts.append(T), stats.append(st)
            print(f"  {scene}/{name}: " + ", ".join(f"{a} {b:.2f}" for a, b in st.items()), flush=True)
        step = np.linalg.norm(np.diff(o_wb, axis=0), axis=1)
        meta = {"source_hw": [H, W], "camera_model": self.camera_model, "sequence": info["sequence"],
                "path_length_m": float(step.sum()), "frame_step_median_m": float(np.median(step)),
                **{f"mean_{key}": float(np.mean([s[key] for s in stats])) for key in stats[0]}}
        return PreparedScene("botanicgarden", scene, names, np.stack(imgs), np.stack([K] * len(sel)), np.stack(deps), np.stack(Ts), meta)
