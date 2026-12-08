from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os

import matplotlib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.ndimage import map_coordinates, uniform_filter
from scipy.spatial import cKDTree

from georeflect.data.botanicgarden import (POINTS_FILE, SEQUENCE_FILE, TIMES_FILE, BotanicGarden, BotanicParams, reference_depth,
                                           spaced_frames)
from georeflect.data.cameras import corner_to_center_K, scaled_pinhole_corner, vggt_output_hw
from georeflect.data.datasets import PrepareConfig
from georeflect.data.lidar_depth import Trajectory, points_to_world
from georeflect.data.resample import resample_view
from georeflect.runmeta import run_metadata

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# New - 2026-11-30
class Sequence:
    def __init__(self, folder: str, cfg: PrepareConfig):
        self.folder, self.cfg, self.p = folder, cfg, BotanicParams.from_dict(cfg.dataset_params)
        with open(os.path.join(folder, SEQUENCE_FILE)) as f:
            self.info = json.load(f)
        z = np.load(os.path.join(folder, "poses.npz"))
        self.traj = Trajectory(z["times"], z["positions"], z["quats"])
        self.params, hw = np.array(self.info["camera_params"]), self.info["camera_hw"]
        self.hw = vggt_output_hw(hw, cfg.image_width, cfg.size_multiple)
        self.K_corner = scaled_pinhole_corner(torch.as_tensor(self.params), hw, self.hw)
        self.K = corner_to_center_K(self.K_corner).numpy()
        self.T_cam_body = np.array(self.info["T_camera_body"])
        self.image_times = np.array(self.info["image_times"])
        self.clouds = {}
        for name in self.p.lidars:
            t = np.load(os.path.join(folder, TIMES_FILE.format(lidar=name))).astype(np.float64) + self.info["time_origin"]
            self.clouds[name] = (np.load(os.path.join(folder, POINTS_FILE.format(lidar=name)), mmap_mode="r"), t,
                                 np.array(self.info["T_body_lidar"][name]))

    def world_points(self, name: str, lo: float, hi: float, offset: float) -> np.ndarray:
        # points whose shifted time lies in [lo, hi]
        xyz, t, T_body_lidar = self.clouds[name]
        a, b = np.searchsorted(t, [max(lo, self.traj.times[0]) - offset, min(hi, self.traj.times[-1]) - offset])
        ts = t[a:b] + offset
        ok = self.traj.covers(ts)
        return points_to_world(np.asarray(xyz[a:b])[ok], ts[ok], self.traj, T_body_lidar)

    def pose(self, t: float) -> np.ndarray:
        R, o = self.traj.at(t)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R[0].T, -R[0].T @ o[0]
        return self.T_cam_body @ T

    def image(self, i: int) -> np.ndarray:
        rgb = np.asarray(Image.open(os.path.join(self.folder, "images", f"{self.info['image_names'][i]}.png")).convert("RGB"))
        return resample_view(rgb, None, BotanicGarden.camera_model, self.params, self.K_corner, self.hw, self.cfg.footprint)[0]

    def depth(self, i: int, camera_offset: float, lidars=None, p=None, window=(-1.0, 1.0)):
        # window: the part of the LiDAR time window that is used, in units of its half width
        t, p = self.image_times[i] + camera_offset, p or self.p
        T, w = self.pose(t), p.lidar_half_window_s
        world = {n: self.world_points(n, t + window[0] * w, t + window[1] * w, p.time_offsets_s[n]) for n in (lidars or p.lidars)}
        return (*reference_depth(world, T, self.K, self.hw, p), T)


def lidar_offset_table(s: Sequence, offsets, samples: int, seed: int) -> pd.DataFrame:
    # points of the second before and the second after a moment, compared as a function of the LiDAR's time offset
    lo, hi = s.image_times[0] + 1.5, s.image_times[-1] - 1.5
    moments = np.linspace(lo, hi, samples)
    rate = s.traj.rotation_rate_deg_s(moments, 0.5)
    rows = []
    for name in s.p.lidars:
        for off in offsets:
            for t, r in zip(moments, rate):
                A, B = s.world_points(name, t - 1.0, t - 0.2, off), s.world_points(name, t + 0.2, t + 1.0, off)
                B = B[np.random.default_rng(seed).permutation(len(B))[:15000]]
                d, _ = cKDTree(A).query(B, distance_upper_bound=0.5)
                near = d[np.isfinite(d)]
                rows.append({"lidar": name, "offset_s": off, "moment_s": t - s.info["time_origin"], "rotation_rate_deg_s": r,
                             "matched_frac": float(np.isfinite(d).mean()), "median_distance_m": float(np.median(near)),
                             "mean_distance_below_0.5_m": float(near.mean())})
    return pd.DataFrame(rows)


def warp_ncc(img_i, img_j, D_i, T_i, T_j, K) -> float:
    gi, gj = img_i.mean(-1).astype(np.float64), img_j.mean(-1).astype(np.float64)
    H, W = D_i.shape
    v, u = np.nonzero(D_i > 0)
    z = D_i[v, u].astype(np.float64)
    X = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)
    T_ij = T_j @ np.linalg.inv(T_i)
    Y = X @ T_ij[:3, :3].T + T_ij[:3, 3]
    uj, vj = K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2], K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]
    ok = (Y[:, 2] > 0.1) & (uj >= 0) & (uj <= W - 1) & (vj >= 0) & (vj <= H - 1)
    m, w = np.zeros((H, W)), np.zeros((H, W))
    m[v[ok], u[ok]] = 1
    w[v[ok], u[ok]] = map_coordinates(gj, [vj[ok], uj[ok]], order=1)
    box = lambda a: uniform_filter(a, 9, mode="constant") * 81  # noqa: E731
    n = np.maximum(box(m), 1)
    a, b = gi * m, w * m
    ma, mb = box(a) / n, box(b) / n
    va, vb = box(a * a) / n - ma ** 2, box(b * b) / n - mb ** 2
    ncc = (box(a * b) / n - ma * mb) / np.sqrt(np.maximum(va, 1e-9) * np.maximum(vb, 1e-9))
    good = (box(m) >= 40) & (va > 4) & (vb > 4) & (m > 0)
    return float(np.median(ncc[good])) if good.sum() > 200 else float("nan")


def camera_offset_table(s: Sequence, offsets, pairs: int) -> pd.DataFrame:
    slow = np.flatnonzero((s.image_times > s.image_times[0] + 1.5) & (s.image_times < s.image_times[-1] - 2.5))
    chosen = slow[spaced_frames(s.image_times[slow], s.traj, 1.0)]
    starts = chosen[np.linspace(0, len(chosen) - 2, pairs).astype(int)]
    rows = []
    for i in starts:
        j = int(chosen[np.searchsorted(chosen, i) + 1])
        img_i, img_j = s.image(i), s.image(j)
        rate = float(s.traj.rotation_rate_deg_s(s.image_times[[i]], 0.5)[0])
        for off in offsets:
            D, stats, T_i = s.depth(i, off)
            rows.append({"frame_i": s.info["image_names"][i], "frame_j": s.info["image_names"][j], "offset_s": off,
                         "rotation_rate_deg_s": rate, "ncc_median": warp_ncc(img_i, img_j, D, T_i, s.pose(s.image_times[j] + off), s.K), **stats})
    return pd.DataFrame(rows)


def agreement(a: np.ndarray, b: np.ndarray) -> dict:
    m = (a > 0) & (b > 0)
    rel = np.abs(a[m] - b[m]) / a[m]
    return {"common_px": int(m.sum()), "abs_rel_mean": float(rel.mean()) if m.any() else np.nan,
            "abs_rel_median": float(np.median(rel)) if m.any() else np.nan,
            "abs_rel_above_0.1_frac": float((rel > 0.1).mean()) if m.any() else np.nan}


def lidar_agreement_table(s: Sequence, frames: int) -> pd.DataFrame:
    # two references of one frame: from each LiDAR alone, and from the LiDAR points before and after the frame
    idx = np.flatnonzero((s.image_times > s.image_times[0] + 1.5) & (s.image_times < s.image_times[-1] - 1.5))
    idx = idx[np.linspace(0, len(idx) - 1, frames).astype(int)]
    off = s.p.time_offsets_s["camera"]
    loose = dataclasses.replace(s.p, cross_lidar_rel_tol=1e9)
    rows = []
    for i in idx:
        per = [s.depth(i, off, [n], loose)[0] for n in s.p.lidars]
        halves = {label: [s.depth(i, off, None, p, w)[0] for w in ((-1.0, 0.0), (0.0, 1.0))] for label, p in (("all", loose), ("agreed", s.p))}
        full = {label: s.depth(i, off, None, p)[0] for label, p in (("all", loose), ("agreed", s.p))}
        base = {"frame": s.info["image_names"][i]}
        rows.append({**base, "compared": "the two LiDARs", **agreement(*per), "valid_frac_full": float((full["all"] > 0).mean())})
        for label in full:
            rows.append({**base, "compared": f"before and after the frame, {label} pixels", **agreement(*halves[label]),
                         "valid_frac_full": float((full[label] > 0).mean())})
    return pd.DataFrame(rows)


def overlays(s: Sequence, out: str, frames: int) -> None:
    idx = np.linspace(5, len(s.image_times) - 6, frames).astype(int)
    for i in idx:
        img, (D, stats, _) = s.image(i), s.depth(i, s.p.time_offsets_s["camera"])
        fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
        ax[0].imshow(img)
        ax[1].imshow(img)
        ax[1].imshow(np.ma.masked_where(D == 0, np.log(np.maximum(D, 1e-3))), cmap="turbo", alpha=0.75, vmin=np.log(1.0), vmax=np.log(40.0))
        ax[1].set_title(f"valid {stats['valid_frac']:.2f}, hit {stats['hit_frac']:.2f}", fontsize=10)
        for a in ax:
            a.axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"overlay__{s.info['image_names'][i]}.png"), dpi=80)
        plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="prepare config of the botanicgarden dataset")
    p.add_argument("--raw-root", required=True)
    p.add_argument("--sequence", required=True)
    p.add_argument("--out-root", required=True)
    p.add_argument("--samples", type=int, default=24)
    p.add_argument("--offsets", nargs="+", type=float, required=True, help="sensor time offsets to try, seconds")
    a = p.parse_args()
    cfg = PrepareConfig.from_json(a.config)
    found = sorted(glob.glob(os.path.join(a.raw_root, "**", a.sequence, SEQUENCE_FILE), recursive=True))
    assert len(found) == 1, found
    s = Sequence(os.path.dirname(found[0]), cfg)
    out = os.path.join(a.out_root, os.path.splitext(os.path.basename(a.config))[0], a.sequence)
    os.makedirs(out, exist_ok=True)
    print(json.dumps({"sequence": a.sequence, "images": len(s.image_times), "lidar": s.info["lidar"]}), flush=True)
    overlays(s, out, 10)
    table = lidar_agreement_table(s, a.samples)
    table.to_csv(os.path.join(out, "lidar_agreement.csv"), index=False)
    print(table.drop(columns=["frame"]).groupby("compared").mean().round(4).to_string(), flush=True)
    offsets = np.array(a.offsets)
    lidar = lidar_offset_table(s, offsets, a.samples, seed=0)
    lidar.to_csv(os.path.join(out, "lidar_time_offsets.csv"), index=False)
    print(lidar.groupby(["lidar", "offset_s"])[["matched_frac", "median_distance_m", "mean_distance_below_0.5_m"]].mean().round(4).to_string(), flush=True)
    camera = camera_offset_table(s, offsets, a.samples)
    camera.to_csv(os.path.join(out, "camera_time_offsets.csv"), index=False)
    print(camera.groupby("offset_s")[["ncc_median", "hit_frac", "valid_frac"]].mean().round(4).to_string(), flush=True)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(run_metadata(a.config, dataclasses.asdict(cfg), seed=0), f, indent=1)


if __name__ == "__main__":
    main()
