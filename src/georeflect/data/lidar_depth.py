from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np


# New - 2026-11-30
@dataclass(frozen=True)
class Trajectory:
    times: np.ndarray      # (M,) float64, increasing
    positions: np.ndarray  # (M, 3) body origin in the world
    quats: np.ndarray      # (M, 4) x, y, z, w; body to world

    def __post_init__(self):
        M = len(self.times)
        assert self.positions.shape == (M, 3) and self.quats.shape == (M, 4) and M > 1
        assert np.all(np.diff(self.times) > 0), "times must increase"
        assert np.isfinite(self.positions).all() and np.isfinite(self.quats).all()

    def covers(self, t: np.ndarray) -> np.ndarray:
        return (t >= self.times[0]) & (t <= self.times[-1])

    def at(self, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Body-to-world rotations (N, 3, 3) and origins (N, 3), interpolated between the samples."""
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        assert self.covers(t).all(), "time outside the trajectory"
        i = np.clip(np.searchsorted(self.times, t, side="right") - 1, 0, len(self.times) - 2)
        a = (t - self.times[i]) / (self.times[i + 1] - self.times[i])
        p = (1 - a)[:, None] * self.positions[i] + a[:, None] * self.positions[i + 1]
        q0 = self.quats[i] / np.linalg.norm(self.quats[i], axis=1, keepdims=True)
        q1 = self.quats[i + 1] / np.linalg.norm(self.quats[i + 1], axis=1, keepdims=True)
        dot = (q0 * q1).sum(1)
        q1 = np.where(dot[:, None] < 0, -q1, q1)
        omega = np.arccos(np.clip(np.abs(dot), 0.0, 1.0))
        sin = np.sin(omega)
        small = sin < 1e-6
        safe = np.where(small, 1.0, sin)
        w0 = np.where(small, 1 - a, np.sin((1 - a) * omega) / safe)
        w1 = np.where(small, a, np.sin(a * omega) / safe)
        q = w0[:, None] * q0 + w1[:, None] * q1
        return quats_to_rots(q / np.linalg.norm(q, axis=1, keepdims=True)), p

    def rotation_rate_deg_s(self, t: np.ndarray, half_window_s: float) -> np.ndarray:
        lo = np.clip(t - half_window_s, self.times[0], self.times[-1])
        hi = np.clip(t + half_window_s, self.times[0], self.times[-1])
        R0, R1 = self.at(lo)[0], self.at(hi)[0]
        cos = (np.einsum("nij,nij->n", R0, R1) - 1) / 2
        return np.degrees(np.arccos(np.clip(cos, -1, 1))) / np.maximum(hi - lo, 1e-9)


def quats_to_rots(q: np.ndarray) -> np.ndarray:
    assert q.ndim == 2 and q.shape[1] == 4, q.shape
    x, y, z, w = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def points_to_world(xyz: np.ndarray, t: np.ndarray, traj: Trajectory, T_body_lidar: np.ndarray,
                    points_per_chunk: int = 2_000_000) -> np.ndarray:
    # every point with the pose at its own time, so the motion inside a scan is removed
    assert xyz.ndim == 2 and xyz.shape[1] == 3 and t.shape == (len(xyz),) and T_body_lidar.shape == (4, 4)
    out = np.empty((len(xyz), 3), np.float32)
    for a in range(0, len(xyz), points_per_chunk):
        b = min(len(xyz), a + points_per_chunk)
        body = xyz[a:b].astype(np.float64) @ T_body_lidar[:3, :3].T + T_body_lidar[:3, 3]
        R, p = traj.at(t[a:b])
        out[a:b] = np.einsum("nij,nj->ni", R, body) + p
    return out


@dataclass(frozen=True)
class LidarDepthConfig:
    min_range_m: float
    max_range_m: float
    occlusion_window_px: int
    occlusion_rel_gap: float
    occlusion_min_count: int
    support_window_px: int
    support_rel_tol: float
    support_min_count: int
    fill_window_px: int
    fill_rel_spread: float
    fill_min_count: int
    fill_passes: int
    # a window of 1 px keeps every pixel
    edge_window_px: int
    edge_max_rel_spread: float

    def __post_init__(self):
        assert 0 < self.min_range_m < self.max_range_m
        assert all(w % 2 == 1 for w in (self.occlusion_window_px, self.support_window_px, self.fill_window_px, self.edge_window_px))
        assert 0 < self.occlusion_rel_gap < 1 and self.occlusion_min_count >= 1 and self.fill_passes >= 0


def nearest_depth(X_cam: np.ndarray, K: np.ndarray, hw: Tuple[int, int], cfg: LidarDepthConfig) -> np.ndarray:
    # (P, 3) camera-frame points, K in pixel-centre convention -> (H, W) nearest z per pixel, 0 where none
    H, W = hw
    r = np.linalg.norm(X_cam, axis=1)
    X = X_cam[(X_cam[:, 2] > cfg.min_range_m / 2) & (r >= cfg.min_range_m) & (r <= cfg.max_range_m)]
    u = np.rint(K[0, 0] * X[:, 0] / X[:, 2] + K[0, 2]).astype(np.int64)
    v = np.rint(K[1, 1] * X[:, 1] / X[:, 2] + K[1, 2]).astype(np.int64)
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    z = np.full(H * W, np.inf, np.float64)
    np.minimum.at(z, v[inb] * W + u[inb], X[inb, 2].astype(np.float64))
    return np.where(np.isfinite(z), z, 0.0).reshape(H, W).astype(np.float32)


def _windows(D: np.ndarray, size: int) -> np.ndarray:
    # (H, W, size * size) neighbourhoods, NaN where there is no depth
    r = size // 2
    P = np.pad(np.where(D > 0, D, np.nan), r, constant_values=np.nan)
    return np.lib.stride_tricks.sliding_window_view(P, (size, size)).reshape(*D.shape, size * size)


def drop_occluded(D: np.ndarray, cfg: LidarDepthConfig) -> np.ndarray:
    # a pixel goes when enough neighbours are clearly nearer: it was probably seen past a foreground edge
    nearer = _windows(D, cfg.occlusion_window_px) < (1 - cfg.occlusion_rel_gap) * D[..., None]
    return np.where((D > 0) & (nearer.sum(-1) >= cfg.occlusion_min_count), 0, D).astype(np.float32)


def drop_unsupported(D: np.ndarray, cfg: LidarDepthConfig) -> np.ndarray:
    # a pixel stays when enough neighbours agree with it; the pixel itself is not counted
    with np.errstate(invalid="ignore"):
        agree = np.abs(_windows(D, cfg.support_window_px) - D[..., None]) <= cfg.support_rel_tol * D[..., None]
    return np.where((D > 0) & (agree.sum(-1) - 1 >= cfg.support_min_count), D, 0).astype(np.float32)


def fill_small_holes(D: np.ndarray, cfg: LidarDepthConfig) -> np.ndarray:
    # an empty pixel takes the median inverse depth of neighbours that agree with each other
    for _ in range(cfg.fill_passes):
        win = _windows(D, cfg.fill_window_px)
        count = np.isfinite(win).sum(-1)
        cand = (D == 0) & (count >= cfg.fill_min_count)
        if not cand.any():
            break
        w = win[cand]
        lo, hi = np.nanmin(w, 1), np.nanmax(w, 1)
        med = 1.0 / np.nanmedian(1.0 / w, 1)
        out = D.copy()
        out[cand] = np.where((hi - lo) <= cfg.fill_rel_spread * med, med, 0)
        D = out.astype(np.float32)
    return D


def drop_edges(D: np.ndarray, cfg: LidarDepthConfig) -> np.ndarray:
    # a pixel goes when the depths around it spread too far: a depth edge, or foliage that the image pixel mixes
    if cfg.edge_window_px == 1:
        return D
    win = np.where(np.isfinite(_windows(D, cfg.edge_window_px)), _windows(D, cfg.edge_window_px), D[..., None])
    return np.where(win.max(-1) - win.min(-1) <= cfg.edge_max_rel_spread * D, D, 0).astype(np.float32)


def lidar_depth(X_cam: np.ndarray, K: np.ndarray, hw: Tuple[int, int], cfg: LidarDepthConfig) -> Tuple[np.ndarray, dict]:
    near = nearest_depth(X_cam, K, hw, cfg)
    visible = drop_occluded(near, cfg)
    kept = drop_unsupported(visible, cfg)
    filled = fill_small_holes(kept, cfg)
    smooth = drop_edges(filled, cfg)
    frac = lambda D: float(np.mean(D > 0))  # noqa: E731
    return smooth, {"hit_frac": frac(near), "visible_frac": frac(visible), "supported_frac": frac(kept), "filled_frac": frac(filled),
                    "valid_frac": frac(smooth)}


# New - 2026-11-30: several sensors that see one pixel must agree on it
def drop_disagreement(D: np.ndarray, maps: Sequence[np.ndarray], rel_tol: float) -> np.ndarray:
    bad = np.zeros(D.shape, bool)
    for a, b in itertools.combinations(maps, 2):
        bad |= (a > 0) & (b > 0) & (np.abs(a - b) > rel_tol * np.minimum(a, b))
    return np.where(bad, 0, D).astype(np.float32)
