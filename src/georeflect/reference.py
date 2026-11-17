from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch

from georeflect.estimates import InitialEstimate
from georeflect.geometry import relative_pose, reproject
from georeflect.sampling import sample_depth


# New - 2026-11-09
def correspondences_from_view(k: int, q: np.ndarray, D: np.ndarray, T: np.ndarray, K: np.ndarray, tol: float
                              ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # true position of query pixels q of view k in every view, and whether the reference says they are visible there
    N, H, W = D.shape
    Q = len(q)
    d = sample_depth(D[k], q)
    decidable = np.isfinite(d)
    uv = np.full((Q, N, 2), np.nan)
    visible = np.zeros((Q, N), bool)
    uv[:, k], visible[:, k] = q, decidable
    rows = np.flatnonzero(decidable)
    for j in range(N):
        if j == k or rows.size == 0:
            continue
        T_kj = relative_pose(torch.from_numpy(T[k]), torch.from_numpy(T[j]))
        p, z = reproject(torch.from_numpy(q[rows].astype(np.float64)), torch.from_numpy(d[rows]),
                         torch.from_numpy(K[k]), torch.from_numpy(K[j]), T_kj)
        p, z = p.numpy(), z.numpy()
        dj = sample_depth(D[j], p)
        inside = (z > 0) & (p[:, 0] >= 0) & (p[:, 0] <= W - 1) & (p[:, 1] >= 0) & (p[:, 1] <= H - 1)
        uv[rows, j] = p
        visible[rows, j] = inside & np.isfinite(dj) & (np.abs(z - dj) <= tol * np.nan_to_num(dj, nan=0.0))
    return uv, visible, decidable


def reference_estimate(name: str, frame_indices: np.ndarray, D: np.ndarray, T: np.ndarray, K: np.ndarray,
                       queries: List[np.ndarray], tol: float) -> InitialEstimate:
    # the reference geometry written as a G^(0): exact depth, poses, and the true correspondences as tracks
    D, T, K = D.astype(np.float64), T.astype(np.float64), K.astype(np.float64)
    parts = [correspondences_from_view(k, q, D, T, K, tol) for k, q in enumerate(queries)]
    uv = np.concatenate([p[0] for p in parts])
    vis = np.concatenate([p[1] for p in parts]).astype(np.float32)
    qv = np.concatenate([np.full(len(q), k) for k, q in enumerate(queries)])
    return InitialEstimate(name, np.asarray(frame_indices), D.astype(np.float32), (D > 0).astype(np.float32), T, K, K,
                           uv, vis, np.ones_like(vis), qv)
