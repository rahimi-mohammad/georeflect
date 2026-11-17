from __future__ import annotations

import numpy as np


# New - 2026-11-09
def sample_depth(D: np.ndarray, uv: np.ndarray) -> np.ndarray:
    # bilinear in inverse depth, which is exact on planes; NaN unless all four neighbours are valid
    H, W = D.shape
    u, v = uv[:, 0], uv[:, 1]
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    out = np.full(len(uv), np.nan)
    ok = (u0 >= 0) & (v0 >= 0) & (u0 + 1 < W) & (v0 + 1 < H)
    if not ok.any():
        return out
    u0, v0, du, dv = u0[ok], v0[ok], u[ok] - u0[ok], v[ok] - v0[ok]
    d = np.stack([D[v0, u0], D[v0, u0 + 1], D[v0 + 1, u0], D[v0 + 1, u0 + 1]], -1)
    valid = (d > 0).all(-1)
    inv = 1.0 / np.where(d > 0, d, 1.0)
    w = np.stack([(1 - du) * (1 - dv), du * (1 - dv), (1 - du) * dv, du * dv], -1)
    res = np.full(len(du), np.nan)
    res[valid] = 1.0 / (inv[valid] * w[valid]).sum(-1)
    out[ok] = res
    return out
