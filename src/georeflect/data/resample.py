from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from georeflect.data.cameras import CAMERA_MODELS


# New - 2026-11-09
@dataclass(frozen=True)
class FootprintConfig:
    depth_min_valid_frac: float
    depth_max_rel_spread: float
    rows_per_chunk: int


def dst_to_src_coords(uv_dst: Tensor, K_dst_corner: Tensor, model: str, params: Tensor) -> Tensor:
    """Target pixel centres (..., 2) of a pinhole camera -> source pixel coords, corner convention."""
    K = K_dst_corner.to(torch.float64)
    xy = (uv_dst.to(torch.float64) + 0.5 - K[:2, 2]) / torch.stack([K[0, 0], K[1, 1]])
    d = CAMERA_MODELS[model].distort(xy, params[4:].to(torch.float64))
    f, c = params[:2].to(torch.float64), params[2:4].to(torch.float64)
    return d * f + c


def resample_view(image: np.ndarray, depth: Optional[np.ndarray], model: str, params: np.ndarray,
                  K_dst_corner: Tensor, dst_hw: Tuple[int, int], cfg: FootprintConfig
                  ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    assert image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8, (image.shape, image.dtype)
    H, W = image.shape[:2]
    if depth is not None:
        assert depth.shape == (H, W), (depth.shape, (H, W))
    h2, w2 = dst_hw
    p = torch.as_tensor(params, dtype=torch.float64)
    ky, kx = math.ceil(H / h2), math.ceil(W / w2)
    off = torch.stack(torch.meshgrid(torch.arange(ky, dtype=torch.float64) - (ky - 1) / 2,
                                     torch.arange(kx, dtype=torch.float64) - (kx - 1) / 2,
                                     indexing="ij")[::-1], -1).reshape(-1, 2)
    img_flat = torch.from_numpy(np.ascontiguousarray(image)).reshape(-1, 3)
    dep_flat = None
    if depth is not None:
        d = torch.from_numpy(np.ascontiguousarray(depth, dtype=np.float32)).reshape(-1)
        dep_flat = torch.where(torch.isfinite(d) & (d > 0), d, torch.full_like(d, float("nan")))
    out_img = np.zeros((h2, w2, 3), np.uint8)
    out_dep = np.zeros((h2, w2), np.float32) if depth is not None else None
    min_count = cfg.depth_min_valid_frac * off.shape[0]
    for r0 in range(0, h2, cfg.rows_per_chunk):
        r1 = min(h2, r0 + cfg.rows_per_chunk)
        v, u = torch.meshgrid(torch.arange(r0, r1, dtype=torch.float64),
                              torch.arange(w2, dtype=torch.float64), indexing="ij")
        src = dst_to_src_coords(torch.stack([u, v], -1).reshape(-1, 2), K_dst_corner, model, p)
        pos = torch.floor(src[:, None, :] + off[None])
        ix, iy = pos[..., 0], pos[..., 1]
        inb = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H) & torch.isfinite(ix) & torch.isfinite(iy)
        idx = torch.where(inb, iy * W + ix, torch.zeros_like(ix)).long()
        # 1. image: box filter over the in-bounds part of the footprint
        cols = img_flat[idx].to(torch.float32) * inb[..., None]
        n_in = inb.sum(-1, keepdim=True).clamp_min(1)
        out_img[r0:r1] = (cols.sum(1) / n_in).round().clamp(0, 255).to(torch.uint8).reshape(r1 - r0, w2, 3).numpy()
        if dep_flat is None:
            continue
        # 2. depth: median of valid samples, rejected near discontinuities
        s = torch.where(inb, dep_flat[idx], torch.full_like(ix, float("nan"), dtype=torch.float32))
        valid = torch.isfinite(s)
        med = torch.nanmedian(s, dim=1).values
        hi = torch.where(valid, s, torch.full_like(s, -float("inf"))).amax(1)
        lo = torch.where(valid, s, torch.full_like(s, float("inf"))).amin(1)
        ok = (valid.sum(1) >= min_count) & ((hi - lo) <= cfg.depth_max_rel_spread * med)
        out_dep[r0:r1] = torch.where(ok, med, torch.zeros_like(med)).reshape(r1 - r0, w2).numpy()
    return out_img, out_dep
