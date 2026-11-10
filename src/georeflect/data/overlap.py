from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from georeflect.data.scene import PreparedScene
from georeflect.geometry import backproject, camera_center, pose_inverse, project, rotation_angle_deg


# New - 2026-11-09
@dataclass(frozen=True)
class OverlapConfig:
    pixel_stride: int
    depth_rel_tol: float

    def dirname(self) -> str:
        return f"pairs_stride_{self.pixel_stride}_tol_{self.depth_rel_tol:g}"


def pair_table(scene: PreparedScene, cfg: OverlapConfig) -> pd.DataFrame:
    F = scene.n_frames
    H, W = scene.gt_depth.shape[1:]
    K = torch.from_numpy(scene.K).double()
    T = torch.from_numpy(scene.gt_T).double()
    D = torch.from_numpy(scene.gt_depth).double()
    C = camera_center(T)
    vis = torch.zeros(F, F, dtype=torch.float64)
    angle = torch.full((F, F), float("nan"), dtype=torch.float64)
    med_depth = torch.zeros(F, dtype=torch.float64)
    for i in range(F):
        d = D[i, ::cfg.pixel_stride, ::cfg.pixel_stride]
        v, u = torch.nonzero(d > 0, as_tuple=True)
        z = d[v, u]
        med_depth[i] = z.median() if z.numel() else float("nan")
        if z.numel() == 0:
            continue
        uv = torch.stack([u, v], -1).double() * cfg.pixel_stride
        Xw = (backproject(uv, z, K[i]) - T[i, :3, 3]) @ T[i, :3, :3]          # (P, 3) world
        Xj = Xw[None] @ T[:, :3, :3].transpose(-1, -2) + T[:, None, :3, 3]   # (F, P, 3)
        uvj, zj = project(Xj, K)
        uj, vj = torch.round(uvj[..., 0]).long(), torch.round(uvj[..., 1]).long()
        inb = (zj > 0) & (uj >= 0) & (uj < W) & (vj >= 0) & (vj < H)
        dj = D[torch.arange(F)[:, None], vj.clamp(0, H - 1), uj.clamp(0, W - 1)]
        seen = inb & (dj > 0) & ((zj - dj).abs() <= cfg.depth_rel_tol * dj)
        vis[i] = seen.double().mean(1)
        ri = torch.nn.functional.normalize(Xw - C[i], dim=-1)
        for j in range(F):
            if j != i and seen[j].any():
                rj = torch.nn.functional.normalize(Xw[seen[j]] - C[j], dim=-1)
                cos = (ri[seen[j]] * rj).sum(-1).clamp(-1, 1)
                angle[i, j] = torch.rad2deg(torch.acos(cos)).median()
    rows = []
    for i in range(F):
        for j in range(i + 1, F):
            R_ij = T[j, :3, :3] @ T[i, :3, :3].T
            rows.append({
                "dataset": scene.dataset, "scene": scene.scene, "view_i": i, "view_j": j,
                "frame_i": scene.frame_names[i], "frame_j": scene.frame_names[j],
                "overlap_i_in_j": float(vis[i, j]), "overlap_j_in_i": float(vis[j, i]),
                "overlap": float(min(vis[i, j], vis[j, i])),
                "triangulation_angle_median_deg": _mean_finite(angle[i, j].item(), angle[j, i].item()),
                "relative_rotation_deg": float(rotation_angle_deg(R_ij)),
                "baseline_over_median_depth": float((C[i] - C[j]).norm() / torch.nanmean(med_depth[[i, j]])),
            })
    return pd.DataFrame(rows)


def _mean_finite(*xs: float) -> float:
    v = [x for x in xs if np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")
