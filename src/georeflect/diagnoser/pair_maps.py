from __future__ import annotations

import itertools
import json
import os
from dataclasses import dataclass, fields
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from georeflect.geometry import backproject, pixel_grid, project, reproject
from georeflect.registry import Registry
from georeflect.sampling import sample_depth

# per view of a pair: I (3), G (2), dense check against the other view (2), per-match check (2)
VIEW_CHANNELS = ["red", "green", "blue", "log_depth_rel", "log_confidence", "depth_consistency", "consistency_valid",
                 "match_residual", "match_present"]
RECORD_INTRINSICS: Registry = Registry("record intrinsics")
RECORD_INTRINSICS.register("known")(lambda rec: rec["K"])
RECORD_INTRINSICS.register("predicted")(lambda rec: rec["pred_K"])


# New - 2026-11-10
@dataclass(frozen=True)
class PairMapsConfig:
    backbone: str
    intrinsics: str
    tau_vis: float
    height: int
    width: int

    @classmethod
    def from_json(cls, path: str) -> "PairMapsConfig":
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"config keys {sorted(d)} != expected {sorted(names)}"
        return cls(**d)


def scale_K(K: np.ndarray, src_hw: Tuple[int, int], dst_hw: Tuple[int, int]) -> np.ndarray:
    # pixel-centre convention: u' = (u + 0.5) s - 0.5
    (h, w), (h2, w2) = src_hw, dst_hw
    K2 = np.asarray(K, np.float64).copy()
    for row, s in ((0, w2 / w), (1, h2 / h)):
        K2[..., row, row] *= s
        K2[..., row, 2] = (K2[..., row, 2] + 0.5) * s - 0.5
    return K2


def area_resize(x: np.ndarray, hw: Tuple[int, int]) -> np.ndarray:
    assert x.ndim in (3, 4), x.shape
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    t = t[:, None] if x.ndim == 3 else t.permute(0, 3, 1, 2)
    t = F.interpolate(t, size=tuple(hw), mode="area")
    return (t[:, 0] if x.ndim == 3 else t.permute(0, 2, 3, 1)).numpy()


def lowres_index(uv: np.ndarray, src_hw: Tuple[int, int], dst_hw: Tuple[int, int]) -> np.ndarray:
    (h, w), (h2, w2) = src_hw, dst_hw
    u = np.clip(np.round((uv[:, 0] + 0.5) * w2 / w - 0.5), 0, w2 - 1).astype(np.int64)
    v = np.clip(np.round((uv[:, 1] + 0.5) * h2 / h - 0.5), 0, h2 - 1).astype(np.int64)
    return v * w2 + u


def match_residuals(uv_a: np.ndarray, uv_b: np.ndarray, D_a: np.ndarray, K_a: np.ndarray, K_b: np.ndarray,
                    T_ab: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # pixel distance between where a's match lands through D_a and T, and where b's match is
    d = sample_depth(D_a, uv_a)
    ok = np.isfinite(d)
    res = np.full(len(uv_a), np.nan)
    if ok.any():
        q, _ = reproject(torch.from_numpy(uv_a[ok]), torch.from_numpy(d[ok]), torch.from_numpy(K_a),
                         torch.from_numpy(K_b), torch.from_numpy(T_ab))
        res[ok] = np.linalg.norm(q.numpy() - uv_b[ok], axis=1)
    return res, ok


def tuple_maps(rec: Dict[str, np.ndarray], rgb: np.ndarray, cfg: PairMapsConfig) -> dict:
    depth = rec["pred_depth"].astype(np.float64)
    N, H, W = depth.shape
    assert rgb.shape == (N, H, W, 3) and rgb.dtype == np.uint8, (rgb.shape, rgb.dtype)
    hw = (cfg.height, cfg.width)
    K, T = RECORD_INTRINSICS[cfg.intrinsics](rec).astype(np.float64), rec["pred_T"].astype(np.float64)
    uv, vis = rec["tracks_uv"].astype(np.float64), rec["tracks_vis"].astype(np.float32)
    low_depth = area_resize(depth, hw)
    out = {"rgb": np.clip(np.round(area_resize(rgb.astype(np.float32), hw)), 0, 255).astype(np.uint8),
           "depth": low_depth.astype(np.float16), "conf": area_resize(rec["pred_depth_conf"], hw).astype(np.float16),
           "K": scale_K(K, (H, W), hw).astype(np.float32), "T": T.astype(np.float32),
           "log_depth_median": float(np.median(np.log(np.maximum(low_depth, 1e-8)))),
           "pairs": [], "lengths": [], "side": [], "pix": [], "value": []}
    for i, j in itertools.combinations(range(N), 2):
        keep = (vis[:, i] > cfg.tau_vis) & (vis[:, j] > cfg.tau_vis)
        T_ij = T[j] @ np.linalg.inv(T[i])
        n = 0
        for s, (a, b, T_ab) in enumerate(((i, j, T_ij), (j, i, np.linalg.inv(T_ij)))):
            res, ok = match_residuals(uv[keep, a], uv[keep, b], depth[a], K[a], K[b], T_ab)
            out["pix"].append(lowres_index(uv[keep, a][ok], (H, W), hw).astype(np.int32))
            out["value"].append(np.log1p(res[ok]).astype(np.float16))
            out["side"].append(np.full(int(ok.sum()), s, np.int8))
            n += int(ok.sum())
        out["pairs"].append((i, j))
        out["lengths"].append(n)
    return out


def scene_arrays(tuples: List[Tuple[str, dict]]) -> Dict[str, np.ndarray]:
    names, view_start, n_views, med = [], [], [], []
    rgb, depth, conf, K, T = [], [], [], [], []
    pair_tuple, pair_i, pair_j, lengths, side, pix, value = [], [], [], [], [], [], []
    v = 0
    for t, (name, m) in enumerate(tuples):
        N = len(m["T"])
        names.append(name), view_start.append(v), n_views.append(N), med.append(m["log_depth_median"])
        rgb.append(m["rgb"]), depth.append(m["depth"]), conf.append(m["conf"]), K.append(m["K"]), T.append(m["T"])
        for (i, j), n in zip(m["pairs"], m["lengths"]):
            pair_tuple.append(t), pair_i.append(i), pair_j.append(j), lengths.append(n)
        side += m["side"]
        pix += m["pix"]
        value += m["value"]
        v += N
    cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)  # noqa: E731
    return {"tuple_name": np.array(names), "tuple_view_start": np.array(view_start, np.int32),
            "tuple_n_views": np.array(n_views, np.int16), "tuple_log_depth_median": np.array(med, np.float32),
            "rgb": np.concatenate(rgb), "depth": np.concatenate(depth), "conf": np.concatenate(conf),
            "K": np.concatenate(K), "T": np.concatenate(T),
            "pair_tuple": np.array(pair_tuple, np.int32), "pair_i": np.array(pair_i, np.int16),
            "pair_j": np.array(pair_j, np.int16), "match_offsets": np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
            "match_side": cat(side, np.int8), "match_pix": cat(pix, np.int32), "match_value": cat(value, np.float16)}


def save_scene(path: str, scene: str, arrays: Dict[str, np.ndarray], meta: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + ".partial.npz"
    np.savez_compressed(tmp, meta=np.array(json.dumps({"scene": scene, **meta})), **arrays)
    os.replace(tmp, path)


def cross_consistency(depth_a: torch.Tensor, depth_b: torch.Tensor, K_a: torch.Tensor, K_b: torch.Tensor,
                      T_ab: torch.Tensor, clamp: float) -> Tuple[torch.Tensor, torch.Tensor]:
    # every pixel of a, lifted with D_a and moved by T into b: log of its depth over b's own depth there
    B, H, W = depth_a.shape
    uv = pixel_grid(H, W, dtype=depth_a.dtype, device=depth_a.device).reshape(1, -1, 2).expand(B, -1, -1)
    X = backproject(uv, depth_a.reshape(B, -1), K_a)
    q, z = project(X @ T_ab[:, :3, :3].transpose(1, 2) + T_ab[:, None, :3, 3], K_b)
    gx, gy = 2 * q[..., 0] / (W - 1) - 1, 2 * q[..., 1] / (H - 1) - 1
    d_b = F.grid_sample(depth_b[:, None], torch.stack([gx, gy], -1).reshape(B, H, W, 2), mode="bilinear",
                        padding_mode="zeros", align_corners=True)[:, 0]
    z = z.reshape(B, H, W)
    inside = (z > 1e-6) & (gx.abs() <= 1).reshape(B, H, W) & (gy.abs() <= 1).reshape(B, H, W) & (depth_a > 0)
    valid = inside & (d_b > 1e-6)
    ratio = torch.log(z.clamp_min(1e-6) / d_b.clamp_min(1e-6)).clamp(-clamp, clamp)
    return torch.where(valid, ratio, torch.zeros_like(ratio))[:, None], valid[:, None]


class MapStore:
    def __init__(self, files: List[str], device: str):
        assert files, "no pair-map files"
        self.device = device
        keys, rgb, depth, conf, K, T, logd_rel, match_maps, va, vb = [], [], [], [], [], [], [], [], [], []
        v0 = 0
        for path in sorted(files):
            with np.load(path) as z:
                a = {k: z[k] for k in z.files}
            meta = json.loads(str(a["meta"]))
            h, w = a["depth"].shape[1:]
            n_t = len(a["tuple_name"])
            view_tuple = np.repeat(np.arange(n_t), a["tuple_n_views"])
            start = a["tuple_view_start"][a["pair_tuple"]]
            keys.append(pd.DataFrame({"scene": meta["scene"], "tuple_name": a["tuple_name"][a["pair_tuple"]],
                                      "view_i": a["pair_i"].astype(int), "view_j": a["pair_j"].astype(int)}))
            va.append(v0 + start + a["pair_i"]), vb.append(v0 + start + a["pair_j"])
            rgb.append(a["rgb"]), depth.append(a["depth"]), conf.append(a["conf"]), K.append(a["K"]), T.append(a["T"])
            logd_rel.append(np.log(np.maximum(a["depth"].astype(np.float32), 1e-8))
                            - a["tuple_log_depth_median"][view_tuple][:, None, None])
            match_maps.append(self._match_maps(a, h, w))
            v0 += len(a["depth"])
        self.hw = (h, w)
        self.pairs = pd.concat(keys, ignore_index=True)
        t = lambda xs, dt: torch.from_numpy(np.concatenate(xs)).to(device=device, dtype=dt)  # noqa: E731
        self.pair_va, self.pair_vb = t(va, torch.long), t(vb, torch.long)
        self.rgb = t(rgb, torch.uint8).permute(0, 3, 1, 2).contiguous()
        self.depth, self.log_conf = t(depth, torch.float16), torch.log(t(conf, torch.float32).clamp_min(1.0)).half()
        self.log_depth_rel = t(logd_rel, torch.float16)
        self.K, self.T = t(K, torch.float32), t(T, torch.float32)
        self.match_maps = t(match_maps, torch.float16)
        print(json.dumps({"map_store": len(files), "pairs": len(self.pairs), "views": int(v0), "hw": list(self.hw),
                          "device": device, "gb_on_device": round(self.nbytes() / 1e9, 2)}), flush=True)

    @staticmethod
    def _match_maps(a: dict, h: int, w: int) -> np.ndarray:
        # (P, 2 views, [mean residual, present], h, w), averaged where several matches fall in one cell
        P = len(a["pair_i"])
        lengths = np.diff(a["match_offsets"])
        flat = (np.repeat(np.arange(P), lengths) * 2 + a["match_side"]) * (h * w) + a["match_pix"]
        total, count = np.zeros(P * 2 * h * w, np.float32), np.zeros(P * 2 * h * w, np.float32)
        np.add.at(total, flat, a["match_value"].astype(np.float32))
        np.add.at(count, flat, 1.0)
        mean = np.where(count > 0, total / np.maximum(count, 1), 0.0)
        return np.stack([mean.reshape(P, 2, h, w), (count > 0).reshape(P, 2, h, w).astype(np.float32)], 2).astype(np.float16)

    def nbytes(self) -> int:
        return sum(x.element_size() * x.nelement() for x in (self.rgb, self.depth, self.log_conf, self.log_depth_rel,
                                                              self.match_maps, self.K, self.T))

    def batch(self, idx: torch.Tensor, clamp: float) -> torch.Tensor:
        assert idx.ndim == 1 and idx.dtype == torch.long, (idx.shape, idx.dtype)
        idx = idx.to(self.device)
        a, b = self.pair_va[idx], self.pair_vb[idx]
        streams = []
        for s, (x, y) in enumerate(((a, b), (b, a))):
            T_xy = self.T[y] @ torch.linalg.inv(self.T[x])
            cons, valid = cross_consistency(self.depth[x].float(), self.depth[y].float(), self.K[x], self.K[y], T_xy, clamp)
            m = self.match_maps[idx, s].float()
            streams.append(torch.cat([self.rgb[x].float() / 255 - 0.5, self.log_depth_rel[x].float().clamp(-3, 3)[:, None] / 3,
                                      self.log_conf[x].float()[:, None] / 3, cons / clamp, valid.float(),
                                      m[:, :1] / 3, m[:, 1:]], 1))
        return torch.stack(streams, 1)
