from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields
from typing import Callable, Dict, List

import numpy as np

from georeflect.registry import Registry

BACKBONES: Registry = Registry("backbone")


# New - 2026-11-09
@dataclass(frozen=True)
class BackboneConfig:
    backbone: str
    checkpoint: str
    precision: str
    query_sampler: str
    queries_per_view: int
    track_iters: int
    seed: int

    @classmethod
    def from_json(cls, path: str) -> "BackboneConfig":
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"config keys {sorted(d)} != expected {sorted(names)}"
        return cls(**d)


@dataclass
class BackboneOutput:
    depth: np.ndarray              # (N, H, W) float32 z-depth, backbone scale
    depth_conf: np.ndarray         # (N, H, W) float32
    T: np.ndarray                  # (N, 4, 4) float32 world to camera, world = camera 0 for VGGT
    K: np.ndarray                  # (N, 3, 3) float32 pixel-centre convention
    tracks_uv: np.ndarray          # (Q, N, 2) float32
    tracks_vis: np.ndarray         # (Q, N) float32
    tracks_conf: np.ndarray        # (Q, N) float32
    tracks_query_view: np.ndarray  # (Q,) int16

    def __post_init__(self):
        N, H, W = self.depth.shape
        Q = self.tracks_uv.shape[0]
        assert self.depth_conf.shape == (N, H, W) and self.T.shape == (N, 4, 4) and self.K.shape == (N, 3, 3)
        assert self.tracks_uv.shape == (Q, N, 2) and self.tracks_vis.shape == (Q, N) and self.tracks_conf.shape == (Q, N)
        assert self.tracks_query_view.shape == (Q,) and self.tracks_query_view.dtype == np.int16
        assert np.isfinite(self.T).all() and np.isfinite(self.K).all()

    def to_record(self) -> Dict[str, np.ndarray]:
        # depth maps are stored as float16 (relative precision 5e-4) to keep caches small
        return {"pred_depth": self.depth.astype(np.float16), "pred_depth_conf": self.depth_conf.astype(np.float16),
                "pred_T": self.T.astype(np.float32), "pred_K": self.K.astype(np.float32),
                "tracks_uv": self.tracks_uv.astype(np.float32), "tracks_vis": self.tracks_vis.astype(np.float16),
                "tracks_conf": self.tracks_conf.astype(np.float16), "tracks_query_view": self.tracks_query_view}


QuerySampler = Callable[[int, int, int, np.random.Generator], np.ndarray]
QUERY_SAMPLERS: Registry[QuerySampler] = Registry("query sampler")


@QUERY_SAMPLERS.register("grid")
def grid_queries(H: int, W: int, n: int, rng: np.random.Generator) -> np.ndarray:
    cols = max(1, round(math.sqrt(n * W / H)))
    rows = max(1, round(n / cols))
    v, u = np.meshgrid((np.arange(rows) + 0.5) * H / rows - 0.5, (np.arange(cols) + 0.5) * W / cols - 0.5,
                       indexing="ij")
    return np.stack([u.ravel(), v.ravel()], -1).astype(np.float32)


# New - 2026-11-25: for a backbone without a tracking head
@QUERY_SAMPLERS.register("none")
def no_queries(H: int, W: int, n: int, rng: np.random.Generator) -> np.ndarray:
    assert n == 0, f"the 'none' sampler takes queries_per_view 0, got {n}"
    return np.zeros((0, 2), np.float32)


def queries_for_views(sampler: str, N: int, H: int, W: int, n: int, rng: np.random.Generator) -> List[np.ndarray]:
    return [QUERY_SAMPLERS[sampler](H, W, n, rng) for _ in range(N)]
