from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import numpy as np

from georeflect.registry import Registry


# New - 2026-11-09
@dataclass
class InitialEstimate:
    tuple_name: str
    frame_indices: np.ndarray      # (N,) indices into the prepared scene
    depth: np.ndarray              # (N, H, W) float32
    depth_conf: np.ndarray         # (N, H, W) float32
    T: np.ndarray                  # (N, 4, 4) float64 world to camera
    K: np.ndarray                  # (N, 3, 3) float64 known intrinsics (docs/conventions.md)
    pred_K: np.ndarray             # (N, 3, 3) float64 backbone intrinsics, kept for later comparison
    tracks_uv: np.ndarray          # (Q, N, 2) float64
    tracks_vis: np.ndarray         # (Q, N) float32
    tracks_conf: np.ndarray        # (Q, N) float32
    tracks_query_view: np.ndarray  # (Q,) int

    @classmethod
    def from_record(cls, name: str, rec: Dict[str, np.ndarray]) -> "InitialEstimate":
        return cls(name, rec["frame_indices"].astype(np.int64), rec["pred_depth"].astype(np.float32),
                   rec["pred_depth_conf"].astype(np.float32), rec["pred_T"].astype(np.float64),
                   rec["K"].astype(np.float64), rec["pred_K"].astype(np.float64),
                   rec["tracks_uv"].astype(np.float64), rec["tracks_vis"].astype(np.float32),
                   rec["tracks_conf"].astype(np.float32), rec["tracks_query_view"].astype(np.int64))

    @property
    def n_views(self) -> int:
        return len(self.frame_indices)

    def pair_matches(self, i: int, j: int, tau_vis: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # a match of views i, j is a track visible in both; its confidence is the smaller of the two
        keep = (self.tracks_vis[:, i] > tau_vis) & (self.tracks_vis[:, j] > tau_vis)
        idx = np.flatnonzero(keep)
        conf = np.minimum(self.tracks_conf[idx, i], self.tracks_conf[idx, j])
        return self.tracks_uv[idx, i], self.tracks_uv[idx, j], conf, idx


# New - 2026-11-10
ESTIMATE_INTRINSICS: Registry[Callable[[InitialEstimate], np.ndarray]] = Registry("estimate intrinsics")
ESTIMATE_INTRINSICS.register("known")(lambda est: est.K)
ESTIMATE_INTRINSICS.register("predicted")(lambda est: est.pred_K)
