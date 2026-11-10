from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import List

import numpy as np


# New - 2026-11-09
@dataclass
class PreparedScene:
    dataset: str
    scene: str
    frame_names: List[str]
    images: np.ndarray    # (F, H, W, 3) uint8
    K: np.ndarray         # (F, 3, 3) float32, pixel-centre convention
    gt_depth: np.ndarray  # (F, H, W) float32 z-depth, 0 where invalid
    gt_T: np.ndarray      # (F, 4, 4) float32 world to camera
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        F = len(self.frame_names)
        assert self.images.dtype == np.uint8 and self.images.ndim == 4 and self.images.shape[0] == F
        H, W = self.images.shape[1:3]
        assert self.K.shape == (F, 3, 3) and self.gt_T.shape == (F, 4, 4)
        assert self.gt_depth.shape == (F, H, W)
        self.K = self.K.astype(np.float32)
        self.gt_T = self.gt_T.astype(np.float32)
        self.gt_depth = self.gt_depth.astype(np.float32)

    @property
    def n_frames(self) -> int:
        return len(self.frame_names)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path, dataset=np.array(self.dataset), scene=np.array(self.scene),
                            frame_names=np.array(self.frame_names), images=self.images, K=self.K,
                            gt_depth=self.gt_depth, gt_T=self.gt_T, meta=np.array(json.dumps(self.meta)))

    @classmethod
    def load(cls, path: str) -> "PreparedScene":
        with np.load(path) as z:
            return cls(str(z["dataset"]), str(z["scene"]), [str(s) for s in z["frame_names"]], z["images"],
                       z["K"], z["gt_depth"], z["gt_T"], json.loads(str(z["meta"])))
