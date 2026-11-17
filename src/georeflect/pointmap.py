from __future__ import annotations

import json
from dataclasses import dataclass, fields
from typing import Callable, Dict, Tuple

import numpy as np
import torch
from scipy.spatial import cKDTree

from georeflect.geometry import backproject_depth
from georeflect.registry import Registry


# New - 2026-11-10
@dataclass(frozen=True)
class PointmapConfig:
    backbone: str
    intrinsics: str
    alignment: str
    prediction_mask: str
    drop_lowest_confidence_frac: float
    max_points: int
    seed: int

    @classmethod
    def from_json(cls, path: str) -> "PointmapConfig":
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"config keys {sorted(d)} != expected {sorted(names)}"
        return cls(**d)


INTRINSICS: Registry[Callable[[Dict[str, np.ndarray]], np.ndarray]] = Registry("intrinsics source")
INTRINSICS.register("predicted")(lambda rec: rec["pred_K"])
INTRINSICS.register("known")(lambda rec: rec["K"])

# New - 2026-11-10: which predicted pixels are scored; the paper does not say
PREDICTION_MASKS: Registry[Callable[[np.ndarray], np.ndarray]] = Registry("prediction mask")
PREDICTION_MASKS.register("reference_valid")(lambda ref_depth: ref_depth > 0)
PREDICTION_MASKS.register("all")(lambda ref_depth: np.ones(ref_depth.shape, bool))

Alignment = Callable[[np.ndarray, np.ndarray], Tuple[float, np.ndarray, np.ndarray]]
ALIGNMENTS: Registry[Alignment] = Registry("alignment")


def world_points(depth: np.ndarray, T: np.ndarray, K: np.ndarray) -> np.ndarray:
    assert depth.ndim == 3 and T.shape == (depth.shape[0], 4, 4) and K.shape == (depth.shape[0], 3, 3)
    T64 = torch.from_numpy(np.asarray(T, np.float64))
    Xc = backproject_depth(torch.from_numpy(np.asarray(depth, np.float64)), torch.from_numpy(np.asarray(K, np.float64)))
    R, t = T64[:, :3, :3], T64[:, :3, 3]
    return ((Xc - t[:, None, None, :]) @ R[:, None]).numpy()


@ALIGNMENTS.register("umeyama")
def umeyama(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    # similarity (s, R, t) minimising |dst - (s R src + t)|^2
    assert src.shape == dst.shape and src.ndim == 2 and src.shape[1] == 3 and len(src) >= 3
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.diag([1.0, 1.0, np.sign(np.linalg.det(U) * np.linalg.det(Vt))])
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / (xs ** 2).sum(1).mean())
    return s, R, mu_d - s * R @ mu_s


def nearest_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return cKDTree(b).query(a, workers=-1)[0]


def _subsample(X: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    return X[rng.choice(len(X), size=n, replace=False)] if n and len(X) > n else X


def pointmap_metrics(rec: Dict[str, np.ndarray], ref_depth: np.ndarray, cfg: PointmapConfig,
                     rng: np.random.Generator) -> dict:
    pred_depth = rec["pred_depth"].astype(np.float64)
    assert ref_depth.shape == pred_depth.shape, (ref_depth.shape, pred_depth.shape)
    assert 0 <= cfg.drop_lowest_confidence_frac < 1, cfg.drop_lowest_confidence_frac
    pred = world_points(pred_depth, rec["pred_T"], INTRINSICS[cfg.intrinsics](rec))
    ref = world_points(ref_depth, rec["gt_T"], rec["K"])
    pred_ok, ref_ok = np.isfinite(pred_depth) & (pred_depth > 0), ref_depth > 0
    # 1. align on pixels that have both a prediction and a reference depth
    both = ref_ok & pred_ok
    s, R, t = ALIGNMENTS[cfg.alignment](pred[both], ref[both])
    # 2. the predicted points that are scored
    keep = PREDICTION_MASKS[cfg.prediction_mask](ref_depth) & pred_ok
    if cfg.drop_lowest_confidence_frac > 0:
        conf = rec["pred_depth_conf"].astype(np.float64)
        keep &= conf >= np.quantile(conf[keep], cfg.drop_lowest_confidence_frac)
    P = _subsample(s * pred[keep] @ R.T + t, cfg.max_points, rng)
    G = _subsample(ref[ref_ok], cfg.max_points, rng)
    # 3. nearest-neighbour distances both ways
    acc, comp = nearest_distance(P, G), nearest_distance(G, P)
    same = np.linalg.norm(s * pred[both] @ R.T + t - ref[both], axis=1)
    return {"predicted_points": int(len(P)), "reference_points": int(len(G)), "accuracy": float(acc.mean()),
            "completeness": float(comp.mean()), "overall": float((acc.mean() + comp.mean()) / 2),
            "accuracy_median": float(np.median(acc)), "completeness_median": float(np.median(comp)),
            "alignment_scale": s, "same_pixel_distance_mean": float(same.mean())}
