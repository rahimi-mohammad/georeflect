from __future__ import annotations

import json
from dataclasses import dataclass, fields
from typing import Callable, List, Sequence, Tuple

import numpy as np
import pandas as pd

from georeflect.data.overlap import OverlapConfig
from georeflect.registry import Registry


# New - 2026-11-09
@dataclass(frozen=True)
class SamplerConfig:
    min_overlap: float
    overlap_bins: List[float]
    attempts_per_tuple: int


@dataclass(frozen=True)
class TuplesConfig:
    prepared: str
    overlap: OverlapConfig
    sampler: str
    sampler_config: SamplerConfig
    n_views: List[int]
    tuples_per_scene: int
    seed: int

    @classmethod
    def from_json(cls, path: str) -> "TuplesConfig":
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"config keys {sorted(d)} != expected {sorted(names)}"
        d["overlap"] = OverlapConfig(**d["overlap"])
        d["sampler_config"] = SamplerConfig(**d["sampler_config"])
        return cls(**d)


TupleSampler = Callable[[np.ndarray, int, int, SamplerConfig, np.random.Generator], List[Tuple[int, ...]]]
TUPLE_SAMPLERS: Registry[TupleSampler] = Registry("tuple sampler")


def overlap_matrix(pairs: pd.DataFrame, n_frames: int, column: str = "overlap") -> np.ndarray:
    O = np.eye(n_frames)
    O[pairs.view_i.to_numpy(), pairs.view_j.to_numpy()] = pairs[column].to_numpy()
    O[pairs.view_j.to_numpy(), pairs.view_i.to_numpy()] = pairs[column].to_numpy()
    return O


def bin_index(x: float, bins: Sequence[float]) -> int:
    return int(np.clip(np.digitize(x, bins) - 1, 0, len(bins) - 2))


def weakest_link(O: np.ndarray, frames: Sequence[int]) -> float:
    sub = O[np.ix_(frames, frames)].copy()
    np.fill_diagonal(sub, -np.inf)
    return float(sub.max(1).min())


@TUPLE_SAMPLERS.register("covisible_growth")
def covisible_growth(O: np.ndarray, n_views: int, count: int, cfg: SamplerConfig,
                     rng: np.random.Generator) -> List[Tuple[int, ...]]:
    F = O.shape[0]
    assert cfg.overlap_bins[0] <= cfg.min_overlap, "first overlap bin must start at or below min_overlap"
    adj = (O >= cfg.min_overlap) & ~np.eye(F, dtype=bool)
    starts = np.flatnonzero(adj.any(1))
    if n_views > F or starts.size == 0:
        return []
    # 1. candidate pool: grow each tuple by adding a view that overlaps any current member
    pool = set()
    for _ in range(cfg.attempts_per_tuple * count):
        members = [int(rng.choice(starts))]
        while len(members) < n_views:
            frontier = np.flatnonzero(adj[members].any(0))
            frontier = np.setdiff1d(frontier, members)
            if frontier.size == 0:
                break
            members.append(int(rng.choice(frontier)))
        if len(members) == n_views:
            pool.add(tuple(sorted(members)))
    pool = sorted(pool)
    # 2. stratify by weakest-link overlap, round-robin over bins
    bins = np.asarray(cfg.overlap_bins)
    which = [bin_index(weakest_link(O, t), bins) for t in pool]
    by_bin = [[t for t, b in zip(pool, which) if b == k] for k in range(len(bins) - 1)]
    for b in by_bin:
        rng.shuffle(b)
    chosen = []
    while len(chosen) < count and any(by_bin):
        for b in by_bin:
            if b and len(chosen) < count:
                chosen.append(b.pop())
    return sorted(chosen)


# New - 2026-11-10
@TUPLE_SAMPLERS.register("uniform_random")
def uniform_random(O: np.ndarray, n_views: int, count: int, cfg: SamplerConfig,
                   rng: np.random.Generator) -> List[Tuple[int, ...]]:
    F = O.shape[0]
    assert cfg.min_overlap == 0, "uniform_random applies no overlap constraint; set min_overlap to 0"
    if n_views > F:
        return []
    chosen = set()
    for _ in range(cfg.attempts_per_tuple * count):
        if len(chosen) == count:
            break
        chosen.add(tuple(sorted(int(i) for i in rng.choice(F, size=n_views, replace=False))))
    return sorted(chosen)


def tuple_name(scene: str, frames: Sequence[int]) -> str:
    return f"{scene}__n{len(frames)}__f_{'_'.join(str(f) for f in frames)}"


def tuple_rows(dataset: str, scene: str, frame_names: Sequence[str], pairs: pd.DataFrame,
               tuples: Sequence[Tuple[int, ...]], bins: Sequence[float]) -> List[dict]:
    O = overlap_matrix(pairs, len(frame_names))
    A = overlap_matrix(pairs, len(frame_names), "triangulation_angle_median_deg")
    rows = []
    for t in tuples:
        iu = np.triu_indices(len(t), 1)
        sub_o, sub_a = O[np.ix_(t, t)][iu], A[np.ix_(t, t)][iu]
        wl = weakest_link(O, t)
        k = bin_index(wl, bins)
        rows.append({
            "dataset": dataset, "scene": scene, "n_views": len(t), "tuple_name": tuple_name(scene, t),
            "frame_indices": " ".join(map(str, t)), "frame_names": " ".join(frame_names[i] for i in t),
            "weakest_link_overlap": wl, "overlap_bin": f"{bins[k]:g}_to_{bins[k + 1]:g}",
            "mean_pair_overlap": float(sub_o.mean()),
            "median_pair_triangulation_angle_deg": float(np.nanmedian(sub_a)) if np.isfinite(sub_a).any() else float("nan"),
        })
    return rows
