from __future__ import annotations

import json
from dataclasses import dataclass, fields
from typing import Callable, Dict, List, Sequence, Tuple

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


# New - 2026-12-04: pairs drawn per overlap range for a whole dataset; the last range is closed when it ends at 1
@dataclass(frozen=True)
class RangeSamplerConfig:
    overlap_ranges: List[List[float]]
    pairs_per_range: int

    def __post_init__(self):
        r = self.overlap_ranges
        assert r and all(len(x) == 2 and 0 <= x[0] < x[1] <= 1 for x in r), f"bad overlap ranges {r}"
        assert all(a[1] <= b[0] for a, b in zip(r, r[1:])), f"overlap ranges must be sorted and disjoint: {r}"
        assert self.pairs_per_range > 0, self.pairs_per_range

    def range_index(self, overlap: float) -> int:
        for k, (lo, hi) in enumerate(self.overlap_ranges):
            if lo <= overlap < hi or (hi >= 1.0 and overlap >= 1.0):
                return k
        return -1

    def label(self, overlap: float) -> str:
        k = self.range_index(overlap)
        assert k >= 0, f"overlap {overlap} lies in no range of {self.overlap_ranges}"
        lo, hi = self.overlap_ranges[k]
        return f"{lo:g}_to_{hi:g}"


@dataclass(frozen=True)
class TuplesConfig:
    prepared: str
    overlap: OverlapConfig
    sampler: str
    sampler_config: SamplerConfig | RangeSamplerConfig
    n_views: List[int]
    # New - 2026-12-04: None for a dataset-level sampler, which sets its own counts
    tuples_per_scene: int | None
    seed: int

    @classmethod
    def from_json(cls, path: str) -> "TuplesConfig":
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"config keys {sorted(d)} != expected {sorted(names)}"
        d["overlap"] = OverlapConfig(**d["overlap"])
        # New - 2026-12-04
        if d["sampler"] in DATASET_SAMPLERS:
            d["sampler_config"] = RangeSamplerConfig(**d["sampler_config"])
            assert d["tuples_per_scene"] is None and d["n_views"] == [2], \
                "a dataset-level pair sampler takes n_views [2] and tuples_per_scene null"
        else:
            assert d["sampler"] in TUPLE_SAMPLERS, f"unknown sampler '{d['sampler']}'"
            d["sampler_config"] = SamplerConfig(**d["sampler_config"])
        return cls(**d)

    def overlap_label(self) -> Callable[[float], str]:
        sc = self.sampler_config
        if isinstance(sc, RangeSamplerConfig):
            return sc.label
        bins = sc.overlap_bins
        return lambda x: f"{bins[bin_index(x, bins)]:g}_to_{bins[bin_index(x, bins) + 1]:g}"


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


# New - 2026-11-30: pool and stratification split so that two samplers share them
def growth_pool(O: np.ndarray, n_views: int, count: int, cfg: SamplerConfig,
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
    return sorted(pool)


def stratified_choice(O: np.ndarray, pool: List[Tuple[int, ...]], count: int, cfg: SamplerConfig,
                      rng: np.random.Generator) -> List[Tuple[int, ...]]:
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


@TUPLE_SAMPLERS.register("covisible_growth")
def covisible_growth(O: np.ndarray, n_views: int, count: int, cfg: SamplerConfig,
                     rng: np.random.Generator) -> List[Tuple[int, ...]]:
    return stratified_choice(O, growth_pool(O, n_views, count, cfg, rng), count, cfg, rng)


# New - 2026-11-30: only tuples whose weakest link lies inside the overlap bins
@TUPLE_SAMPLERS.register("covisible_growth_within_bins")
def covisible_growth_within_bins(O: np.ndarray, n_views: int, count: int, cfg: SamplerConfig,
                                 rng: np.random.Generator) -> List[Tuple[int, ...]]:
    lo, hi = cfg.overlap_bins[0], cfg.overlap_bins[-1]
    pool = [t for t in growth_pool(O, n_views, count, cfg, rng) if lo <= weakest_link(O, t) < hi]
    return stratified_choice(O, pool, count, cfg, rng)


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


# New - 2026-12-04: every scene gets the same count, capped by what it has; the rest goes to scenes with more
def even_quota(available: Sequence[int], total: int, rng: np.random.Generator) -> np.ndarray:
    a = np.asarray(available, dtype=np.int64)
    assert a.ndim == 1 and (a >= 0).all() and total >= 0, (a, total)
    total = int(min(total, a.sum()))
    lo, hi = 0, int(a.max()) if a.size else 0
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if np.minimum(a, mid).sum() <= total:
            lo = mid
        else:
            hi = mid - 1
    q = np.minimum(a, lo)
    extra = total - int(q.sum())
    if extra:
        q[rng.choice(np.flatnonzero(a > q), size=extra, replace=False)] += 1
    assert q.sum() == total and (q <= a).all()
    return q


DatasetSampler = Callable[[Dict[str, np.ndarray], RangeSamplerConfig, int], Dict[str, List[Tuple[int, ...]]]]
DATASET_SAMPLERS: Registry[DatasetSampler] = Registry("dataset pair sampler")


# New - 2026-12-04
@DATASET_SAMPLERS.register("pairs_in_overlap_ranges")
def pairs_in_overlap_ranges(overlaps: Dict[str, np.ndarray], cfg: RangeSamplerConfig,
                            seed: int) -> Dict[str, List[Tuple[int, ...]]]:
    scenes = sorted(overlaps)
    pairs, which = {}, {}
    for s in scenes:
        O = overlaps[s]
        assert O.ndim == 2 and O.shape[0] == O.shape[1], O.shape
        i, j = np.triu_indices(O.shape[0], 1)
        pairs[s] = np.stack([i, j], 1)
        which[s] = np.array([cfg.range_index(o) for o in O[i, j]], dtype=np.int64)
    chosen: Dict[str, List[Tuple[int, ...]]] = {s: [] for s in scenes}
    for k in range(len(cfg.overlap_ranges)):
        candidates = {s: pairs[s][which[s] == k] for s in scenes}
        rng = np.random.default_rng([seed, k])
        quota = even_quota([len(candidates[s]) for s in scenes], cfg.pairs_per_range, rng)
        for s, q in zip(scenes, quota):
            if q:
                picked = np.sort(rng.choice(len(candidates[s]), size=int(q), replace=False))
                chosen[s] += [(int(a), int(b)) for a, b in candidates[s][picked]]
    return {s: sorted(t) for s, t in chosen.items()}


def tuple_name(scene: str, frames: Sequence[int]) -> str:
    return f"{scene}__n{len(frames)}__f_{'_'.join(str(f) for f in frames)}"


# New - 2026-12-04: the overlap label comes from the config, which may use bins or ranges
def tuple_rows(dataset: str, scene: str, frame_names: Sequence[str], pairs: pd.DataFrame,
               tuples: Sequence[Tuple[int, ...]], overlap_label: Callable[[float], str]) -> List[dict]:
    O = overlap_matrix(pairs, len(frame_names))
    A = overlap_matrix(pairs, len(frame_names), "triangulation_angle_median_deg")
    rows = []
    for t in tuples:
        iu = np.triu_indices(len(t), 1)
        sub_o, sub_a = O[np.ix_(t, t)][iu], A[np.ix_(t, t)][iu]
        wl = weakest_link(O, t)
        rows.append({
            "dataset": dataset, "scene": scene, "n_views": len(t), "tuple_name": tuple_name(scene, t),
            "frame_indices": " ".join(map(str, t)), "frame_names": " ".join(frame_names[i] for i in t),
            "weakest_link_overlap": wl, "overlap_bin": overlap_label(wl),
            "mean_pair_overlap": float(sub_o.mean()),
            "median_pair_triangulation_angle_deg": float(np.nanmedian(sub_a)) if np.isfinite(sub_a).any() else float("nan"),
        })
    return rows
