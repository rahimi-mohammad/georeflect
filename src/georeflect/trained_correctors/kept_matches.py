from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch

from georeflect.estimates import InitialEstimate
from georeflect.registry import Registry
from georeflect.trained_correctors.inputs import InputStore
from georeflect.trained_correctors.variants import TrainedCorrector

# New - 2026-11-22: (store, match corrector or None, pairs per batch) -> (n_matches,) bool, which matches a filter keeps
MatchFilter = Callable[[InputStore, Optional[TrainedCorrector], int], np.ndarray]
MATCH_FILTERS: Registry[MatchFilter] = Registry("match filter")
CORRECTOR_FILTER, REFERENCE_FILTER = "match_corrector", "reference_within_cutoff"
NEEDS_CORRECTOR = {CORRECTOR_FILTER}


# New - 2026-11-22: an estimate whose pairs give only the kept matches, so every check that asks for a pair's matches sees the same subset
@dataclass
class KeptMatchesEstimate(InitialEstimate):
    pair_keep: Dict[Tuple[int, int], np.ndarray] = field(default_factory=dict)

    def pair_matches(self, i: int, j: int, tau_vis: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        uv_i, uv_j, conf, idx = super().pair_matches(i, j, tau_vis)
        assert (i, j) in self.pair_keep, f"no kept matches given for pair ({i}, {j}) of '{self.tuple_name}'"
        keep = self.pair_keep[(i, j)]
        assert keep.dtype == bool and keep.shape == (len(idx),), \
            f"pair ({i}, {j}) of '{self.tuple_name}' has {len(idx)} matches, the filter covers {keep.shape}; the two must use the same tau_vis"
        return uv_i[keep], uv_j[keep], conf[keep], idx[keep]


@dataclass(frozen=True)
class KeptMatchEvidenceConfig:
    evidence: str
    inputs: str
    match_filter: str
    match_corrector: str

    def __post_init__(self):
        assert self.match_filter in MATCH_FILTERS, f"unknown match filter '{self.match_filter}'; known: {MATCH_FILTERS.names()}"
        assert bool(self.match_corrector) == (self.match_filter in NEEDS_CORRECTOR), \
            (f"match filter '{self.match_filter}' with match_corrector='{self.match_corrector}': name a trained match corrector "
             f"config exactly when the filter is one of {sorted(NEEDS_CORRECTOR)}")

    @classmethod
    def from_json(cls, path: str) -> "KeptMatchEvidenceConfig":
        with open(path) as fh:
            d = json.load(fh)
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"config keys {sorted(d)} != expected {sorted(names)}"
        return cls(**d)


def pair_lengths(store: InputStore) -> np.ndarray:
    offsets = store.match_offsets.cpu().numpy()
    return offsets[1:] - offsets[:-1]


@MATCH_FILTERS.register(CORRECTOR_FILTER)
@torch.no_grad()
def kept_by_corrector(store: InputStore, corrector: Optional[TrainedCorrector], batch_size: int) -> np.ndarray:
    assert corrector is not None and corrector.variable == "match", "this filter needs a trained match corrector"
    corrector.check_diagnosis(store)
    corrector.eval()
    offsets, keep = store.match_offsets.cpu().numpy(), np.zeros(store.n_matches, bool)
    rows = np.flatnonzero(pair_lengths(store) > 0)
    for k in range(0, len(rows), batch_size):
        part = rows[k:k + batch_size]
        b = store.pair_batch(torch.from_numpy(part), None, None)
        good = ((torch.sigmoid(corrector.logits(b)) >= corrector.p.keep_threshold) & b.mask).cpu().numpy()
        for n, row in enumerate(part):
            keep[offsets[row]:offsets[row + 1]] = good[n, :offsets[row + 1] - offsets[row]]
    return keep


@MATCH_FILTERS.register(REFERENCE_FILTER)
def within_cutoff_of_reference(store: InputStore, corrector: Optional[TrainedCorrector], batch_size: int) -> np.ndarray:
    # needs the reference: the matches known to be off by at most the outlier cutoff, as an upper bound for any filter
    epe = store.match["epe"][:store.n_matches].float().cpu().numpy()
    return np.isfinite(epe) & (epe <= float(store.meta["errors_config"]["match_outlier_px"]))


# New - 2026-11-22: a pair left with fewer matches than a pose needs keeps all of them, which is the match corrector's own rule
def kept_matches(store: InputStore, name: str, corrector: Optional[TrainedCorrector], min_matches: int, batch_size: int) -> np.ndarray:
    keep = MATCH_FILTERS[name](store, corrector, batch_size)
    assert keep.dtype == bool and keep.shape == (store.n_matches,), (keep.dtype, keep.shape)
    lengths = pair_lengths(store)
    pair_of_match = np.repeat(np.arange(len(lengths)), lengths)
    kept = np.bincount(pair_of_match, weights=keep.astype(np.float64), minlength=len(lengths))
    keep[np.repeat(kept < min_matches, lengths)] = True
    return keep


def tuple_pair_keep(store: InputStore, keep: np.ndarray, rows: np.ndarray) -> Dict[Tuple[int, int], np.ndarray]:
    offsets = store.match_offsets.cpu().numpy()
    view_i, view_j = store.pairs.view_i.to_numpy(), store.pairs.view_j.to_numpy()
    return {(int(view_i[r]), int(view_j[r])): keep[offsets[r]:offsets[r + 1]] for r in rows}
