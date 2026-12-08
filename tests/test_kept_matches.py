from __future__ import annotations

import dataclasses
import glob
import itertools
import os

import numpy as np
import pytest
import torch
from test_evidence import CFG, _by_pair, _room
from test_evidence_groups import _same
from test_trained_correctors import _corrector
from test_trained_inputs import SCENES, build_store

from georeflect.evidence import EvidenceConfig, needs_images, tuple_evidence
from georeflect.trained_correctors.kept_matches import (CORRECTOR_FILTER, MATCH_FILTERS, NEEDS_CORRECTOR, REFERENCE_FILTER,
                                                        KeptMatchesEstimate, KeptMatchEvidenceConfig, kept_matches, pair_lengths,
                                                        tuple_pair_keep)
from georeflect.trained_correctors.training import propose_rows

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIPPED = sorted(glob.glob(os.path.join(REPO, "configs", "kept_match_evidence", "*.json")))
PAIRS = list(itertools.combinations(range(4), 2))
GROUPS = EvidenceConfig.from_json(os.path.join(REPO, "configs", "evidence", f"{KeptMatchEvidenceConfig.from_json(SHIPPED[0]).evidence}.json"))
CFG_GROUPS = dataclasses.replace(CFG, extra_groups=GROUPS.extra_groups, group_params=GROUPS.group_params)


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    return build_store(str(tmp_path_factory.mktemp("inputs")), maps=False)


def _kept(est, pair_keep) -> KeptMatchesEstimate:
    return KeptMatchesEstimate(**{f.name: getattr(est, f.name) for f in dataclasses.fields(est)}, pair_keep=pair_keep)


def _per_pair(x: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    return np.bincount(np.repeat(np.arange(len(lengths)), lengths), weights=x.astype(np.float64), minlength=len(lengths)).astype(np.int64)


def _right(store) -> np.ndarray:
    epe = store.match["epe"][:store.n_matches].numpy()
    return np.isfinite(epe) & (np.nan_to_num(epe, nan=np.inf) <= float(store.meta["errors_config"]["match_outlier_px"]))


# New - 2026-11-22
def test_configs_are_checked():
    with pytest.raises(AssertionError):
        KeptMatchEvidenceConfig(evidence="e", inputs="i", match_filter="no_such_filter", match_corrector="")
    with pytest.raises(AssertionError):
        KeptMatchEvidenceConfig(evidence="e", inputs="i", match_filter=CORRECTOR_FILTER, match_corrector="")
    with pytest.raises(AssertionError):
        KeptMatchEvidenceConfig(evidence="e", inputs="i", match_filter=REFERENCE_FILTER, match_corrector="a_corrector")
    assert SHIPPED and {KeptMatchEvidenceConfig.from_json(f).match_filter for f in SHIPPED} == set(MATCH_FILTERS.names())
    for path in SHIPPED:
        cfg = KeptMatchEvidenceConfig.from_json(path)
        assert f"matches_kept_by_{cfg.match_filter}" in os.path.basename(path)
        assert not needs_images(EvidenceConfig.from_json(os.path.join(REPO, "configs", "evidence", f"{cfg.evidence}.json")))
        assert os.path.exists(os.path.join(REPO, "configs", "corrector_inputs", f"{cfg.inputs}.json"))
        if cfg.match_filter in NEEDS_CORRECTOR:
            assert os.path.exists(os.path.join(REPO, "configs", "trained_correctors", f"{cfg.match_corrector}.json"))


# New - 2026-11-22
def test_keeping_every_match_gives_the_evidence_of_the_plain_estimate():
    est = SCENES["swapped"]()
    everything = {(i, j): np.ones(len(est.pair_matches(i, j, CFG.tau_vis)[3]), bool) for i, j in PAIRS}
    plain, kept = tuple_evidence(est, CFG_GROUPS), tuple_evidence(_kept(est, everything), CFG_GROUPS)
    assert len(plain) == len(kept) == 6 and "valid_shape" in plain[0] and "valid_pnp" in plain[0]
    for a, b in zip(plain, kept):
        assert a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)


# New - 2026-11-22
def test_a_filter_must_cover_the_matches_of_every_pair():
    est = _room()
    full = est.pair_matches(0, 1, CFG.tau_vis)
    n = len(full[3])
    with pytest.raises(AssertionError, match="no kept matches"):
        _kept(est, {}).pair_matches(0, 1, CFG.tau_vis)
    with pytest.raises(AssertionError, match="tau_vis"):
        _kept(est, {(0, 1): np.ones(n - 1, bool)}).pair_matches(0, 1, CFG.tau_vis)
    with pytest.raises(AssertionError):
        _kept(est, {(0, 1): np.ones(n, np.int64)}).pair_matches(0, 1, CFG.tau_vis)
    keep = np.zeros(n, bool)
    keep[::3] = True
    uv_i, uv_j, conf, idx = _kept(est, {(0, 1): keep}).pair_matches(0, 1, CFG.tau_vis)
    assert len(idx) == int(keep.sum()) and np.array_equal(uv_i, full[0][keep]) and np.array_equal(uv_j, full[1][keep])
    assert np.array_equal(conf, full[2][keep]) and np.array_equal(idx, full[3][keep])


# New - 2026-11-22
def test_the_reference_filter_drops_the_wrong_matches_and_restores_the_evidence(store):
    lengths, right = pair_lengths(store), _right(store)
    keep = kept_matches(store, REFERENCE_FILTER, None, CFG.min_matches, 4)
    assert keep.dtype == bool and keep.shape == (store.n_matches,) and int(lengths.sum()) == store.n_matches
    enough = _per_pair(right, lengths) >= CFG.min_matches
    assert enough.mean() > 0.9 and np.array_equal(keep, right | np.repeat(~enough, lengths))
    rows = np.flatnonzero((store.pairs.scene == "swapped").to_numpy())
    wrong = store.pairs.match_outlier_frac.to_numpy()[rows] > 0.2
    est = SCENES["swapped"]()
    pair_keep = tuple_pair_keep(store, keep, rows)
    assert sorted(pair_keep) == PAIRS and all(len(pair_keep[p]) == len(est.pair_matches(*p, CFG.tau_vis)[3]) for p in PAIRS)
    before, after = _by_pair(tuple_evidence(est, CFG_GROUPS)), _by_pair(tuple_evidence(_kept(est, pair_keep), CFG_GROUPS))
    checked = 0
    for pair, bad, whole in zip(PAIRS, wrong, enough[rows]):
        b, a = before[pair], after[pair]
        assert a["matches"] == int(pair_keep[pair].sum()) <= b["matches"]
        if bad and whole:
            checked += 1
            assert a["matches"] < b["matches"] and b["reproj_inlier_frac"] < a["reproj_inlier_frac"] - 0.1
        if whole:
            assert a["reproj_inlier_frac"] > 0.9 and a["reproj_median_px"] < 1e-3 and a["epi_sampson_median_px"] < 1e-3
            assert a["valid_pose"] == 1 and a["pose_rotation_gap_deg"] < 0.05
    assert checked >= 1


# New - 2026-11-22
def test_the_corrector_filter_keeps_what_the_corrector_keeps(store):
    c = _corrector("match", store)
    batch = 5
    keep = kept_matches(store, CORRECTOR_FILTER, c, c.min_kept, batch)
    lengths = pair_lengths(store)
    assert keep.dtype == bool and keep.shape == (store.n_matches,) and bool((lengths > 0).all())
    table = propose_rows(c, store, torch.arange(len(store.pairs)), batch)
    kept = _per_pair(keep, lengths)
    assert np.array_equal(kept, table.kept.to_numpy().astype(np.int64))
    assert bool(((table.proposed.to_numpy() == 1) | (kept == lengths)).all())
    with pytest.raises(AssertionError):
        kept_matches(store, CORRECTOR_FILTER, None, c.min_kept, batch)
    with pytest.raises(AssertionError):
        kept_matches(store, CORRECTOR_FILTER, _corrector("rotation", store), c.min_kept, batch)


# New - 2026-11-22
def test_a_pair_left_with_too_few_matches_keeps_all_of_them(store):
    lengths = pair_lengths(store)
    assert bool(kept_matches(store, REFERENCE_FILTER, None, int(lengths.max()) + 1, 4).all())
    kept = _per_pair(kept_matches(store, REFERENCE_FILTER, None, 0, 4), lengths)
    assert np.array_equal(kept, _per_pair(_right(store), lengths))
    floor = int(np.sort(kept)[len(kept) // 2])
    after = _per_pair(kept_matches(store, REFERENCE_FILTER, None, floor, 4), lengths)
    assert np.array_equal(after, np.where(kept < floor, lengths, kept)) and bool((kept >= floor).any())
