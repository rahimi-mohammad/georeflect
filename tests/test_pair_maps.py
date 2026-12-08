from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch

from georeflect.diagnoser.model import MODELS
from georeflect.diagnoser.pair_maps import (VIEW_CHANNELS, MapStore, PairMapsConfig, cross_consistency, lowres_index,
                                            save_scene, scale_K, scene_arrays, tuple_maps)
from georeflect.diagnoser.train_maps import (DiagnoserMapsConfig, join_store, predict_logits, prepare_maps_fold,
                                             train_maps_fold)
from georeflect.diagnoser.training import classification_metrics
from georeflect.diagnosis_analysis import FEATURE_SETS, KEYS

from test_evidence import H, K, W, _room

CFG = PairMapsConfig(backbone="test", intrinsics="known", tau_vis=0.5, height=30, width=40)


# New - 2026-11-10
def _record(est, depth_gain=None):
    depth = est.depth.astype(np.float32).copy()
    if depth_gain is not None:
        depth[depth_gain[0]] *= depth_gain[1]
    return {"pred_depth": depth.astype(np.float16), "pred_depth_conf": np.full(depth.shape, 2.0, np.float16),
            "pred_T": est.T.astype(np.float32), "pred_K": est.K.astype(np.float32), "K": est.K.astype(np.float32),
            "tracks_uv": est.tracks_uv.astype(np.float32), "tracks_vis": est.tracks_vis.astype(np.float16),
            "tracks_conf": est.tracks_conf.astype(np.float16), "tracks_query_view": est.tracks_query_view.astype(np.int16),
            "frame_indices": np.arange(est.n_views, dtype=np.int16), "gt_T": est.T.astype(np.float32)}


def _rgb(n, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, H, W, 3), dtype=np.uint8)


def test_lowres_intrinsics_and_pixels_agree():
    K2 = scale_K(K, (H, W), (30, 40))
    X = np.array([[0.3, -0.2, 4.0], [-1.0, 0.5, 6.0]])
    full, low = (X @ K.T)[:, :2] / X[:, 2:], (X @ K2.T)[:, :2] / X[:, 2:]
    assert np.allclose(low, (full + 0.5) * 0.25 - 0.5)
    idx = lowres_index(full, (H, W), (30, 40))
    assert np.array_equal(idx, np.round(low[:, 1]).astype(int) * 40 + np.round(low[:, 0]).astype(int))


def test_matches_have_near_zero_residual_on_reference_geometry():
    est = _room()
    m = tuple_maps(_record(est), _rgb(est.n_views), CFG)
    assert m["pairs"] == [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] and min(m["lengths"]) > 50
    res = np.expm1(np.concatenate(m["value"]).astype(np.float64))
    assert np.median(res) < 0.1 and np.quantile(res, 0.9) < 0.5
    assert m["rgb"].shape == (4, 30, 40, 3) and m["depth"].shape == (4, 30, 40) and m["K"].shape == (4, 3, 3)


def test_dense_consistency_is_zero_for_reference_and_not_for_a_depth_fault():
    est = _room()
    m = tuple_maps(_record(est), _rgb(est.n_views), CFG)
    D, Kl, T = (torch.from_numpy(m[k].astype(np.float32)) for k in ("depth", "K", "T"))
    T01 = (T[1] @ torch.linalg.inv(T[0]))[None]
    cons, valid = cross_consistency(D[0:1], D[1:2], Kl[0:1], Kl[1:2], T01, 1.0)
    assert cons.shape == valid.shape == (1, 1, 30, 40) and valid.float().mean() > 0.3
    assert cons[valid].abs().median() < 0.01
    cons2, valid2 = cross_consistency(D[0:1] * 1.3, D[1:2], Kl[0:1], Kl[1:2], T01, 1.0)
    assert cons2[valid2].abs().median() > 0.05


def _write_scenes(tmp_path, scenes, tuples_per_scene, seed=0):
    rng = np.random.default_rng(seed)
    est = _room()
    files, rows = [], []
    feats = FEATURE_SETS["evidence"]
    for s in scenes:
        tuples = []
        for t in range(tuples_per_scene):
            faulty = t % 4 if t % 2 == 0 else None
            rec = _record(est, None if faulty is None else (faulty, 1.3))
            name = f"{s}__n4__t{t}"
            tuples.append((name, tuple_maps(rec, _rgb(4, seed + t), CFG)))
            for i, j in tuples[-1][1]["pairs"]:
                bad = faulty in (i, j)
                # New - 2026-11-12: splitters read the dataset of every scene
                rows.append({"dataset": "eth3d", "scene": s, "tuple_name": name, "view_i": i, "view_j": j, "n_views": 4,
                             "depth_abs_rel_max": 0.3 if bad else 0.01, "rotation_error_deg": 0.1,
                             "translation_direction_error_deg": 0.5, "match_outlier_frac": 0.0,
                             **{f: float(rng.normal()) for f in feats}})
        path = str(tmp_path / f"{s}.npz")
        save_scene(path, s, scene_arrays(tuples), {"test": True})
        files.append(path)
    return files, pd.DataFrame(rows)


def test_store_assembles_both_views_of_a_pair(tmp_path):
    files, table = _write_scenes(tmp_path, ["s0", "s1"], 2)
    store = MapStore(files, "cpu")
    # 2 scenes x 2 tuples x 6 pairs
    assert len(store.pairs) == 24 and list(store.pairs.columns) == KEYS
    x = store.batch(torch.arange(24), 1.0)
    assert x.shape == (24, 2, len(VIEW_CHANNELS), 30, 40) and torch.isfinite(x).all()
    present = VIEW_CHANNELS.index("match_present")
    assert (x[:, :, present].sum((-1, -2)) > 10).all()
    d = join_store(store, table)
    assert len(d) == 24 and d.pair_index.is_unique


def test_pair_cnn_shapes_and_gradients():
    model = MODELS["pair_cnn"](in_channels=len(VIEW_CHANNELS), n_scalars=18, n_classes=6, channels=[8, 16], embed=16,
                               head_hidden=16, dropout=0.0)
    out = model(torch.randn(4, 2, len(VIEW_CHANNELS), 30, 40), torch.randn(4, 18))
    assert out.shape == (4, 6)
    out.sum().backward()
    assert all(p.grad is not None for p in model.parameters())


# New - 2026-11-12
def test_training_finds_a_depth_fault_from_the_maps_alone(tmp_path):
    files, table = _write_scenes(tmp_path, ["s0", "s1", "s2", "s3"], 8)
    store = MapStore(files, "cpu")
    d = join_store(store, table)
    cfg = DiagnoserMapsConfig(
        errors="e", evidence="r", pair_maps="m", scalar_features="evidence", feature_transform="signed_log1p",
        labeler="single_fault_or_ambiguous",
        thresholds={"kind": "absolute", "depth_abs_rel": 0.05, "rotation_deg": 2.0, "translation_direction_deg": 5.0,
                    "match_outlier_frac": 0.5},
        model="pair_cnn", model_params={"channels": [8, 16], "embed": 16, "head_hidden": 16, "dropout": 0.0},
        consistency_clamp=1.0, hflip=True, splitter="leave_one_scene_out", splitter_params={"n_val_scenes": 1},
        class_weighting="inverse_frequency", optimizer_params={"lr": 0.003, "weight_decay": 0.0}, batch_size=16,
        max_epochs=25, patience=25, seed=0)
    data = prepare_maps_fold(d, cfg, 0, "cpu")
    assert data.scenes["test"] == ["s0"] and len(data.y["train"]) == 96 and (data.rows["test"].dataset == "eth3d").all()
    model, history, summary = train_maps_fold(store, cfg, data, 0, "cpu")
    assert list(history.columns) == ["epoch", "train_loss", "val_loss", "val_macro_f1", "val_balanced_accuracy"]
    assert history.train_loss.iloc[-1] < history.train_loss.iloc[0]
    logits = predict_logits(model, store, data.idx["test"], data.scalars["test"], 1.0, 16)
    m = classification_metrics(data.y["test"].numpy(), logits.argmax(1).numpy())
    assert m["balanced_accuracy"] > 0.8, m
    assert math.isfinite(summary["best_val_macro_f1"])


# New - 2026-12-05: the map CNN with one flag per fault (multilabel variant) trains and keeps its best fault macro-F1 epoch
def test_map_cnn_trains_on_fault_flags(tmp_path):
    files, table = _write_scenes(tmp_path, ["s0", "s1", "s2", "s3"], 8)
    store = MapStore(files, "cpu")
    d = join_store(store, table)
    cfg = DiagnoserMapsConfig(
        errors="e", evidence="r", pair_maps="m", scalar_features="evidence", feature_transform="signed_log1p",
        labeler="fault_flags",
        thresholds={"kind": "absolute", "depth_abs_rel": 0.05, "rotation_deg": 2.0, "translation_direction_deg": 5.0,
                    "match_outlier_frac": 0.5},
        model="pair_cnn", model_params={"channels": [8, 16], "embed": 16, "head_hidden": 16, "dropout": 0.0},
        consistency_clamp=1.0, hflip=True, splitter="leave_one_scene_out", splitter_params={"n_val_scenes": 1},
        class_weighting="none", optimizer_params={"lr": 0.003, "weight_decay": 0.0}, batch_size=16,
        max_epochs=10, patience=10, seed=0, diagnoser="multilabel_mlp",
        diagnoser_params={"decision_thresholds": {"match": 0.5, "depth": 0.5, "translation": 0.5, "rotation": 0.5}})
    data = prepare_maps_fold(d, cfg, 0, "cpu")
    assert data.y["train"].shape[1] == 4 and data.y["train"].dtype == torch.float32
    model, history, summary = train_maps_fold(store, cfg, data, 0, "cpu")
    assert "val_fault_macro_f1" in history.columns and history.train_loss.iloc[-1] < history.train_loss.iloc[0]
    assert math.isfinite(summary["best_val_fault_macro_f1"]) and model.n_classes == 4
