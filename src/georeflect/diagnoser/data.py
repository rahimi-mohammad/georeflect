from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional, Sequence, Set, Union

import numpy as np
import pandas as pd
import torch

from georeflect.diagnosis_analysis import NO_DATASET, SIX_WAY_CLASSES, Thresholds, six_way_labels
from georeflect.diagnosis_analysis import UNLABELED  # noqa: F401  re-exported for the diagnoser
from georeflect.registry import Registry

CLASSES = SIX_WAY_CLASSES


# New - 2026-11-10
Labeler = Callable[[pd.DataFrame, Thresholds], np.ndarray]
LABELERS: Registry[Labeler] = Registry("labeler")
# New - 2026-11-12
LABELERS.register("single_fault_or_ambiguous")(six_way_labels)


TRANSFORMS: Registry[Callable[[np.ndarray], np.ndarray]] = Registry("feature transform")
TRANSFORMS.register("identity")(lambda x: x)
TRANSFORMS.register("signed_log1p")(lambda x: np.sign(x) * np.log1p(np.abs(x)))


class FeatureTransform:
    def __init__(self, features: List[str], kind: str, mean: np.ndarray = None, std: np.ndarray = None):
        self.features, self.kind, self.mean, self.std = list(features), kind, mean, std

    def fit(self, X: np.ndarray) -> "FeatureTransform":
        assert X.ndim == 2 and X.shape[1] == len(self.features), (X.shape, len(self.features))
        Z = TRANSFORMS[self.kind](np.asarray(X, np.float64))
        self.mean = np.nan_to_num(np.nanmean(Z, 0), nan=0.0)
        std = np.nan_to_num(np.nanstd(Z, 0), nan=1.0)
        self.std = np.where(std < 1e-8, 1.0, std)
        return self

    def __call__(self, X: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        assert self.mean is not None, "fit the transform on training rows first"
        X = X.detach().cpu().numpy() if isinstance(X, torch.Tensor) else np.asarray(X)
        assert X.ndim == 2 and X.shape[1] == len(self.features), (X.shape, len(self.features))
        Z = (TRANSFORMS[self.kind](X.astype(np.float64)) - self.mean) / self.std
        # missing evidence becomes the training mean; the validity flags carry the fact that it was missing
        return torch.from_numpy(np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)).float()

    def state(self) -> dict:
        return {"features": self.features, "kind": self.kind, "mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state(cls, s: dict) -> "FeatureTransform":
        return cls(s["features"], s["kind"], np.asarray(s["mean"]), np.asarray(s["std"]))


# New - 2026-11-12: splitters take a scene table (columns scene, dataset; one row per scene) and name their test set
Split = Dict[str, Union[List[str], str]]
Splitter = Callable[[pd.DataFrame, int, dict, int], Split]
Rounds = Callable[[pd.DataFrame, dict], int]
SPLITTERS: Registry[Splitter] = Registry("splitter")
SPLITTER_ROUNDS: Registry[Rounds] = Registry("splitter rounds")
DATASET_SPLIT_KEYS = {"test_dataset", "train_datasets", "n_val_scenes"}


# New - 2026-11-12
def splitter(name: str, rounds: Rounds) -> Callable[[Splitter], Splitter]:
    def deco(fn: Splitter) -> Splitter:
        SPLITTER_ROUNDS.register(name)(rounds)
        return SPLITTERS.register(name)(fn)
    return deco


# New - 2026-11-12
def n_folds(name: str, table: pd.DataFrame, params: dict) -> int:
    return SPLITTER_ROUNDS[name](table, params)


# New - 2026-12-05: transfer to another dataset: its scenes are dealt out over the trained rounds in sorted order, so every scene
# is scored once by a model that never saw it, and the diagnoser, the correctors and the gates of a round score the same scenes
def deal_out_scenes(scenes: Sequence[str], folds: Sequence[int]) -> Dict[int, List[str]]:
    folds, scenes = sorted(int(f) for f in folds), sorted(set(scenes))
    assert folds and len(set(folds)) == len(folds), f"need distinct trained rounds; got {folds}"
    return {f: scenes[i::len(folds)] for i, f in enumerate(folds)}


# New - 2026-12-05
def fold_of_dir(path: str) -> int:
    name = os.path.basename(os.path.dirname(path))
    assert name.startswith("fold_"), f"{path} is not inside a fold_<k> folder"
    # folders are named fold_<k> or fold_<k>__test_<scene>
    return int(name[len("fold_"):].split("__", 1)[0])


# New - 2026-11-12
def scene_table(df: pd.DataFrame) -> pd.DataFrame:
    assert "dataset" in df.columns, NO_DATASET
    t = df[["scene", "dataset"]].drop_duplicates()
    assert t.dataset.notna().all(), f"scenes without a dataset: {sorted(t.scene[t.dataset.isna()])}; {NO_DATASET}"
    shared = sorted(set(t.scene[t.scene.duplicated()]))
    assert not shared, f"scenes listed under several datasets: {shared}"
    return t.sort_values("scene").reset_index(drop=True)


# New - 2026-11-12
def _scenes(table: pd.DataFrame, datasets: Optional[Sequence[str]] = None) -> List[str]:
    assert {"scene", "dataset"} <= set(table.columns) and table.scene.is_unique, \
        f"a splitter needs one row per scene with columns scene, dataset; got {list(table.columns)}"
    if datasets is None:
        return sorted(table.scene)
    unknown = sorted(set(datasets) - set(table.dataset))
    assert not unknown, f"unknown datasets {unknown}; the table has {sorted(table.dataset.unique())}"
    return sorted(table.scene[table.dataset.isin(datasets)])


# New - 2026-11-12
def _draw(pool: List[str], n: int, seed: List[int]) -> List[str]:
    assert 0 < n <= len(pool), f"cannot draw {n} validation scenes from {len(pool)}"
    order = np.random.default_rng(seed).permutation(len(pool))
    return sorted(pool[i] for i in order[:n])


# New - 2026-11-12
def _check_params(params: dict, keys: Set[str]) -> None:
    assert set(params) == keys, f"splitter params {sorted(params)} != expected {sorted(keys)}"


# New - 2026-11-12
@splitter("leave_one_scene_out", rounds=lambda table, params: len(_scenes(table)))
def leave_one_scene_out(table: pd.DataFrame, fold: int, params: dict, seed: int) -> Split:
    scenes = _scenes(table)
    assert 0 <= fold < len(scenes), f"fold {fold} out of range for {len(scenes)} scenes"
    n_val = params["n_val_scenes"]
    assert 0 < n_val < len(scenes) - 1, "need at least one validation and one training scene"
    rest = [s for s in scenes if s != scenes[fold]]
    val = _draw(rest, n_val, [seed, fold])
    return {"train": sorted(set(rest) - set(val)), "val": val, "test": [scenes[fold]], "test_name": scenes[fold]}


# New - 2026-11-12
@splitter("fixed", rounds=lambda table, params: 1)
def fixed(table: pd.DataFrame, fold: int, params: dict, seed: int) -> Split:
    assert fold == 0, "the fixed split has a single fold"
    scenes = _scenes(table)
    val, test = sorted(params["val_scenes"]), sorted(params["test_scenes"])
    unknown = (set(val) | set(test)) - set(scenes)
    assert not unknown and not set(val) & set(test), f"unknown scenes {sorted(unknown)} or val/test overlap"
    return {"train": sorted(set(scenes) - set(val) - set(test)), "val": val, "test": test, "test_name": "_and_".join(test)}


# New - 2026-11-12
@splitter("leave_one_scene_out_of_dataset", rounds=lambda table, params: len(_scenes(table, [params["test_dataset"]])))
def leave_one_scene_out_of_dataset(table: pd.DataFrame, fold: int, params: dict, seed: int) -> Split:
    _check_params(params, DATASET_SPLIT_KEYS)
    own = _scenes(table, [params["test_dataset"]])
    assert 0 <= fold < len(own), f"fold {fold} out of range for {len(own)} {params['test_dataset']} scenes"
    test = own[fold]
    val = _draw([s for s in own if s != test], params["n_val_scenes"], [seed, fold])
    train = sorted(set(_scenes(table, params["train_datasets"])) - set(val) - {test})
    assert train, "no training scene left; add a train dataset or lower n_val_scenes"
    return {"train": train, "val": val, "test": [test], "test_name": test}


# New - 2026-11-12
@splitter("scene_groups_of_dataset", rounds=lambda table, params: params["n_groups"])
def scene_groups_of_dataset(table: pd.DataFrame, fold: int, params: dict, seed: int) -> Split:
    _check_params(params, DATASET_SPLIT_KEYS | {"n_groups"})
    own, n_groups = _scenes(table, [params["test_dataset"]]), params["n_groups"]
    assert 2 <= n_groups <= len(own) and 0 <= fold < n_groups, \
        f"need 2 <= n_groups <= {len(own)} {params['test_dataset']} scenes and 0 <= fold < n_groups; got {n_groups}, fold {fold}"
    groups = np.array_split(np.random.default_rng([seed]).permutation(len(own)), n_groups)
    test = sorted(own[i] for i in groups[fold])
    held_out = set(test)
    val = _draw([s for s in own if s not in held_out], params["n_val_scenes"], [seed, fold])
    train = sorted(set(_scenes(table, params["train_datasets"])) - set(test) - set(val))
    assert train, "no training scene left; add a train dataset or lower n_val_scenes"
    return {"train": train, "val": val, "test": test, "test_name": f"{params['test_dataset']}_group_{fold}_of_{n_groups}"}


# New - 2026-11-12
@splitter("train_datasets_test_dataset", rounds=lambda table, params: 1)
def train_datasets_test_dataset(table: pd.DataFrame, fold: int, params: dict, seed: int) -> Split:
    _check_params(params, DATASET_SPLIT_KEYS)
    assert fold == 0, "this splitter has a single round"
    assert params["test_dataset"] not in params["train_datasets"], "the test dataset is held out whole; drop it from train_datasets"
    pool = _scenes(table, params["train_datasets"])
    val = _draw(pool, params["n_val_scenes"], [seed, 0])
    train = sorted(set(pool) - set(val))
    assert train, "no training scene left; lower n_val_scenes"
    return {"train": train, "val": val, "test": _scenes(table, [params["test_dataset"]]), "test_name": params["test_dataset"]}
