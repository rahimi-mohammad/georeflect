from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields
from typing import Dict

import numpy as np

from georeflect.backbones.base import BackboneConfig

TRACK_FIELDS = ("tracks_uv", "tracks_vis", "tracks_conf", "tracks_query_view")
SHARED_FIELDS = ("frame_indices", "K", "gt_T")


# New - 2026-11-25
@dataclass(frozen=True)
class TracksOfConfig:
    geometry: str
    tracks: str

    @classmethod
    def from_json(cls, path: str) -> "TracksOfConfig":
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"config keys {sorted(d)} != expected {sorted(names)}"
        return cls(**d)


# New - 2026-11-26: a tracks-of output takes its query settings from the backbone that made its tracks
def backbone_config(repo: str, name: str) -> BackboneConfig:
    direct = os.path.join(repo, "configs", "backbone", f"{name}.json")
    if os.path.exists(direct):
        return BackboneConfig.from_json(direct)
    composite = os.path.join(repo, "configs", "tracks_of", f"{name}.json")
    assert os.path.exists(composite), f"no config '{name}' in configs/backbone or configs/tracks_of"
    return BackboneConfig.from_json(os.path.join(repo, "configs", "backbone", f"{TracksOfConfig.from_json(composite).tracks}.json"))


def attach_tracks(geometry: Dict[str, np.ndarray], tracks: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    # depth, poses and intrinsics of one backbone with the tracks of another, for the same tuple
    assert all(geometry[k].shape[0] == 0 for k in TRACK_FIELDS), "the geometry record already has tracks"
    assert np.array_equal(geometry["frame_indices"], tracks["frame_indices"]), "different frames"
    # New - 2026-11-30: scenes prepared on two machines may differ in the last bit
    assert all(np.allclose(geometry[k], tracks[k], rtol=1e-6, atol=1e-6) for k in SHARED_FIELDS[1:]), "different reference cameras"
    n = len(geometry["frame_indices"])
    assert tracks["tracks_uv"].shape[1:] == (n, 2), (tracks["tracks_uv"].shape, n)
    return {**geometry, **{k: tracks[k] for k in TRACK_FIELDS}}
