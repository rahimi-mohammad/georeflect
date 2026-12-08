from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from georeflect.backbones.base import BackboneOutput, queries_for_views
from georeflect.backbones.compose import attach_tracks, backbone_config
from georeflect.backbones.vggt import vggt_K_to_centre
from georeflect.backbones.vggt_omega import OMEGA_CHECKPOINTS, balanced_input_hw, no_tracks, rescale_K


# New - 2026-11-25
def test_balanced_input_matches_the_model_card():
    # README: 3:2 images at resolution 512 become 624 x 416; our 518 x 350 frames at 416 become 512 x 336
    assert balanced_input_hw(4032, 6048, 512, 16) == (416, 624)
    assert balanced_input_hw(350, 518, 416, 16) == (336, 512)
    spec = OMEGA_CHECKPOINTS["vggt_omega_1b_416_reproduce"]
    assert (spec.image_resolution, spec.patch_size) == (416, 16)
    with pytest.raises(AssertionError):
        balanced_input_hw(100, 518, 416, 16)


def test_rescaled_intrinsics_keep_the_image_centre():
    h, w, H, W = 336, 512, 350, 518
    K = torch.tensor([[[400.0, 0, w / 2], [0, 410.0, h / 2], [0, 0, 1]]])
    K2 = vggt_K_to_centre(rescale_K(K, (h, w), (H, W)))
    assert torch.allclose(K2[0, :2, 2], torch.tensor([W / 2 - 0.5, H / 2 - 0.5]))
    assert torch.isclose(K2[0, 0, 0], torch.tensor(400.0 * W / w)) and torch.isclose(K2[0, 1, 1], torch.tensor(410.0 * H / h))
    assert torch.equal(K2[0, 2], torch.tensor([0.0, 0, 1]))


def test_none_sampler_gives_empty_queries():
    q = queries_for_views("none", 3, 350, 518, 0, np.random.default_rng(0))
    assert len(q) == 3 and all(qk.shape == (0, 2) for qk in q)
    with pytest.raises(AssertionError):
        queries_for_views("none", 3, 350, 518, 5, np.random.default_rng(0))


def _record(N: int, tracks: dict, frames=(0, 1, 2)) -> dict:
    out = BackboneOutput(np.ones((N, 14, 28), np.float32), np.ones((N, 14, 28), np.float32),
                         np.tile(np.eye(4, dtype=np.float32), (N, 1, 1)), np.tile(np.eye(3, dtype=np.float32), (N, 1, 1)),
                         **tracks)
    rec = out.to_record()
    rec.update({"frame_indices": np.array(frames, np.int16), "K": np.tile(np.eye(3, dtype=np.float32), (N, 1, 1)),
                "gt_T": np.tile(np.eye(4, dtype=np.float32), (N, 1, 1))})
    return rec


def test_attach_tracks_takes_geometry_of_one_and_tracks_of_the_other():
    N, Q = 3, 5
    tracked = {"tracks_uv": np.full((Q, N, 2), 7.0, np.float32), "tracks_vis": np.ones((Q, N), np.float32),
               "tracks_conf": np.ones((Q, N), np.float32), "tracks_query_view": np.zeros(Q, np.int16)}
    geometry, tracks = _record(N, no_tracks(N)), _record(N, tracked)
    geometry["pred_depth"] = geometry["pred_depth"] * 2
    merged = attach_tracks(geometry, tracks)
    assert np.array_equal(merged["pred_depth"], geometry["pred_depth"]) and merged["tracks_uv"].shape == (Q, N, 2)
    with pytest.raises(AssertionError):
        attach_tracks(geometry, _record(N, tracked, frames=(0, 1, 3)))
    with pytest.raises(AssertionError):
        attach_tracks(tracks, tracks)


# New - 2026-11-26
def test_tracks_of_output_takes_the_query_settings_of_its_tracks():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    omega = backbone_config(repo, "vggt_omega_1b_416_reproduce__fp16__tracks_of_vggt_1b__fp16__grid_256__track_iters_4")
    vggt = backbone_config(repo, "vggt_1b__fp16__grid_256__track_iters_4")
    assert omega == vggt and (omega.query_sampler, omega.queries_per_view) == ("grid", 256)
    with pytest.raises(AssertionError):
        backbone_config(repo, "no_such_backbone")
