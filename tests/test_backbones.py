from __future__ import annotations

import numpy as np
import pytest
import torch

from georeflect.backbones.base import BackboneOutput, grid_queries
from georeflect.backbones.store import load_group, save_group
from georeflect.backbones.vggt import extrinsic_to_T, track_from_every_view, vggt_K_to_centre


# New - 2026-11-09
def test_grid_queries_cover_the_image():
    q = grid_queries(350, 518, 256, np.random.default_rng(0))
    assert q.dtype == np.float32 and q.shape[1] == 2
    assert 230 <= len(q) <= 280
    assert q[:, 0].min() > 0 and q[:, 0].max() < 517 and q[:, 1].min() > 0 and q[:, 1].max() < 349


def _fake_tracker(query_points, fmaps, iters):
    # coords: query + original frame id (stored in fmaps); vis: position in the permuted order
    B, S = fmaps.shape[:2]
    fid = fmaps[0, :, 0, 0, 0]
    coords = query_points[:, None] + fid[None, :, None, None]
    pos = torch.arange(S, dtype=torch.float32)[None, :, None].expand(B, S, query_points.shape[1])
    return [coords * 0, coords], pos, pos + 0.5


def test_tracks_from_every_view_restore_frame_order():
    S, Q = 4, 3
    fmaps = torch.arange(S, dtype=torch.float32)[None, :, None, None, None].expand(1, S, 2, 5, 5).clone()
    queries = [torch.full((Q, 2), 10.0 * k) for k in range(S)]
    uv, vis, conf, qv = track_from_every_view(_fake_tracker, fmaps, queries, iters=1)
    assert uv.shape == (S * Q, S, 2) and vis.shape == (S * Q, S) and qv.dtype == torch.int16
    for k in range(S):
        rows = qv == k
        order = [k] + [s for s in range(S) if s != k]
        assert torch.allclose(uv[rows], 10.0 * k + torch.arange(S, dtype=torch.float32)[None, :, None].expand(Q, S, 2))
        assert torch.equal(vis[rows][0], torch.tensor([float(order.index(j)) for j in range(S)]))
        assert vis[rows][0, k] == 0


def test_pose_and_intrinsics_conversion():
    extri = torch.tensor([[[1.0, 0, 0, 1], [0, 1, 0, 2], [0, 0, 1, 3]]])
    T = extrinsic_to_T(extri)
    assert T.shape == (1, 4, 4) and torch.equal(T[0, 3], torch.tensor([0.0, 0, 0, 1]))
    K = vggt_K_to_centre(torch.tensor([[[300.0, 0, 259], [0, 300, 175], [0, 0, 1]]]))
    assert K[0, 0, 2] == 258.5 and K[0, 1, 2] == 174.5


def _output(N=3, H=14, W=28, Q=5):
    return BackboneOutput(np.ones((N, H, W), np.float32), np.ones((N, H, W), np.float32),
                          np.tile(np.eye(4, dtype=np.float32), (N, 1, 1)), np.tile(np.eye(3, dtype=np.float32), (N, 1, 1)),
                          np.zeros((Q, N, 2), np.float32), np.ones((Q, N), np.float32), np.ones((Q, N), np.float32),
                          np.zeros(Q, np.int16))


def test_backbone_output_rejects_bad_shapes():
    good = _output()
    with pytest.raises(AssertionError):
        BackboneOutput(good.depth, good.depth_conf[:2], good.T, good.K, good.tracks_uv, good.tracks_vis,
                       good.tracks_conf, good.tracks_query_view)


def test_group_store_roundtrip(tmp_path):
    recs = {"pipes__n3__f_0_1_2": _output().to_record(), "pipes__n3__f_0_1_5": _output().to_record()}
    path = str(tmp_path / "pipes__n3__shard_0_of_2.npz")
    save_group(path, recs, {"scene": "pipes"})
    back, meta = load_group(path)
    assert meta == {"scene": "pipes"} and set(back) == set(recs)
    for name in recs:
        for key, arr in recs[name].items():
            assert back[name][key].dtype == arr.dtype and np.array_equal(back[name][key], arr)
    assert back["pipes__n3__f_0_1_2"]["pred_depth"].dtype == np.float16
