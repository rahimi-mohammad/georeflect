from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from georeflect.data.cameras import (CAMERA_MODELS, corner_to_center_K, project_with_model, scaled_pinhole_corner,
                                     vggt_output_hw)
from georeflect.data.colmap import quat_to_rot, read_images_txt
from georeflect.data.overlap import OverlapConfig, pair_table
from georeflect.data.resample import FootprintConfig, dst_to_src_coords, resample_view
from georeflect.data.scene import PreparedScene
from georeflect.data.tuples import (DATASET_SAMPLERS, RangeSamplerConfig, SamplerConfig, TUPLE_SAMPLERS, TuplesConfig,
                                    even_quota, overlap_matrix, tuple_name, weakest_link)

FISHEYE = np.array([3430.27, 3429.23, 3032.95, 2003.59, 0.218983, 0.155576, -0.000274629, -0.000387159,
                    -0.0364669, 0.302935, 0.00133613, 0.00101227])


# New - 2026-11-09
def test_quaternion_rotation():
    assert np.allclose(quat_to_rot(np.array([1.0, 0, 0, 0])), np.eye(3))
    c = math.cos(math.pi / 4)
    Rz = quat_to_rot(np.array([c, 0, 0, c]))
    assert np.allclose(Rz @ [1, 0, 0], [0, 1, 0])


def test_images_txt_with_empty_points_line(tmp_path):
    p = tmp_path / "images.txt"
    p.write_text("# header\n1 1 0 0 0 1 2 3 7 a/x.JPG\n10 20 5\n2 1 0 0 0 0 0 0 7 a/y.JPG\n\n")
    ims = read_images_txt(str(p))
    assert [im.name for im in ims] == ["a/x.JPG", "a/y.JPG"]
    assert ims[0].points2d.shape == (1, 3) and ims[1].points2d.shape == (0, 3)
    assert np.allclose(ims[0].t, [1, 2, 3]) and ims[1].camera_id == 7


def test_vggt_output_size():
    assert vggt_output_hw((4032, 6048), 518, 14) == (350, 518)


@pytest.mark.parametrize("model,params", [("PINHOLE", FISHEYE[:4]), ("THIN_PRISM_FISHEYE", FISHEYE)])
def test_target_pixels_map_to_source_projection(model, params):
    g = torch.Generator().manual_seed(0)
    X = torch.rand(500, 3, generator=g, dtype=torch.float64) * torch.tensor([4.0, 3.0, 5.0]) \
        - torch.tensor([2.0, 1.5, -1.0])
    p = torch.as_tensor(params)
    K_corner = scaled_pinhole_corner(p, (4032, 6048), (350, 518))
    K = corner_to_center_K(K_corner)
    uv_dst = (X @ K.T)[:, :2] / X[:, 2:3]
    assert torch.allclose(dst_to_src_coords(uv_dst, K_corner, model, p), project_with_model(X, model, p), atol=1e-6)


def test_fisheye_is_equidistant_without_coefficients():
    xy = torch.tensor([[0.3, -0.4], [1e-9, 0.0]], dtype=torch.float64)
    d = CAMERA_MODELS["THIN_PRISM_FISHEYE"].distort(xy, torch.zeros(8, dtype=torch.float64))
    r = xy.norm(dim=-1)
    assert torch.allclose(d.norm(dim=-1), torch.atan(r), atol=1e-12)


def _plane_view(H=120, W=180, z_left=5.0, z_right=5.0):
    params = np.array([150.0, 150.0, W / 2, H / 2])
    depth = np.full((H, W), z_left, np.float32)
    depth[:, W // 2 + 1:] = z_right
    img = np.zeros((H, W, 3), np.uint8)
    img[..., 0] = 200
    return img, depth, params


def test_resample_keeps_plane_depth_and_colour():
    img, depth, params = _plane_view()
    depth[::3] = np.inf
    cfg = FootprintConfig(depth_min_valid_frac=0.02, depth_max_rel_spread=0.05, rows_per_chunk=7)
    Kc = scaled_pinhole_corner(torch.as_tensor(params), (120, 180), (40, 60))
    out_img, out_dep = resample_view(img, depth, "PINHOLE", params, Kc, (40, 60), cfg)
    assert out_img.shape == (40, 60, 3) and out_dep.shape == (40, 60)
    assert np.all(out_img[..., 0] == 200) and np.all(out_img[..., 1:] == 0)
    assert np.allclose(out_dep, 5.0)


def test_resample_rejects_depth_discontinuities():
    img, depth, params = _plane_view(z_left=5.0, z_right=10.0)
    cfg = FootprintConfig(depth_min_valid_frac=0.02, depth_max_rel_spread=0.05, rows_per_chunk=40)
    Kc = scaled_pinhole_corner(torch.as_tensor(params), (120, 180), (40, 60))
    _, d = resample_view(img, depth, "PINHOLE", params, Kc, (40, 60), cfg)
    assert np.allclose(d[:, :30], 5.0) and np.allclose(d[:, 31:], 10.0)
    assert np.all(d[:, 30] == 0)


def _plane_scene():
    H, W = 48, 64
    K = np.array([[100.0, 0, 31.5], [0, 100.0, 23.5], [0, 0, 1]])
    def pose(R, C):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, -R @ np.asarray(C, float)
        return T
    flip = np.diag([-1.0, 1.0, -1.0])
    Ts = [pose(np.eye(3), [0, 0, 0]), pose(np.eye(3), [1, 0, 0]), pose(flip, [0, 0, 0])]
    depth = np.stack([np.full((H, W), 10.0), np.full((H, W), 10.0), np.zeros((H, W))]).astype(np.float32)
    return PreparedScene("synthetic", "plane", ["a", "b", "c"], np.zeros((3, H, W, 3), np.uint8),
                         np.stack([K] * 3), depth, np.stack(Ts))


def test_pair_overlap_on_a_plane():
    pairs = pair_table(_plane_scene(), OverlapConfig(pixel_stride=1, depth_rel_tol=0.01))
    o = {(r.view_i, r.view_j): r.overlap for r in pairs.itertuples()}
    assert o[(0, 1)] == pytest.approx(1 - 100 / 640, abs=0.03)
    assert o[(0, 2)] == 0 and o[(1, 2)] == 0
    angle = pairs.set_index(["view_i", "view_j"]).loc[(0, 1), "triangulation_angle_median_deg"]
    assert 0 < angle < 10


# New - 2026-11-30
def test_pair_overlap_can_skip_points_without_a_reference():
    scene = _plane_scene()
    scene.gt_depth[1, :, ::2] = 0
    o = lambda mode: {(r.view_i, r.view_j): r.overlap_i_in_j for r in  # noqa: E731
                      pair_table(scene, OverlapConfig(1, 0.01, mode)).itertuples()}[(0, 1)]
    full = 1 - 100 / 640
    assert o("hidden") == pytest.approx(full / 2, abs=0.04) and o("skipped") == pytest.approx(full, abs=0.06)
    assert OverlapConfig(2, 0.05).dirname() == "pairs_stride_2_tol_0.05"
    assert OverlapConfig(2, 0.05, "skipped").dirname() == "pairs_stride_2_tol_0.05__undecidable_skipped"


def test_covisible_growth_is_seeded_connected_and_named():
    rng_O = np.random.default_rng(1)
    F = 12
    O = rng_O.uniform(0, 1, (F, F))
    O = np.triu(O, 1) + np.triu(O, 1).T + np.eye(F)
    cfg = SamplerConfig(min_overlap=0.3, overlap_bins=[0.3, 0.5, 0.7, 1.0], attempts_per_tuple=20)
    sample = TUPLE_SAMPLERS["covisible_growth"]
    a = sample(O, 4, 30, cfg, np.random.default_rng(0))
    b = sample(O, 4, 30, cfg, np.random.default_rng(0))
    assert a == b and len(a) == 30 and len(set(a)) == 30
    for t in a:
        assert len(set(t)) == 4 and list(t) == sorted(t)
        assert weakest_link(O, t) >= 0.3
    assert tuple_name("pipes", (0, 3, 7)) == "pipes__n3__f_0_3_7"


# New - 2026-11-30
def test_growth_within_bins_keeps_the_weakest_link_inside_the_range():
    O = np.random.default_rng(2).uniform(0, 1, (20, 20))
    O = np.triu(O, 1) + np.triu(O, 1).T + np.eye(20)
    cfg = SamplerConfig(min_overlap=0.05, overlap_bins=[0.05, 0.1, 0.2, 0.35], attempts_per_tuple=50)
    sample = TUPLE_SAMPLERS["covisible_growth_within_bins"]
    for n in (2, 4):
        a = sample(O, n, 30, cfg, np.random.default_rng(0))
        assert a == sample(O, n, 30, cfg, np.random.default_rng(0)) and a
        assert all(0.05 <= weakest_link(O, t) < 0.35 for t in a)
    assert sample(np.eye(5), 2, 10, cfg, np.random.default_rng(0)) == []


def test_overlap_matrix_is_symmetric():
    import pandas as pd
    pairs = pd.DataFrame({"view_i": [0, 0, 1], "view_j": [1, 2, 2], "overlap": [0.5, 0.1, 0.9]})
    O = overlap_matrix(pairs, 3)
    assert np.allclose(O, O.T) and np.allclose(np.diag(O), 1)


# New - 2026-12-04
def test_even_quota_spreads_and_refills():
    rng = np.random.default_rng(0)
    assert list(even_quota([10, 10, 10], 30, rng)) == [10, 10, 10]
    assert list(even_quota([2, 50, 50], 30, rng)) == [2, 14, 14]
    q = even_quota([2, 50, 50, 50], 31, rng)
    assert q.sum() == 31 and q[0] == 2 and sorted(q[1:]) == [9, 10, 10]
    assert list(even_quota([1, 2], 10, rng)) == [1, 2]


def test_pairs_in_overlap_ranges_draws_per_range_for_the_dataset():
    cfg = RangeSamplerConfig(overlap_ranges=[[0.05, 0.15], [0.4, 0.6], [0.85, 1.0]], pairs_per_range=12)
    overlaps = {}
    for s, seed in (("a", 3), ("b", 4), ("c", 5)):
        O = np.random.default_rng(seed).uniform(0, 1, (15, 15))
        overlaps[s] = np.triu(O, 1) + np.triu(O, 1).T + np.eye(15)
    overlaps["c"][0, 1] = overlaps["c"][1, 0] = 1.0
    sample = DATASET_SAMPLERS["pairs_in_overlap_ranges"]
    a = sample(overlaps, cfg, 0)
    assert a == sample(overlaps, cfg, 0) and set(a) == {"a", "b", "c"}
    counts = np.zeros(3, int)
    for s, pairs in a.items():
        for i, j in pairs:
            k = cfg.range_index(overlaps[s][i, j])
            assert i < j and k >= 0
            counts[k] += 1
    assert list(counts) == [12, 12, 12]
    assert cfg.label(1.0) == "0.85_to_1" and cfg.label(0.4) == "0.4_to_0.6" and cfg.range_index(0.3) == -1
    with pytest.raises(AssertionError):
        RangeSamplerConfig(overlap_ranges=[[0.4, 0.6], [0.5, 0.7]], pairs_per_range=1)


def test_range_tuples_config_parses(tmp_path):
    import json
    path = tmp_path / "t.json"
    d = {"prepared": "eth3d_width_518", "overlap": {"pixel_stride": 2, "depth_rel_tol": 0.05},
         "sampler": "pairs_in_overlap_ranges", "sampler_config": {"overlap_ranges": [[0.05, 0.15], [0.15, 0.35]],
                                                                   "pairs_per_range": 300},
         "n_views": [2], "tuples_per_scene": None, "seed": 0}
    path.write_text(json.dumps(d))
    cfg = TuplesConfig.from_json(str(path))
    assert isinstance(cfg.sampler_config, RangeSamplerConfig) and cfg.overlap_label()(0.2) == "0.15_to_0.35"
    d.update(sampler="covisible_growth", sampler_config={"min_overlap": 0.2, "overlap_bins": [0.2, 0.5, 1.0],
                                                         "attempts_per_tuple": 5}, tuples_per_scene=10)
    path.write_text(json.dumps(d))
    assert TuplesConfig.from_json(str(path)).overlap_label()(0.6) == "0.5_to_1"
