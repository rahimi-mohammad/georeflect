from __future__ import annotations

import json
import math
import os

import numpy as np
import pytest
import torch

from georeflect.data.cameras import CAMERA_MODELS, opencv_fisheye_undistort, project_with_model
from georeflect.data.colmap import filter_images_txt, filter_points3d_txt, read_images_txt, read_points3d_txt
from georeflect.data.datasets import DATASETS, PrepareConfig
from georeflect.data.scannetpp import (FRAME_SELECTORS, ScanNetPPParams, candidate_frames, mesh_raycaster,
                                       raycast_depth, select_frames, source_pixel_rays)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCANNETPP_CONFIG = os.path.join(ROOT, "configs", "prepare", "scannetpp_nvs_sem_val_width_518__frames_60.json")
ETH3D_CONFIG = os.path.join(ROOT, "configs", "prepare", "eth3d_width_518.json")
C49A8C6CFF = np.array([616.24482301564, 617.0472648587864, 881.4013427737481, 586.7923896640762,
                       0.06064568599222944, 0.0038749130480432038, 0.0024340455472307678, -0.0007952903134978064])


# New - 2026-11-12
def test_fisheye_undistort_inverts_distort():
    g = torch.Generator().manual_seed(0)
    theta = torch.rand(2000, generator=g, dtype=torch.float64) * math.radians(80.0)
    phi = torch.rand(2000, generator=g, dtype=torch.float64) * 2 * math.pi
    theta[0] = 0.0
    xy = torch.tan(theta)[:, None] * torch.stack([phi.cos(), phi.sin()], -1)
    extra = torch.as_tensor(C49A8C6CFF[4:])
    distort = CAMERA_MODELS["OPENCV_FISHEYE"].distort
    xy_d = distort(xy, extra)
    xy_u, valid = opencv_fisheye_undistort(xy_d, extra, math.radians(89.0), 20)
    assert valid.all()
    assert torch.allclose(distort(xy_u, extra), xy_d, rtol=0, atol=1e-10)
    assert torch.allclose(xy_u, xy, rtol=1e-8, atol=1e-12)
    far = distort(torch.tensor([[math.tan(math.radians(85.0)), 0.0]], dtype=torch.float64), extra)
    xy_far, valid_far = opencv_fisheye_undistort(far, extra, math.radians(80.0), 20)
    assert not valid_far.any() and torch.isnan(xy_far).all()


# New - 2026-11-12
def test_opencv_fisheye_is_thin_prism_fisheye_without_tangential_and_prism_terms():
    k1, k2, k3, k4 = C49A8C6CFF[4:]
    thin_prism = np.concatenate([C49A8C6CFF[:4], [k1, k2, 0.0, 0.0, k3, k4, 0.0, 0.0]])
    g = torch.Generator().manual_seed(1)
    X = torch.rand(500, 3, generator=g, dtype=torch.float64) * torch.tensor([8.0, 6.0, 3.0]) \
        - torch.tensor([4.0, 3.0, -0.2])
    X[0] = torch.tensor([0.0, 0.0, 2.0], dtype=torch.float64)
    a = project_with_model(X, "OPENCV_FISHEYE", torch.as_tensor(C49A8C6CFF))
    b = project_with_model(X, "THIN_PRISM_FISHEYE", torch.as_tensor(thin_prism))
    assert torch.allclose(a, b, rtol=0, atol=1e-9)


def _transforms(n_frames: int, n_test: int, bad: set) -> dict:
    def entry(i: int) -> dict:
        return {"file_path": f"DSC{i:05d}.JPG", "is_bad": i in bad, "mask_path": f"DSC{i:05d}.png"}
    order = np.random.default_rng(0).permutation(n_frames)
    return {"frames": [entry(int(i)) for i in order], "test_frames": [entry(i) for i in range(n_frames, n_frames + n_test)]}


# New - 2026-11-12
def test_frame_selection_is_deterministic_even_and_skips_bad_frames(tmp_path):
    tf = _transforms(100, 10, bad={3, 50, 51})
    pool = candidate_frames(tf, skip_bad=True)
    assert len(pool) == 107 and pool == sorted(pool)
    assert not {"DSC00003.JPG", "DSC00050.JPG", "DSC00051.JPG"} & set(pool) and "DSC00109.JPG" in pool
    assert len(candidate_frames(tf, skip_bad=False)) == 110
    pick = FRAME_SELECTORS["evenly_spaced_by_name"]
    chosen = pick(pool, 12)
    assert chosen == pick(pool[::-1], 12) == pick(pool, 12)
    idx = np.array([pool.index(n) for n in chosen])
    assert len(chosen) == 12 and idx[0] == 0 and idx[-1] == len(pool) - 1
    gaps = np.diff(idx)
    assert gaps.min() >= 1 and gaps.max() - gaps.min() <= 1
    assert pick(pool, len(pool)) == pool and pick(pool, 500) == pool
    dslr = tmp_path / "dslr"
    (dslr / "nerfstudio").mkdir(parents=True)
    (dslr / "nerfstudio" / "transforms.json").write_text(json.dumps(tf))
    params = ScanNetPPParams(frames_per_scene=12, frame_selector="evenly_spaced_by_name", skip_bad_frames=True,
                             mask_anonymized_depth=True, max_ray_angle_deg=89.0)
    assert select_frames(str(dslr), params) == chosen


# New - 2026-11-12
def test_colmap_subset_files_round_trip(tmp_path):
    images = tmp_path / "images.txt"
    images.write_text("# Image list with two lines of data per image:\n# Number of images: 3\n"
                      "1 1 0 0 0 0.1 0.2 0.3 1 A.JPG\n10.5 20.5 7 11 12 -1 13 14 8\n"
                      "2 0.9 0.1 0 0 1 2 3 1 B.JPG\n\n"
                      "3 0.8 0 0.2 0 4 5 6 1 C.JPG\n1 2 8 3 4 9\n")
    points = tmp_path / "points3D.txt"
    points.write_text("# 3D point list\n7 1 2 3 0 0 0 0.5 1 0\n8 4 5 6 0 0 0 0.5 1 2 3 0\n9 7 8 9 0 0 0 0.5 3 1\n"
                      "10 1 1 1 0 0 0 0.5 2 0\n")
    ids = filter_images_txt(str(images), str(tmp_path / "images_ac.txt"), ["C.JPG", "A.JPG"])
    assert ids == {7, 8, 9}
    assert filter_points3d_txt(str(points), str(tmp_path / "points_ac.txt"), ids) == 3
    full = {im.name: im for im in read_images_txt(str(images))}
    sub = read_images_txt(str(tmp_path / "images_ac.txt"))
    assert [im.name for im in sub] == ["A.JPG", "C.JPG"]
    for im in sub:
        ref = full[im.name]
        assert im.camera_id == ref.camera_id and np.allclose(im.R, ref.R) and np.allclose(im.t, ref.t)
        assert np.array_equal(im.points2d, ref.points2d)
    p_full, p_sub = read_points3d_txt(str(points)), read_points3d_txt(str(tmp_path / "points_ac.txt"))
    assert sorted(p_sub) == [7, 8, 9] and all(np.array_equal(p_sub[i], p_full[i]) for i in p_sub)
    assert (tmp_path / "images_ac.txt").read_text().startswith("# Image list with two lines of data per image:\n")
    assert filter_images_txt(str(images), str(tmp_path / "images_b.txt"), ["B.JPG"]) == set()
    assert read_images_txt(str(tmp_path / "images_b.txt"))[0].points2d.shape == (0, 3)
    with pytest.raises(FileExistsError):
        filter_images_txt(str(images), str(tmp_path / "images_ac.txt"), ["A.JPG"])
    with pytest.raises(AssertionError):
        filter_images_txt(str(images), str(tmp_path / "images_x.txt"), ["X.JPG"])


def _rot(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    a, b = math.radians(yaw_deg), math.radians(pitch_deg)
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    return Rx @ Ry


def _box_z_depth(rays_world: np.ndarray, C: np.ndarray, half: np.ndarray) -> np.ndarray:
    hit = np.full(rays_world.shape[0], np.inf)
    for a in range(3):
        for s in (-half[a], half[a]):
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (s - C[a]) / rays_world[:, a]
            hit = np.where((t > 0) & (t < hit), t, hit)
    return hit


# New - 2026-11-12
def test_mesh_raycast_depth_is_the_analytic_z_depth_in_a_box():
    o3d = pytest.importorskip("open3d")
    H, W = 48, 72
    params = C49A8C6CFF.copy()
    params[[0, 2]] *= W / 1752
    params[[1, 3]] *= H / 1168
    half = np.array([3.0, 2.0, 6.0])
    rc = mesh_raycaster(o3d.geometry.TriangleMesh.create_box(*(2 * half)).translate(-half))
    R, C = _rot(25.0, -10.0), np.array([0.5, -0.3, 1.0])
    rays = source_pixel_rays(params, (H, W), math.radians(60.0))
    valid = np.isfinite(rays).all(-1)
    assert 0.3 < valid.mean() < 1.0
    depth = raycast_depth(rc, rays, R, -R @ C)
    assert depth.shape == (H, W) and depth.dtype == np.float32 and np.isnan(depth[~valid]).all()
    expected = _box_z_depth(rays[valid] @ R, C, half)
    got = depth[valid].astype(np.float64)
    hit = np.isfinite(got)
    assert hit.mean() > 0.99
    assert np.allclose(got[hit], expected[hit], rtol=1e-4, atol=0)
    assert np.isfinite(source_pixel_rays(params, (H, W), math.radians(89.0))).all()


# New - 2026-11-12
def test_prepare_configs_parse():
    sp = PrepareConfig.from_json(SCANNETPP_CONFIG)
    assert sp.dataset == "scannetpp" and len(sp.scenes) == 50 and sp.scenes == sorted(set(sp.scenes))
    assert sp.url_template == "" and sp.archive_subdirs == {}
    p = ScanNetPPParams.from_dict(sp.dataset_params)
    assert p.frames_per_scene == 60 and p.skip_bad_frames and p.mask_anonymized_depth
    eth = PrepareConfig.from_json(ETH3D_CONFIG)
    assert eth.dataset == "eth3d" and eth.dataset_params == {} and eth.footprint == sp.footprint
    assert DATASETS["eth3d"].raw_is_temporary and not DATASETS["scannetpp"].raw_is_temporary
    with pytest.raises(AssertionError):
        ScanNetPPParams.from_dict({k: v for k, v in sp.dataset_params.items() if k != "skip_bad_frames"})


# New - 2026-11-12
def test_fetch_finds_the_scene_folder_locally_and_on_kaggle(tmp_path):
    cfg = PrepareConfig.from_json(SCANNETPP_CONFIG)
    adapter = DATASETS["scannetpp"]()
    local, kaggle = tmp_path / "local", tmp_path / "kaggle"
    for d in (local / "data" / "aaa", kaggle / "slug" / "bbb", kaggle / "slug2" / "data" / "ccc"):
        (d / "dslr").mkdir(parents=True)
        (d / "scans").mkdir()
    (kaggle / "outputs" / "bbb").mkdir(parents=True)
    assert adapter.fetch("aaa", str(local), cfg) == os.path.realpath(local / "data" / "aaa")
    assert adapter.fetch("bbb", str(kaggle), cfg) == os.path.realpath(kaggle / "slug" / "bbb")
    assert adapter.fetch("ccc", str(kaggle), cfg) == os.path.realpath(kaggle / "slug2" / "data" / "ccc")
    with pytest.raises(AssertionError):
        adapter.fetch("zzz", str(tmp_path), cfg)
