from __future__ import annotations

import glob
import json
import math
import os
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

from georeflect.data.cameras import corner_to_center_K, opencv_fisheye_undistort, scaled_pinhole_corner, vggt_output_hw
from georeflect.data.colmap import read_cameras_txt, read_images_txt, read_points3d_txt, sfm_depth_ratios
from georeflect.data.datasets import DATASETS, PrepareConfig
from georeflect.data.resample import resample_view
from georeflect.data.scene import PreparedScene
from georeflect.registry import Registry

if TYPE_CHECKING:
    import open3d

# New - 2026-11-12
FrameSelector = Callable[[List[str], int], List[str]]
FRAME_SELECTORS: Registry[FrameSelector] = Registry("frame selector")
UNDISTORT_NEWTON_ITERS = 20


# New - 2026-11-12
@FRAME_SELECTORS.register("evenly_spaced_by_name")
def evenly_spaced_by_name(names: List[str], k: int) -> List[str]:
    assert k > 0, k
    names = sorted(names)
    n = len(names)
    idx = np.unique(np.round(np.linspace(0, n - 1, min(k, n))).astype(int))
    return [names[i] for i in idx]


# New - 2026-11-12
@dataclass(frozen=True)
class ScanNetPPParams:
    frames_per_scene: int
    frame_selector: str
    skip_bad_frames: bool
    mask_anonymized_depth: bool
    max_ray_angle_deg: float

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ScanNetPPParams":
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"dataset_params keys {sorted(d)} != expected {sorted(names)}"
        p = cls(**d)
        assert type(p.frames_per_scene) is int and p.frames_per_scene > 0, p.frames_per_scene
        assert p.frame_selector in FRAME_SELECTORS, \
            f"unknown frame selector '{p.frame_selector}'; known: {FRAME_SELECTORS.names()}"
        assert isinstance(p.skip_bad_frames, bool) and isinstance(p.mask_anonymized_depth, bool), d
        assert 0 < p.max_ray_angle_deg < 90, p.max_ray_angle_deg
        return p


# New - 2026-11-12
def mask_name(image_name: str) -> str:
    return os.path.splitext(image_name)[0] + ".png"


# New - 2026-11-12
def candidate_frames(transforms: Dict[str, Any], skip_bad: bool) -> List[str]:
    entries = transforms["frames"] + transforms["test_frames"]
    names = [e["file_path"] for e in entries if not (skip_bad and e["is_bad"])]
    assert len(set(names)) == len(names), "transforms.json lists a frame twice"
    return sorted(names)


# New - 2026-11-12
def select_frames(dslr_dir: str, params: ScanNetPPParams) -> List[str]:
    with open(os.path.join(dslr_dir, ScanNetPPDSLR.transforms_file)) as f:
        names = candidate_frames(json.load(f), params.skip_bad_frames)
    chosen = sorted(FRAME_SELECTORS[params.frame_selector](names, params.frames_per_scene))
    assert chosen, f"no frames to select in {dslr_dir}"
    return chosen


# New - 2026-11-12
def source_pixel_rays(params: np.ndarray, hw: Tuple[int, int], max_theta: float) -> np.ndarray:
    assert params.shape == (8,), params.shape
    H, W = hw
    fx, fy, cx, cy = params[:4]
    v, u = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    xy_d = torch.from_numpy(np.stack([(u + 0.5 - cx) / fx, (v + 0.5 - cy) / fy], -1))
    xy, valid = opencv_fisheye_undistort(xy_d, torch.as_tensor(params[4:], dtype=torch.float64), max_theta,
                                         UNDISTORT_NEWTON_ITERS)
    rays = np.concatenate([xy.numpy(), np.ones((H, W, 1))], -1)
    rays[~valid.numpy()] = np.nan
    assert rays.shape == (H, W, 3) and rays.dtype == np.float64, (rays.shape, rays.dtype)
    return rays


# New - 2026-11-12
def mesh_raycaster(mesh: open3d.geometry.TriangleMesh) -> open3d.t.geometry.RaycastingScene:
    import open3d as o3d
    rc = o3d.t.geometry.RaycastingScene()
    rc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return rc


# New - 2026-11-12
def raycast_depth(rc: open3d.t.geometry.RaycastingScene, rays_cam: np.ndarray, R: np.ndarray,
                  t: np.ndarray) -> np.ndarray:
    import open3d as o3d
    assert rays_cam.ndim == 3 and rays_cam.shape[2] == 3 and rays_cam.dtype == np.float64, \
        (rays_cam.shape, rays_cam.dtype)
    assert R.shape == (3, 3) and t.shape == (3,), (R.shape, t.shape)
    H, W = rays_cam.shape[:2]
    valid = np.isfinite(rays_cam).all(-1)
    d = np.where(valid[..., None], rays_cam, np.array([0.0, 0.0, 1.0])) @ R
    C = -R.T @ t
    rays = np.concatenate([np.broadcast_to(C, d.shape), d], -1).reshape(-1, 6).astype(np.float32)
    # t_hit is in units of the direction's length; camera z = 1 makes it the z-depth
    hit = rc.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().reshape(H, W)
    return np.where(valid & np.isfinite(hit), hit, np.nan).astype(np.float32)


# New - 2026-11-12
@DATASETS.register("scannetpp")
class ScanNetPPDSLR:
    raw_is_temporary = False
    camera_model = "OPENCV_FISHEYE"
    dslr_dir = "dslr"
    image_dir = "resized_images"
    mask_dir = "resized_anon_masks"
    colmap_dir = "colmap"
    transforms_file = os.path.join("nerfstudio", "transforms.json")
    train_test_file = "train_test_lists.json"
    scans_dir = "scans"
    mesh_file = os.path.join(scans_dir, "mesh_aligned_0.05.ply")
    mesh_mask_file = os.path.join(scans_dir, "mesh_aligned_0.05_mask.txt")

    def fetch(self, scene: str, raw_root: str, cfg: PrepareConfig) -> str:
        assert cfg.url_template == "" and cfg.archive_subdirs == {}, \
            "scannetpp reads a local or mounted copy; set url_template to \"\" and archive_subdirs to {}"
        assert os.path.isdir(raw_root), f"raw root {raw_root} is not a folder"
        pattern = os.path.join(glob.escape(raw_root), "**", glob.escape(scene))
        found = sorted({os.path.realpath(p) for p in glob.glob(pattern, recursive=True)
                        if os.path.isdir(os.path.join(p, self.dslr_dir)) and os.path.isdir(os.path.join(p, self.scans_dir))})
        assert len(found) == 1, \
            f"need exactly one folder {scene}/ holding {self.dslr_dir}/ and {self.scans_dir}/ under {raw_root}; found {found}"
        return found[0]

    def prepare(self, raw_scene_dir: str, scene: str, cfg: PrepareConfig) -> PreparedScene:
        import open3d as o3d
        params = ScanNetPPParams.from_dict(cfg.dataset_params)
        dslr = os.path.join(raw_scene_dir, self.dslr_dir)
        colmap = os.path.join(dslr, self.colmap_dir)
        # 1. frames, camera, poses and SfM points
        with open(os.path.join(dslr, self.transforms_file)) as f:
            transforms = json.load(f)
        n_all = len(candidate_frames(transforms, False))
        n_pool = len(candidate_frames(transforms, params.skip_bad_frames))
        names = select_frames(dslr, params)
        cams = read_cameras_txt(os.path.join(colmap, "cameras.txt"))
        assert len(cams) == 1, f"{scene}: expected one DSLR camera, got {len(cams)}"
        (cam_id, cam), = cams.items()
        assert cam.model == self.camera_model, f"{scene}: camera model {cam.model}, expected {self.camera_model}"
        H, W = cam.height, cam.width
        views = {im.name: im for im in read_images_txt(os.path.join(colmap, "images.txt"))}
        missing = [n for n in names if n not in views]
        assert not missing, f"{scene}: no COLMAP pose for {missing[:5]} ({len(missing)} missing)"
        points = read_points3d_txt(os.path.join(colmap, "points3D.txt"))
        # 2. mesh raycaster and source-pixel rays, once per scene
        mesh_path = os.path.join(raw_scene_dir, self.mesh_file)
        assert os.path.isfile(mesh_path), f"{scene}: no mesh at {mesh_path}"
        mesh = o3d.io.read_triangle_mesh(mesh_path)
        assert len(mesh.triangles) > 0, f"{scene}: {mesh_path} has no triangles"
        rc = mesh_raycaster(mesh)
        rays_cam = source_pixel_rays(cam.params, (H, W), math.radians(params.max_ray_angle_deg))
        dst_hw = vggt_output_hw((H, W), cfg.image_width, cfg.size_multiple)
        K_corner = scaled_pinhole_corner(torch.as_tensor(cam.params), (H, W), dst_hw)
        K = corner_to_center_K(K_corner).numpy()
        # 3. per frame: mesh depth at every source pixel, then the same resampling as ETH3D
        frame_names, imgs, deps, Ts, sfm_ratio = [], [], [], [], []
        for name in names:
            v = views[name]
            assert v.camera_id == cam_id, (name, v.camera_id, cam_id)
            rgb = np.asarray(Image.open(os.path.join(dslr, self.image_dir, name)).convert("RGB"))
            assert rgb.shape[:2] == (H, W), (name, rgb.shape, (H, W))
            src_depth = raycast_depth(rc, rays_cam, v.R, v.t)
            if params.mask_anonymized_depth:
                keep = np.asarray(Image.open(os.path.join(dslr, self.mask_dir, mask_name(name))).convert("L"))
                assert keep.shape == (H, W), (name, keep.shape, (H, W))
                src_depth[keep == 0] = np.nan
            img, dep = resample_view(rgb, src_depth, cam.model, cam.params, K_corner, dst_hw, cfg.footprint)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = v.R, v.t
            sfm_ratio.append(sfm_depth_ratios(v, points, K, dep))
            frame_names.append(os.path.splitext(os.path.basename(name))[0])
            imgs.append(img), deps.append(dep), Ts.append(T)
            print(f"  {scene}/{frame_names[-1]}: source depth valid {np.mean(np.isfinite(src_depth)):.2f}, "
                  f"depth valid {np.mean(dep > 0):.2f}, "
                  f"sfm depth ratio median {np.nanmedian(sfm_ratio[-1]) if sfm_ratio[-1].size else float('nan'):.4f}",
                  flush=True)
        r = np.concatenate(sfm_ratio)
        meta = {"source_hw": [H, W], "camera_model": cam.model, "frames_available": n_all,
                "frames_selected": len(names), "bad_frames_skipped": n_all - n_pool,
                "mesh_triangles": len(mesh.triangles), "n_sfm_points_checked": int(r.size),
                "sfm_depth_ratio_median": float(np.median(r)) if r.size else None,
                "sfm_depth_abs_rel_median": float(np.median(np.abs(r - 1))) if r.size else None}
        return PreparedScene("scannetpp", scene, frame_names, np.stack(imgs), np.stack([K] * len(names)),
                             np.stack(deps), np.stack(Ts), meta)
