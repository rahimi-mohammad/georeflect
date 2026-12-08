from __future__ import annotations

import dataclasses
import functools
import glob
import os
import re
from dataclasses import dataclass, fields
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

from georeflect.data.cameras import corner_to_center_K, scaled_pinhole_corner, vggt_output_hw
from georeflect.data.datasets import DATASETS, PrepareConfig
from georeflect.data.resample import resample_view
from georeflect.data.scene import PreparedScene
from georeflect.registry import Registry

# New - 2026-12-02: paths inside the archives Dataset-<n>.zip that the reader and the reference check need
NEEDED_MEMBERS = (r"Dataset-\d/Depth_resized/[^/]+(/[^/]+)?\.(tiff|jpg)",
                  r"Dataset-\d/Image_orientations_dataset\d\.xyz",
                  r"Dataset-\d/Camera_Inputs/tp\.txt",
                  r"Dataset-\d/Camera_Inputs/Metashape_outputs_images/[^/]+_obs\.txt")
# the camera images that the orientation file and the tie-point observations refer to (paper and image headers)
ORIGINAL_HW = (5304, 7952)
DEPTH_DIR, DEPTH_SUFFIX = "Depth_resized/depth_maps", "_depth_res.tiff"
IMAGE_DIR, IMAGE_SUFFIX = "Depth_resized/undistorted_images", "_res.jpg"
CORRECTION_GLOB = "Depth_resized/correction_area_*.tiff"
ORIENTATION_GLOB = "Image_orientations_dataset*.xyz"
TIE_POINTS_FILE = "Camera_Inputs/tp.txt"
OBSERVATION_DIR, OBSERVATION_SUFFIX = "Camera_Inputs/Metashape_outputs_images", "_obs.txt"
# photogrammetric camera axes (x right, y up, z backward) -> OpenCV axes (x right, y down, z forward)
OPENCV_FROM_PHOTOGRAMMETRIC = np.diag([1.0, -1.0, -1.0])


def scene_folder(scene: str) -> str:
    m = re.fullmatch(r"dataset_(\d)", scene)
    assert m, f"usegeo scenes are named dataset_<n>, got '{scene}'"
    return f"Dataset-{m.group(1)}"


def find_scene_folder(raw_root: str, scene: str) -> str:
    name = scene_folder(scene)
    found = sorted(glob.glob(os.path.join(glob.escape(raw_root), "**", name, DEPTH_DIR), recursive=True))
    assert len(found) == 1, f"need exactly one {name}/{DEPTH_DIR} under {raw_root}; found {found}"
    return found[0][:-len(DEPTH_DIR) - 1]


# New - 2026-12-02
@dataclass(frozen=True)
class Orientation:
    centre: np.ndarray      # (3,) float64 projection centre, map metres
    angles_deg: np.ndarray  # (3,) omega, phi, kappa
    interior: np.ndarray    # (3,) c, x0, y0 in original-image pixels; pixel-centre origin, y up, so y0 < 0


def read_orientations(path: str) -> Dict[str, Orientation]:
    # label X0 Y0 Z0 omega phi kappa c x0 y0 a3 a4 a5 a6 rho0
    out = {}
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            assert len(parts) == 15, f"{path}: expected 15 columns, got {len(parts)}: {line!r}"
            v = np.array(parts[1:], dtype=np.float64)
            assert np.all(v[9:] == 0), f"{parts[0]}: lens distortion terms {v[9:]} are not zero; the reader assumes pinhole images"
            out[os.path.splitext(parts[0])[0]] = Orientation(v[:3], v[3:6], v[6:9])
    assert out, f"no orientations in {path}"
    return out


def _rx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def _rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


# camera-to-map rotation of the photogrammetric camera axes from omega, phi, kappa in radians
ROTATIONS: Registry[Callable[[np.ndarray], np.ndarray]] = Registry("rotation convention")
ROTATIONS.register("omega_phi_kappa")(lambda a: _rx(a[0]) @ _ry(a[1]) @ _rz(a[2]))
ROTATIONS.register("kappa_phi_omega")(lambda a: _rz(a[2]) @ _ry(a[1]) @ _rx(a[0]))


def world_to_camera(R_map_cam: np.ndarray, centre: np.ndarray) -> np.ndarray:
    # (4, 4) map-to-OpenCV-camera; centre already moved near the origin so that float32 keeps centimetres
    assert R_map_cam.shape == (3, 3) and centre.shape == (3,)
    T = np.eye(4)
    T[:3, :3] = OPENCV_FROM_PHOTOGRAMMETRIC @ R_map_cam.T
    T[:3, 3] = -T[:3, :3] @ centre
    return T


def project_photogrammetric(X: np.ndarray, o: Orientation, rotation: str) -> np.ndarray:
    # (N, 3) map points -> (N, 2) image coordinates of the orientation file (pixel-centre origin, y up)
    assert X.ndim == 2 and X.shape[1] == 3, X.shape
    Xc = (X - o.centre) @ ROTATIONS[rotation](np.radians(o.angles_deg))
    c, x0, y0 = o.interior
    return np.stack([x0 - c * Xc[:, 0] / Xc[:, 2], y0 - c * Xc[:, 1] / Xc[:, 2]], -1)


def interior_pinhole_corner(o: Orientation) -> np.ndarray:
    # fx fy cx cy of the original image, pixel-corner convention, y down
    c, x0, y0 = o.interior
    return np.array([c, c, x0 + 0.5, -y0 + 0.5])


# New - 2026-12-02
def correction_ratio(params_corner: np.ndarray, hw: Tuple[int, int]) -> np.ndarray:
    # z-depth / range of every pixel of a pinhole camera
    fx, fy, cx, cy = params_corner
    H, W = hw
    x = (np.arange(W) + 0.5 - cx) / fx
    y = (np.arange(H) + 0.5 - cy) / fy
    return 1.0 / np.sqrt(1.0 + x[None, :] ** 2 + y[:, None] ** 2)


# how an 8-bit correction value was rounded from 255 * z / range
DN_ROUNDING: Registry[Tuple[float, Callable[[np.ndarray], np.ndarray]]] = Registry("correction rounding")
DN_ROUNDING.register("nearest")((0.0, np.rint))
DN_ROUNDING.register("down")((0.5, np.floor))


def fit_correction_map(dn: np.ndarray, rounding: str, max_dn: int = 250) -> Tuple[np.ndarray, Dict[str, float]]:
    # 1 / ratio^2 - 1 = ((u - cx)^2 + (v - cy)^2) / f^2 is linear in 1/f^2, cx/f^2, cy/f^2; saturated pixels near 255 are left out
    assert dn.ndim == 2 and dn.dtype == np.uint8, (dn.shape, dn.dtype)
    offset, _ = DN_ROUNDING[rounding]
    H, W = dn.shape
    v, u = np.mgrid[0:H, 0:W].astype(np.float64) + 0.5
    ok = (dn > 0) & (dn < max_dn)
    q = (255.0 / (dn[ok] + offset)) ** 2 - 1
    A = np.stack([u[ok] ** 2 + v[ok] ** 2, u[ok], v[ok], np.ones(ok.sum())], -1)
    a, b, c, _ = np.linalg.lstsq(A, q, rcond=None)[0]
    assert a > 0, f"correction map fit failed: 1/f^2 = {a}"
    f, cx, cy = 1 / np.sqrt(a), -b / (2 * a), -c / (2 * a)
    params = np.array([f, f, cx, cy])
    return params, correction_agreement(dn, params, rounding)


def correction_agreement(dn: np.ndarray, params_corner: np.ndarray, rounding: str) -> Dict[str, float]:
    pred = DN_ROUNDING[rounding][1](255.0 * correction_ratio(params_corner, dn.shape))
    diff = np.abs(pred - dn.astype(np.float64))
    return {"dn_exact_share": float(np.mean(diff == 0)), "dn_abs_diff_mean": float(diff.mean()), "dn_abs_diff_max": float(diff.max())}


@functools.lru_cache(maxsize=8)
def _correction_params(folder: str, hw: Tuple[int, int], rounding: str) -> Tuple[float, ...]:
    found = sorted(glob.glob(os.path.join(glob.escape(folder), CORRECTION_GLOB)))
    assert len(found) == 1, f"need one correction file in {folder}, found {found}"
    dn = np.asarray(Image.open(found[0]))
    assert dn.shape == hw, f"correction map {dn.shape} != images {hw}"
    return tuple(fit_correction_map(dn, rounding)[0])


def _orientation_file_params(folder: str, o: Orientation, hw: Tuple[int, int]) -> np.ndarray:
    K = scaled_pinhole_corner(torch.as_tensor(interior_pinhole_corner(o)), ORIGINAL_HW, hw).numpy()
    return np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2]])


# fx fy cx cy (pixel-corner convention) of the images that come with the depth maps
INTRINSICS: Registry[Callable[[str, Orientation, Tuple[int, int]], np.ndarray]] = Registry("usegeo intrinsics")
INTRINSICS.register("orientation_file")(_orientation_file_params)
INTRINSICS.register("correction_map_nearest")(lambda folder, o, hw: np.array(_correction_params(folder, hw, "nearest")))
INTRINSICS.register("correction_map_down")(lambda folder, o, hw: np.array(_correction_params(folder, hw, "down")))

# what a depth-map value measures -> z-depth
DEPTH_KINDS: Registry[Callable[[np.ndarray, np.ndarray], np.ndarray]] = Registry("usegeo depth kind")
DEPTH_KINDS.register("range")(lambda D, params: D * correction_ratio(params, D.shape))
DEPTH_KINDS.register("z")(lambda D, params: D)


def read_depth(path: str) -> np.ndarray:
    D = np.asarray(Image.open(path), dtype=np.float32)
    return np.where(np.isfinite(D) & (D > 0), D, 0).astype(np.float32)


# New - 2026-12-02
@dataclass(frozen=True)
class UseGeoParams:
    intrinsics: str
    depth_kind: str
    rotation: str

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "UseGeoParams":
        names = {f.name for f in fields(cls)}
        assert set(d) == names, f"dataset_params keys {sorted(d)} != expected {sorted(names)}"
        p = cls(**d)
        assert p.intrinsics in INTRINSICS and p.depth_kind in DEPTH_KINDS and p.rotation in ROTATIONS, p
        return p


class SceneFiles:
    def __init__(self, folder: str):
        self.folder = folder
        found = sorted(glob.glob(os.path.join(glob.escape(folder), ORIENTATION_GLOB)))
        assert len(found) == 1, f"need one orientation file in {folder}, found {found}"
        self.orientations = read_orientations(found[0])
        stem = lambda p, s: os.path.basename(p)[:-len(s)]  # noqa: E731
        depths = {stem(p, DEPTH_SUFFIX) for p in glob.glob(os.path.join(glob.escape(folder), DEPTH_DIR, "*" + DEPTH_SUFFIX))}
        images = {stem(p, IMAGE_SUFFIX) for p in glob.glob(os.path.join(glob.escape(folder), IMAGE_DIR, "*" + IMAGE_SUFFIX))}
        self.stems: List[str] = sorted(set(self.orientations) & depths & images)
        self.missing = {"no_depth": len(set(self.orientations) - depths), "no_image": len(set(self.orientations) - images),
                        "no_orientation": len((depths | images) - set(self.orientations))}
        assert self.stems, f"no image has an orientation, a depth map and an image in {folder}"
        # rounded mean projection centre; poses are stored relative to it
        self.origin = np.round(np.mean([self.orientations[s].centre for s in self.stems], 0))

    def image(self, stem: str) -> np.ndarray:
        return np.asarray(Image.open(os.path.join(self.folder, IMAGE_DIR, stem + IMAGE_SUFFIX)).convert("RGB"))

    def raw_depth(self, stem: str) -> np.ndarray:
        return read_depth(os.path.join(self.folder, DEPTH_DIR, stem + DEPTH_SUFFIX))

    def view(self, stem: str, p: UseGeoParams, hw: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # pinhole params (corner), z-depth and world-to-camera at the resolution of the depth maps
        o = self.orientations[stem]
        params = INTRINSICS[p.intrinsics](self.folder, o, hw)
        depth = DEPTH_KINDS[p.depth_kind](self.raw_depth(stem), params).astype(np.float32)
        T = world_to_camera(ROTATIONS[p.rotation](np.radians(o.angles_deg)), o.centre - self.origin)
        return params, depth, T


# New - 2026-12-02
@DATASETS.register("usegeo")
class UseGeo:
    raw_is_temporary = False
    camera_model = "PINHOLE"

    def fetch(self, scene: str, raw_root: str, cfg: PrepareConfig) -> str:
        assert cfg.url_template == "" and cfg.archive_subdirs == {}, \
            "usegeo reads the output of unpack_usegeo.py; set url_template to \"\" and archive_subdirs to {}"
        return find_scene_folder(raw_root, scene)

    def prepare(self, raw_scene_dir: str, scene: str, cfg: PrepareConfig) -> PreparedScene:
        p = UseGeoParams.from_dict(cfg.dataset_params)
        files = SceneFiles(raw_scene_dir)
        names, imgs, deps, Ks, Ts, centres = [], [], [], [], [], []
        for stem in files.stems:
            rgb = files.image(stem)
            hw = rgb.shape[:2]
            params, depth, T = files.view(stem, p, hw)
            dst_hw = vggt_output_hw(hw, cfg.image_width, cfg.size_multiple)
            K_corner = scaled_pinhole_corner(torch.as_tensor(params), hw, dst_hw)
            img, dep = resample_view(rgb, depth, self.camera_model, params, K_corner, dst_hw, cfg.footprint)
            names.append(stem), imgs.append(img), deps.append(dep), Ts.append(T)
            Ks.append(corner_to_center_K(K_corner).numpy())
            centres.append(files.orientations[stem].centre - files.origin)
            print(f"  {scene}/{stem}: depth valid {np.mean(dep > 0):.3f}, median z {np.median(dep[dep > 0]):.1f} m", flush=True)
        step = np.linalg.norm(np.diff(np.stack(centres), axis=0), axis=1)
        meta = {"source_hw": list(hw), "camera_model": self.camera_model, **dataclasses.asdict(p),
                "world_origin": files.origin.tolist(), "fx_source_px": float(params[0]), "cx_source_px": float(params[2]),
                "cy_source_px": float(params[3]), "frame_step_median_m": float(np.median(step)), **files.missing}
        return PreparedScene("usegeo", scene, names, np.stack(imgs), np.stack(Ks), np.stack(deps), np.stack(Ts), meta)
