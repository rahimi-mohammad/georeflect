from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Tuple

import torch
from torch import Tensor

from georeflect.registry import Registry


# New - 2026-11-09
@dataclass(frozen=True)
class CameraModel:
    n_params: int
    distort: Callable[[Tensor, Tensor], Tensor]  # (..., 2) normalized undistorted, extra params -> (..., 2) distorted


CAMERA_MODELS: Registry[CameraModel] = Registry("camera model")


def _pinhole_distort(xy: Tensor, extra: Tensor) -> Tensor:
    assert extra.numel() == 0
    return xy


def _thin_prism_fisheye_distort(xy: Tensor, extra: Tensor) -> Tensor:
    assert extra.shape == (8,), extra.shape
    k1, k2, p1, p2, k3, k4, sx1, sy1 = extra.to(xy.dtype).unbind()
    r = xy.norm(dim=-1)
    theta = torch.atan(r)
    scale = torch.where(r > 1e-12, theta / r.clamp_min(1e-12), torch.ones_like(r))
    ud, vd = (xy * scale[..., None]).unbind(-1)
    t2 = theta * theta
    tr = 1 + k1 * t2 + k2 * t2 ** 2 + k3 * t2 ** 3 + k4 * t2 ** 4
    un = ud * tr + 2 * p1 * ud * vd + p2 * (t2 + 2 * ud * ud) + sx1 * t2
    vn = vd * tr + 2 * p2 * ud * vd + p1 * (t2 + 2 * vd * vd) + sy1 * t2
    return torch.stack([un, vn], -1)


# New - 2026-11-12
def _fisheye_theta_d(theta: Tensor, k: Tensor) -> Tuple[Tensor, Tensor]:
    k1, k2, k3, k4 = k.to(theta.dtype).unbind()
    t2 = theta * theta
    theta_d = theta * (1 + k1 * t2 + k2 * t2 ** 2 + k3 * t2 ** 3 + k4 * t2 ** 4)
    slope = 1 + 3 * k1 * t2 + 5 * k2 * t2 ** 2 + 7 * k3 * t2 ** 3 + 9 * k4 * t2 ** 4
    return theta_d, slope


# New - 2026-11-12
def _opencv_fisheye_distort(xy: Tensor, extra: Tensor) -> Tensor:
    assert extra.shape == (4,), extra.shape
    r = xy.norm(dim=-1)
    theta_d, _ = _fisheye_theta_d(torch.atan(r), extra)
    scale = torch.where(r > 1e-12, theta_d / r.clamp_min(1e-12), torch.ones_like(r))
    return xy * scale[..., None]


# New - 2026-11-12
def opencv_fisheye_undistort(xy_d: Tensor, extra: Tensor, max_theta: float, iters: int,
                             tol: float = 1e-10) -> Tuple[Tensor, Tensor]:
    assert xy_d.dtype == torch.float64 and xy_d.shape[-1] == 2, (xy_d.dtype, xy_d.shape)
    assert extra.shape == (4,) and 0 < max_theta < math.pi / 2 and iters > 0, (extra.shape, max_theta, iters)
    k = extra.to(torch.float64)
    theta_d = xy_d.norm(dim=-1)
    theta = theta_d.clone()
    for _ in range(iters):
        value, slope = _fisheye_theta_d(theta, k)
        theta = torch.where(slope > 0, theta - (value - theta_d) / slope, theta)
    value, slope = _fisheye_theta_d(theta, k)
    valid = ((value - theta_d).abs() < tol) & (slope > 0) & (theta >= 0) & (theta < max_theta)
    scale = torch.where(theta_d > 1e-12, torch.tan(theta) / theta_d.clamp_min(1e-12), torch.ones_like(theta_d))
    xy = xy_d * scale[..., None]
    return torch.where(valid[..., None], xy, torch.full_like(xy, float("nan"))), valid


# New - 2026-11-30
def _opencv_distort(xy: Tensor, extra: Tensor) -> Tensor:
    assert extra.shape == (4,), extra.shape
    k1, k2, p1, p2 = extra.to(xy.dtype).unbind()
    x, y = xy.unbind(-1)
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 * r2
    return torch.stack([x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                        y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y], -1)


CAMERA_MODELS.register("PINHOLE")(CameraModel(4, _pinhole_distort))
CAMERA_MODELS.register("THIN_PRISM_FISHEYE")(CameraModel(12, _thin_prism_fisheye_distort))
# New - 2026-11-12
CAMERA_MODELS.register("OPENCV_FISHEYE")(CameraModel(8, _opencv_fisheye_distort))
# New - 2026-11-30
CAMERA_MODELS.register("OPENCV")(CameraModel(8, _opencv_distort))


def project_with_model(X: Tensor, model: str, params: Tensor) -> Tensor:
    """Camera-frame points (..., 3) -> pixels (..., 2) in corner convention; z <= 0 gives NaN."""
    cam = CAMERA_MODELS[model]
    assert params.shape == (cam.n_params,), (model, params.shape)
    fx, fy, cx, cy = params[:4].to(X.dtype).unbind()
    z = X[..., 2]
    xy = X[..., :2] / z.clamp_min(1e-12)[..., None]
    d = cam.distort(xy, params[4:])
    uv = torch.stack([fx * d[..., 0] + cx, fy * d[..., 1] + cy], -1)
    return torch.where((z > 0)[..., None], uv, torch.full_like(uv, float("nan")))


def scaled_pinhole_corner(params: Tensor, src_hw: tuple, dst_hw: tuple) -> Tensor:
    """Pinhole K (corner convention) at dst_hw sharing the source focal lengths and principal point."""
    (h, w), (h2, w2) = src_hw, dst_hw
    fx, fy, cx, cy = params[:4].double().unbind()
    sx, sy = w2 / w, h2 / h
    return torch.tensor([[fx * sx, 0.0, cx * sx], [0.0, fy * sy, cy * sy], [0.0, 0.0, 1.0]], dtype=torch.float64)


def corner_to_center_K(K: Tensor) -> Tensor:
    K = K.clone()
    K[..., 0, 2] -= 0.5
    K[..., 1, 2] -= 0.5
    return K


def vggt_output_hw(src_hw: tuple, width: int, multiple: int) -> tuple:
    h, w = src_hw
    return int(round(h * width / w / multiple) * multiple), width
