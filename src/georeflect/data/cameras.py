from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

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


CAMERA_MODELS.register("PINHOLE")(CameraModel(4, _pinhole_distort))
CAMERA_MODELS.register("THIN_PRISM_FISHEYE")(CameraModel(12, _thin_prism_fisheye_distort))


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
