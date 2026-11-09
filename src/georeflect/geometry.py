"""Core multi-view geometry shared by every GeoReflect module.

Conventions (full version in docs/conventions.md):

* Poses are world-to-camera with OpenCV axes (x right, y down, z forward):
  ``X_cam_i = R_i @ X_world + t_i``, stored as 4x4 matrices ``T_i``.
* The relative pose from view i to view j is ``T_ij = T_j @ inv(T_i)``, so
  ``X_cam_j = R_ij @ X_cam_i + t_ij``.
* Depth is z-depth along the optical axis, not distance along the ray.
* Pixels are ``(u, v) = (column, row)``; integer coordinates are pixel centres.
* Twists are ``xi = (rho, phi)``: translational part first, rotational second.
  ``se3_exp`` returns the 4x4 matrix exponential of the twist.

Every function accepts arbitrary leading batch dimensions.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

__all__ = [
    "hat", "vee", "so3_exp", "so3_log", "se3_exp", "se3_log",
    "make_pose", "pose_inverse", "relative_pose", "camera_center", "transform_points",
    "pixel_grid", "backproject", "backproject_depth", "project", "reproject",
    "rotation_angle_deg", "rotation_error_deg", "translation_direction_error_deg",
]

_SMALL = 1e-4  # angle (rad) below which Taylor expansions are used


# ----------------------------------------------------------------------------- SO(3)
def hat(w: Tensor) -> Tensor:
    """(..., 3) -> (..., 3, 3) skew-symmetric matrix with hat(w) @ x = w x x."""
    wx, wy, wz = w.unbind(-1)
    o = torch.zeros_like(wx)
    return torch.stack(
        [torch.stack([o, -wz, wy], -1),
         torch.stack([wz, o, -wx], -1),
         torch.stack([-wy, wx, o], -1)], -2)


def vee(W: Tensor) -> Tensor:
    """Inverse of :func:`hat`: (..., 3, 3) -> (..., 3)."""
    return torch.stack([W[..., 2, 1], W[..., 0, 2], W[..., 1, 0]], -1)


def _theta(w: Tensor):
    """Angle of an axis-angle vector, plus a mask for small angles and a safe copy."""
    theta = w.norm(dim=-1)
    small = theta < _SMALL
    safe = torch.where(small, torch.ones_like(theta), theta)  # avoids 0/0 in gradients
    return theta, small, safe


def so3_exp(w: Tensor) -> Tensor:
    """Rodrigues formula: axis-angle (..., 3) -> rotation matrix (..., 3, 3)."""
    theta, small, ts = _theta(w)
    t2 = theta * theta
    a = torch.where(small, 1 - t2 / 6, torch.sin(ts) / ts)
    b = torch.where(small, 0.5 - t2 / 24, (1 - torch.cos(ts)) / (ts * ts))
    W = hat(w)
    eye = torch.eye(3, dtype=w.dtype, device=w.device).expand(W.shape)
    return eye + a[..., None, None] * W + b[..., None, None] * (W @ W)


def so3_log(R: Tensor) -> Tensor:
    """Rotation matrix (..., 3, 3) -> axis-angle (..., 3) with angle in [0, pi]."""
    cos = ((R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1.0, 1.0)
    theta = torch.acos(cos)
    v = vee(R - R.transpose(-1, -2)) / 2  # = sin(theta) * axis
    small = theta < _SMALL
    near_pi = theta > math.pi - 1e-2
    sin_safe = torch.where(small | near_pi, torch.ones_like(theta), torch.sin(theta))
    scale = torch.where(small, 1 + theta * theta / 6, theta / sin_safe)
    w = v * scale[..., None]
    # Near pi, sin(theta) ~ 0, so read the axis from the symmetric part instead:
    # (R + R^T) / 2 - cos(theta) I = (1 - cos(theta)) a a^T.
    eye = torch.eye(3, dtype=R.dtype, device=R.device)
    S = (R + R.transpose(-1, -2)) / 2 - cos[..., None, None] * eye
    M = S / (1 - cos).clamp_min(1e-12)[..., None, None]  # = a a^T
    diag = M.diagonal(dim1=-2, dim2=-1)
    idx = diag.argmax(-1)
    col = torch.take_along_dim(M, idx[..., None, None].expand(*idx.shape, 3, 1), dim=-1)[..., 0]
    axis = col / torch.take_along_dim(diag, idx[..., None], dim=-1).clamp_min(1e-12).sqrt()
    sign = torch.where((axis * v).sum(-1, keepdim=True) < 0, -1.0, 1.0).to(R.dtype)
    w_pi = axis * sign * theta[..., None]
    return torch.where(near_pi[..., None], w_pi, w)


# ----------------------------------------------------------------------------- SE(3)
def make_pose(R: Tensor, t: Tensor) -> Tensor:
    """Stack R (..., 3, 3) and t (..., 3) into a 4x4 pose (..., 4, 4)."""
    T = torch.zeros(*R.shape[:-2], 4, 4, dtype=R.dtype, device=R.device)
    T[..., :3, :3] = R
    T[..., :3, 3] = t
    T[..., 3, 3] = 1
    return T


def se3_exp(xi: Tensor) -> Tensor:
    """Twist (..., 6) = (rho, phi) -> 4x4 pose, the exponential of [[hat(phi), rho], [0, 0]]."""
    rho, phi = xi[..., :3], xi[..., 3:]
    theta, small, ts = _theta(phi)
    t2 = theta * theta
    b = torch.where(small, 0.5 - t2 / 24, (1 - torch.cos(ts)) / (ts * ts))
    c = torch.where(small, 1.0 / 6 - t2 / 120, (ts - torch.sin(ts)) / (ts * ts * ts))
    W = hat(phi)
    eye = torch.eye(3, dtype=xi.dtype, device=xi.device).expand(W.shape)
    J = eye + b[..., None, None] * W + c[..., None, None] * (W @ W)  # left Jacobian of SO(3)
    t = (J @ rho[..., None])[..., 0]
    return make_pose(so3_exp(phi), t)


def se3_log(T: Tensor) -> Tensor:
    """4x4 pose (..., 4, 4) -> twist (..., 6) = (rho, phi). Inverse of :func:`se3_exp`."""
    phi = so3_log(T[..., :3, :3])
    theta, small, ts = _theta(phi)
    t2 = theta * theta
    d = torch.where(small, 1.0 / 12 + t2 / 720,
                    (1 - ts * torch.sin(ts) / (2 * (1 - torch.cos(ts)))) / (ts * ts))
    W = hat(phi)
    eye = torch.eye(3, dtype=T.dtype, device=T.device).expand(W.shape)
    J_inv = eye - 0.5 * W + d[..., None, None] * (W @ W)
    rho = (J_inv @ T[..., :3, 3:4])[..., 0]
    return torch.cat([rho, phi], -1)


def pose_inverse(T: Tensor) -> Tensor:
    """Closed-form inverse of a rigid 4x4 pose."""
    Rt = T[..., :3, :3].transpose(-1, -2)
    return make_pose(Rt, -(Rt @ T[..., :3, 3:4])[..., 0])


def relative_pose(T_i: Tensor, T_j: Tensor) -> Tensor:
    """T_ij = T_j @ inv(T_i): maps camera-i coordinates to camera-j coordinates."""
    return T_j @ pose_inverse(T_i)


def camera_center(T: Tensor) -> Tensor:
    """World position of the camera centre, C = -R^T t."""
    return pose_inverse(T)[..., :3, 3]


def transform_points(T: Tensor, X: Tensor) -> Tensor:
    """Apply a pose (..., 4, 4) to points (..., P, 3): R X + t."""
    return X @ T[..., :3, :3].transpose(-1, -2) + T[..., None, :3, 3]


# ----------------------------------------------------------------------------- cameras
def pixel_grid(H: int, W: int, dtype=torch.float32, device=None) -> Tensor:
    """(H, W, 2) grid of pixel centres (u, v) = (column, row)."""
    v, u = torch.meshgrid(torch.arange(H, dtype=dtype, device=device),
                          torch.arange(W, dtype=dtype, device=device), indexing="ij")
    return torch.stack([u, v], -1)


def backproject(uv: Tensor, depth: Tensor, K: Tensor) -> Tensor:
    """Pixels (..., P, 2) with z-depth (..., P) -> camera-frame points (..., P, 3)."""
    uv1 = torch.cat([uv, torch.ones_like(uv[..., :1])], -1)
    rays = uv1 @ torch.linalg.inv(K).transpose(-1, -2)  # z-component is exactly 1
    return rays * depth[..., None]


def backproject_depth(depth: Tensor, K: Tensor) -> Tensor:
    """Dense depth map (..., H, W) -> camera-frame point map (..., H, W, 3)."""
    H, W = depth.shape[-2:]
    uv = pixel_grid(H, W, depth.dtype, depth.device).reshape(-1, 2)
    uv = uv.expand(*depth.shape[:-2], H * W, 2)
    X = backproject(uv, depth.reshape(*depth.shape[:-2], H * W), K)
    return X.reshape(*depth.shape, 3)


def project(X: Tensor, K: Tensor, eps: float = 1e-8):
    """Camera-frame points (..., P, 3) -> pixels (..., P, 2) and their depths z (..., P).

    Points with z <= eps get their depth clamped for the division only; callers should
    mask them with the returned z.
    """
    z = X[..., 2]
    x = X @ K.transpose(-1, -2)
    uv = x[..., :2] / z.clamp_min(eps)[..., None]
    return uv, z


def reproject(uv_i: Tensor, depth_i: Tensor, K_i: Tensor, K_j: Tensor, T_ij: Tensor):
    """The proposal's q: pixels of view i with depth, moved into view j through T_ij.

    Returns pixels in view j (..., P, 2) and depths in camera j (..., P). Multiplying
    ``depth_i`` and the translation of ``T_ij`` by the same a > 0 leaves the pixels unchanged.
    """
    X_i = backproject(uv_i, depth_i, K_i)
    return project(transform_points(T_ij, X_i), K_j)


# ----------------------------------------------------------------------------- errors
def rotation_angle_deg(R: Tensor) -> Tensor:
    """Rotation angle of R in degrees."""
    cos = ((R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(cos))


def rotation_error_deg(R_est: Tensor, R_gt: Tensor) -> Tensor:
    """Angle of R_est R_gt^T in degrees."""
    return rotation_angle_deg(R_est @ R_gt.transpose(-1, -2))


def translation_direction_error_deg(t_est: Tensor, t_gt: Tensor, eps: float = 1e-12) -> Tensor:
    """Angle in degrees between two translations; scale-free. NaN if either is ~0."""
    n_est, n_gt = t_est.norm(dim=-1), t_gt.norm(dim=-1)
    cos = (t_est * t_gt).sum(-1) / (n_est * n_gt).clamp_min(eps)
    ang = torch.rad2deg(torch.acos(cos.clamp(-1.0, 1.0)))
    return torch.where((n_est > eps) & (n_gt > eps), ang, torch.full_like(ang, float("nan")))
