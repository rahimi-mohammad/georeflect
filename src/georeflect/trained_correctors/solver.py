from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn.functional as F

from georeflect.geometry import hat, so3_exp


# New - 2026-11-21: the pose after a bounded step from (R0, t0); phi is left-multiplied, u turns the direction of t
@dataclass
class PoseStep:
    phi: torch.Tensor          # (B, 3) rad, R = exp(phi) R0
    u: torch.Tensor            # (B, 2) step of the unit translation in the plane orthogonal to it; the turn is atan(|u|)
    basis: torch.Tensor        # (B, 3, 2) the two directions of that plane
    R: torch.Tensor            # (B, 3, 3)
    t: torch.Tensor            # (B, 3) with the length of t0
    precision_R: torch.Tensor  # (B,) trace of the rotation block of the normal matrix at the start
    precision_t: torch.Tensor


def homogeneous(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([x, torch.ones_like(x[..., :1])], -1)


def unit(v: torch.Tensor, eps: float = 1e-12) -> Tuple[torch.Tensor, torch.Tensor]:
    n = v.norm(dim=-1, keepdim=True)
    return v / n.clamp_min(eps), n[..., 0]


def tangent_basis(d: torch.Tensor) -> torch.Tensor:
    # (B, 3) unit vectors -> (B, 3, 2) orthonormal basis of the plane orthogonal to each
    e = F.one_hot(d.abs().argmin(-1), 3).to(d.dtype)
    b1 = unit(torch.linalg.cross(d, e))[0]
    return torch.stack([b1, torch.linalg.cross(d, b1)], -1)


def clip_norm(x: torch.Tensor, bound: float) -> torch.Tensor:
    return x * (bound / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0)


def _epipolar(xi: torch.Tensor, xj: torch.Tensor, R: torch.Tensor, tau: torch.Tensor):
    y = xi @ R.transpose(1, 2)
    tb = tau[:, None].expand_as(y)
    ty = torch.linalg.cross(tb, y)        # E x_i with E = [tau]x R
    xt = torch.linalg.cross(xj, tb)       # E^T x_j = R^T (x_j x tau)
    etx = xt @ R
    s = torch.sqrt(ty[..., 0] ** 2 + ty[..., 1] ** 2 + etx[..., 0] ** 2 + etx[..., 1] ** 2 + 1e-12)
    n = torch.linalg.cross(y, xj)         # x_j . (tau x y) = tau . (y x x_j)
    return (tb * n).sum(-1) / s, s, y, xt, n


# New - 2026-11-21: signed distance of each match from its epipolar line (Sampson), in normalized image units;
# xi, xj are (B, M, 3) homogeneous, tau (B, 3) need not be unit
def epipolar_distance(xi: torch.Tensor, xj: torch.Tensor, R: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    return _epipolar(xi, xj, R, tau)[0]


# New - 2026-11-21: that distance and its derivative with respect to (phi, u)
def epipolar_rows(xi: torch.Tensor, xj: torch.Tensor, R: torch.Tensor, tau: torch.Tensor, basis: torch.Tensor
                  ) -> Tuple[torch.Tensor, torch.Tensor]:
    r, s, y, xt, n = _epipolar(xi, xj, R, tau)
    J = torch.cat([torch.linalg.cross(y, xt), n @ basis], -1) / s[..., None]
    return r, J


# New - 2026-11-21: a surface direction a of view i should be b in view j: residual b - exp(phi) R a and its derivative in phi
def direction_rows(dirs_i: torch.Tensor, dirs_j: torch.Tensor, R: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    c = dirs_i @ R.transpose(1, 2)
    return dirs_j - c, hat(c)


# New - 2026-11-21: the pose that best satisfies the weighted epipolar and surface-direction constraints, pulled towards
# (R0, t0) by the two dampings; Gauss-Newton on (phi, u) kept inside the bounds
def weighted_pose_step(xi: torch.Tensor, xj: torch.Tensor, w: torch.Tensor, R0: torch.Tensor, t0: torch.Tensor,
                       dirs_i: torch.Tensor, dirs_j: torch.Tensor, v: torch.Tensor, damping_R: torch.Tensor,
                       damping_t: torch.Tensor, iterations: int, bound_R: float, bound_t: float) -> PoseStep:
    B, M, _ = xi.shape
    assert xi.shape == xj.shape == (B, M, 3) and w.shape == (B, M), (xi.shape, xj.shape, w.shape)
    assert R0.shape == (B, 3, 3) and t0.shape == (B, 3), (R0.shape, t0.shape)
    assert dirs_i.shape == dirs_j.shape and dirs_i.shape[:1] == (B,) and v.shape == dirs_i.shape[:2], (dirs_i.shape, v.shape)
    assert damping_R.shape == damping_t.shape == (B,) and iterations >= 1, (damping_R.shape, damping_t.shape, iterations)
    assert 0 < bound_R < math.pi and 0 < bound_t < math.pi / 2, (bound_R, bound_t)
    t_hat, t_norm = unit(t0)
    basis = tangent_basis(t_hat)
    lam = torch.cat([damping_R[:, None].expand(B, 3), damping_t[:, None].expand(B, 2)], 1)
    theta = torch.zeros(B, 5, dtype=xi.dtype, device=xi.device)
    max_u = math.tan(bound_t)
    precision = None
    for _ in range(iterations):
        R = so3_exp(theta[:, :3]) @ R0
        tau = t_hat + (basis @ theta[:, 3:, None])[..., 0]
        r, J = epipolar_rows(xi, xj, R, tau, basis)
        wJ = w[..., None] * J
        H = wJ.transpose(1, 2) @ J
        g = (wJ * r[..., None]).sum(1)
        rd, Jd = direction_rows(dirs_i, dirs_j, R)
        vJd = v[..., None, None] * Jd
        H = H + F.pad((vJd.transpose(2, 3) @ Jd).sum(1), (0, 2, 0, 2))
        g = g + F.pad((vJd.transpose(2, 3) @ rd[..., None])[..., 0].sum(1), (0, 2))
        if precision is None:
            precision = (H[:, 0, 0] + H[:, 1, 1] + H[:, 2, 2], H[:, 3, 3] + H[:, 4, 4])
        # five unknowns per pair: solved on the CPU in double precision, where small systems are fast and well conditioned
        A, b = (H + torch.diag_embed(lam)).double().cpu(), -(g + lam * theta).double().cpu()
        delta = torch.linalg.solve(A, b[..., None])[..., 0].to(device=xi.device, dtype=xi.dtype)
        theta = theta + delta
        theta = torch.cat([clip_norm(theta[:, :3], bound_R), clip_norm(theta[:, 3:], max_u)], 1)
    phi, u = theta[:, :3], theta[:, 3:]
    t = unit(t_hat + (basis @ u[..., None])[..., 0])[0] * t_norm[:, None]
    return PoseStep(phi, u, basis, so3_exp(phi) @ R0, t, precision[0], precision[1])


# New - 2026-11-21: the same step applied in double precision; a zero step returns R0 and t0 exactly
def apply_rotation(R0: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    return so3_exp(phi.to(R0.dtype)) @ R0


def apply_translation(t0: torch.Tensor, basis: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    t_hat, t_norm = unit(t0)
    moved = unit(t_hat + (basis.to(t0.dtype) @ u.to(t0.dtype)[..., None])[..., 0])[0] * t_norm[:, None]
    return torch.where((u == 0).all(-1, keepdim=True), t0, moved)


def rotation_step_deg(phi: torch.Tensor) -> torch.Tensor:
    return torch.rad2deg(phi.norm(dim=-1))


def translation_step_deg(u: torch.Tensor) -> torch.Tensor:
    return torch.rad2deg(torch.atan(u.norm(dim=-1)))


# New - 2026-11-21: error angles in degrees with finite gradients at zero error (the chord, not the arc cosine)
def rotation_error_deg(R_a: torch.Tensor, R_b: torch.Tensor) -> torch.Tensor:
    d = (R_a - R_b).flatten(1)
    chord = torch.sqrt((d * d).sum(1) + 1e-24)
    return torch.rad2deg(2 * torch.asin((chord / (2 * math.sqrt(2))).clamp(max=1.0)))


def direction_error_deg(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    d = unit(a)[0] - unit(b)[0]
    chord = torch.sqrt((d * d).sum(1) + 1e-24)
    return torch.rad2deg(2 * torch.asin((chord / 2).clamp(max=1.0)))
