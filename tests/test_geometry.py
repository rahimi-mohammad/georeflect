import math

import pytest
import torch

from georeflect import geometry as g

torch.manual_seed(0)
D = torch.float64


def rand_rot(n):
    return g.so3_exp(torch.randn(n, 3, dtype=D))


def rand_pose(n, t_scale=2.0):
    return g.make_pose(rand_rot(n), t_scale * torch.randn(n, 3, dtype=D))


def K_default(n=1):
    K = torch.tensor([[500.0, 0, 320], [0, 480.0, 240], [0, 0, 1]], dtype=D)
    return K.expand(n, 3, 3).clone()


def test_hat_vee_and_cross_product():
    w, x = torch.randn(5, 3, dtype=D), torch.randn(5, 3, dtype=D)
    assert torch.allclose(g.vee(g.hat(w)), w)
    assert torch.allclose((g.hat(w) @ x[..., None])[..., 0], torch.cross(w, x, dim=-1))


@pytest.mark.parametrize("angle", [0.0, 1e-7, 1e-3, 0.5, 2.0, math.pi - 1e-2, math.pi - 1e-5])
def test_so3_exp_log_roundtrip(angle):
    axis = torch.nn.functional.normalize(torch.randn(16, 3, dtype=D), dim=-1)
    w = axis * angle
    R = g.so3_exp(w)
    eye = torch.eye(3, dtype=D).expand(16, 3, 3)
    assert torch.allclose(R @ R.transpose(-1, -2), eye, atol=1e-12)
    assert torch.allclose(torch.linalg.det(R), torch.ones(16, dtype=D))
    assert torch.allclose(g.so3_exp(g.so3_log(R)), R, atol=1e-9)
    assert torch.allclose(g.rotation_angle_deg(R), torch.full((16,), math.degrees(angle), dtype=D),
                          atol=1e-4 if angle > math.pi - 1e-3 else 1e-6)


def test_se3_exp_equals_matrix_exponential_and_log_inverts_it():
    xi = torch.randn(32, 6, dtype=D)
    xi[:4, 3:] *= 1e-6  # include near-zero rotations
    M = torch.zeros(32, 4, 4, dtype=D)
    M[:, :3, :3] = g.hat(xi[:, 3:])
    M[:, :3, 3] = xi[:, :3]
    assert torch.allclose(g.se3_exp(xi), torch.linalg.matrix_exp(M), atol=1e-10)
    xi_small = xi.clone()
    xi_small[:, 3:] = torch.nn.functional.normalize(xi_small[:, 3:], dim=-1) * 1.0  # angle < pi
    assert torch.allclose(g.se3_log(g.se3_exp(xi_small)), xi_small, atol=1e-9)


def test_exp_maps_have_finite_gradients_at_zero():
    w = torch.zeros(3, 3, dtype=D, requires_grad=True)
    g.so3_exp(w).sum().backward()
    assert torch.isfinite(w.grad).all()
    xi = torch.zeros(2, 6, dtype=D, requires_grad=True)
    g.se3_exp(xi).sum().backward()
    assert torch.isfinite(xi.grad).all()


def test_pose_inverse_relative_pose_and_camera_center():
    T_i, T_j = rand_pose(8), rand_pose(8)
    eye = torch.eye(4, dtype=D).expand(8, 4, 4)
    assert torch.allclose(T_i @ g.pose_inverse(T_i), eye, atol=1e-12)
    X_w = torch.randn(8, 50, 3, dtype=D)
    X_i, X_j = g.transform_points(T_i, X_w), g.transform_points(T_j, X_w)
    assert torch.allclose(g.transform_points(g.relative_pose(T_i, T_j), X_i), X_j, atol=1e-10)
    C = g.camera_center(T_i)
    assert torch.allclose(g.transform_points(T_i, C[:, None]), torch.zeros(8, 1, 3, dtype=D), atol=1e-10)


def test_backproject_project_roundtrip_and_dense_map():
    K = K_default(2)
    uv = torch.rand(2, 100, 2, dtype=D) * torch.tensor([640.0, 480.0], dtype=D)
    z = 0.5 + 5 * torch.rand(2, 100, dtype=D)
    uv2, z2 = g.project(g.backproject(uv, z, K), K)
    assert torch.allclose(uv2, uv, atol=1e-9) and torch.allclose(z2, z)
    depth = 1 + torch.rand(2, 4, 5, dtype=D)
    P = g.backproject_depth(depth, K)
    assert P.shape == (2, 4, 5, 3) and torch.allclose(P[..., 2], depth)
    assert torch.allclose(P[0, 2, 3], g.backproject(torch.tensor([[3.0, 2.0]], dtype=D), depth[0, 2, 3:4], K[0])[0])


def test_reproject_agrees_with_projecting_world_points():
    T_i, T_j = rand_pose(4, 0.3), rand_pose(4, 0.3)
    K = K_default(4)
    X_w = torch.randn(4, 60, 3, dtype=D)
    X_w = g.transform_points(g.pose_inverse(T_i), g.transform_points(T_i, X_w) * 0 + torch.cat(
        [torch.randn(4, 60, 2, dtype=D), 4 + torch.rand(4, 60, 1, dtype=D)], -1))  # points in front of cam i
    uv_i, z_i = g.project(g.transform_points(T_i, X_w), K)
    uv_j_direct, z_j_direct = g.project(g.transform_points(T_j, X_w), K)
    uv_j, z_j = g.reproject(uv_i, z_i, K, K, g.relative_pose(T_i, T_j))
    ok = z_j_direct > 1e-3
    assert torch.allclose(uv_j[ok], uv_j_direct[ok], atol=1e-7) and torch.allclose(z_j, z_j_direct)


def test_reprojection_is_blind_to_common_scale():
    """The proposal's identity: q(aD, R, a t) = q(D, R, t) for every a > 0."""
    K = K_default(1)[0]
    T_ij = g.make_pose(g.so3_exp(torch.tensor([0.05, -0.1, 0.02], dtype=D)),
                       torch.tensor([0.4, 0.0, 0.1], dtype=D))
    uv = torch.rand(200, 2, dtype=D) * 400 + 100
    d = 2 + 3 * torch.rand(200, dtype=D)
    base, _ = g.reproject(uv, d, K, K, T_ij)
    for a in [0.1, 0.5, 2.0, 37.0]:
        T_a = T_ij.clone()
        T_a[:3, 3] *= a
        assert torch.allclose(g.reproject(uv, a * d, K, K, T_a)[0], base, atol=1e-9)
    # scaling depth alone (a depth error) does move the pixels
    assert (g.reproject(uv, 2 * d, K, K, T_ij)[0] - base).norm(dim=-1).min() > 1.0


def test_error_metrics():
    R_gt = rand_rot(10)
    axis = torch.nn.functional.normalize(torch.randn(10, 3, dtype=D), dim=-1)
    R_est = g.so3_exp(axis * math.radians(3.0)) @ R_gt
    assert torch.allclose(g.rotation_error_deg(R_est, R_gt), torch.full((10,), 3.0, dtype=D), atol=1e-6)
    t = torch.tensor([[1.0, 0, 0], [0, 2.0, 0], [0, 0, 0]], dtype=D)
    t_ref = torch.tensor([[5.0, 0, 0], [3.0, 0, 0], [1.0, 0, 0]], dtype=D)
    err = g.translation_direction_error_deg(t, t_ref)
    assert torch.allclose(err[:2], torch.tensor([0.0, 90.0], dtype=D), atol=1e-6)
    assert torch.isnan(err[2])
