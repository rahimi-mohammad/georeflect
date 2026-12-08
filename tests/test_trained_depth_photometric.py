from __future__ import annotations

import torch

from georeflect.geometry import pixel_grid
from georeflect.trained_correctors.inputs import ViewBatch, edge_aware_smoothness, photometric_error, ssim_dissimilarity, warp_rgb


# New - 2026-12-05: a textured plane at depth d seen by two cameras that differ by a sideways step; both images are rendered
# from the same world texture, so the true depth carries one image onto the other
def _plane_pair(d: float = 4.0, step: float = 0.3, h: int = 44, w: int = 64):
    K = torch.tensor([[50.0, 0.0, (w - 1) / 2], [0.0, 50.0, (h - 1) / 2], [0.0, 0.0, 1.0]])
    uv = pixel_grid(h, w)

    def render(cam_x: float) -> torch.Tensor:
        X = (uv[..., 0] - K[0, 2]) / K[0, 0] * d + cam_x
        Y = (uv[..., 1] - K[1, 2]) / K[1, 1] * d
        return torch.stack([torch.sin(3 * X) * torch.cos(2 * Y), torch.cos(5 * X + Y), torch.sin(4 * Y - X)], 0) * 0.4

    T_a, T_b = torch.eye(4), torch.eye(4)
    T_b[0, 3] = -step  # world-to-camera: camera b sits at x = +step
    return K, render(0.0), render(step), T_a, T_b


def _batch(depth: torch.Tensor, K, rgb_a, rgb_b, T_a, T_b) -> ViewBatch:
    h, w = depth.shape
    z = torch.zeros(1, h, w)
    return ViewBatch(index=torch.zeros(1, dtype=torch.long), rgb=rgb_a[None], depth=depth[None], log_conf=z, log_depth_rel=z,
                     target=z, weight=z, K_inv=torch.linalg.inv(K)[None], T=T_a[None], other_depth=depth[None, None],
                     other_K=K[None, None], other_T=T_b[None, None], other_present=torch.ones(1, 1, dtype=torch.bool),
                     diagnosis=torch.full((1, 3), 0.5), other_rgb=rgb_b[None, None])


def test_identity_warp_returns_the_image():
    K, rgb_a, _, T_a, _ = _plane_pair()
    warped, inside = warp_rgb(torch.full((1, *rgb_a.shape[1:]), 4.0), rgb_a[None], torch.linalg.inv(K)[None], K[None], T_a[None])
    assert inside.all() and torch.allclose(warped[0], rgb_a, atol=1e-4)


def test_true_depth_has_the_lowest_photometric_error():
    K, rgb_a, rgb_b, T_a, T_b = _plane_pair()
    errors = {}
    for f in (0.8, 0.9, 1.0, 1.1, 1.25):
        depth = torch.full(rgb_a.shape[1:], 4.0 * f)
        e, seen = photometric_error(depth[None], _batch(depth, K, rgb_a, rgb_b, T_a, T_b), 0.85)
        errors[f] = float((e * seen).sum() / seen.sum())
    assert min(errors, key=errors.get) == 1.0 and errors[1.0] < 0.25 * errors[1.25], errors


def test_photometric_error_has_a_gradient_towards_the_true_depth():
    K, rgb_a, rgb_b, T_a, T_b = _plane_pair()
    log_scale = torch.tensor(0.1, requires_grad=True)
    depth = torch.full(rgb_a.shape[1:], 4.0) * torch.exp(log_scale)
    e, seen = photometric_error(depth[None], _batch(depth.detach(), K, rgb_a, rgb_b, T_a, T_b), 0.85)
    ((e * seen).sum() / seen.sum()).backward()
    assert log_scale.grad is not None and float(log_scale.grad) > 0


def test_ssim_and_smoothness_behave():
    x = torch.rand(2, 3, 16, 16)
    assert float(ssim_dissimilarity(x, x).max()) < 1e-4 and float(ssim_dissimilarity(x, 1 - x).mean()) > 0.2
    flat, ramp = torch.zeros(1, 16, 16), torch.linspace(0, 1, 16).repeat(16, 1)[None]
    rgb = torch.zeros(1, 3, 16, 16)
    assert float(edge_aware_smoothness(flat, rgb)) == 0 and float(edge_aware_smoothness(ramp, rgb)) > 0
