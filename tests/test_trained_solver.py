from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from test_evidence import K, _room
from test_evidence_residuals import _move, _turn

from georeflect import geometry
from georeflect.trained_correctors import solver
from georeflect.trained_correctors.solver import weighted_pose_step

F64 = torch.float64
NO_DIRECTIONS = (torch.zeros(1, 1, 3, dtype=F64), torch.zeros(1, 1, 3, dtype=F64), torch.zeros(1, 1, dtype=F64))


# New - 2026-11-21: the matches of one pair of the exact room in normalized coordinates, the pose as the estimate has it, and the true pose
def _pair(est, i: int, j: int):
    ref = _room()
    uv_i, uv_j, _, _ = est.pair_matches(i, j, 0.5)
    inv = np.linalg.inv(K).T
    one = lambda x: torch.from_numpy(np.asarray(x, np.float64))[None]  # noqa: E731
    T, G = est.T[j] @ np.linalg.inv(est.T[i]), ref.T[j] @ np.linalg.inv(ref.T[i])
    return (one(np.c_[uv_i, np.ones(len(uv_i))] @ inv), one(np.c_[uv_j, np.ones(len(uv_j))] @ inv), one(T[:3, :3]), one(T[:3, 3]),
            one(G[:3, :3]), one(G[:3, 3]))


def _step(xi, xj, R0, t0, damping_R, damping_t, bound_R=30.0, bound_t=45.0, w=None, iterations=6):
    w = torch.ones(xi.shape[:2], dtype=F64) if w is None else w
    return weighted_pose_step(xi, xj, w, R0, t0, *NO_DIRECTIONS, torch.full((1,), damping_R, dtype=F64),
                              torch.full((1,), damping_t, dtype=F64), iterations, math.radians(bound_R), math.radians(bound_t))


# New - 2026-11-21
def test_equal_weights_recover_a_turned_camera():
    est = _room()
    _turn(est, 1, 0.0, 3.0)
    xi, xj, R0, t0, R_ref, t_ref = _pair(est, 0, 1)
    assert float(geometry.rotation_error_deg(R0, R_ref)) == pytest.approx(3.0, abs=1e-6)
    s = _step(xi, xj, R0, t0, 1e-9, 1e-9)
    assert float(geometry.rotation_error_deg(s.R, R_ref)) < 1e-4
    assert float(geometry.translation_direction_error_deg(s.t, t_ref)) < 1e-3
    assert float(solver.rotation_step_deg(s.phi)) == pytest.approx(3.0, abs=1e-3)
    assert float(s.t.norm()) == pytest.approx(float(t0.norm()), rel=1e-9)


# New - 2026-11-21
def test_a_moved_camera_is_recovered_with_the_rotation_held():
    est = _room()
    _move(est, 1, [0.0, 0.3, 0.0])
    xi, xj, R0, t0, R_ref, t_ref = _pair(est, 0, 1)
    before = float(geometry.translation_direction_error_deg(t0, t_ref))
    assert before > 5.0
    s = _step(xi, xj, R0, t0, 1e12, 1e-9)
    assert float(geometry.translation_direction_error_deg(s.t, t_ref)) < 1e-3
    assert float(solver.translation_step_deg(s.u)) == pytest.approx(before, abs=1e-2)
    assert float(solver.rotation_step_deg(s.phi)) < 1e-6 and float(geometry.rotation_error_deg(s.R, R_ref)) < 1e-6


# New - 2026-11-21
def test_strong_damping_leaves_the_pose_and_a_zero_step_is_exact():
    est = _room()
    _turn(est, 1, 2.0, 3.0)
    xi, xj, R0, t0, _, _ = _pair(est, 0, 1)
    s = _step(xi, xj, R0, t0, 1e12, 1e12)
    assert float(solver.rotation_step_deg(s.phi)) < 1e-6 and float(solver.translation_step_deg(s.u)) < 1e-6
    zero3, zero2 = torch.zeros(1, 3, dtype=torch.float32), torch.zeros(1, 2, dtype=torch.float32)
    assert torch.equal(solver.apply_rotation(R0, zero3), R0) and torch.equal(solver.apply_translation(t0, s.basis, zero2), t0)


# New - 2026-11-21
def test_the_step_stops_at_its_bound():
    est = _room()
    _turn(est, 1, 0.0, 12.0)
    xi, xj, R0, t0, R_ref, _ = _pair(est, 0, 1)
    s = _step(xi, xj, R0, t0, 1e-9, 1e-9, bound_R=5.0)
    assert float(solver.rotation_step_deg(s.phi)) == pytest.approx(5.0, abs=1e-6)
    assert 6.5 < float(geometry.rotation_error_deg(s.R, R_ref)) < 8.0
    free = _step(xi, xj, R0, t0, 1e-9, 1e-9, bound_R=30.0, iterations=10)
    assert float(geometry.rotation_error_deg(free.R, R_ref)) < 1e-3


# New - 2026-11-21
def test_surface_directions_alone_give_the_rotation():
    R_true = torch.from_numpy(Rotation.from_rotvec([0.2, -0.4, 0.1]).as_matrix())[None]
    R0 = torch.from_numpy(Rotation.from_rotvec(np.radians([2.0, -3.0, 1.5])).as_matrix())[None] @ R_true
    a = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.6, 0.8]]], dtype=F64)
    b = a @ R_true.transpose(1, 2)
    t0 = torch.tensor([[0.3, 0.1, 1.0]], dtype=F64)
    x = torch.zeros(1, 1, 3, dtype=F64)
    s = weighted_pose_step(x, x, torch.zeros(1, 1, dtype=F64), R0, t0, a, b, torch.ones(1, 2, dtype=F64),
                           torch.full((1,), 1e-9, dtype=F64), torch.full((1,), 1.0, dtype=F64), 6, math.radians(30), math.radians(30))
    assert float(geometry.rotation_error_deg(R0, R_true)) > 3.0 and float(geometry.rotation_error_deg(s.R, R_true)) < 1e-5
    assert float(solver.translation_step_deg(s.u)) == 0.0 and torch.equal(solver.apply_translation(t0, s.basis, s.u), t0)
    # one direction leaves the turn about it unseen: the step has no part along it
    one = weighted_pose_step(x, x, torch.zeros(1, 1, dtype=F64), R0, t0, a[:, :1], b[:, :1], torch.ones(1, 1, dtype=F64),
                             torch.full((1,), 1e-9, dtype=F64), torch.full((1,), 1.0, dtype=F64), 6, math.radians(30), math.radians(30))
    assert float(((a[:, 0] @ one.R.transpose(1, 2)) - b[:, 0]).norm()) < 1e-6


# New - 2026-11-21
def test_padded_matches_do_not_change_the_step_and_gradients_reach_the_weights():
    est = _room()
    _turn(est, 1, 1.0, 2.0)
    xi, xj, R0, t0, R_ref, _ = _pair(est, 0, 1)
    M = xi.shape[1]
    w = torch.full((1, M), 0.7, dtype=F64, requires_grad=True)
    s = _step(xi, xj, R0, t0, 5.0, 5.0, w=w, iterations=3)
    pad = torch.zeros(1, 40, 3, dtype=F64)
    padded = _step(torch.cat([xi, pad], 1), torch.cat([xj, pad], 1), R0, t0, 5.0, 5.0,
                   w=torch.cat([w.detach(), torch.zeros(1, 40, dtype=F64)], 1), iterations=3)
    assert torch.allclose(s.phi, padded.phi, atol=1e-12) and torch.allclose(s.u, padded.u, atol=1e-12)
    solver.rotation_error_deg(s.R, R_ref).sum().backward()
    assert torch.isfinite(w.grad).all() and float(w.grad.abs().sum()) > 0


# New - 2026-11-21
def test_error_angles_match_the_geometry_module_and_have_finite_gradients_at_zero():
    rng = np.random.default_rng(0)
    A = torch.from_numpy(Rotation.from_rotvec(rng.normal(size=(20, 3))).as_matrix())
    B = torch.from_numpy(Rotation.from_rotvec(rng.normal(size=(20, 3)) * 0.05).as_matrix()) @ A
    assert torch.allclose(solver.rotation_error_deg(A, B), geometry.rotation_error_deg(A, B), atol=1e-5)
    a, b = torch.from_numpy(rng.normal(size=(20, 3))), torch.from_numpy(rng.normal(size=(20, 3)))
    assert torch.allclose(solver.direction_error_deg(a, b), geometry.translation_direction_error_deg(a, b), atol=1e-5)
    phi = torch.zeros(1, 3, dtype=F64, requires_grad=True)
    solver.rotation_error_deg(solver.apply_rotation(A[:1], phi), A[:1]).sum().backward()
    assert torch.isfinite(phi.grad).all()
    d = torch.tensor([[0.0, 0.6, 0.8]], dtype=F64)
    basis = solver.tangent_basis(d)
    assert torch.allclose(basis.transpose(1, 2) @ basis, torch.eye(2, dtype=F64)[None], atol=1e-12)
    assert float((d[:, None] @ basis).abs().max()) < 1e-12
