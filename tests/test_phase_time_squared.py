import numpy as np
import pytest
import torch

from bsplinex import BsplineMPRn, PhaseTimeSquaredBspline
from bsplinex.phase_time import _squared_constraints, _squared_duration


def test_squared_rate_derivatives_and_time_map():
    # A linear squared rate x = 1 + 3s has an elementary time integral.
    phase = PhaseTimeSquaredBspline(torch.arange(1, 5, dtype=torch.float64), num_time_points=1025)
    r = (1 + 3 * phase.ss).sqrt()
    torch.testing.assert_close(phase.x, r.square())
    torch.testing.assert_close(phase.r_fn(phase.ss), r)
    torch.testing.assert_close(phase.r_fn(phase.ss[3]), r[3])
    torch.testing.assert_close(phase.d2s_dt2, torch.full_like(r, 1.5))
    torch.testing.assert_close(phase.dr_ds, 1.5 / r)
    torch.testing.assert_close(phase.d2r_ds2, -2.25 / r**3)
    torch.testing.assert_close(phase.tt, 2 * (r - 1) / 3, atol=2e-7, rtol=0)
    torch.testing.assert_close(phase.phi_inv_t(phase.phi_s(phase.ss)), phase.ss)
    phase.set_control_points(torch.full((4,), 0.25))
    torch.testing.assert_close(phase.tt, 2 * phase.ss)
    with pytest.raises(ValueError, match="control points"):
        phase.set_control_points(torch.zeros(4))


def test_objective_gradient_and_linear_jacobians():
    w = torch.tensor([0.3, 0.8, 0.4, 0.6, 0.2], dtype=torch.float64, requires_grad=True)
    phase = PhaseTimeSquaredBspline(w, num_time_points=51)
    B = phase.bspline_basis.B.numpy()
    dB = phase.bspline_basis.dB_ds.numpy()
    weights = np.full(51, 0.02)
    weights[[0, -1]] *= 0.5
    value, gradient = _squared_duration(w.detach().numpy(), B, weights)
    assert value == pytest.approx(phase.total_duration)
    np.testing.assert_allclose(gradient, torch.autograd.grad(phase.tt[-1], w)[0].numpy(), atol=1e-12)

    dq = np.stack((phase.ss.numpy(), -np.ones(51)), axis=1)
    ddq = np.broadcast_to([1.0, 0.0], dq.shape)
    v, a = np.array([0.3, 0.5]), np.array([1.0, 2.0])
    velocity, acceleration = _squared_constraints(B, dB, dq, ddq, v, a)

    def physical_limits(coefficients):
        x = (B @ coefficients)[:, None]
        dx = (dB @ coefficients)[:, None]
        return np.concatenate([((dq * np.sqrt(x) / v) ** 2).ravel(), ((ddq * x + dq * dx / 2) / a).ravel()])

    point = w.detach().numpy()
    steps = 1e-5 * np.eye(len(point))
    numeric = np.column_stack([(physical_limits(point + h) - physical_limits(point - h)) / 2e-5 for h in steps])
    np.testing.assert_allclose(np.vstack((velocity.A, acceleration.A)), numeric, atol=1e-9)


@pytest.mark.parametrize("speed", [0.001, 0.5, 10.0])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_line_optimum_and_device(speed, device):
    dq = torch.ones(101, 1, dtype=torch.float32, device=device)
    result = PhaseTimeSquaredBspline.optimize_for_path(dq, torch.zeros_like(dq), speed, 1.0)
    assert result.success, result.message
    assert result.phase_time.r.device == dq.device
    assert result.phase_time.r.dtype == dq.dtype
    assert result.phase_time.total_duration == pytest.approx(1 / speed, rel=1e-6)


def test_fixed_path_constraints_and_geometry():
    controls = torch.tensor([[[0.0, 0.0], [0.2, 0.8], [0.7, -0.5], [1.0, 0.3]]], dtype=torch.float64)
    bmp = BsplineMPRn(
        control_points=controls, degree=3, num_control_points=4, num_phase_points=129, dtype=controls.dtype
    )
    path = bmp.get_phase_trajectory()
    v, a = controls.new_tensor([0.5, 0.6]), controls.new_tensor([0.6, 1.0])
    result = PhaseTimeSquaredBspline.optimize_for_path(path.dq[0], path.ddq[0], v, a)
    assert result.success, result.message
    phase = bmp.phase_time = result.phase_time
    trajectory = bmp.get_time_trajectory()
    assert torch.equal(path.q, trajectory.q)
    assert torch.all(phase.control_points > 0)
    torch.testing.assert_close(trajectory.dq, path.dq * phase.x.sqrt()[:, None])
    torch.testing.assert_close(trajectory.ddq, path.ddq * phase.x[:, None] + path.dq * phase.dx_ds[:, None] / 2)
    assert torch.all(trajectory.dq.abs() <= v + 1e-6)
    assert torch.all(trajectory.ddq.abs() <= a + 1e-6)
    assert (trajectory.ddq.abs() / a).max().item() == pytest.approx(1.0)


def test_squared_initial_coefficients_and_infeasible_floor():
    dq = torch.ones(51, 1, dtype=torch.float64)
    initial = dq.new_full((4,), 0.04)
    result = PhaseTimeSquaredBspline.optimize_for_path(
        dq, torch.zeros_like(dq), 0.2, 1.0, min_rate=0.1, num_control_points=4, initial_control_points=initial
    )
    assert result.success, result.message
    torch.testing.assert_close(result.phase_time.control_points, initial)
    infeasible = PhaseTimeSquaredBspline.optimize_for_path(dq, torch.zeros_like(dq), 0.2, 1.0, min_rate=0.3)
    assert not infeasible.success
    assert infeasible.max_velocity_violation >= 0.099


def test_stationary_path_has_unbounded_speed():
    dq = torch.zeros(51, 1)
    with pytest.raises(ValueError, match="stationary"):
        PhaseTimeSquaredBspline.optimize_for_path(dq, dq, 1.0, 1.0)
