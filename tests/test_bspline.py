import torch
import numpy as np
import pytest

from bsplinex.bspline import BsplineBasisClamped, bspline_basis_at_s
from bsplinex.movement_primitive import BsplineMPRn
from bsplinex.phase_time import PhaseTime, PhaseTimeExponentialDecay, PhaseTimeLinear, PhaseTimeParabola

from scipy.interpolate import BSpline
from scipy.spatial import ConvexHull


@pytest.mark.parametrize("is_clamped", [False, True])
def test_bspline_partition_of_unity_param(is_clamped: bool):
    degree = 3
    num_control_points = 6
    num_knots = num_control_points + degree + 1

    if not is_clamped:
        knots = torch.linspace(0.0, 1.0, steps=num_knots)
    else:
        # pad endpoints with repeated knots for clamped B-spline
        base = torch.linspace(0.0, 1.0, steps=(num_control_points - degree + 1))

        knots = torch.cat(
            [
                torch.full((degree,), base[0]),
                base,
                torch.full((degree,), base[-1]),
            ]
        )

    if not is_clamped:
        # evaluate B-spline basis functions inside valid domain (avoid endpoints)
        ss = torch.linspace(knots[degree].item(), knots[-degree - 1].item(), steps=17)
    else:
        # Remove the right endpoint, where the half-open basis is zero.
        ss = torch.linspace(0.0, knots[-1].item(), steps=17 + 1)[:-1]

    for s in ss:
        B_s = bspline_basis_at_s(s, knots, degree)
        partition_sum = B_s.sum()
        assert torch.isclose(partition_sum, torch.tensor(1.0), atol=1e-6).item(), (
            f"is_clamped={is_clamped}, s={s}, sum={partition_sum}"
        )


@pytest.mark.parametrize("degree", range(4))
def test_clamped_basis_supports_low_degree_endpoint_corrections(degree: int):
    basis = BsplineBasisClamped(degree=degree, num_control_points=5, num_phase_points=32)

    assert basis.B[0, 0] == 1.0
    assert basis.B[-1, -1] == 1.0

    derivatives = (basis.dB_ds, basis.d2B_ds2, basis.d3B_ds3)
    for derivative_order, derivative in enumerate(derivatives, start=1):
        if derivative_order > degree:
            assert torch.count_nonzero(derivative) == 0


@pytest.mark.parametrize("degree", range(6))
def test_clamped_endpoint_limits_match_scipy(degree: int):
    num_control_points = degree + 5
    basis = BsplineBasisClamped(
        degree=degree,
        num_control_points=num_control_points,
        num_phase_points=32,
        dtype=torch.float64,
    )
    reference = BSpline(basis.knots.numpy(), np.eye(num_control_points), degree)

    actual_derivatives = (basis.B, basis.dB_ds, basis.d2B_ds2, basis.d3B_ds3)
    for derivative_order, actual in enumerate(actual_derivatives[: min(degree, 3) + 1]):
        expected = reference.derivative(derivative_order)(np.array([0.0, 1.0]))
        torch.testing.assert_close(actual[[0, -1]], torch.from_numpy(expected))


def test_basis_is_half_open_but_sampled_clamped_basis_includes_right_limit():
    basis = BsplineBasisClamped(degree=3, num_control_points=8, num_phase_points=32)

    assert torch.count_nonzero(bspline_basis_at_s(torch.tensor(1.0), basis.knots, basis.degree)) == 0
    assert basis.ss[-1] == 1.0
    assert basis.B[-1, -1] == 1.0


@pytest.mark.parametrize("derivative_order", range(4))
def test_basis_evaluation_helpers_match_sampled_matrices(derivative_order: int):
    basis = BsplineBasisClamped(
        degree=3,
        num_control_points=8,
        num_phase_points=32,
        dtype=torch.float64,
    )
    control_points = torch.linspace(0.0, 1.0, basis.num_control_points, dtype=torch.float64)
    sample_indices = torch.tensor([0, 11, 31])

    sampled_curve = basis.evaluate(control_points, derivative_order=derivative_order)
    arbitrary_curve = basis.evaluate_at(
        basis.ss[sample_indices],
        control_points,
        derivative_order=derivative_order,
    )

    torch.testing.assert_close(arbitrary_curve, sampled_curve[sample_indices])


def test_basis_evaluation_supports_batched_vector_control_points():
    basis = BsplineBasisClamped(degree=3, num_control_points=8, num_phase_points=32)
    control_points = torch.arange(48, dtype=torch.float32).reshape(3, 8, 2)

    curve = basis.evaluate(control_points)
    curve_at_samples = basis.evaluate_at(basis.ss[[3, 17]], control_points)

    assert curve.shape == (3, 32, 2)
    assert curve_at_samples.shape == (3, 2, 2)
    torch.testing.assert_close(curve_at_samples, curve[:, [3, 17]])


@pytest.mark.parametrize("method_name", ["evaluate", "evaluate_at"])
def test_basis_evaluation_rejects_invalid_control_point_shapes(method_name: str):
    basis = BsplineBasisClamped(degree=3, num_control_points=8, num_phase_points=32)
    method = getattr(basis, method_name)
    args = (torch.tensor(0.5), torch.tensor(1.0)) if method_name == "evaluate_at" else (torch.tensor(1.0),)

    with pytest.raises(ValueError, match="at least one dimension"):
        method(*args)


@pytest.mark.parametrize("method_name", ["basis_at", "evaluate", "evaluate_at"])
def test_basis_evaluation_rejects_unsupported_derivative_order(method_name: str):
    basis = BsplineBasisClamped(degree=3, num_control_points=8, num_phase_points=32)
    method = getattr(basis, method_name)
    control_points = torch.zeros(8)
    args = (torch.tensor(0.5), control_points) if method_name == "evaluate_at" else (control_points,)
    if method_name == "basis_at":
        args = (torch.tensor(0.5),)

    with pytest.raises(ValueError, match=r"derivative_order must be in \[0, 3\]"):
        method(*args, derivative_order=4)


def test_bspline_requires_more_control_points_than_degree():
    with pytest.raises(ValueError, match="at least 5 control points"):
        BsplineBasisClamped(degree=4, num_control_points=4)


@pytest.mark.parametrize("phase_time_cls", [PhaseTimeLinear, PhaseTimeParabola])
def test_phase_time(phase_time_cls: type[PhaseTime]):
    phase_time = phase_time_cls(num_time_points=512, total_duration=7.0)
    # tt assumed to be a torch tensor
    assert torch.isclose(phase_time.tt[0], torch.tensor(0.0)).item()
    assert torch.isclose(phase_time.tt[-1], torch.tensor(7.0)).item()


def test_bspline_movement_primitive():
    bmp = BsplineMPRn(degree=4, num_control_points=12, num_phase_points=512, total_duration=7.0)

    B = 10
    N = bmp.num_control_points

    # create control points with batch dim: (B, N, 2)
    control_points = (
        torch.linspace(0, 1, steps=N)
        .unsqueeze(-1)  # (N, 1)
        .repeat(1, 2)  # (N, 2)
        .unsqueeze(0)  # (1, N, 2)
        .expand(B, -1, -1)  # (B, N, 2), no copy
        .clone()  # clone so we can modify
    )

    # set RNG seed (reproducible across runs, but different per batch)
    torch.manual_seed(0)

    # generate batch-wise noise for interior points only
    noise = 0.025 * torch.randn(B, N - 2, 2, device=control_points.device)

    # apply noise
    control_points[:, 1:-1, :] += noise

    bmp.set_control_points(control_points)
    bmp.set_boundary_derivatives_to_zero()
    bmp.set_boundary_conditions(q_initial=control_points[..., 0, :], q_final=control_points[..., -1, :])
    trajectory = bmp.get_time_trajectory()

    assert torch.allclose(trajectory.q[..., 0, :], control_points[..., 0, :])
    assert torch.allclose(trajectory.q[..., -1, :], control_points[..., -1, :])
    assert torch.allclose(trajectory.dq[..., 0, :], torch.zeros_like(control_points[..., 0, :]))
    assert torch.allclose(trajectory.dq[..., -1, :], torch.zeros_like(control_points[..., -1, :]))
    assert torch.allclose(trajectory.ddq[..., 0, :], torch.zeros_like(control_points[..., 0, :]))
    assert torch.allclose(trajectory.ddq[..., -1, :], torch.zeros_like(control_points[..., -1, :]))

    # set some arbitrary velocity and acceleration boundary conditions
    dq_dt_initial = torch.tensor([-0.1, 0.7]).expand(B, -1)
    dq_dt_final = torch.tensor([0.2, 0.3]).expand(B, -1)
    d2q_dt2_initial = torch.tensor([0.1, 0.2]).expand(B, -1)
    d2q_dt2_final = torch.tensor([-0.3, 0.6]).expand(B, -1)
    bmp.set_boundary_conditions(
        dq_dt_initial=dq_dt_initial,
        dq_dt_final=dq_dt_final,
        d2q_dt2_initial=d2q_dt2_initial,
        d2q_dt2_final=d2q_dt2_final,
    )
    trajectory = bmp.get_time_trajectory()
    assert torch.allclose(trajectory.dq[..., 0, :], dq_dt_initial)
    assert torch.allclose(trajectory.dq[..., -1, :], dq_dt_final)
    assert torch.allclose(trajectory.ddq[..., 0, :], d2q_dt2_initial)
    assert torch.allclose(trajectory.ddq[..., -1, :], d2q_dt2_final, atol=1e-5)


def test_phase_and_time_trajectory_domains_are_explicit():
    bmp = BsplineMPRn(degree=3, num_control_points=8, num_phase_points=32)
    bmp.set_control_points(torch.linspace(0.0, 1.0, 8).reshape(1, 8, 1))

    phase_trajectory = bmp.get_phase_trajectory()
    time_trajectory = bmp.get_time_trajectory()

    assert phase_trajectory.domain == "phase"
    assert time_trajectory.domain == "time"
    assert phase_trajectory[0].domain == "phase"
    torch.testing.assert_close(bmp.get_trajectory(in_phase=True).dq, phase_trajectory.dq)
    torch.testing.assert_close(bmp.get_trajectory().dq, time_trajectory.dq)

    with pytest.raises(ValueError, match="derivatives with respect to time"):
        bmp.fit_to_trajectory(phase_trajectory)


def test_phase_to_time_derivatives_follow_chain_rule_through_third_order():
    bmp = BsplineMPRn(
        degree=3,
        num_control_points=8,
        num_phase_points=41,
        total_duration=2.0,
        dtype=torch.float64,
        phase_time_cls=PhaseTimeExponentialDecay,
        phase_time_kwargs={"decay_rate": 1.2},
    )
    control_points = torch.tensor([-0.2, 0.1, 0.7, -0.4, 0.3, 1.0, 0.8, 1.4], dtype=torch.float64).reshape(1, 8, 1)
    bmp.set_control_points(control_points)

    sample_index = 17
    phase = bmp.bspline_basis.ss[sample_index]
    time = bmp.phase_time.phi_s(phase)
    time_trajectory = bmp.get_time_trajectory()

    def position_at_time(t):
        s = bmp.phase_time.phi_inv_t(t)
        return bmp.bspline_basis.evaluate_at(s, control_points[0])

    velocity_fn = torch.func.jacrev(position_at_time)
    acceleration_fn = torch.func.jacrev(velocity_fn)
    jerk_fn = torch.func.jacrev(acceleration_fn)

    torch.testing.assert_close(time_trajectory.dq[0, sample_index], velocity_fn(time))
    torch.testing.assert_close(time_trajectory.ddq[0, sample_index], acceleration_fn(time))
    torch.testing.assert_close(time_trajectory.dddq[0, sample_index], jerk_fn(time))


def inside_convex_hull(points: torch.Tensor, hull: ConvexHull, tol: float = 1e-6) -> bool:
    """
    Check if all points lie inside (or on) a convex hull in any dimension.

    Args:
        points: (M, D) torch tensor of points to test.
        hull: scipy.spatial.ConvexHull object (built from control points).
        tol: numerical tolerance for inclusion.
    Returns:
        True if all points lie inside or on the hull.
    """
    # Convert to numpy and use hull.equations (numeric)
    pts_np = points.detach().cpu().numpy()
    A = hull.equations[:, :-1]  # (F, D)
    b = hull.equations[:, -1]  # (F,)
    vals = np.dot(pts_np, A.T) + b  # (M, F)
    return np.all(vals <= tol)


def curve_inside_convex_hull(curve: torch.Tensor, control_points: torch.Tensor, tol: float = 1e-6) -> bool:
    """
    Verify if all curve points lie inside convex hull of control points.
    Works in arbitrary dimension.
    """
    # ConvexHull needs numpy array on CPU
    hull = ConvexHull(control_points.detach().cpu().numpy())
    return inside_convex_hull(curve, hull, tol)


@pytest.mark.parametrize("dof", [2, 3, 4])
def test_convex_hull_property_Rn(dof, degree=3):
    bmp = BsplineMPRn(degree=degree, num_control_points=2 * (degree + 1) + 2, num_phase_points=512, total_duration=5.0)
    control_points = torch.linspace(0, 1, steps=bmp.num_control_points).unsqueeze(-1).repeat(1, dof)
    # add some noise to avoid collinear points
    torch.manual_seed(0)
    control_points[1:-1] = control_points[1:-1] + 0.05 * torch.randn_like(control_points[1:-1])
    bmp.set_control_points(control_points[None, ...])
    bmp.set_boundary_derivatives_to_zero()
    trajectory = bmp.get_phase_trajectory()
    assert curve_inside_convex_hull(trajectory.q.squeeze(0), control_points), (
        f"Convex hull property failed for dof={dof}"
    )


if __name__ == "__main__":
    pytest.main([__file__])
