import pytest
import torch

from bsplinex.bspline import BsplineBasisClamped
from bsplinex.fitting import solve_constrained_least_squares
from bsplinex.movement_primitive import BsplineMPRn, TrajectoryRn
from bsplinex.phase_time import PhaseTimeLinear
from bsplinex.utils import solve_least_squares, validate_batch_shape


def test_constrained_least_squares_satisfies_data_and_constraints():
    data_matrix = torch.eye(3, dtype=torch.float64)
    data_targets = torch.tensor([[[1.0], [2.0], [3.0]]], dtype=torch.float64)
    constraint_matrix = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    constraint_targets = torch.tensor([[[4.0]]], dtype=torch.float64)

    solution = solve_constrained_least_squares(
        data_matrix,
        data_targets,
        batch_shape=(1,),
        constraint_matrix=constraint_matrix,
        constraint_targets=constraint_targets,
    )

    torch.testing.assert_close(solution[..., 0, :], constraint_targets[..., 0, :])
    torch.testing.assert_close(solution[..., 1:, :], data_targets[..., 1:, :])


def test_least_squares_returns_minimum_norm_rank_deficient_solution():
    matrix = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
    target = torch.tensor([[2.0]], dtype=torch.float64)

    solution = solve_least_squares(matrix, target)

    torch.testing.assert_close(solution, torch.ones((2, 1), dtype=torch.float64))


def test_batch_shape_validation_raises_value_error():
    with pytest.raises(ValueError, match="batch dims"):
        validate_batch_shape("q", torch.zeros(2, 3, 1), (3,))


def test_movement_primitive_accepts_separate_basis_and_phase_time():
    basis = BsplineBasisClamped(degree=3, num_control_points=7, num_phase_points=31, dtype=torch.float64)
    phase_time = PhaseTimeLinear(total_duration=2.0, num_time_points=31, dtype=torch.float64)

    movement_primitive = BsplineMPRn(bspline_basis=basis, phase_time=phase_time)

    assert movement_primitive.bspline_basis is basis
    assert movement_primitive.phase_time is phase_time


def test_movement_primitive_rejects_mismatched_sampling_grids():
    basis = BsplineBasisClamped(num_phase_points=31)
    phase_time = PhaseTimeLinear(num_time_points=32)

    with pytest.raises(ValueError, match="same number of samples"):
        BsplineMPRn(bspline_basis=basis, phase_time=phase_time)


def test_movement_primitive_rejects_mismatched_basis_and_timing_dtype():
    basis = BsplineBasisClamped(num_phase_points=31, dtype=torch.float64)
    phase_time = PhaseTimeLinear(num_time_points=31, dtype=torch.float32)

    with pytest.raises(ValueError, match="same device and dtype"):
        BsplineMPRn(bspline_basis=basis, phase_time=phase_time)


def test_movement_primitive_rejects_shared_arguments_in_phase_kwargs():
    with pytest.raises(ValueError, match="Pass shared phase-time arguments directly"):
        BsplineMPRn(phase_time_kwargs={"total_duration": 2.0})


def test_fit_round_trips_time_derivative_observations():
    source = BsplineMPRn(
        degree=3,
        num_control_points=7,
        num_phase_points=31,
        total_duration=2.0,
        dtype=torch.float64,
    )
    control_points = torch.tensor(
        [[[-0.2], [0.4], [0.1], [0.8], [0.5], [1.2], [1.0]]],
        dtype=torch.float64,
    )
    source.set_control_points(control_points)
    generated = source.get_time_trajectory()
    observations = TrajectoryRn(q=generated.q, dq=generated.dq, ddq=generated.ddq)

    fitted = BsplineMPRn(
        degree=3,
        num_control_points=7,
        num_phase_points=31,
        total_duration=2.0,
        dtype=torch.float64,
    )
    actual = fitted.fit_to_trajectory(observations)

    torch.testing.assert_close(actual, control_points, atol=1e-10, rtol=1e-10)


def test_constraint_at_time_enforces_time_derivatives():
    movement_primitive = BsplineMPRn(
        degree=4,
        num_control_points=12,
        num_phase_points=41,
        total_duration=2.0,
        dtype=torch.float64,
    )
    control_points = torch.linspace(0.0, 1.0, 12, dtype=torch.float64).reshape(1, 12, 1)
    movement_primitive.set_control_points(control_points)
    movement_primitive.set_boundary_derivatives_to_zero()

    sample_index = 20
    q = torch.tensor([[0.25]], dtype=torch.float64)
    dq_dt = torch.tensor([[0.4]], dtype=torch.float64)
    d2q_dt2 = torch.tensor([[-0.3]], dtype=torch.float64)
    movement_primitive.set_constraint_at_time(
        movement_primitive.phase_time.tt[[sample_index]],
        q=q,
        dq_dt=dq_dt,
        d2q_dt2=d2q_dt2,
    )

    trajectory = movement_primitive.get_time_trajectory()
    torch.testing.assert_close(trajectory.q[:, sample_index], q)
    torch.testing.assert_close(trajectory.dq[:, sample_index], dq_dt)
    torch.testing.assert_close(trajectory.ddq[:, sample_index], d2q_dt2)
