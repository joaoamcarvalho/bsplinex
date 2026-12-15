import pytest
import torch

from bsplinex import PhaseTimeBspline, PhaseTimeSquaredBspline
from bsplinex._timing_solvers import squared_hessian
from bsplinex.phase_time import _timing_basis


def test_squared_hessian_matches_autograd():
    w = torch.tensor([0.3, 0.8, 0.4, 0.6, 0.1], dtype=torch.float64)
    B = PhaseTimeSquaredBspline(w, num_time_points=51).bspline_basis.B
    weights = w.new_full((51,), 0.02)
    weights[[0, -1]] *= 0.5
    expected = torch.autograd.functional.hessian(lambda z: weights @ (B @ z).rsqrt(), w)
    torch.testing.assert_close(squared_hessian(w, B, weights), expected)


def test_basis_cache_reuses_grid_but_isolates_public_tensors():
    _timing_basis.cache_clear()
    dq = torch.ones(31, 1, dtype=torch.float64)
    first = PhaseTimeSquaredBspline.optimize_for_path(dq, 0 * dq, 1, 2).phase_time
    first.bspline_basis.B.zero_()
    first.ss.zero_()
    second = PhaseTimeBspline.optimize_for_path(dq, 0 * dq, 1, 2).phase_time
    assert _timing_basis.cache_info().misses == 1
    assert second.ss[-1] == 1
    assert second.total_duration == pytest.approx(1, abs=1e-5)


def require_solver(solver):
    if solver == "moreau":
        pytest.importorskip("cvxpylayers")
    if solver == "clarabel":
        pytest.importorskip("cvxpy")
    pytest.importorskip(solver)


@pytest.mark.parametrize("solver", ["slsqp", "ipax", "clarabel", "moreau"])
def test_solver_agreement_on_curved_path(solver):
    if solver != "slsqp":
        require_solver(solver)
    s = torch.linspace(0, 1, 61, dtype=torch.float64)
    dq = torch.stack((torch.ones_like(s), 2 * s), dim=1)
    ddq = torch.stack((torch.zeros_like(s), torch.full_like(s, 2)), dim=1)
    # x=0.25 saturates both the first velocity and second acceleration bounds.
    result = PhaseTimeSquaredBspline.optimize_for_path(dq, ddq, [0.5, 1.2], [1, 0.5], solver=solver)
    assert result.success, result.message
    assert result.phase_time.total_duration == pytest.approx(2, abs=2e-6)
    assert max(result.max_acceleration_violation, result.max_velocity_violation) < 1e-6


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_moreau_batch_uses_separate_path_scales(device):
    require_solver("moreau")
    dq = torch.tensor([1.0, 2.0, 0.5], device=device, dtype=torch.float32)[:, None, None].expand(-1, 51, 1)
    results = PhaseTimeSquaredBspline.optimize_for_paths(dq, torch.zeros_like(dq), 0.5, 1.0)
    assert len(results) == 3
    for result, duration in zip(results, [2, 4, 1]):
        assert result.success, result.message
        assert result.phase_time.total_duration == pytest.approx(duration, rel=1e-6)
        assert result.phase_time.r.device == dq.device
        assert result.phase_time.r.dtype == dq.dtype


def test_moreau_reports_iteration_limit_on_cached_grid():
    require_solver("moreau")
    dq = torch.ones(51, 1)
    result = PhaseTimeSquaredBspline.optimize_for_path(dq, 0 * dq, 0.5, 1.0, solver="moreau", max_iterations=1)
    assert not result.success
    assert result.num_iterations == 1


def test_solver_input_errors():
    dq = torch.ones(31, 1)
    with pytest.raises(ValueError, match="Unsupported solver"):
        PhaseTimeBspline.optimize_for_path(dq, 0 * dq, 1, 2, solver="moreau")
    with pytest.raises(ValueError, match="Unsupported solver"):
        PhaseTimeSquaredBspline.optimize_for_path(dq, 0 * dq, 1, 2, solver="unknown")
    with pytest.raises(ValueError, match="initial_control_points"):
        PhaseTimeSquaredBspline.optimize_for_path(
            dq, 0 * dq, 1, 2, solver="clarabel", initial_control_points=torch.ones(8)
        )


@pytest.mark.parametrize("solver", ["ipax", "clarabel", "moreau"])
def test_optional_solvers_reject_infeasible_floor(solver):
    require_solver(solver)
    dq = torch.ones(31, 1)
    result = PhaseTimeSquaredBspline.optimize_for_path(dq, 0 * dq, 0.2, 1, min_rate=0.3, solver=solver)
    assert not result.success
    assert result.max_velocity_violation > 0.09
