"""Optional solver adapters for positive squared phase rates."""

from functools import lru_cache
from threading import RLock

import numpy as np
import torch
from scipy.optimize import OptimizeResult


def squared_hessian(w, B, weights):
    """Exact Hessian of sum_i weights[i] / sqrt((B @ w)[i])."""
    return B.T @ ((0.75 * weights * (B @ w).pow(-2.5))[:, None] * B)


def solve_ipax(B, weights, constraints, initial, minimum, max_iterations, tolerance):
    try:
        import ipax
    except ImportError as exc:
        raise ImportError("Install bsplinex[ipax] to use solver='ipax'") from exc

    B, weights, start = map(torch.from_numpy, (B, weights, initial))
    matrix = torch.from_numpy(np.vstack([c.A for c in constraints]))
    lower = torch.from_numpy(np.concatenate([c.lb for c in constraints]))
    upper = torch.from_numpy(np.concatenate([c.ub for c in constraints]))
    problem = ipax.FunctionProblem(
        start.numel(),
        objective=lambda w: weights @ (B @ w).rsqrt(),
        gradient=lambda w: -0.5 * (B.T @ (weights * (B @ w).pow(-1.5))),
        lagrangian_hessian=lambda w, y, z, sigma: sigma * squared_hessian(w, B, weights),
        bounds=(torch.full_like(start, minimum), None),
        linear_ineq=(matrix, lower, upper),
    )
    options = ipax.Options(
        max_iter=max_iterations,
        hessian="exact",
        linsolve="dense",
        optimality=ipax.OptimalityConditionOptions(constr_viol_tol=tolerance),
    )
    result = ipax.solve(problem, start, options=options)
    return OptimizeResult(
        x=result.x.detach().numpy(), success=result.success, message=result.message, nit=result.n_iter
    )


# CVXPY Problems and Moreau layers store the last solution and solver status.
# Keep the solve and the read of that status together when reusing a model.
_model_lock = RLock()


@lru_cache(maxsize=8)
def _conic_model(basis, dof, solver, device, max_iterations, tolerance):
    try:
        import cvxpy as cp
    except ImportError as exc:
        raise ImportError(f"Install bsplinex[{solver}] to use solver='{solver}'") from exc

    n, m = basis.B.shape
    w = cp.Variable(m)
    t = cp.Variable(n)
    x = basis.B.numpy() @ w
    dx = basis.dB_ds.numpy() @ w
    velocity = cp.Parameter(n)
    curvature = cp.Parameter((n, dof))
    tangent = cp.Parameter((n, dof))
    floor = cp.Parameter(1)
    acceleration = cp.multiply(curvature, x[:, None]) + cp.multiply(tangent, dx[:, None])
    weights = np.full(n, 1.0 / (n - 1))
    weights[[0, -1]] *= 0.5
    problem = cp.Problem(
        cp.Minimize(weights @ t),
        [
            w >= floor[0],
            cp.multiply(velocity, x) <= 1,
            acceleration <= 1,
            acceleration >= -1,
            # x^(1/3) t^(2/3) >= 1 is equivalent to t >= 1/sqrt(x).
            cp.PowCone3D(x, t, np.ones(n), 1 / 3),
        ],
    )
    params = [velocity, curvature, tangent, floor]
    if solver == "clarabel":
        return problem, params, w
    try:
        from cvxpylayers.torch import CvxpyLayer
        import moreau
    except ImportError as exc:
        raise ImportError("Install bsplinex[moreau] to use solver='moreau'") from exc
    if device.type == "cuda" and not moreau.device_available("cuda"):
        raise ImportError("Install the matching Moreau CUDA extra, e.g. moreau[cuda13]")
    return CvxpyLayer(
        problem,
        parameters=params,
        variables=[w],
        solver=cp.MOREAU,
        solver_args={"max_iter": max_iterations, "ipm_settings": {"tol_feas": min(tolerance, 1e-8)}},
    ).to(device)


def solve_conic(basis, dq, ddq, velocity_limits, acceleration_limits, minimum, solver, max_iterations, tolerance):
    """Solve (batch, samples, dof) paths with one normalized coefficient vector per path."""
    # All coordinates at a sample constrain the same scalar x.
    velocity = (dq / velocity_limits).square().amax(dim=-1)
    curvature = ddq / acceleration_limits
    tangent = 0.5 * dq / acceleration_limits
    inverse_scale = torch.maximum(velocity.amax(dim=1), curvature.abs().amax(dim=(1, 2)))
    if (inverse_scale == 0).any():
        raise ValueError("A stationary path has no finite optimal phase rate")
    scale = inverse_scale.reciprocal().clamp_min(minimum)[:, None]
    inputs = (velocity * scale, curvature * scale[:, :, None], tangent * scale[:, :, None], minimum / scale)
    with _model_lock:
        model = _conic_model(basis, dq.shape[-1], solver, dq.device, max_iterations, tolerance)
        if solver == "clarabel":
            import cvxpy as cp

            problem, params, w = model
            for param, value in zip(params, inputs):
                param.value = value[0].numpy()
            problem.solve(solver=cp.CLARABEL, max_iter=max_iterations, tol_feas=min(tolerance, 1e-8), warm_start=False)
            # On infeasibility CVXPY exposes no iterate. Return the rate floor
            # for diagnostics and keep the failed status in the public result.
            if w.value is None:
                controls = inputs[-1].expand(1, basis.num_control_points)
            else:
                controls = torch.from_numpy(w.value.copy())[None, :]
            statuses = [(problem.status == cp.OPTIMAL, problem.status, problem.solver_stats.num_iters)]
        else:
            import moreau

            (controls,) = model(*inputs)
            # CVXPYlayers 1.3 returns primal values even on an iteration limit.
            info = model.ctx.solver_ctx.get_torch_solver(dq.device.type).info
            statuses = [(s == moreau.SolverStatus.Solved, str(s), int(i)) for s, i in zip(info.status, info.iterations)]
        controls = (controls.detach() * scale).clamp_min(minimum)
        if not torch.isfinite(controls).all():
            raise RuntimeError(f"{solver} returned non-finite timing coefficients")
    return controls, statuses
