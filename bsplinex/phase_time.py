import abc
import math
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import numpy as np
import torch
import torch.func as tf
from scipy.optimize import LinearConstraint, minimize

from bsplinex._timing_solvers import solve_conic, solve_ipax
from bsplinex.bspline import BsplineBasisClamped
from bsplinex.parameterization import phase_to_time_acceleration, phase_to_time_velocity


def integrate_phase_rate(phase_rate: torch.Tensor) -> torch.Tensor:
    """Integrate ``dt/ds = 1 / phase_rate`` on a uniform phase grid."""
    phase_rate = torch.as_tensor(phase_rate)
    if phase_rate.ndim != 1:
        raise ValueError(f"phase_rate must be one-dimensional, got shape {tuple(phase_rate.shape)}")
    if not phase_rate.is_floating_point():
        raise ValueError("phase_rate must use a floating-point dtype")
    if not bool(torch.all(torch.isfinite(phase_rate))) or bool(torch.any(phase_rate <= 0.0)):
        raise ValueError("phase_rate must contain only finite, positive values")

    n = phase_rate.shape[0]
    if n == 0:
        raise ValueError("phase_rate must contain at least one sample")
    if n == 1:
        return torch.zeros_like(phase_rate)

    ds = 1.0 / float(n - 1)
    dt_ds = 1.0 / phase_rate
    increments = 0.5 * (dt_ds[:-1] + dt_ds[1:]) * ds
    t = torch.cat([torch.zeros_like(phase_rate[:1]), torch.cumsum(increments, dim=0)], dim=0)
    return t


def convert_r_to_t(r: torch.Tensor) -> torch.Tensor:
    """Compatibility alias for :func:`integrate_phase_rate`."""
    return integrate_phase_rate(r)


def linear_interpolate(x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
    """Linearly interpolate ``fp`` sampled at strictly increasing ``xp``."""
    x = torch.as_tensor(x, device=xp.device, dtype=xp.dtype)
    x_clamped = torch.clamp(x, min=xp[0], max=xp[-1])
    upper = torch.searchsorted(xp, x_clamped).clamp(1, xp.numel() - 1)
    lower = upper - 1
    fraction = (x_clamped - xp[lower]) / (xp[upper] - xp[lower])
    return fp[lower] + fraction * (fp[upper] - fp[lower])


@dataclass(frozen=True)
class PhaseTimeOptimizationResult:
    """Summary returned by :meth:`PhaseTimeBspline.optimize_for_path`."""

    phase_time: "PhaseTimeBspline"
    success: bool
    message: str
    num_iterations: int
    max_velocity_violation: float
    max_acceleration_violation: float


class PhaseTime(abc.ABC):
    def __init__(
        self,
        total_duration: float = 5.0,
        num_time_points: int = 248,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ):
        """
        total_duration: desired trajectory time T
        num_time_points: number of phase/time samples N
        device, dtype: torch device/dtype for tensors
        """
        if not math.isfinite(total_duration) or total_duration <= 0.0:
            raise ValueError("total_duration must be positive")
        if not isinstance(num_time_points, int) or num_time_points < 2:
            raise ValueError("num_time_points must be at least 2")
        if not dtype.is_floating_point:
            raise ValueError("dtype must be a floating-point torch dtype")

        super().__init__()
        self.total_duration = float(total_duration)
        self.num_time_points = int(num_time_points)
        self.device = device or torch.device("cpu")
        self.dtype = dtype

        # phase variable
        self.ss = torch.linspace(0.0, 1.0, self.num_time_points, device=self.device, dtype=self.dtype)
        self.ds = 1.0 / float(self.num_time_points - 1)

        self.ratio = 1.0
        # scale r(s) so integrated time matches total_duration
        # Given r(s)=ds/dt(s), we want t_1 = T (trajectory duration)
        # But t_1 = \int_{0}^{1} dt/ds(s) ds = \int_{0}^{1} 1/r(s) ds = T_tmp
        # Adjust r(s) such that T_tmp = T
        rs_tmp = self.r_fn(self.ss)
        T_tmp = integrate_phase_rate(rs_tmp)[-1].item()
        self.ratio = T_tmp / float(self.total_duration)

        # r(s)
        self.r = self._r_fn(self.ss)
        # r(s)^-1 = dt/ds(s)
        self.r_inv = 1.0 / self.r

        # derivatives wrt s
        self.dr_ds = tf.vmap(tf.jacrev(self._r_fn))(self.ss)
        self.d2r_ds2 = tf.vmap(tf.jacrev(tf.jacrev(self._r_fn)))(self.ss)

        # time variable
        self.tt = integrate_phase_rate(self.r)

    def _r_fn(self, s: torch.Tensor) -> torch.Tensor:
        """Implements r(s) = ds/dt as a function of s, and corrects it to match the desired duration."""
        return (self.ratio * self.r_fn(s)).to(device=self.device, dtype=self.dtype)

    @abc.abstractmethod
    def r_fn(self, s: torch.Tensor) -> torch.Tensor:
        """Implements r(s) = ds/dt as a function of s. Accepts tensor s (vector or scalar)."""
        raise NotImplementedError

    def phi_s(self, s: torch.Tensor) -> torch.Tensor:
        r"""Evaluate ``t = \phi(s)`` from the sampled phase-time mapping."""
        return linear_interpolate(s, self.ss, self.tt)

    def phi_inv_t(self, t: torch.Tensor) -> torch.Tensor:
        r"""Evaluate ``s = \phi^{-1}(t)`` from the sampled mapping."""
        return linear_interpolate(t, self.tt, self.ss)


class PhaseTimeLinear(PhaseTime):
    r"""Linear phase-time mapping.
    Phase and time evolving linearly with t = phi(s) = s * T, with T being the total duration.
    """

    def r_fn(self, s: torch.Tensor) -> torch.Tensor:
        # r(s) = ds/dt = 1 / T  (works for scalar or vector s)
        return torch.ones_like(s, device=self.device, dtype=self.dtype) / float(self.total_duration)

    def phi_s(self, s: torch.Tensor) -> torch.Tensor:
        return s * float(self.total_duration)

    def phi_inv_t(self, t: torch.Tensor) -> torch.Tensor:
        return t / float(self.total_duration)


class PhaseTimeParabola(PhaseTime):
    r"""Parabola phase-time mapping.
    Prevents the velocity and acceleration changing abruptly at the start and end of the trajectory.
    """

    def __init__(
        self,
        c1: float = -5.0,
        c2: float = 1.0,
        total_duration: float = 5.0,
        num_time_points: int = 248,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ):
        if not math.isfinite(c1) or c1 >= 0.0:
            raise ValueError("c1 must be less than 0")
        if not math.isfinite(c2) or not 0.0 < c2 <= 1.0:
            raise ValueError("c2 must be between 0 and 1")
        self.c1 = float(c1)
        self.c2 = float(c2)
        super().__init__(
            total_duration=total_duration,
            num_time_points=num_time_points,
            device=device,
            dtype=dtype,
        )

    def r_fn(self, s: torch.Tensor) -> torch.Tensor:
        # c1 * s * (s - 1) + 1/(c2*T)
        # works for vector or scalar s
        return (self.c1 * s * (s - 1.0) + 1.0 / (self.c2 * float(self.total_duration))).to(
            device=self.device, dtype=self.dtype
        )


@lru_cache(maxsize=16)
def _timing_basis(degree, controls, samples, device, dtype):
    """Private template only. Public phase objects own independent tensor copies."""
    with torch.inference_mode(False):
        return BsplineBasisClamped(degree, controls, samples, device=device, dtype=dtype)


def _path_inputs(dq, ddq, velocity, acceleration, device, ndim):
    dq = torch.as_tensor(dq, device=device, dtype=torch.float64).detach()
    ddq = torch.as_tensor(ddq, device=device, dtype=torch.float64).detach()
    if dq.ndim != ndim or ddq.shape != dq.shape or dq.numel() == 0:
        raise ValueError("dq_ds and d2q_ds2 must have matching nonempty path shapes")
    if dq.shape[-2] < 2:
        raise ValueError("At least two phase samples are required")
    if not torch.isfinite(dq).all() or not torch.isfinite(ddq).all():
        raise ValueError("dq_ds and d2q_ds2 must contain only finite values")

    def expand_limits(value, name):
        limit = torch.as_tensor(value, dtype=torch.float64, device=device).detach()
        if limit.ndim == 0:
            limit = limit.repeat(dq.shape[-1])
        if limit.shape != (dq.shape[-1],) or not torch.isfinite(limit).all() or (limit <= 0).any():
            raise ValueError(f"{name} must be positive and scalar or have shape ({dq.shape[-1]},)")
        return limit

    return dq, ddq, expand_limits(velocity, "velocity_limits"), expand_limits(acceleration, "acceleration_limits")


class PhaseTimeBspline(PhaseTime):
    r"""Positive B-spline representation of the phase rate ``r(s) = ds/dt``.

    Unlike the fixed-duration phase classes, the duration here is determined by

    .. math:: T = \int_0^1 \frac{1}{r(s)}\,ds.

    Consequently, changing these control points changes only the time
    parameterization of a separately represented spatial path.
    """

    _rate_power = 1

    def __init__(
        self,
        control_points: torch.Tensor,
        degree: int = 3,
        num_time_points: int = 512,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        min_rate: float = 1e-6,
    ):
        control_points = torch.as_tensor(control_points)
        if control_points.ndim != 1:
            raise ValueError(f"control_points must be one-dimensional, got shape {tuple(control_points.shape)}")
        if not isinstance(num_time_points, int) or num_time_points < 2:
            raise ValueError("num_time_points must be at least 2")
        if not math.isfinite(min_rate) or min_rate <= 0.0:
            raise ValueError("min_rate must be positive")
        if dtype is None:
            dtype = control_points.dtype if control_points.is_floating_point() else torch.float32

        self.device = device or control_points.device
        self.dtype = dtype
        self.num_time_points = int(num_time_points)
        self.min_rate = float(min_rate)
        self.ratio = 1.0
        self.bspline_basis = deepcopy(
            _timing_basis(degree, control_points.numel(), self.num_time_points, torch.device(self.device), self.dtype)
        )
        self.ss = self.bspline_basis.ss
        self.ds = 1.0 / float(self.num_time_points - 1)
        self.set_control_points(control_points)

    @property
    def degree(self) -> int:
        return self.bspline_basis.degree

    @property
    def num_control_points(self) -> int:
        return self.bspline_basis.num_control_points

    def set_control_points(self, control_points: torch.Tensor) -> None:
        """Set positive rate control points and refresh the sampled phase mapping."""
        control_points = torch.as_tensor(control_points, device=self.device, dtype=self.dtype)
        if control_points.shape != (self.num_control_points,):
            raise ValueError(
                f"Expected {self.num_control_points} control points, got shape {tuple(control_points.shape)}"
            )
        minimum = self.min_rate**self._rate_power
        if not bool(torch.all(torch.isfinite(control_points))) or bool(torch.any(control_points < minimum)):
            raise ValueError(f"All control points must be finite and at least {minimum}")

        self.control_points = control_points
        self._sample_rate()
        self.r_inv = 1.0 / self.r
        self.tt = integrate_phase_rate(self.r)
        self.total_duration = float(self.tt[-1].detach().cpu())

    def _sample_rate(self) -> None:
        self.r = self.bspline_basis.evaluate(self.control_points)
        self.dr_ds = self.bspline_basis.evaluate(self.control_points, derivative_order=1)
        self.d2r_ds2 = self.bspline_basis.evaluate(self.control_points, derivative_order=2)

    def r_fn(self, s: torch.Tensor) -> torch.Tensor:
        """Evaluate ``r(s)`` at scalar or tensor phase values."""
        return self.bspline_basis.evaluate_at(s, self.control_points)

    @classmethod
    def optimize_for_path(
        cls,
        dq_ds: torch.Tensor,
        d2q_ds2: torch.Tensor,
        velocity_limits: torch.Tensor | float,
        acceleration_limits: torch.Tensor | float,
        *,
        degree: int = 3,
        num_control_points: int = 8,
        initial_control_points: Optional[torch.Tensor] = None,
        min_rate: float = 1e-5,
        max_iterations: int = 500,
        constraint_tolerance: float = 1e-6,
        solver: str = "slsqp",
    ) -> PhaseTimeOptimizationResult:
        r"""Minimize traversal time for a fixed sampled path.

        Only the timing coefficients change. Supply initial_control_points
        in the class's native units (rate or squared rate). min_rate always
        bounds ds/dt. Limits apply only at the supplied uniform phase samples.
        Squared rates also support ipax, clarabel and moreau. The conic
        backends initialize internally and do not accept initial_control_points.
        """
        if solver != "slsqp" and (cls._rate_power != 2 or solver not in ("ipax", "clarabel", "moreau")):
            raise ValueError(f"Unsupported solver {solver!r} for {cls.__name__}")
        if solver in ("moreau", "clarabel") and initial_control_points is not None:
            raise ValueError("Conic solvers do not accept initial_control_points")
        source = torch.as_tensor(dq_ds)
        device = source.device if solver == "moreau" and source.is_cuda else torch.device("cpu")
        dq_ds, d2q_ds2, velocity_limits, acceleration_limits = _path_inputs(
            dq_ds, d2q_ds2, velocity_limits, acceleration_limits, device, 2
        )
        num_phase_points = dq_ds.shape[0]
        basis = cls._optimization_basis(
            num_phase_points, degree, num_control_points, min_rate, max_iterations, constraint_tolerance
        )
        minimum = min_rate**cls._rate_power
        output = source if cls._rate_power == 2 and source.is_floating_point() else dq_ds
        if solver in ("moreau", "clarabel"):
            controls, statuses = solve_conic(
                basis,
                dq_ds[None],
                d2q_ds2[None],
                velocity_limits,
                acceleration_limits,
                minimum,
                solver,
                max_iterations,
                constraint_tolerance,
            )
            coefficients, status = controls[0], statuses[0]
        else:
            dq_ds_np = dq_ds.numpy()
            d2q_ds2_np = d2q_ds2.numpy()
            v_limit = velocity_limits.numpy()
            a_limit = acceleration_limits.numpy()

            if initial_control_points is None:
                candidates = []
                moving = np.abs(dq_ds_np) > 1e-12
                curved = np.abs(d2q_ds2_np) > 1e-12
                if moving.any():
                    candidates.append(
                        np.min(np.broadcast_to(v_limit, dq_ds_np.shape)[moving] / np.abs(dq_ds_np[moving]))
                    )
                if curved.any():
                    candidates.append(
                        np.min(np.sqrt(np.broadcast_to(a_limit, d2q_ds2_np.shape)[curved] / np.abs(d2q_ds2_np[curved])))
                    )
                feasible_rate = min(candidates) if candidates else 1.0
                initial = np.full(
                    num_control_points, max(min_rate, 0.8 * feasible_rate) ** cls._rate_power, dtype=np.float64
                )
            else:
                initial = torch.as_tensor(initial_control_points, dtype=torch.float64, device="cpu").detach().numpy()
                if initial.shape != (num_control_points,):
                    raise ValueError(f"initial_control_points must have shape ({num_control_points},)")
                if not np.all(np.isfinite(initial)) or np.any(initial < minimum):
                    raise ValueError(f"initial_control_points must be at least {minimum}")

            result = cls._solve(
                basis,
                dq_ds_np,
                d2q_ds2_np,
                v_limit,
                a_limit,
                initial,
                minimum,
                max_iterations,
                constraint_tolerance,
                solver,
            )
            coefficients = torch.from_numpy(result.x)
            status = result.success, result.message, result.nit
        return cls._result(
            coefficients,
            status,
            output,
            dq_ds,
            d2q_ds2,
            velocity_limits,
            acceleration_limits,
            degree,
            min_rate,
            constraint_tolerance,
        )

    @staticmethod
    def _optimization_basis(samples, degree, num_control_points, min_rate, max_iterations, constraint_tolerance):
        if not isinstance(degree, int) or degree < 0:
            raise ValueError("degree must be a non-negative integer")
        if not isinstance(num_control_points, int) or num_control_points < degree + 1:
            raise ValueError("num_control_points must be at least degree + 1")
        if not math.isfinite(min_rate) or min_rate <= 0.0:
            raise ValueError("min_rate must be positive")
        if not isinstance(max_iterations, int) or max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        if not math.isfinite(constraint_tolerance) or constraint_tolerance <= 0.0:
            raise ValueError("constraint_tolerance must be positive")

        return _timing_basis(degree, num_control_points, samples, torch.device("cpu"), torch.float64)

    @classmethod
    def _result(
        cls,
        controls,
        status,
        output,
        dq_ds,
        d2q_ds2,
        velocity_limits,
        acceleration_limits,
        degree,
        min_rate,
        constraint_tolerance,
    ):
        success, message, iterations = status
        optimized = cls(
            controls,
            degree=degree,
            num_time_points=dq_ds.shape[0],
            device=output.device,
            dtype=output.dtype,
            min_rate=min_rate,
        )
        rate = optimized.r[:, None].to(dq_ds)
        velocity = phase_to_time_velocity(dq_ds, rate)
        acceleration = phase_to_time_acceleration(dq_ds, d2q_ds2, rate, optimized.dr_ds[:, None].to(dq_ds))
        velocity_violation = torch.clamp(torch.abs(velocity) - velocity_limits, min=0.0).max()
        acceleration_violation = torch.clamp(torch.abs(acceleration) - acceleration_limits, min=0.0).max()
        max_velocity_violation = float(velocity_violation)
        max_acceleration_violation = float(acceleration_violation)
        feasible = max(max_velocity_violation, max_acceleration_violation) <= 10.0 * constraint_tolerance

        return PhaseTimeOptimizationResult(
            phase_time=optimized,
            success=bool(success and feasible),
            message=str(message) if feasible else f"{message} (sampled limits violated)",
            num_iterations=int(iterations),
            max_velocity_violation=max_velocity_violation,
            max_acceleration_violation=max_acceleration_violation,
        )

    @staticmethod
    def _solve(basis, dq_ds_np, d2q_ds2_np, v_limit, a_limit, initial, min_rate, max_iterations, tolerance, solver):
        ds = 1.0 / (basis.num_phase_points - 1)

        def duration(control_points: np.ndarray) -> float:
            rate = basis.evaluate(torch.from_numpy(control_points)).numpy()
            return float(np.sum(0.5 * (1.0 / rate[:-1] + 1.0 / rate[1:])) * ds)

        def margins(control_points: np.ndarray) -> np.ndarray:
            control_points_tensor = torch.from_numpy(control_points)
            rate = basis.evaluate(control_points_tensor).numpy()
            rate_derivative = basis.evaluate(control_points_tensor, derivative_order=1).numpy()
            velocity = phase_to_time_velocity(dq_ds_np, rate[:, None])
            acceleration = phase_to_time_acceleration(
                dq_ds_np,
                d2q_ds2_np,
                rate[:, None],
                rate_derivative[:, None],
            )
            velocity_margin = v_limit[None, :] ** 2 - velocity**2
            acceleration_margin = a_limit[None, :] ** 2 - acceleration**2
            return np.concatenate([velocity_margin.ravel(), acceleration_margin.ravel()])

        return minimize(
            duration,
            initial,
            method="SLSQP",
            bounds=[(min_rate, None)] * initial.size,
            constraints={"type": "ineq", "fun": margins},
            options={"maxiter": max_iterations, "ftol": tolerance, "disp": False},
        )


def _squared_duration(w: np.ndarray, B: np.ndarray, weights: np.ndarray) -> tuple[float, np.ndarray]:
    """Trapezoidal duration and gradient with respect to squared-rate coefficients."""
    x = B @ w
    terms = weights / np.sqrt(x)
    return float(terms.sum()), -0.5 * (B.T @ (terms / x))


def _squared_constraints(B, dB, dq, ddq, v_limit, a_limit):
    """Return linear constraints whose matrices are their constant Jacobians."""
    # Normalize each bound to one and avoid division by zero at stationary samples.
    velocity = (dq / v_limit)[:, :, None] ** 2 * B[:, None, :]
    acceleration = (ddq[:, :, None] * B[:, None, :] + 0.5 * dq[:, :, None] * dB[:, None, :]) / a_limit[None, :, None]
    return [
        LinearConstraint(velocity.reshape(-1, B.shape[1]), -np.inf, 1.0),
        LinearConstraint(acceleration.reshape(-1, B.shape[1]), -1.0, 1.0),
    ]


class PhaseTimeSquaredBspline(PhaseTimeBspline):
    """Positive squared phase rate x(s) = B(s) @ w, following arXiv:2611.06913, III-C.

    Control points are squared speeds bounded below by min_rate**2.
    The sampled rate and its phase derivatives retain the PhaseTime interface.
    Optimization returns the floating dtype and device of dq_ds.
    """

    _rate_power = 2

    def _sample_rate(self) -> None:
        self.x = self.bspline_basis.evaluate(self.control_points)
        self.dx_ds = self.bspline_basis.evaluate(self.control_points, derivative_order=1)
        self.d2x_ds2 = self.bspline_basis.evaluate(self.control_points, derivative_order=2)
        self.r = self.x.sqrt()
        self.d2s_dt2 = 0.5 * self.dx_ds
        self.dr_ds = self.d2s_dt2 / self.r
        self.d2r_ds2 = (0.5 * self.d2x_ds2 - self.dr_ds.square()) / self.r

    def r_fn(self, s: torch.Tensor) -> torch.Tensor:
        return super().r_fn(s).sqrt()

    @classmethod
    def optimize_for_paths(
        cls,
        dq_ds,
        d2q_ds2,
        velocity_limits,
        acceleration_limits,
        *,
        degree=3,
        num_control_points=8,
        min_rate=1e-5,
        max_iterations=500,
        constraint_tolerance=1e-6,
    ) -> list[PhaseTimeOptimizationResult]:
        """Solve (batch, samples, dof) paths together with Moreau and shared limits."""
        source = torch.as_tensor(dq_ds)
        device = source.device if source.is_cuda else torch.device("cpu")
        dq, ddq, v, a = _path_inputs(dq_ds, d2q_ds2, velocity_limits, acceleration_limits, device, 3)
        basis = cls._optimization_basis(
            dq.shape[1], degree, num_control_points, min_rate, max_iterations, constraint_tolerance
        )
        controls, statuses = solve_conic(
            basis, dq, ddq, v, a, min_rate**2, "moreau", max_iterations, constraint_tolerance
        )
        output = source if source.is_floating_point() else dq
        return [
            cls._result(w, status, output, d, dd, v, a, degree, min_rate, constraint_tolerance)
            for w, status, d, dd in zip(controls, statuses, dq, ddq, strict=True)
        ]

    @staticmethod
    def _solve(basis, dq, ddq, v_limit, a_limit, initial, minimum, max_iterations, tolerance, solver):
        B = basis.B.numpy()
        weights = np.full(len(B), 1.0 / (len(B) - 1))
        weights[[0, -1]] *= 0.5
        # Optimize w / scale so even very slow paths have order-one variables.
        # The objective in these units differs only by a constant factor.
        inverse_scale = max(np.max((dq / v_limit) ** 2), np.max(np.abs(ddq / a_limit)))
        if inverse_scale == 0:
            raise ValueError("A stationary path has no finite optimal phase rate")
        scale = max(minimum, 1.0 / inverse_scale)
        constraints = _squared_constraints(scale * B, scale * basis.dB_ds.numpy(), dq, ddq, v_limit, a_limit)
        if solver == "ipax":
            result = solve_ipax(B, weights, constraints, initial / scale, minimum / scale, max_iterations, tolerance)
        else:
            result = minimize(
                _squared_duration,
                initial / scale,
                args=(B, weights),
                jac=True,
                method="SLSQP",
                bounds=[(minimum / scale, None)] * initial.size,
                constraints=constraints,
                options={"maxiter": max_iterations, "ftol": tolerance},
            )
        result.x = np.maximum(result.x * scale, minimum)
        return result


class PhaseTimeExponentialDecay(PhaseTime):
    r"""Exponential-decay phase with no offset (a = 0), decay_rate k fixed.

    Base (unscaled) profile:
        r0(s) = exp(-k * s)

    The PhaseTime base class computes:
        ratio = T_tmp / total_duration
    and _r_fn returns ratio * r0(s). Therefore phi(s) and phi_inv_t account
    for that scaling (phi(s) = (1/ratio) * I(s) where I(s) is the integral
    of 1/r0).
    """

    def __init__(
        self,
        decay_rate: float = 3.0,
        total_duration: float = 5.0,
        num_time_points: int = 248,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ):
        """
        decay_rate: fixed k >= 0 (no solver).
        """
        if not math.isfinite(decay_rate) or decay_rate < 0.0:
            raise ValueError("decay_rate must be non-negative")
        self.k = float(decay_rate)
        super().__init__(
            total_duration=total_duration,
            num_time_points=num_time_points,
            device=device,
            dtype=dtype,
        )

    def r_fn(self, s: torch.Tensor) -> torch.Tensor:
        """r0(s) = exp(-k s). Works for vector or scalar s."""
        return torch.exp(-self.k * s)

    def phi_s(self, s: torch.Tensor) -> torch.Tensor:
        """t = phi(s) = (1/ratio) * I(s), where I(s) = ∫_0^s 1/r0(u) du.

        For a=0: I(s) = ∫_0^s e^{k u} du = (e^{k s} - 1)/k  (k != 0),
        or I(s) = s when k == 0.
        """

        if self.k == 0.0:
            return s / float(self.ratio)
        base = torch.expm1(self.k * s) / self.k
        return base / float(self.ratio)

    def phi_inv_t(self, t: torch.Tensor) -> torch.Tensor:
        """s = phi^{-1}(t).
        Let t_scaled = ratio * t = I(s).
        For k != 0: I(s) = (e^{k s} - 1)/k  => s = (1/k) * ln(1 + k * t_scaled).
        For k == 0: I(s) = s => s = t_scaled.
        """

        t_scaled = float(self.ratio) * t  # this equals I(s)
        if self.k == 0.0:
            return t_scaled
        return torch.log1p(self.k * t_scaled) / self.k


if __name__ == "__main__":
    # simple smoke tests
    rs = torch.ones(248, dtype=torch.float32) / 5.0
    t = integrate_phase_rate(rs)
    print("t.shape:", t.shape, "t[-1]:", float(t[-1].item()))

    phase_time_linear = PhaseTimeLinear(total_duration=5.0, num_time_points=1024)
    print("Linear: r[0:5]:", phase_time_linear.r[:5].cpu().numpy(), "tt[-1]:", float(phase_time_linear.tt[-1].item()))

    phase_time_parabola = PhaseTimeParabola(total_duration=5.0, num_time_points=1024)
    print(
        "Parabola: r[0:5]:",
        phase_time_parabola.r[:5].cpu().numpy(),
        "tt[-1]:",
        float(phase_time_parabola.tt[-1].item()),
    )

    # Exponential decay smoke test
    phase_time_exp = PhaseTimeExponentialDecay(decay_rate=3.0, total_duration=5.0, num_time_points=1024)
    print(
        "Exponential: r[0:5]:",
        phase_time_exp.r[:5].cpu().numpy(),
        "tt[-1]:",
        float(phase_time_exp.tt[-1].item()),
    )

    # test phi_s/phi_inv_t consistency (few sample points)
    s_samples = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float32)
    t_from_s = phase_time_exp.phi_s(s_samples)
    s_recovered = phase_time_exp.phi_inv_t(t_from_s)
    print("s_samples:", s_samples.numpy())
    print("t_from_s:", t_from_s.detach().cpu().numpy())
    print("s_recovered:", s_recovered.detach().cpu().numpy())
