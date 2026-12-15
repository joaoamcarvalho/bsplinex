import abc
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.func as tf
from scipy.optimize import minimize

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


class PhaseTimeBspline(PhaseTime):
    r"""Positive B-spline representation of the phase rate ``r(s) = ds/dt``.

    Unlike the fixed-duration phase classes, the duration here is determined by

    .. math:: T = \int_0^1 \frac{1}{r(s)}\,ds.

    Consequently, changing these control points changes only the time
    parameterization of a separately represented spatial path.
    """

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
        self.bspline_basis = BsplineBasisClamped(
            degree=degree,
            num_control_points=control_points.numel(),
            num_phase_points=self.num_time_points,
            device=self.device,
            dtype=self.dtype,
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
        if not bool(torch.all(torch.isfinite(control_points))) or bool(torch.any(control_points < self.min_rate)):
            raise ValueError(f"All r(s) control points must be finite and at least min_rate={self.min_rate}")

        self.control_points = control_points
        self.r = self.bspline_basis.evaluate(self.control_points)
        self.r_inv = 1.0 / self.r
        self.dr_ds = self.bspline_basis.evaluate(self.control_points, derivative_order=1)
        self.d2r_ds2 = self.bspline_basis.evaluate(self.control_points, derivative_order=2)
        self.tt = integrate_phase_rate(self.r)
        self.total_duration = float(self.tt[-1].detach().cpu())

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
    ) -> PhaseTimeOptimizationResult:
        r"""Minimize traversal time for a fixed sampled path.

        The path samples ``q(s)`` are not optimization variables. Only the
        control points of ``r(s)`` are changed, subject to sampled constraints

        ``|dq/ds * r| <= velocity_limits`` and
        ``|d2q/ds2 * r^2 + dq/ds * dr/ds * r| <= acceleration_limits``.

        The nonlinear program is solved with SciPy SLSQP. Constraints are
        enforced at the supplied phase samples; increase their number when
        tighter between-sample guarantees are needed.
        """
        dq_ds = torch.as_tensor(dq_ds, dtype=torch.float64, device="cpu").detach()
        d2q_ds2 = torch.as_tensor(d2q_ds2, dtype=torch.float64, device="cpu").detach()
        if dq_ds.ndim != 2 or d2q_ds2.shape != dq_ds.shape:
            raise ValueError("dq_ds and d2q_ds2 must have matching shape (num_phase_points, dof)")
        if dq_ds.shape[0] < 2:
            raise ValueError("At least two phase samples are required")
        if not bool(torch.all(torch.isfinite(dq_ds))) or not bool(torch.all(torch.isfinite(d2q_ds2))):
            raise ValueError("dq_ds and d2q_ds2 must contain only finite values")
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

        num_phase_points, num_dof = dq_ds.shape

        def expand_limits(value: torch.Tensor | float, name: str) -> torch.Tensor:
            limit = torch.as_tensor(value, dtype=torch.float64, device="cpu").detach()
            if limit.ndim == 0:
                limit = limit.repeat(num_dof)
            if limit.shape != (num_dof,) or not bool(torch.all(torch.isfinite(limit))) or bool(torch.any(limit <= 0.0)):
                raise ValueError(f"{name} must be positive and scalar or have shape ({num_dof},)")
            return limit

        velocity_limits = expand_limits(velocity_limits, "velocity_limits")
        acceleration_limits = expand_limits(acceleration_limits, "acceleration_limits")

        basis = BsplineBasisClamped(
            degree=degree,
            num_control_points=num_control_points,
            num_phase_points=num_phase_points,
            dtype=torch.float64,
        )
        dq_ds_np = dq_ds.numpy()
        d2q_ds2_np = d2q_ds2.numpy()
        v_limit = velocity_limits.numpy()
        a_limit = acceleration_limits.numpy()
        ds = 1.0 / float(num_phase_points - 1)

        if initial_control_points is None:
            candidates = []
            moving = np.abs(dq_ds_np) > 1e-12
            curved = np.abs(d2q_ds2_np) > 1e-12
            if moving.any():
                candidates.append(np.min(np.broadcast_to(v_limit, dq_ds_np.shape)[moving] / np.abs(dq_ds_np[moving])))
            if curved.any():
                candidates.append(
                    np.min(np.sqrt(np.broadcast_to(a_limit, d2q_ds2_np.shape)[curved] / np.abs(d2q_ds2_np[curved])))
                )
            feasible_rate = min(candidates) if candidates else 1.0
            initial = np.full(num_control_points, max(min_rate, 0.8 * feasible_rate), dtype=np.float64)
        else:
            initial = torch.as_tensor(initial_control_points, dtype=torch.float64, device="cpu").detach().numpy()
            if initial.shape != (num_control_points,):
                raise ValueError(f"initial_control_points must have shape ({num_control_points},)")
            if not np.all(np.isfinite(initial)) or np.any(initial < min_rate):
                raise ValueError(f"initial_control_points must be at least min_rate={min_rate}")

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

        scipy_result = minimize(
            duration,
            initial,
            method="SLSQP",
            bounds=[(min_rate, None)] * num_control_points,
            constraints={"type": "ineq", "fun": margins},
            options={"maxiter": max_iterations, "ftol": constraint_tolerance, "disp": False},
        )

        optimized = cls(
            torch.from_numpy(scipy_result.x),
            degree=degree,
            num_time_points=num_phase_points,
            dtype=torch.float64,
            min_rate=min_rate,
        )
        velocity = phase_to_time_velocity(dq_ds, optimized.r[:, None])
        acceleration = phase_to_time_acceleration(dq_ds, d2q_ds2, optimized.r[:, None], optimized.dr_ds[:, None])
        velocity_violation = torch.clamp(torch.abs(velocity) - velocity_limits, min=0.0).max()
        acceleration_violation = torch.clamp(torch.abs(acceleration) - acceleration_limits, min=0.0).max()
        max_velocity_violation = float(velocity_violation)
        max_acceleration_violation = float(acceleration_violation)
        feasible = max(max_velocity_violation, max_acceleration_violation) <= 10.0 * constraint_tolerance

        return PhaseTimeOptimizationResult(
            phase_time=optimized,
            success=bool(scipy_result.success and feasible),
            message=str(scipy_result.message),
            num_iterations=int(scipy_result.nit),
            max_velocity_violation=max_velocity_violation,
            max_acceleration_violation=max_acceleration_violation,
        )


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
