from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import torch

from bsplinex.bspline import BsplineBasisClamped
from bsplinex.fitting import solve_constrained_least_squares
from bsplinex.parameterization import (
    phase_to_time_acceleration,
    phase_to_time_jerk,
    phase_to_time_velocity,
    time_to_phase_acceleration,
    time_to_phase_velocity,
)
from bsplinex.phase_time import PhaseTime, PhaseTimeLinear
from bsplinex.utils import solve_least_squares


def maybe_index(x, idx):
    return None if x is None else x[idx]


def _as_batched_dof_tensor(
    name: str,
    value: torch.Tensor,
    *,
    batch_shape: tuple[int, ...],
    num_dof: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    tensor = torch.as_tensor(value, device=device, dtype=dtype)
    expected_shape = batch_shape + (num_dof,)
    if tensor.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {tuple(tensor.shape)}")
    if not bool(torch.all(torch.isfinite(tensor))):
        raise ValueError(f"{name} must contain only finite values")
    return tensor


@dataclass
class TrajectoryRn:
    """A sampled Euclidean trajectory with an explicit derivative domain.

    ``q`` is independent of the parameterization. The derivative fields are
    interpreted according to ``domain``: ``"phase"`` means
    derivatives with respect to ``s`` and ``"time"`` means derivatives with
    respect to ``t``.
    """

    q: Optional[torch.Tensor] = None
    dq: Optional[torch.Tensor] = None
    ddq: Optional[torch.Tensor] = None
    dddq: Optional[torch.Tensor] = None
    domain: Literal["phase", "time"] = "time"

    def __post_init__(self) -> None:
        if self.domain not in ("phase", "time"):
            raise ValueError("domain must be 'phase' or 'time'")

    def __getitem__(self, idx) -> "TrajectoryRn":
        return TrajectoryRn(
            q=maybe_index(self.q, idx),
            dq=maybe_index(self.dq, idx),
            ddq=maybe_index(self.ddq, idx),
            dddq=maybe_index(self.dddq, idx),
            domain=self.domain,
        )


def create_trajectory_rn(positions: torch.Tensor) -> TrajectoryRn:
    """
    Helper to create a TrajectoryRn from positions.

    Args:
        positions: (*add_dims, Timesteps, D) array of positions.

    Returns:
        TrajectoryRn.
    """
    positions = torch.as_tensor(positions)
    return TrajectoryRn(q=positions)


class BsplineMP:
    """Base class for B-spline movement primitives."""

    def __init__(
        self,
        control_points: Optional[torch.Tensor] = None,
        phase_time: Optional["PhaseTime"] = None,
        phase_time_cls: type["PhaseTime"] = PhaseTimeLinear,
        phase_time_kwargs: Optional[dict] = None,
        *,
        bspline_basis: Optional[BsplineBasisClamped] = None,
        degree: int = 5,
        num_control_points: int = 16,
        num_phase_points: int = 1024,
        total_duration: float = 5.0,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ):
        """Construct a movement primitive from separate path and timing configuration.

        Args:
            control_points: Optional ``(*batch, num_control_points, dof)`` tensor.
            phase_time: Existing phase-time mapping. When supplied,
                ``phase_time_cls`` and ``phase_time_kwargs`` are ignored.
            phase_time_cls: Phase-time class used when ``phase_time`` is absent.
            phase_time_kwargs: Arguments specific to ``phase_time_cls``.
            bspline_basis: Existing clamped basis. When absent, the explicit
                basis parameters are used to construct one.
        """
        self.bspline_basis = bspline_basis or BsplineBasisClamped(
            degree=degree,
            num_control_points=num_control_points,
            num_phase_points=num_phase_points,
            device=device,
            dtype=dtype,
        )

        if phase_time is not None:
            self.phase_time = phase_time
        else:
            phase_time_kwargs = dict(phase_time_kwargs or {})
            reserved = {"total_duration", "num_time_points", "device", "dtype"}.intersection(phase_time_kwargs)
            if reserved:
                names = ", ".join(sorted(reserved))
                raise ValueError(f"Pass shared phase-time arguments directly, not through phase_time_kwargs: {names}")
            self.phase_time = phase_time_cls(
                total_duration=total_duration,
                num_time_points=self.bspline_basis.num_phase_points,
                device=self.bspline_basis.device,
                dtype=self.bspline_basis.dtype,
                **phase_time_kwargs,
            )

        if self.phase_time.num_time_points != self.bspline_basis.num_phase_points:
            raise ValueError(
                "phase_time and bspline_basis must use the same number of samples: "
                f"{self.phase_time.num_time_points} != {self.bspline_basis.num_phase_points}"
            )
        if self.phase_time.device != self.bspline_basis.device or self.phase_time.dtype != self.bspline_basis.dtype:
            raise ValueError("phase_time and bspline_basis must use the same device and dtype")

        self.control_points = None
        self.pad_size = 0
        self.boundary_derivatives_set = False
        self.batch_shape = None
        if control_points is not None:
            self.set_control_points(control_points)

    @property
    def degree(self) -> int:
        return self.bspline_basis.degree

    @property
    def num_control_points(self) -> int:
        return self.bspline_basis.num_control_points

    @property
    def _tensor_options(self) -> dict:
        return {"device": self.bspline_basis.device, "dtype": self.bspline_basis.dtype}

    def set_control_points(self, control_points: torch.Tensor) -> None:
        """
        Args:
          control_points: [*add_dim, number of control points, degree of freedom]
        """
        control_points = torch.as_tensor(
            control_points,
            device=self.bspline_basis.device,
            dtype=self.bspline_basis.dtype,
        )
        if control_points.ndim < 3:
            raise ValueError(
                "control_points must have shape (*batch, num_control_points, dof) with at least one batch dimension"
            )
        if control_points.shape[-2] != self.num_control_points:
            raise ValueError(
                f"Expected {self.num_control_points} control points, got shape {tuple(control_points.shape)}"
            )
        if not bool(torch.all(torch.isfinite(control_points))):
            raise ValueError("control_points must contain only finite values")

        self.control_points = control_points
        self.batch_shape = control_points.shape[:-2]  # Now we expect everything to have this batch shape
        self.boundary_derivatives_set = False

    def set_boundary_derivatives_to_zero(self, up_to_order: Optional[int] = 2) -> None:
        # Repeat control points to set the initial and final derivatives up to given order to zero
        # By default, this sets initial and final velocities/accelerations/... to zero
        if self.control_points is None:
            raise ValueError("control_points must be set before applying boundary derivatives")

        # Assert that up_to_order is valid
        if up_to_order is None:
            up_to_order = self.degree
        if not 1 <= up_to_order <= self.degree:
            raise ValueError(f"up_to_order={up_to_order} must be in [1, {self.degree}]")

        if not self.boundary_derivatives_set:
            self.pad_size = up_to_order

            def pad_array(cp: torch.Tensor) -> torch.Tensor:
                # cp shape: (*add_dim, num_ctrl, dim)
                head = cp[..., :1, :]
                tail = cp[..., -1:, :]
                front_pad = head.repeat_interleave(self.pad_size, dim=-2)
                back_pad = tail.repeat_interleave(self.pad_size, dim=-2)
                middle = cp[..., 1:-1, :].clone()
                return torch.cat([head, front_pad, middle, back_pad, tail], dim=-2)

            self.control_points = pad_array(self.control_points)
            num_control_points = self.control_points.shape[-2]

            # Don't compute basis again if it is already set for num_control_points
            if num_control_points != self.num_control_points:
                self.bspline_basis.get_basis_functions(num_control_points)

            self.boundary_derivatives_set = True

    def _get_closest_time_index(self, t: torch.Tensor) -> torch.LongTensor:
        """
        Get the index of the closest time point in the phase time to each value in t.
        t: tensor of shape [*add_dim]
        returns: LongTensor of shape [*add_dim] with the closest indices
        """
        t = torch.as_tensor(t, device=self.phase_time.device, dtype=self.phase_time.dtype)
        if not bool(torch.all(torch.isfinite(t))):
            raise ValueError("t must contain only finite values")
        if not bool(torch.all((t >= 0.0) & (t <= self.phase_time.total_duration))):
            raise ValueError(f"t values outside [0, {self.phase_time.total_duration}]")

        # phase_time.tt has shape [T] (time grid)
        tt = self.phase_time.tt  # [T]

        # Add extra dims at the end of t so broadcast works
        # t shape: [...], tt shape: [T] → expands to [..., T]
        diffs = torch.abs(tt - t.unsqueeze(-1))

        # get indices of the minimum distance along the time axis
        idx = torch.argmin(diffs, dim=-1)  # shape: same as t

        return idx.long()

    def _apply_boundary_derivatives_vector(
        self,
        control_points: torch.Tensor,
        dq_dt_initial: Optional[torch.Tensor],
        dq_dt_final: Optional[torch.Tensor],
        d2q_dt2_initial: Optional[torch.Tensor],
        d2q_dt2_final: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Enforce boundary velocity and acceleration conditions on vector-valued control points.

        - control_points: [*add_dim, num_ctrl, dof]
        - dq_dt_*:        [*add_dim, dof]
        - d2q_dt2_*:      [*add_dim, dof]
        """
        dim = control_points.shape[-1]
        batch_shape = self.batch_shape

        def default_like(name, x):
            if x is None:
                return torch.zeros(batch_shape + (dim,), dtype=control_points.dtype, device=control_points.device)
            return _as_batched_dof_tensor(
                name,
                x,
                batch_shape=batch_shape,
                num_dof=dim,
                device=control_points.device,
                dtype=control_points.dtype,
            )

        # Defaults to zeros if not provided
        dq_dt_initial = default_like("dq_dt_initial", dq_dt_initial)
        dq_dt_final = default_like("dq_dt_final", dq_dt_final)
        d2q_dt2_initial = default_like("d2q_dt2_initial", d2q_dt2_initial)
        d2q_dt2_final = default_like("d2q_dt2_final", d2q_dt2_final)

        # Phase rate r(s) = ds/dt and its phase derivative.
        ds_dt_initial = self.phase_time.r[0]
        ds_dt_final = self.phase_time.r[-1]
        dr_ds_initial = self.phase_time.dr_ds[0]
        dr_ds_final = self.phase_time.dr_ds[-1]

        # Basis values at boundaries
        dB0 = self.bspline_basis.dB_ds[0, 0]
        dBT = self.bspline_basis.dB_ds[-1, -1]

        d2B00 = self.bspline_basis.d2B_ds2[0, 0]
        d2B01 = self.bspline_basis.d2B_ds2[0, 1]
        d2B02 = self.bspline_basis.d2B_ds2[0, 2]

        d2BTT = self.bspline_basis.d2B_ds2[-1, -1]
        d2BTm1 = self.bspline_basis.d2B_ds2[-1, -2]
        d2BTm2 = self.bspline_basis.d2B_ds2[-1, -3]

        # Velocities in phase
        dq_ds_initial = time_to_phase_velocity(dq_dt_initial, ds_dt_initial)
        dq_ds_final = time_to_phase_velocity(dq_dt_final, ds_dt_final)

        # We must not do in-place ops that break autograd; create a copy
        cp = control_points.clone()

        # Set first derivative constraints (indices 1 and -2)
        cp[..., 1, :] = cp[..., 0, :] - dq_ds_initial / dB0
        cp[..., -2, :] = cp[..., -1, :] - dq_ds_final / dBT

        # Convert d2q/dt2 to d2q/ds2 using d2s/dt2 = dr/ds * ds/dt.
        d2q_ds2_initial = time_to_phase_acceleration(dq_dt_initial, d2q_dt2_initial, ds_dt_initial, dr_ds_initial)
        d2q_ds2_final = time_to_phase_acceleration(dq_dt_final, d2q_dt2_final, ds_dt_final, dr_ds_final)

        # Set second derivative constraints (indices 2 and -3)
        cp[..., 2, :] = (d2q_ds2_initial - d2B00 * cp[..., 0, :] - d2B01 * cp[..., 1, :]) / d2B02
        cp[..., -3, :] = (d2q_ds2_final - d2BTT * cp[..., -1, :] - d2BTm1 * cp[..., -2, :]) / d2BTm2

        return cp


class BsplineMPRn(BsplineMP):
    """B-spline movement primitive in Euclidean space."""

    @property
    def num_dof(self) -> int:
        if self.control_points is None:
            raise ValueError("control_points have not been set")
        # [*add_dim, num_ctrl, dof]
        return self.control_points.shape[-1]

    def set_boundary_conditions(
        self,
        q_initial: Optional[torch.Tensor] = None,
        q_final: Optional[torch.Tensor] = None,
        dq_dt_initial: Optional[torch.Tensor] = None,
        dq_dt_final: Optional[torch.Tensor] = None,
        d2q_dt2_initial: Optional[torch.Tensor] = None,
        d2q_dt2_final: Optional[torch.Tensor] = None,
    ):
        """Sets boundary conditions for the B-spline movement primitive.
        Defaults derivatives to zero if not specified.
        - q_*:        [*add_dim, dof] in time units
        - dq_dt_*:    [*add_dim, dof] in time units
        - d2q_dt2_*:  [*add_dim, dof] in time units

        """
        if self.control_points is None:
            raise ValueError("control_points must be set before applying boundary conditions")

        def prepare(name: str, value: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if value is None:
                return None
            return _as_batched_dof_tensor(
                name,
                value,
                batch_shape=self.batch_shape,
                num_dof=self.num_dof,
                device=self.control_points.device,
                dtype=self.control_points.dtype,
            )

        q_initial = prepare("q_initial", q_initial)
        q_final = prepare("q_final", q_final)

        # Set initial and final positions
        if q_initial is not None:
            cp = self.control_points.clone()
            cp[..., 0, :] = q_initial
            self.control_points = cp
        if q_final is not None:
            cp = self.control_points.clone()
            cp[..., -1, :] = q_final
            self.control_points = cp

        # Shared helper for velocity and acceleration boundary conditions
        updated = self._apply_boundary_derivatives_vector(
            self.control_points, dq_dt_initial, dq_dt_final, d2q_dt2_initial, d2q_dt2_final
        )
        self.control_points = updated

    def fit_to_trajectory(
        self,
        trajectory: TrajectoryRn,
        q_initial: Optional[torch.Tensor] = None,
        q_final: Optional[torch.Tensor] = None,
        dq_dt_initial: Optional[torch.Tensor] = None,
        dq_dt_final: Optional[torch.Tensor] = None,
        d2q_dt2_initial: Optional[torch.Tensor] = None,
        d2q_dt2_final: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Fit control points to time-parameterized trajectory data.

        The ``dq`` and ``ddq`` fields must be derivatives with respect to
        time. They are converted to phase derivatives before fitting the
        B-spline path. Position-only data is independent of the derivative
        domain.

        min_w ||B_data w - p_data||^2
        s.t. A w = c
        where:
        - w: control points to optimize
        - B_data: basis functions evaluated at data points (positions, velocities, accelerations)
        - p_data: trajectory data (positions, velocities, accelerations)
        - A: basis functions evaluated at boundary points
        - c: boundary constraint values (positions, velocities, accelerations) in phase space

        We solve this using a constrained least squares approach with the method of null space projection.
        """
        has_derivatives = any(value is not None for value in (trajectory.dq, trajectory.ddq, trajectory.dddq))
        if trajectory.domain != "time" and has_derivatives:
            raise ValueError("fit_to_trajectory expects trajectory derivatives with respect to time")
        if trajectory.dddq is not None:
            raise ValueError("fit_to_trajectory does not support third-derivative observations")

        data_rows = []
        data_rhs = []

        q = None if trajectory.q is None else torch.as_tensor(trajectory.q, **self._tensor_options)
        dq_dt = None if trajectory.dq is None else torch.as_tensor(trajectory.dq, **self._tensor_options)
        d2q_dt2 = None if trajectory.ddq is None else torch.as_tensor(trajectory.ddq, **self._tensor_options)
        provided = [value for value in (q, dq_dt, d2q_dt2) if value is not None]
        if not provided:
            raise ValueError("At least one of trajectory.q, trajectory.dq, or trajectory.ddq must be provided")

        reference_shape = provided[0].shape
        if len(reference_shape) < 3:
            raise ValueError("Trajectory tensors must have shape (*batch, num_phase_points, dof)")
        if reference_shape[-2] != self.bspline_basis.num_phase_points:
            raise ValueError(
                f"Expected {self.bspline_basis.num_phase_points} trajectory samples, got {reference_shape[-2]}"
            )
        if any(value.shape != reference_shape for value in provided[1:]):
            raise ValueError("All provided trajectory tensors must have the same shape")
        if any(not bool(torch.all(torch.isfinite(value))) for value in provided):
            raise ValueError("Trajectory tensors must contain only finite values")

        trajectory_batch_shape = reference_shape[:-2]
        if self.batch_shape is None:
            self.batch_shape = trajectory_batch_shape
        elif self.batch_shape != trajectory_batch_shape:
            raise ValueError(
                f"Trajectory batch shape {trajectory_batch_shape} does not match existing batch shape {self.batch_shape}"
            )
        batch_shape = self.batch_shape

        if q is not None:
            data_rows.append(self.bspline_basis.B)
            data_rhs.append(q)

        if dq_dt is not None:
            dq_ds = time_to_phase_velocity(dq_dt, self.phase_time.r[:, None])
            data_rows.append(self.bspline_basis.dB_ds)
            data_rhs.append(dq_ds)

        if d2q_dt2 is not None:
            if dq_dt is None:
                raise ValueError("trajectory.dq must be provided when supplying trajectory.ddq.")
            d2q_ds2 = time_to_phase_acceleration(
                dq_dt,
                d2q_dt2,
                self.phase_time.r[:, None],
                self.phase_time.dr_ds[:, None],
            )
            data_rows.append(self.bspline_basis.d2B_ds2)
            data_rhs.append(d2q_ds2)

        B_data = torch.cat(data_rows, dim=0)  # shape (M, n_ctrl)
        p_data = torch.cat(
            data_rhs, dim=-2
        )  # shape (*add_dim, M,  dof) Concatenate along timestep dimension , i.e [*add_dim, timesteps, dof]

        constraint_rows = []
        constraint_targets = []

        def prepare_constraint(name: str, value: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if value is None:
                return None
            return _as_batched_dof_tensor(
                name,
                value,
                batch_shape=batch_shape,
                num_dof=reference_shape[-1],
                **self._tensor_options,
            )

        q_initial = prepare_constraint("q_initial", q_initial)
        q_final = prepare_constraint("q_final", q_final)
        dq_dt_initial = prepare_constraint("dq_dt_initial", dq_dt_initial)
        dq_dt_final = prepare_constraint("dq_dt_final", dq_dt_final)
        d2q_dt2_initial = prepare_constraint("d2q_dt2_initial", d2q_dt2_initial)
        d2q_dt2_final = prepare_constraint("d2q_dt2_final", d2q_dt2_final)

        # Constraints are defined in phase space
        def add_constraint(row, target):
            constraint_rows.append(row)
            constraint_targets.append(target)

        r0 = self.phase_time.r[0]
        rT = self.phase_time.r[-1]
        dr0 = self.phase_time.dr_ds[0]
        drT = self.phase_time.dr_ds[-1]

        if q_initial is not None:
            add_constraint(self.bspline_basis.B[0], q_initial)
        if q_final is not None:
            add_constraint(self.bspline_basis.B[-1], q_final)

        if dq_dt_initial is not None:
            add_constraint(self.bspline_basis.dB_ds[0], time_to_phase_velocity(dq_dt_initial, r0))
        if dq_dt_final is not None:
            add_constraint(self.bspline_basis.dB_ds[-1], time_to_phase_velocity(dq_dt_final, rT))

        if d2q_dt2_initial is not None:
            if dq_dt_initial is None:
                raise ValueError("dq_dt_initial is required when specifying d2q_dt2_initial")
            d2q_ds2_initial = time_to_phase_acceleration(dq_dt_initial, d2q_dt2_initial, r0, dr0)
            add_constraint(self.bspline_basis.d2B_ds2[0], d2q_ds2_initial)

        if d2q_dt2_final is not None:
            if dq_dt_final is None:
                raise ValueError("dq_dt_final is required when specifying d2q_dt2_final")
            d2q_ds2_final = time_to_phase_acceleration(dq_dt_final, d2q_dt2_final, rT, drT)
            add_constraint(self.bspline_basis.d2B_ds2[-1], d2q_ds2_final)

        if constraint_rows:
            constraint_matrix = torch.stack(constraint_rows, dim=0)  # (k, n_ctrl) k: constraints
            constraint_targets_matrix = torch.stack(constraint_targets, dim=0)  # (k, *add_dim, dof)
            permutation = (*range(1, len(batch_shape) + 1), 0, len(batch_shape) + 1)
            constraint_targets_matrix = constraint_targets_matrix.permute(permutation)
        else:
            constraint_matrix = None
            constraint_targets_matrix = None

        control_points = solve_constrained_least_squares(
            B_data,
            p_data,
            batch_shape=batch_shape,
            constraint_matrix=constraint_matrix,
            constraint_targets=constraint_targets_matrix,
        )

        self.set_control_points(control_points)  # [*add_dim, n_ctrl, dof]
        return control_points

    def set_constraint_at_time(
        self,
        t: torch.Tensor,
        q: Optional[torch.Tensor],
        dq_dt: Optional[torch.Tensor] = None,
        d2q_dt2: Optional[torch.Tensor] = None,
        control_points: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Find the closest (in L2-norm) control points such that the B-spline
        trajectory satisfies position/velocity/acceleration constraints at time t.

        min_w ||w - w0||^2
        s.t. A w = c
        w0: current control points
        A: basis functions evaluated at phase s(t)
        c: constraint values (position/velocity/acceleration -> [*add_dim, dof])
        """
        if control_points is None:
            control_points = self.control_points
        if control_points is None:
            raise ValueError("control_points must be provided or set before applying constraints")
        if q is None and dq_dt is None and d2q_dt2 is None:
            raise ValueError("At least one position, velocity, or acceleration constraint is required")
        if d2q_dt2 is not None and dq_dt is None:
            raise ValueError("dq_dt must be provided when d2q_dt2 is constrained")

        idx: torch.LongTensor = self._get_closest_time_index(t)  # shape [*add_dim]
        batch_shape = self.batch_shape if self.batch_shape is not None else tuple(idx.shape)
        if tuple(idx.shape) != batch_shape:
            raise ValueError(f"t must have batch shape {batch_shape}, got {tuple(idx.shape)}")

        def prepare_constraint(name: str, value: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if value is None:
                return None
            return _as_batched_dof_tensor(
                name,
                value,
                batch_shape=batch_shape,
                num_dof=control_points.shape[-1],
                device=control_points.device,
                dtype=control_points.dtype,
            )

        q = prepare_constraint("q", q)
        dq_dt = prepare_constraint("dq_dt", dq_dt)
        d2q_dt2 = prepare_constraint("d2q_dt2", d2q_dt2)

        rows = []
        rhs = []

        # for allowing correct broadcasting
        r = self.phase_time.r[idx].unsqueeze(-1)  # [*add_dim, 1]
        dr_ds = self.phase_time.dr_ds[idx].unsqueeze(-1)  # [*add_dim, 1]

        # Position constraint
        if q is not None:
            rows.append(self.bspline_basis.B[idx])
            rhs.append(q)

        # Velocity constraint
        if dq_dt is not None:
            rows.append(self.bspline_basis.dB_ds[idx])
            dq_ds = time_to_phase_velocity(dq_dt, r)
            rhs.append(dq_ds)

        # Acceleration constraint
        if d2q_dt2 is not None:
            rows.append(self.bspline_basis.d2B_ds2[idx])
            d2q_ds2 = time_to_phase_acceleration(dq_dt, d2q_dt2, r, dr_ds)
            rhs.append(d2q_ds2)

        # Basis matrix A and constraints vector c
        A = torch.stack(rows, dim=0)  # [ k, *add_dim, n_ctrl] k contraints
        c = torch.stack(rhs, dim=0)  # [k, *add_dim, dof]

        perm = list(range(1, 1 + len(batch_shape))) + [0, -1]
        A = A.permute(*perm)  # shape (*add_dim, k, n_ctrl)
        c = c.permute(*perm)  # shape (*add_dim, k, dof)

        # Compute correction
        clamped_size = self.pad_size + 1
        A_sub = A[..., :, clamped_size:-clamped_size]  # (*batch_shape, k, n_ctrl_unclamped)
        cp_sub = control_points[..., clamped_size:-clamped_size, :]  # (*batch_shape, n_ctrl_unclamped, dof)

        Aw0 = A_sub @ cp_sub  # Exclude clamped control points: shape [*add_dim, k, dof]
        delta = c - Aw0

        # Minimal-norm solution of A * correction = delta
        correction = solve_least_squares(A_sub, delta)  # [*add_dim, n_ctrl_unclamped, dof]

        # Update control points safely
        cp_new = control_points.clone()
        cp_new[..., clamped_size:-clamped_size, :] = cp_new[..., clamped_size:-clamped_size, :] + correction
        self.control_points = cp_new
        return self.control_points

    def get_phase_trajectory(self, control_points: Optional[torch.Tensor] = None) -> TrajectoryRn:
        """Evaluate position and its derivatives with respect to phase ``s``."""
        if control_points is None:
            control_points = self.control_points
        if control_points is None:
            raise ValueError("control_points must be provided or set before evaluating a trajectory")
        return TrajectoryRn(
            q=self.bspline_basis.evaluate(control_points),
            dq=self.bspline_basis.evaluate(control_points, derivative_order=1),
            ddq=self.bspline_basis.evaluate(control_points, derivative_order=2),
            dddq=self.bspline_basis.evaluate(control_points, derivative_order=3),
            domain="phase",
        )

    def get_time_trajectory(self, control_points: Optional[torch.Tensor] = None) -> TrajectoryRn:
        r"""Evaluate position and its derivatives with respect to time ``t``.

        The phase rate is ``r(s) = ds/dt``. The conversion uses the chain
        rule, including all terms through the third time derivative.
        """
        phase = self.get_phase_trajectory(control_points)
        phase_rate = self.phase_time.r[..., None]
        dphase_rate_ds = self.phase_time.dr_ds[..., None]

        return TrajectoryRn(
            q=phase.q,
            dq=phase_to_time_velocity(phase.dq, phase_rate),
            ddq=phase_to_time_acceleration(phase.dq, phase.ddq, phase_rate, dphase_rate_ds),
            dddq=phase_to_time_jerk(
                phase.dq,
                phase.ddq,
                phase.dddq,
                phase_rate,
                dphase_rate_ds,
                self.phase_time.d2r_ds2[..., None],
            ),
            domain="time",
        )

    def get_trajectory(self, control_points: Optional[torch.Tensor] = None, in_phase: bool = False) -> TrajectoryRn:
        """Evaluate a trajectory.

        This compatibility method defaults to time derivatives. Prefer
        :meth:`get_time_trajectory` or :meth:`get_phase_trajectory` in new
        code so the derivative domain is explicit at the call site.
        """
        if in_phase:
            return self.get_phase_trajectory(control_points)
        return self.get_time_trajectory(control_points)


if __name__ == "__main__":
    bmp = BsplineMPRn(degree=4, num_control_points=12, num_phase_points=512, total_duration=7.0)
    control_points = torch.repeat_interleave(torch.linspace(0, 1, bmp.num_control_points)[:, None], repeats=2, dim=-1)
    # small noise
    control_points = control_points.clone()
    control_points[1:-1] = control_points[1:-1] + 0.025 * torch.randn_like(control_points[1:-1])
    control_points = control_points[None, ...]  # Now, BsplineMP always expects at least one batch dimension
    bmp.set_control_points(control_points)
    bmp.set_boundary_derivatives_to_zero()
    bmp.set_boundary_conditions(q_initial=control_points[..., 0, :], q_final=control_points[..., -1, :])
    trajectory = bmp.get_time_trajectory()
    print("Trajectory q shape:", trajectory.q.shape)
