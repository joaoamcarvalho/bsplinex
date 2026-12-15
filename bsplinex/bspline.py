from typing import Optional

import torch
import torch.func as tf

torch.set_float32_matmul_precision("high")


def _safe_div(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
    """Return ``num / den``, with zero where ``den`` is zero."""
    denom_safe = torch.where(den == 0.0, torch.ones_like(den), den)
    return (num / denom_safe) * (den != 0.0).to(num.dtype)


def bspline_basis_at_s(
    s: torch.Tensor, knots: torch.Tensor, degree: int, *, _extend_right_endpoint: bool = False
) -> torch.Tensor:
    """Compute B-spline basis values on the half-open knot domain.

    Args:
        s (float): The phase parameter.
        knots (torch.Tensor): The knot vector.
        degree (int): The degree of the B-spline.

    Returns:
        torch.Tensor: The B-spline basis values at ``s``. At the final knot,
            the result is zero because knot spans are half-open.

    """
    num_knots = knots.shape[0]
    num_control_points = num_knots - degree - 1
    last_row_len = num_knots - 1

    dtype = knots.dtype
    device = knots.device

    # Degree-zero bases are defined on half-open knot spans. For a sampled
    # trajectory's final row only, select the final non-empty span so the
    # recursion evaluates the polynomial's unique left limit at the last knot.
    u_left = knots[:-1]
    u_right = knots[1:]
    active_spans = (s >= u_left) & (s < u_right)
    if _extend_right_endpoint:
        active_spans = active_spans | ((s == knots[-1]) & (u_right == knots[-1]) & (u_left < u_right))
    B0 = active_spans.to(dtype)

    B_levels = [B0]

    idx = torch.arange(last_row_len, device=device)

    # Cox–de Boor recursion
    for k in range(1, degree + 1):
        L = last_row_len - k

        # Safe indexing
        idx_i = torch.clamp(idx, 0, num_knots - 1)
        idx_ik = torch.clamp(idx + k, 0, num_knots - 1)
        idx_i1 = torch.clamp(idx + 1, 0, num_knots - 1)
        idx_ik1 = torch.clamp(idx + k + 1, 0, num_knots - 1)

        u_i = knots[idx_i]
        u_i_k = knots[idx_ik]
        u_i1 = knots[idx_i1]
        u_i_k1 = knots[idx_ik1]

        B_prev = B_levels[-1]
        Bprev_i = B_prev[torch.clamp(idx, 0, B_prev.shape[0] - 1)]
        Bprev_ip = B_prev[torch.clamp(idx + 1, 0, B_prev.shape[0] - 1)]

        a = _safe_div((s - u_i) * Bprev_i, (u_i_k - u_i))
        b = _safe_div((u_i_k1 - s) * Bprev_ip, (u_i_k1 - u_i1))

        Bk_full = a + b
        Bk = Bk_full * (idx < L)

        B_levels.append(Bk)

    return B_levels[-1][:num_control_points].clone()


class BsplineBasis:
    r"""Abstract base class for B-spline basis function matrices (position, velocity, acceleration, jerk).
    We use an uniformly spaced knot vector u \in [0, 1], adapted if a clamped B-spline is used.
    Given a vector of control points w \in R^{n_b}, the B-spline basis matrices allow for computing paths
    and derivatives for a point in phase space s \in [0, 1].
        p(s) = \sum_{i=0}^{n_b-1} B_i(s) w_i
        dp/ds(s) = \sum_{i=0}^{n_b-1} dB_ds_i(s) w_i
        ...
    Note that in this form dB_ds is not a ``true" B-spline basis, because it does not satisfy the
    partition of unity property, since \sum_{i=0}^{n_b-1} dB_ds_i(s) != 0.
    """

    _DERIVATIVE_MATRIX_NAMES = ("B", "dB_ds", "d2B_ds2", "d3B_ds3")

    def __init__(
        self,
        degree: int = 5,
        num_control_points: int = 16,
        is_clamped: bool = False,
        num_phase_points: int = 1024,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ):
        if not isinstance(degree, int) or degree < 0:
            raise ValueError("degree must be a non-negative integer")
        if not isinstance(num_phase_points, int) or num_phase_points < 2:
            raise ValueError("num_phase_points must be an integer of at least 2")
        if not dtype.is_floating_point:
            raise ValueError("dtype must be a floating-point torch dtype")

        self.degree = degree
        self.is_clamped = is_clamped
        self.type_bspline = "clamped" if is_clamped else "standard"
        self.num_phase_points = num_phase_points
        self.device = device or torch.device("cpu")
        self.dtype = dtype

        self.get_basis_functions(num_control_points)

    def basis_at(self, s: torch.Tensor, derivative_order: int = 0) -> torch.Tensor:
        """Evaluate the basis or one of its derivatives at arbitrary phase values."""
        self._validate_derivative_order(derivative_order)

        s = torch.as_tensor(s, device=self.device, dtype=self.dtype)

        def basis_fn(value: torch.Tensor) -> torch.Tensor:
            return bspline_basis_at_s(
                value,
                self.knots,
                self.degree,
                _extend_right_endpoint=self.is_clamped,
            )

        derivative_fn = basis_fn
        for _ in range(derivative_order):
            derivative_fn = tf.jacrev(derivative_fn)

        values = tf.vmap(derivative_fn)(s.reshape(-1))
        return values.reshape(s.shape + (self.num_control_points,)).clone()

    @classmethod
    def _validate_derivative_order(cls, derivative_order: int) -> None:
        max_order = len(cls._DERIVATIVE_MATRIX_NAMES) - 1
        if not 0 <= derivative_order <= max_order:
            raise ValueError(f"derivative_order must be in [0, {max_order}], got {derivative_order}")

    def _prepare_control_points(self, control_points: torch.Tensor) -> torch.Tensor:
        control_points = torch.as_tensor(control_points, device=self.device, dtype=self.dtype)
        if control_points.ndim == 0:
            raise ValueError("control_points must have at least one dimension")

        control_point_axis = -1 if control_points.ndim == 1 else -2
        if control_points.shape[control_point_axis] != self.num_control_points:
            raise ValueError(
                f"Expected {self.num_control_points} control points, got shape {tuple(control_points.shape)}"
            )
        return control_points

    def _basis_matrix(self, derivative_order: int) -> torch.Tensor:
        self._validate_derivative_order(derivative_order)
        return getattr(self, self._DERIVATIVE_MATRIX_NAMES[derivative_order])

    def evaluate(self, control_points: torch.Tensor, derivative_order: int = 0) -> torch.Tensor:
        """Evaluate a sampled B-spline curve or derivative from its control points."""
        return self._basis_matrix(derivative_order) @ self._prepare_control_points(control_points)

    def evaluate_at(self, s: torch.Tensor, control_points: torch.Tensor, derivative_order: int = 0) -> torch.Tensor:
        """Evaluate a B-spline curve or derivative at arbitrary phase values."""
        control_points = self._prepare_control_points(control_points)
        return self.basis_at(s, derivative_order=derivative_order) @ control_points

    def get_basis_functions(self, num_control_points: int):
        if num_control_points < self.degree + 1:
            raise ValueError(
                f"Got degree={self.degree} and num_control_points={num_control_points}; "
                f"at least {self.degree + 1} control points are required."
            )
        self.num_control_points = num_control_points

        # u = [u_0, ..., u_m], num_knots_intervals := m
        self.num_knots_intervals = self.num_control_points + self.degree
        self.num_knots = self.num_knots_intervals + 1

        # Build knots vector
        if self.is_clamped:
            inner = torch.linspace(0.0, 1.0, num_control_points - self.degree + 1, device=self.device, dtype=self.dtype)
            # For setting boundary conditions, the first and last knot points should be repeated degree+1 times.
            left = inner[0].repeat(self.degree)
            right = inner[-1].repeat(self.degree)
            self.knots = torch.cat([left, inner, right])

        else:
            self.knots = torch.linspace(0, 1, self.num_knots, device=self.device, dtype=self.dtype)

        # The basis itself is defined on [0, 1). We nevertheless include phase 1
        # in the sampled trajectory grid so it aligns with the final time sample;
        # the clamped final row is filled with the polynomial's left limit below.
        self.ss = torch.linspace(0, 1, self.num_phase_points, device=self.device, dtype=self.dtype)

        # Store the basis and its first three derivatives on the phase grid.
        # ``basis_at`` also evaluates the exact one-sided endpoint values for a
        # clamped B-spline.
        self.B = self.basis_at(self.ss)
        self.dB_ds = self.basis_at(self.ss, derivative_order=1)
        self.d2B_ds2 = self.basis_at(self.ss, derivative_order=2)
        self.d3B_ds3 = self.basis_at(self.ss, derivative_order=3)


class BsplineBasisClamped(BsplineBasis):
    def __init__(
        self,
        degree: int = 5,
        num_control_points: int = 16,
        num_phase_points: int = 1024,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__(
            degree=degree,
            num_control_points=num_control_points,
            is_clamped=True,
            num_phase_points=num_phase_points,
            device=device,
            dtype=dtype,
        )


if __name__ == "__main__":
    bspline = BsplineBasis(degree=5, num_control_points=12, num_phase_points=1024)
    bspline = BsplineBasisClamped(degree=3, num_control_points=9, num_phase_points=248)
