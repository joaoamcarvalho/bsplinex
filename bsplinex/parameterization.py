"""Chain-rule conversions between phase and time derivatives.

The phase rate is always ``phase_rate = ds/dt``. Its derivatives are taken
with respect to phase ``s``. Keeping these formulas here avoids duplicating
and subtly changing them across fitting, constraints, and evaluation.
"""

import torch


def time_to_phase_velocity(dq_dt: torch.Tensor, phase_rate: torch.Tensor) -> torch.Tensor:
    """Convert ``dq/dt`` to ``dq/ds`` for ``phase_rate = ds/dt``."""
    return dq_dt / phase_rate


def time_to_phase_acceleration(
    dq_dt: torch.Tensor,
    d2q_dt2: torch.Tensor,
    phase_rate: torch.Tensor,
    dphase_rate_ds: torch.Tensor,
) -> torch.Tensor:
    """Convert ``d²q/dt²`` to ``d²q/ds²``."""
    dq_ds = time_to_phase_velocity(dq_dt, phase_rate)
    d2s_dt2 = dphase_rate_ds * phase_rate
    return (d2q_dt2 - dq_ds * d2s_dt2) / phase_rate**2


def phase_to_time_velocity(dq_ds: torch.Tensor, phase_rate: torch.Tensor) -> torch.Tensor:
    """Convert ``dq/ds`` to ``dq/dt`` for ``phase_rate = ds/dt``."""
    return dq_ds * phase_rate


def phase_to_time_acceleration(
    dq_ds: torch.Tensor,
    d2q_ds2: torch.Tensor,
    phase_rate: torch.Tensor,
    dphase_rate_ds: torch.Tensor,
) -> torch.Tensor:
    """Convert ``d²q/ds²`` to ``d²q/dt²``."""
    d2s_dt2 = dphase_rate_ds * phase_rate
    return d2q_ds2 * phase_rate**2 + dq_ds * d2s_dt2


def phase_to_time_jerk(
    dq_ds: torch.Tensor,
    d2q_ds2: torch.Tensor,
    d3q_ds3: torch.Tensor,
    phase_rate: torch.Tensor,
    dphase_rate_ds: torch.Tensor,
    d2phase_rate_ds2: torch.Tensor,
) -> torch.Tensor:
    """Convert ``d³q/ds³`` to ``d³q/dt³``."""
    d2s_dt2 = dphase_rate_ds * phase_rate
    d3s_dt3 = d2phase_rate_ds2 * phase_rate**2 + dphase_rate_ds**2 * phase_rate
    return d3q_ds3 * phase_rate**3 + 3.0 * d2q_ds2 * phase_rate * d2s_dt2 + dq_ds * d3s_dt3
