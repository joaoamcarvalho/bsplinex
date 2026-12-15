import torch

from bsplinex.parameterization import (
    phase_to_time_acceleration,
    phase_to_time_jerk,
    phase_to_time_velocity,
    time_to_phase_acceleration,
    time_to_phase_velocity,
)


def test_velocity_and_acceleration_conversions_round_trip():
    dq_ds = torch.tensor([[0.5, -1.0], [2.0, 0.25]], dtype=torch.float64)
    d2q_ds2 = torch.tensor([[1.5, 0.75], [-0.5, 2.0]], dtype=torch.float64)
    phase_rate = torch.tensor([[0.4], [0.8]], dtype=torch.float64)
    dphase_rate_ds = torch.tensor([[-0.2], [0.3]], dtype=torch.float64)

    dq_dt = phase_to_time_velocity(dq_ds, phase_rate)
    d2q_dt2 = phase_to_time_acceleration(dq_ds, d2q_ds2, phase_rate, dphase_rate_ds)

    torch.testing.assert_close(time_to_phase_velocity(dq_dt, phase_rate), dq_ds)
    torch.testing.assert_close(
        time_to_phase_acceleration(dq_dt, d2q_dt2, phase_rate, dphase_rate_ds),
        d2q_ds2,
    )


def test_phase_to_time_jerk_matches_automatic_differentiation():
    dtype = torch.float64
    phase = torch.tensor(0.4, dtype=dtype)

    def phase_from_time(t):
        return torch.log1p(t)

    def position_from_phase(s):
        return torch.stack((s**3, torch.sin(s)))

    def position_from_time(t):
        return position_from_phase(phase_from_time(t))

    time = torch.expm1(phase)
    dq_ds = torch.func.jacrev(position_from_phase)(phase)
    d2q_ds2 = torch.func.jacrev(torch.func.jacrev(position_from_phase))(phase)
    d3q_ds3 = torch.func.jacrev(torch.func.jacrev(torch.func.jacrev(position_from_phase)))(phase)

    # s(t) = log(1+t), so ds/dt = exp(-s).
    phase_rate = torch.exp(-phase)
    dphase_rate_ds = -phase_rate
    d2phase_rate_ds2 = phase_rate
    expected = torch.func.jacrev(torch.func.jacrev(torch.func.jacrev(position_from_time)))(time)

    actual = phase_to_time_jerk(
        dq_ds,
        d2q_ds2,
        d3q_ds3,
        phase_rate,
        dphase_rate_ds,
        d2phase_rate_ds2,
    )
    torch.testing.assert_close(actual, expected)
