"""Fit a fixed 2D path, then optimize its squared phase rate with a B-spline."""

from matplotlib import pyplot as plt
from scipy.signal import savgol_filter
import torch
import torch.nn.functional as F

from bsplinex.movement_primitive import BsplineMPRn, TrajectoryRn
from bsplinex.phase_time import PhaseTimeSquaredBspline


def fit_example_path():
    """Create the shared, deterministic path and per-axis limits for timing examples."""
    # Keep the spatial samples fixed when changing the initial traversal time.
    original_duration = 10.0
    num_sampled_points = 30
    q_data_raw = torch.linspace(0, 1, num_sampled_points, dtype=torch.float64)[:, None].repeat(1, 2)
    q_data_raw[:, 1] = torch.sin(q_data_raw[:, 0] * 2 * torch.pi) * 0.5 + 0.5

    generator = torch.Generator().manual_seed(0)
    q_data_raw[:, 0] += 0.01 * torch.randn(num_sampled_points, generator=generator, dtype=torch.float64)
    q_data_raw[:, 1] += 0.05 * torch.randn(num_sampled_points, generator=generator, dtype=torch.float64)
    q_data_raw = torch.from_numpy(savgol_filter(q_data_raw.numpy(), window_length=5, polyorder=2, axis=0))

    # Fit the geometry q(s) once. No timing information is used in this fit.
    num_phase_points = 512
    q_data = (
        F.interpolate(q_data_raw.T.unsqueeze(0), size=num_phase_points, mode="linear", align_corners=True).squeeze(0).T
    )
    bmp = BsplineMPRn(
        degree=5,
        num_control_points=20,
        num_phase_points=num_phase_points,
        total_duration=original_duration,
        dtype=q_data.dtype,
    )
    bmp.fit_to_trajectory(
        trajectory=TrajectoryRn(q=q_data[None, ...]),
        q_initial=q_data[None, 0, :],
        q_final=q_data[None, -1, :],
    )

    velocity_limits = torch.tensor([0.25, 0.50], dtype=q_data.dtype)
    acceleration_limits = torch.tensor([5.00, 5.00], dtype=q_data.dtype)
    return bmp, q_data, velocity_limits, acceleration_limits


if __name__ == "__main__":
    bmp, q_data, velocity_limits, acceleration_limits = fit_example_path()
    original_phase = bmp.phase_time
    original_duration = original_phase.total_duration
    original = bmp.get_time_trajectory()
    # Freeze this spatial path. Its phase derivatives are data for the timing
    # problem, not optimization variables.
    path = bmp.get_phase_trajectory()
    fixed_positions = path.q.detach().clone()
    dq_ds = path.dq[0]
    d2q_ds2 = path.ddq[0]

    # The spline coefficients represent squared phase rates, so start at (1/T)².
    num_timing_controls = 8
    optimization = PhaseTimeSquaredBspline.optimize_for_path(
        dq_ds=dq_ds,
        d2q_ds2=d2q_ds2,
        velocity_limits=velocity_limits,
        acceleration_limits=acceleration_limits,
        degree=3,
        num_control_points=num_timing_controls,
        initial_control_points=q_data.new_full((num_timing_controls,), (1.0 / original_duration) ** 2),
    )
    if not optimization.success:
        raise RuntimeError(f"Timing optimization failed: {optimization.message}")

    # Reuse the exact same configuration control points with the optimized timing.
    bmp.phase_time = optimization.phase_time
    trajectory = bmp.get_time_trajectory()
    torch.testing.assert_close(trajectory.q, fixed_positions, rtol=0.0, atol=0.0)

    q = trajectory.q[0]
    dq = trajectory.dq[0]
    ddq = trajectory.ddq[0]
    tt = bmp.phase_time.tt

    saved = original_duration - bmp.phase_time.total_duration
    print(f"Original duration:         {original_duration:.3f} s")
    print(f"Optimized duration:        {bmp.phase_time.total_duration:.3f} s")
    print(f"Time saved:                {saved:.3f} s ({saved / original_duration:.1%})")
    print(f"SLSQP iterations:          {optimization.num_iterations}")
    print(f"Maximum velocity:          {torch.abs(dq).amax(dim=0).tolist()}")
    print(f"Maximum acceleration:      {torch.abs(ddq).amax(dim=0).tolist()}")
    print(f"Maximum position change:   {torch.max(torch.abs(trajectory.q - fixed_positions)).item():.1e}")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(q_data[:, 0], q_data[:, 1], label="Position samples", s=4)
    ax.scatter(
        bmp.control_points[0, :, 0],
        bmp.control_points[0, :, 1],
        color="green",
        label="Spatial control points",
    )
    ax.plot(q[:, 0], q[:, 1], color="orange", label="Fixed fitted path")
    ax.set(xlabel="X", ylabel="Y", title="Geometry is unchanged by timing optimization")
    ax.legend()

    baseline = dict(color="C1", linestyle="--", label=f"Original ({original_duration:.3f} s)")
    optimized = dict(color="C0", label=f"Optimized ({bmp.phase_time.total_duration:.3f} s)")
    fig, axs = plt.subplots(nrows=3, ncols=2, figsize=(10, 8), sharex=True)
    for dof in range(q.shape[-1]):
        for row, (before, after) in enumerate(((original.q, q), (original.dq, dq), (original.ddq, ddq))):
            axs[row, dof].plot(original_phase.tt, before[0, :, dof], **baseline)
            axs[row, dof].plot(tt, after[:, dof], **optimized)
        for row, limits in enumerate((velocity_limits, acceleration_limits), start=1):
            for sign in (-1, 1):
                axs[row, dof].axhline(sign * limits[dof], color="red", linestyle=":")
        axs[0, dof].set_title(f"Coordinate {dof}")
        axs[2, dof].set_xlabel("t [s]")
    axs[0, 0].set_ylabel("q")
    axs[1, 0].set_ylabel("dq/dt")
    axs[2, 0].set_ylabel("d2q/dt2")
    fig.suptitle(f"Squared phase rate optimization · {saved / original_duration:.1%} shorter traversal")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    fig, axs = plt.subplots(ncols=2, figsize=(10, 4))
    axs[0].plot(original_phase.ss, original_phase.r, **baseline)
    axs[0].plot(bmp.phase_time.ss, bmp.phase_time.r, **optimized)
    axs[0].set(xlabel="s", ylabel="r(s) = ds/dt", title="Phase rate")
    axs[0].legend()
    axs[1].plot(original_phase.ss, original_phase.tt, **baseline)
    axs[1].plot(bmp.phase_time.ss, tt, **optimized)
    axs[1].set(xlabel="s", ylabel="t [s]", title="Integrated phase-to-time map")
    fig.tight_layout()

    plt.show()
