"""Fit a fixed 2D path, then optimize only its B-spline time scaling."""

from matplotlib import pyplot as plt
from scipy.signal import savgol_filter
import torch
import torch.nn.functional as F

from bsplinax.movement_primitive import BsplineMPRn, TrajectoryRn
from bsplinax.phase_time import PhaseTimeBspline


if __name__ == "__main__":
    # Generate the same synthetic set of positions as the original fitting example.
    original_duration = 3.0
    sampling_frequency = 10
    num_sampled_points = int(original_duration * sampling_frequency)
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

    # Freeze this spatial path. Its phase derivatives are data for the timing
    # problem, not optimization variables.
    path = bmp.get_phase_trajectory()
    fixed_positions = path.q.detach().clone()
    dq_ds = path.dq[0]
    d2q_ds2 = path.ddq[0]

    velocity_limits = torch.tensor([0.25, 0.50], dtype=q_data.dtype)
    acceleration_limits = torch.tensor([5.00, 5.00], dtype=q_data.dtype)
    optimization = PhaseTimeBspline.optimize_for_path(
        dq_ds=dq_ds,
        d2q_ds2=d2q_ds2,
        velocity_limits=velocity_limits,
        acceleration_limits=acceleration_limits,
        degree=3,
        num_control_points=8,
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

    print(f"Original nominal duration: {original_duration:.3f} s")
    print(f"Optimized duration:        {bmp.phase_time.total_duration:.3f} s")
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

    fig, axs = plt.subplots(nrows=3, ncols=2, figsize=(10, 8), sharex=True)
    for dof in range(q.shape[-1]):
        axs[0, dof].plot(tt, q[:, dof])
        axs[1, dof].plot(tt, dq[:, dof])
        axs[1, dof].axhline(velocity_limits[dof], color="red", linestyle="--")
        axs[1, dof].axhline(-velocity_limits[dof], color="red", linestyle="--")
        axs[2, dof].plot(tt, ddq[:, dof])
        axs[2, dof].axhline(acceleration_limits[dof], color="red", linestyle="--")
        axs[2, dof].axhline(-acceleration_limits[dof], color="red", linestyle="--")
        axs[0, dof].set_title(f"Coordinate {dof}")
        axs[2, dof].set_xlabel("t [s]")
    axs[0, 0].set_ylabel("q")
    axs[1, 0].set_ylabel("dq/dt")
    axs[2, 0].set_ylabel("d2q/dt2")
    fig.suptitle("Shortest-time B-spline phase scaling with sampled limits")
    fig.tight_layout()

    fig, axs = plt.subplots(ncols=2, figsize=(10, 4))
    axs[0].plot(bmp.phase_time.ss, bmp.phase_time.r)
    axs[0].scatter(
        torch.linspace(0, 1, bmp.phase_time.num_control_points),
        bmp.phase_time.control_points,
        color="orange",
        label="control points",
    )
    axs[0].set(xlabel="s", ylabel="r(s) = ds/dt", title="Optimized phase rate")
    axs[0].legend()
    axs[1].plot(bmp.phase_time.ss, tt)
    axs[1].set(xlabel="s", ylabel="t [s]", title="Integrated phase-to-time map")
    fig.tight_layout()

    plt.show()
