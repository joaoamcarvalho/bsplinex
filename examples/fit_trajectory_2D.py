from matplotlib import pyplot as plt
from scipy.signal import savgol_filter
import torch
import torch.nn.functional as F

from bsplinex.movement_primitive import BsplineMPRn, TrajectoryRn


if __name__ == "__main__":
    """
    Fit a B-spline to a synthetic trajectory of positions and velocities.
    """
    # Generate synthetic trajectory data
    total_duration = 3.0  # seconds
    freq_sampling = 10  # Hz
    num_sampled_points = int(total_duration * freq_sampling)
    tt_sampling = torch.linspace(0, total_duration, num_sampled_points)
    q_t_data_raw = torch.linspace(0, 1, num_sampled_points)[:, None].repeat(1, 2)
    q_t_data_raw[:, 1] = torch.sin(q_t_data_raw[:, 0] * 2 * torch.pi) * 0.5 + 0.5
    # add some noise to dof
    generator = torch.Generator().manual_seed(0)
    q_t_data_raw[:, 0] += 0.01 * torch.randn(num_sampled_points, generator=generator)
    q_t_data_raw[:, 1] += 0.05 * torch.randn(num_sampled_points, generator=generator)
    q_t_data_raw = torch.from_numpy(savgol_filter(q_t_data_raw.numpy(), window_length=5, polyorder=2, axis=0))
    # Get finite difference velocities
    dq_dt_data_raw = torch.gradient(q_t_data_raw, spacing=(tt_sampling,), dim=(0,))[0]

    # Interpolate to desired number of points
    num_phase_points = 512
    q_t_data = (
        F.interpolate(q_t_data_raw.T.unsqueeze(0), size=num_phase_points, mode="linear", align_corners=True)
        .squeeze(0)
        .T
    )
    dq_dt_data = (
        F.interpolate(dq_dt_data_raw.T.unsqueeze(0), size=num_phase_points, mode="linear", align_corners=True)
        .squeeze(0)
        .T
    )

    traj_data = TrajectoryRn(q=q_t_data[None, ...], dq=dq_dt_data[None, ...])

    # Fit control points to data (position and velocity) in phase space
    # Note that the velocities were estimated via finite differences, and not measured directly.
    # Therefore, using velocities for fitting is mainly acting as a regularizer to get smoother results.
    bmp = BsplineMPRn(degree=5, num_control_points=20, num_phase_points=num_phase_points, total_duration=total_duration)
    # q_initial, q_final, dq_dt_initial, dq_dt_final should be torch tensors (they come from traj_data)
    q_initial = traj_data.q[..., 0, :]
    q_final = traj_data.q[..., -1, :]
    dq_dt_initial = traj_data.dq[..., 0, :]
    dq_dt_final = traj_data.dq[..., -1, :]
    control_points = bmp.fit_to_trajectory(
        trajectory=traj_data,
        q_initial=q_initial,
        q_final=q_final,
        dq_dt_initial=dq_dt_initial,
        dq_dt_final=dq_dt_final,
    )

    # Reconstruction with derivatives explicitly taken with respect to time.
    traj_pred = bmp.get_time_trajectory()

    q_data = traj_data.q[0]
    dq_data = traj_data.dq[0]
    q_pred = traj_pred.q[0]
    dq_pred = traj_pred.dq[0]
    control_points = bmp.control_points[0]
    tt = bmp.phase_time.tt

    mse_position = torch.mean((q_data - q_pred) ** 2)
    mse_velocity = torch.mean((dq_data - dq_pred) ** 2)
    print(f"Reconstruction MSE - Position: {mse_position:.6f}, Velocity: {mse_velocity:.6f}")

    q_initial = q_initial[0]
    q_final = q_final[0]
    dq_dt_initial = dq_dt_initial[0]
    dq_dt_final = dq_dt_final[0]

    # Plot data and fitted B-spline
    # In 2D space
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(q_data[:, 0], q_data[:, 1], label="Trajectory", s=1)
    ax.scatter(control_points[:, 0], control_points[:, 1], color="green", label="Control Points")
    ax.plot(q_pred[:, 0], q_pred[:, 1], color="orange", label="Fitted B-spline")
    ax.quiver(
        q_initial[0],
        q_initial[1],
        dq_dt_initial[0],
        dq_dt_initial[1],
        color="red",
        label="dq_dt initial desired",
        angles="xy",
        scale_units="xy",
        scale=5,
    )
    ax.quiver(
        q_pred[0, 0],
        q_pred[0, 1],
        dq_pred[0, 0],
        dq_pred[0, 1],
        color="blue",
        label="dq_dt initial",
        angles="xy",
        scale_units="xy",
        scale=5,
    )
    ax.quiver(
        q_final[0],
        q_final[1],
        dq_dt_final[0],
        dq_dt_final[1],
        color="red",
        label="dq_dt final desired",
        angles="xy",
        scale_units="xy",
        scale=5,
    )
    ax.quiver(
        q_pred[-1, 0],
        q_pred[-1, 1],
        dq_pred[-1, 0],
        dq_pred[-1, 1],
        color="blue",
        label="dq_dt final",
        angles="xy",
        scale_units="xy",
        scale=5,
    )
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title("2D Trajectory")
    ax.legend()

    # In time
    fig, axs = plt.subplots(figsize=(8, 6), nrows=q_pred.shape[-1], ncols=2)
    for i, ax in enumerate(axs):
        ax[0].scatter(tt[0], q_initial[i], color="red", s=10, label="initial")
        ax[0].scatter(tt[-1], q_final[i], color="red", s=10, label="final")
        ax[0].plot(tt, q_data[:, i], label="data")
        ax[0].plot(tt, q_pred[:, i], label="prediction")
        ax[1].scatter(tt[0], dq_dt_initial[i], color="red", s=10, label="initial")
        ax[1].scatter(tt[-1], dq_dt_final[i], color="red", s=10, label="final")
        ax[1].plot(tt, dq_data[:, i], label="data")
        ax[1].plot(tt, dq_pred[:, i], label="prediction")

        ax[0].set_ylabel(f"d_{i}")

    axs[0, 0].set_title("Position")
    axs[0, 1].set_title("Velocity")
    axs[-1, 0].set_xlabel("t")
    axs[-1, 1].set_xlabel("t")

    plt.show()
