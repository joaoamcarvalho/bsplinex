import matplotlib.pyplot as plt
import torch

from bsplinex.movement_primitive import BsplineMPRn
from bsplinex.phase_time import PhaseTimeExponentialDecay


if __name__ == "__main__":
    bmp = BsplineMPRn(
        degree=4,
        num_control_points=12,
        num_phase_points=512,
        total_duration=3.0,
        phase_time_cls=PhaseTimeExponentialDecay,
        phase_time_kwargs={"decay_rate": 3.0},
    )
    control_points = torch.linspace(0, 1, bmp.num_control_points)[:, None].repeat(1, 3)
    # Add some noise to the inner control points
    generator = torch.Generator().manual_seed(0)
    control_points[1:-1] += 0.05 * torch.randn(control_points[1:-1].shape, generator=generator)
    bmp.set_control_points(control_points[None, ...])
    bmp.set_boundary_derivatives_to_zero()

    # Set boundary conditions
    q_initial = control_points[0][None, ...]
    q_final = control_points[-1][None, ...]
    dq_dt_initial = torch.tensor([[0.1, 0.2, 0.0]])
    dq_dt_final = torch.tensor([[0.1, -0.1, 0.0]])
    d2q_dt2_initial = torch.tensor([[0.0, 0.0, 0.0]])
    d2q_dt2_final = torch.tensor([[0.0, 0.0, 0.0]])
    bmp.set_boundary_conditions(
        q_initial=q_initial,
        q_final=q_final,
        dq_dt_initial=dq_dt_initial,
        dq_dt_final=dq_dt_final,
        d2q_dt2_initial=d2q_dt2_initial,
        d2q_dt2_final=d2q_dt2_final,
    )

    # Set a position constraint at time t=total_duration/2
    q_des = torch.tensor([[0.7, 0.6, 0.2]])
    dq_dt_des = torch.tensor([[0.1, 0.4, 0.0]])
    d2q_dt2_des = torch.tensor([[-1.0, -0.5, 0.0]])
    t_des = torch.tensor([bmp.phase_time.total_duration / 2], dtype=q_des.dtype, device=q_des.device)
    bmp.set_constraint_at_time(t_des, q=q_des, dq_dt=dq_dt_des, d2q_dt2=d2q_dt2_des)

    # Compute trajectories
    traj_t = bmp.get_time_trajectory()
    traj_s = bmp.get_phase_trajectory()

    # remove the additional dummy batch dim
    bmp.control_points = bmp.control_points.squeeze(0)
    traj_t.q = traj_t.q.squeeze(0)
    traj_t.dq = traj_t.dq.squeeze(0)
    traj_t.ddq = traj_t.ddq.squeeze(0)
    traj_t.dddq = traj_t.dddq.squeeze(0)

    traj_s.q = traj_s.q.squeeze(0)
    traj_s.dq = traj_s.dq.squeeze(0)
    traj_s.ddq = traj_s.ddq.squeeze(0)
    traj_s.dddq = traj_s.dddq.squeeze(0)

    q_initial = q_initial.squeeze(0)
    q_final = q_final.squeeze(0)
    dq_dt_initial = dq_dt_initial.squeeze(0)
    dq_dt_final = dq_dt_final.squeeze(0)
    d2q_dt2_initial = d2q_dt2_initial.squeeze(0)
    d2q_dt2_final = d2q_dt2_final.squeeze(0)

    q_des = q_des.squeeze(0)
    dq_dt_des = dq_dt_des.squeeze(0)
    d2q_dt2_des = d2q_dt2_des.squeeze(0)

    t_des = t_des.squeeze().item()

    # Plot trajectories in 3D
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    # Path
    ax.plot3D(traj_t.q[:, 0], traj_t.q[:, 1], traj_t.q[:, 2], label="B-spline path")

    # Control points (use scatter so the marker shows clearly in 3D)
    ax.scatter3D(
        bmp.control_points[:, 0],
        bmp.control_points[:, 1],
        bmp.control_points[:, 2],
        marker="x",
        color="red",
        label="Control points",
    )

    for i in range(bmp.control_points.shape[0]):
        ax.text(
            bmp.control_points[i, 0],
            bmp.control_points[i, 1],
            bmp.control_points[i, 2],
            str(i),
            fontsize=12,
            ha="right",
        )

    # --- 3D quivers (no angles/scale_units/scale) ---
    # Choose how long you want arrows to be in data units:
    arrow_len = 1.0  # tweak to taste
    head_ratio = 0.2  # size of arrow head relative to the arrow

    ax.quiver(
        q_initial[0],
        q_initial[1],
        q_initial[2],
        dq_dt_initial[0],
        dq_dt_initial[1],
        dq_dt_initial[2],
        color="red",
        label="dq_dt initial desired",
        length=arrow_len,
        normalize=False,
        arrow_length_ratio=head_ratio,
    )

    ax.quiver(
        bmp.control_points[0, 0],
        bmp.control_points[0, 1],
        bmp.control_points[0, 2],
        traj_t.dq[0, 0],
        traj_t.dq[0, 1],
        traj_t.dq[0, 2],
        color="blue",
        label="dq_dt initial",
        length=arrow_len,
        normalize=False,
        arrow_length_ratio=head_ratio,
    )

    ax.quiver(
        q_final[0],
        q_final[1],
        q_final[2],
        dq_dt_final[0],
        dq_dt_final[1],
        dq_dt_final[2],
        color="red",
        label="dq_dt final desired",
        length=arrow_len,
        normalize=False,
        arrow_length_ratio=head_ratio,
    )

    ax.quiver(
        bmp.control_points[-1, 0],
        bmp.control_points[-1, 1],
        bmp.control_points[-1, 2],
        traj_t.dq[-1, 0],
        traj_t.dq[-1, 1],
        traj_t.dq[-1, 2],
        color="blue",
        label="dq_dt final",
        length=arrow_len,
        normalize=False,
        arrow_length_ratio=head_ratio,
    )

    ax.legend()
    ax.set_xlabel("d_0")
    ax.set_ylabel("d_1")
    ax.set_zlabel("d_2")
    fig.tight_layout()

    # Plot trajectories in phase space
    fig, axs = plt.subplots(bmp.control_points.shape[-1], 4, figsize=(8, 4))
    ss = bmp.bspline_basis.ss
    for i in range(traj_s.q.shape[-1]):
        # axs[i, 0] = plt.axes(projection='3d')
        axs[i, 0].plot(ss, traj_s.q[:, i], label=f"p_{i}(s)")
        axs[i, 1].plot(ss, traj_s.dq[:, i], label=f"dp_{i}/ds(s)")
        axs[i, 2].plot(ss, traj_s.ddq[:, i], label=f"d2p_{i}/ds2(s)")
        axs[i, 3].plot(ss, traj_s.dddq[:, i], label=f"d3p_{i}/ds3(s)")
    for i in range(axs.shape[-1]):
        axs[0, i].set_title(f"d^{i}p/ds^{i}(s)")
        axs[-1, i].set_xlabel("s")
    for i in range(traj_s.q.shape[-1]):
        axs[i, 0].set_ylabel(f"d_{i}")
    fig.tight_layout()

    # Plot trajectories in time
    fig, axs = plt.subplots(bmp.control_points.shape[-1], 4, figsize=(8, 4))
    tt = bmp.phase_time.tt
    for i in range(bmp.num_dof):
        axs[i, 0].plot(tt, traj_t.q[:, i], label=f"q_{i}(t)")
        axs[i, 1].plot(tt, traj_t.dq[:, i], label=f"dq_{i}/dt(t)")
        axs[i, 2].plot(tt, traj_t.ddq[:, i], label=f"d2q_{i}/dt2(t)")
        axs[i, 3].plot(tt, traj_t.dddq[:, i], label=f"d3q_{i}/dt3(t)")
    # Plot desired boundaries
    for i in range(bmp.num_dof):
        axs[i, 0].scatter([tt[0], tt[-1]], [q_initial[i], q_final[i]], color="red", marker="o")
        axs[i, 1].scatter([tt[0], tt[-1]], [dq_dt_initial[i], dq_dt_final[i]], color="red", marker="o")
        axs[i, 2].scatter([tt[0], tt[-1]], [d2q_dt2_initial[i], d2q_dt2_final[i]], color="red", marker="o")
    for i in range(axs.shape[-1]):
        axs[0, i].set_title(f"d^{i}q/dt^{i}(t)")
        axs[-1, i].set_xlabel("t")
    for i in range(bmp.num_dof):
        axs[i, 0].set_ylabel(f"d_{i}")
    for i in range(traj_s.q.shape[-1]):
        axs[i, 0].scatter(t_des, q_des[i], color="red", marker="x")
        axs[i, 1].scatter(t_des, dq_dt_des[i], color="red", marker="x")
        axs[i, 2].scatter(t_des, d2q_dt2_des[i], color="red", marker="x")
    fig.tight_layout()

    plt.show()
