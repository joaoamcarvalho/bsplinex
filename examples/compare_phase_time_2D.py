"""Compare direct and squared phase rates on the same fitted 2D path."""

from statistics import median
from time import perf_counter

import torch
from matplotlib import pyplot as plt

from bsplinex import PhaseTimeBspline, PhaseTimeSquaredBspline

if __package__:
    from .optimize_phase_time_2D import fit_example_path
else:
    from optimize_phase_time_2D import fit_example_path


def compare(repeats=5):
    bmp, _, velocity_limits, acceleration_limits = fit_example_path()
    path = bmp.get_phase_trajectory()
    methods = {"Rate": PhaseTimeBspline, "Squared rate": PhaseTimeSquaredBspline}
    timings = {name: [] for name in methods}
    results = {}
    # Warm up both optimizers and alternate order. Exclude fitting and plotting.
    for run in range(repeats + 1):
        for name in reversed(methods) if run % 2 else methods:
            start = perf_counter()
            result = methods[name].optimize_for_path(
                path.dq[0], path.ddq[0], velocity_limits, acceleration_limits, degree=3, num_control_points=8
            )
            elapsed = 1000 * (perf_counter() - start)
            if not result.success:
                raise RuntimeError(f"{name} failed: {result.message}")
            if run:
                timings[name].append(elapsed)
            results[name] = result

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    fig.suptitle("Fixed 2D path · cubic timing splines with eight coefficients")
    for color, (name, result) in enumerate(results.items()):
        phase = result.phase_time
        bmp.phase_time = phase
        trajectory = bmp.get_time_trajectory()
        torch.testing.assert_close(trajectory.q, path.q, rtol=0, atol=0)
        runtime = median(timings[name])
        print(f"{name}: {phase.total_duration:.6f} s, {result.num_iterations} iterations, median {runtime:.3f} ms")
        print("Peak |velocity|:", trajectory.dq.abs().amax(dim=1)[0].tolist())
        print("Peak |acceleration|:", trajectory.ddq.abs().amax(dim=1)[0].tolist())
        print("Max violations:", result.max_velocity_violation, result.max_acceleration_violation)
        style = dict(color=f"C{color}", label=name, linestyle="--" if color else "-")
        axes[0, 0].plot(phase.ss, phase.r, **style)
        for col, values in enumerate((trajectory.dq, trajectory.ddq), start=1):
            for row in range(2):
                axes[row, col].plot(phase.tt, values[0, :, row], **style)

    axes[0, 0].set(xlabel="Phase", ylabel="Phase rate (1/s)")
    axes[0, 0].legend()
    for col, (label, limits) in enumerate((("Velocity", velocity_limits), ("Acceleration", acceleration_limits)), 1):
        for row, axis in enumerate("XY"):
            ax = axes[row, col]
            ax.set(xlabel="Time (s)", ylabel=f"{axis} {label.lower()}")
            for sign in (-1, 1):
                ax.axhline(sign * limits[row], color="0.4", linestyle=":")

    slot = axes[1, 0].get_subplotspec()
    axes[1, 0].remove()
    panels = slot.subgridspec(2, 1)
    durations = [result.phase_time.total_duration for result in results.values()]
    runtimes = [median(samples) for samples in timings.values()]
    for panel, values, title in zip(
        (panels[0], panels[1]), (durations, runtimes), ("Duration (s)", f"Median runtime (ms, n={repeats})")
    ):
        ax = fig.add_subplot(panel)
        bars = ax.barh(list(methods), values, color=["C0", "C1"])
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.set(title=title, xlim=(0, max(values) * 1.4), xticks=[])
    return fig


if __name__ == "__main__":
    compare()
    plt.show()
