"""Measure end-to-end fixed-path solve time, excluding path fitting and plotting."""

import argparse
from statistics import median
from time import perf_counter

import torch

from bsplinex import PhaseTimeSquaredBspline

if __package__:
    from .optimize_phase_time_2D import fit_example_path
else:
    from optimize_phase_time_2D import fit_example_path


def benchmark(repeats=5, batch_size=4, device="cpu"):
    if repeats < 1 or batch_size < 1:
        raise ValueError("repeats and batch_size must be positive")
    bmp, _, v, a = fit_example_path()
    path = bmp.get_phase_trajectory()
    dq, ddq = path.dq[0], path.ddq[0]
    print(f"{len(dq)} samples, 8 cubic coefficients, median of {repeats} calls after warm-up")
    print("Solver        Device  Paths   ms/call   ms/path   Duration(s)   Iter   Max violation")

    def measure(name, inputs, solve):
        samples = []
        for run in range(repeats + 1):
            if inputs.is_cuda:
                torch.cuda.synchronize(inputs.device)
            start = perf_counter()
            results = solve()
            if inputs.is_cuda:
                torch.cuda.synchronize(inputs.device)
            elapsed = (perf_counter() - start) * 1000
            if run:
                samples.append(elapsed)
            for result in results:
                if not result.success:
                    raise RuntimeError(f"{name} failed: {result.message}")
        runtime = median(samples)
        peak = max(max(r.max_velocity_violation, r.max_acceleration_violation) for r in results)
        first = results[0]
        print(
            f"{name:<13} {inputs.device.type:<7} {len(results):5} {runtime:9.3f} {runtime / len(results):9.3f}"
            f" {first.phase_time.total_duration:13.6f} {first.num_iterations:6} {peak:15.2e}"
        )

    for solver in ("slsqp", "ipax", "clarabel", "moreau"):
        target = device if solver == "moreau" else "cpu"
        d, dd = dq.to(target), ddq.to(target)
        measure(solver, d, lambda: [PhaseTimeSquaredBspline.optimize_for_path(d, dd, v, a, solver=solver)])

    # Replicas measure throughput on the identical problem.
    batch = dq.to(device).expand(batch_size, -1, -1)
    curvature = ddq.to(device).expand_as(batch)
    measure("moreau-batch", batch, lambda: PhaseTimeSquaredBspline.optimize_for_paths(batch, curvature, v, a))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="Device for Moreau")
    benchmark(**vars(parser.parse_args()))
