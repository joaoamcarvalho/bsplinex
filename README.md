# BSplineX

B-spline basis functions and movement primitives in Rn, implemented in PyTorch.

## Installation

Install [Pixi](https://pixi.sh) first if needed:

```bash
curl -fsSL https://pixi.sh/install.sh | bash
```

From the repository root:

```bash
pixi install
pixi run pre-commit-install
pixi run verify
```

On a Linux x86-64 host with an NVIDIA GPU and a CUDA 13-compatible driver, use
the Linux-only `gpu` environment instead:

```bash
pixi install -e gpu
pixi run -e gpu verify-gpu
```

The GPU install uses the PyTorch CUDA 13.0 wheels. It is not selected by the
default install.

Run the tests with `pixi run test`.

## Usage

The spatial path `q(s)` describes positions as phase `s` advances from 0 to 1.
The phase rate `r(s) = ds/dt` determines how quickly the trajectory moves along the path.
You can [optimize timing on a fixed path](#optimizing-timing-on-a-fixed-path) without changing its spatial control points.

Primes denote derivatives with respect to phase.
The chain rule gives the time derivatives of position.

```text
dq/dt   = q' r
d²q/dt² = q'' r² + q' r' r
```

Use the explicit trajectory methods to select the derivative domain:

```python
import torch

from bsplinex import BsplineMPRn

bmp = BsplineMPRn(
    degree=3,
    num_control_points=8,
    num_phase_points=256,
    total_duration=2.0,
)

# Movement primitives use at least one batch dimension:
# (*batch, num_control_points, degrees_of_freedom).
control_points = torch.rand(1, 8, 2)
bmp.set_control_points(control_points)

phase_trajectory = bmp.get_phase_trajectory()
time_trajectory = bmp.get_time_trajectory()

assert phase_trajectory.domain == "phase"  # dq means dq/ds
assert time_trajectory.domain == "time"    # dq means dq/dt
```

### Configuring timing

For a prescribed duration, select a timing class with `phase_time_cls` and pass its settings through `phase_time_kwargs`.
The default is `PhaseTimeLinear`.

```python
from bsplinex import BsplineMPRn, PhaseTimeExponentialDecay

bmp = BsplineMPRn(
    degree=4,
    num_control_points=12,
    num_phase_points=512,
    total_duration=3.0,
    phase_time_cls=PhaseTimeExponentialDecay,
    phase_time_kwargs={"decay_rate": 3.0},
)
```

Pass an existing timing object through `phase_time`, including a B-spline timing model returned by an optimizer.
Its sample count, device, and dtype must match the spatial basis.

```python
from bsplinex import BsplineBasisClamped, BsplineMPRn, PhaseTimeLinear

basis = BsplineBasisClamped(
    degree=3,
    num_control_points=8,
    num_phase_points=256,
    dtype=torch.float64,
)
phase_time = PhaseTimeLinear(
    total_duration=2.0,
    num_time_points=256,
    dtype=torch.float64,
)
bmp = BsplineMPRn(bspline_basis=basis, phase_time=phase_time)
```

### Fitting observations

`fit_to_trajectory` accepts position, velocity, and acceleration samples.
Derivative observations must be with respect to time:

```python
from bsplinex import TrajectoryRn

observations = TrajectoryRn(
    q=positions,
    dq=velocities,
    ddq=accelerations,
    domain="time",
)
control_points = bmp.fit_to_trajectory(observations)
```

See the [examples](./examples) folder for boundary constraints, trajectory
fitting, plotting, and B-spline phase-time optimization.

### Optimizing timing on a fixed path

Both timing models minimize traversal time along a fixed path subject to per-coordinate velocity and acceleration limits.
The optimized rate determines the duration.

| Timing model | Spline coefficients represent | Acceleration constraints | SLSQP derivatives |
| --- | --- | --- | --- |
| `PhaseTimeBspline` | Phase rate `r(s) = B(s) @ w` | Nonlinear | Finite differences |
| `PhaseTimeSquaredBspline` | Squared phase rate `x(s) = B(s) @ w` | Linear | Analytical gradient and constant constraint Jacobians |

The squared model follows [Section III-C of cuRoboV2-Fast](https://arxiv.org/pdf/2611.06913#page=4).
Positive coefficients keep the phase rate positive throughout the path.

```text
ds/dt   = sqrt(x)
d²s/dt² = x' / 2
dq/dt   = q' sqrt(x)
d²q/dt² = q'' x + q' x' / 2
```

Squaring the velocity bound gives `(q')² x <= v_max²`.
This bound and the two acceleration bounds are linear in the coefficients because both `x` and `x'` are linear in `w`.
The objective integrates `1/sqrt(x)` over phase using the same trapezoidal rule as the time map.
The resulting sampled problem is convex.

#### Retiming a 2D path

This example uses four spatial control points and eight timing coefficients.

```python
import torch

from bsplinex import BsplineMPRn, PhaseTimeSquaredBspline

points = torch.tensor(
    [[[0.0, 0.0], [0.2, 0.8], [0.7, -0.5], [1.0, 0.3]]],
    dtype=torch.float64,
)
bmp = BsplineMPRn(
    control_points=points,
    degree=3,
    num_control_points=4,
    num_phase_points=256,
    dtype=points.dtype,
)
path = bmp.get_phase_trajectory()
result = PhaseTimeSquaredBspline.optimize_for_path(
    dq_ds=path.dq[0],
    d2q_ds2=path.ddq[0],
    velocity_limits=points.new_tensor([0.25, 0.5]),
    acceleration_limits=5.0,
    degree=3,
    num_control_points=8,
)
if not result.success:
    raise RuntimeError(result.message)

bmp.phase_time = result.phase_time
trajectory = bmp.get_time_trajectory()
assert torch.equal(trajectory.q, path.q)
print(f"Duration: {bmp.phase_time.total_duration:.3f} s")
```

- Supply phase derivatives for one path with shape `(num_phase_points, dof)`.
- Each limit accepts a positive scalar or a vector of shape `(dof,)`.
- `min_rate` bounds `ds/dt` in both models.
  For the squared model, supply `initial_control_points` in squared-rate units with a minimum of `min_rate**2`.
- Both optimizers default to SciPy SLSQP on the CPU in `float64`.
  The squared model returns tensors on the device and in the floating dtype of `dq_ds`.
  The direct-rate optimizer returns CPU `float64` tensors.

Limits apply at the supplied uniform phase samples and may be exceeded between them.
Neither optimizer enforces torque or jerk limits.

#### Choosing a squared-rate solver

Pass `solver` to `PhaseTimeSquaredBspline.optimize_for_path` to select a backend.
The direct-rate model supports only `"slsqp"`.

| Solver | Formulation | Execution | Python extra |
| --- | --- | --- | --- |
| `"slsqp"` (default) | [SciPy SLSQP](https://github.com/scipy/scipy) with a nonlinear objective and linear constraints | CPU | Included |
| `"ipax"` | [IPAX](https://github.com/wahln/ipax) with the exact objective Hessian | CPU | `bsplinex[ipax]` |
| `"clarabel"` | [Clarabel](https://github.com/oxfordcontrol/Clarabel.rs) through [CVXPY](https://github.com/cvxpy/cvxpy) | CPU | `bsplinex[clarabel]` |
| `"moreau"` | [Moreau](https://github.com/moreau-project/moreau) through [CVXPYlayers](https://github.com/cvxpy/cvxpylayers) | CPU or CUDA, including batches | `bsplinex[moreau]` |

Clarabel and Moreau introduce one variable `t` per sample and enforce `x^(1/3) t^(2/3) >= 1` with a power cone.
Minimizing the trapezoidal sum of `t` gives the same objective as integrating `1/sqrt(x)`.
These solvers initialize internally, so omit `initial_control_points`.
SLSQP and IPAX accept explicit starting coefficients.

Use the optional `solvers` environment to run the [solver benchmark](./examples/benchmark_phase_time_solvers.py).

```bash
pixi run -e solvers python examples/benchmark_phase_time_solvers.py --repeats 7 --batch-size 4
```

The benchmark reports median elapsed time after warm-up, including validation and construction of each returned timing model.
The first call builds the timing basis and, for the conic solvers, compiles the model.
Repeated calls reuse those structures.

#### Retiming a batch with Moreau

Pass derivatives with shape `(batch, samples, dof)` and shared per-coordinate limits to `optimize_for_paths`.
The following example uses the path above and a second path scaled by a factor of two.

```python
results = PhaseTimeSquaredBspline.optimize_for_paths(
    torch.cat([path.dq, 2 * path.dq]),
    torch.cat([path.ddq, 2 * path.ddq]),
    velocity_limits=points.new_tensor([0.25, 0.5]),
    acceleration_limits=5.0,
)
for result in results:
    if not result.success:
        raise RuntimeError(result.message)
    print(result.phase_time.total_duration)
```

The method returns one result per input path, in order.
Optimization detaches the inputs and does not propagate gradients through the solver.
For a Linux CUDA 13 system, use CUDA tensors and the `gpu-solvers` environment.

```bash
pixi run -e gpu-solvers python examples/benchmark_phase_time_solvers.py --device cuda
```

#### Comparing the timing models

Run the [comparison example](./examples/compare_phase_time_2D.py) from the repository root.

```bash
pixi run python examples/compare_phase_time_2D.py
```

The example fits the same path as the [squared-rate example](./examples/optimize_phase_time_2D.py) and checks that both models preserve every sampled position.
It plots phase rate, velocity, acceleration, traversal duration, and median optimization runtime across five runs after warm-up.

With 512 phase samples and eight cubic spline coefficients per model, a reference run gave 6.314 s for the direct rate and 6.488 s for the squared rate.
The square root of a cubic spline generally is not a cubic spline, so the two models can produce different traversal times even with the same number of coefficients.
