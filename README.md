# BSplineX

B-spline basis functions and movement primitives in Rn, implemented in PyTorch.
The Jax version is not yet available.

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

The spatial path is represented as a function of phase, `q(s)`, where
`s` ranges from 0 to 1. Timing is represented separately by the phase rate

```text
r(s) = ds/dt.
```

Consequently, derivatives with respect to phase and time are different:

```text
dq/dt   = dq/ds * r
d²q/dt² = d²q/ds² * r² + dq/ds * dr/ds * r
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

Basis and timing configuration are kept separate. A timing class can be
configured through `phase_time_kwargs`:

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

Existing basis and timing objects can also be injected explicitly. Their
sample count, device, and dtype must match:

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
