"""Linear solvers used to fit B-spline control points."""

from typing import Optional

import torch

from bsplinex.utils import solve_least_squares


def solve_constrained_least_squares(
    data_matrix: torch.Tensor,
    data_targets: torch.Tensor,
    *,
    batch_shape: tuple[int, ...],
    constraint_matrix: Optional[torch.Tensor] = None,
    constraint_targets: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""Solve ``min ||B w - p||²`` with optional equality constraints.

    Equality constraints ``A w = c`` are enforced through null-space
    projection. The matrices are shared across batches while targets may have
    leading batch dimensions.
    """
    batched_data_matrix = data_matrix[(None,) * len(batch_shape) + (...,)]
    if constraint_matrix is None:
        if constraint_targets is not None:
            raise ValueError("constraint_targets require constraint_matrix")
        return solve_least_squares(batched_data_matrix, data_targets)
    if constraint_targets is None:
        raise ValueError("constraint_matrix requires constraint_targets")

    batched_constraint_matrix = constraint_matrix[(None,) * len(batch_shape) + (...,)]
    constrained_solution = solve_least_squares(
        batched_constraint_matrix,
        constraint_targets,
    )
    residual = data_targets - data_matrix @ constrained_solution

    constraint_rank = int(torch.linalg.matrix_rank(constraint_matrix))
    q_full, _ = torch.linalg.qr(constraint_matrix.T, mode="complete")
    null_basis = q_full[:, constraint_rank:]
    if null_basis.shape[-1] == 0:
        return constrained_solution

    correction = solve_least_squares(
        (data_matrix @ null_basis)[(None,) * len(batch_shape) + (...,)],
        residual,
    )
    return constrained_solution + null_basis @ correction
