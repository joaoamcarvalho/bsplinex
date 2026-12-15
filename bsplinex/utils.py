import torch


def solve_least_squares(A: torch.Tensor, B: torch.Tensor, rcond=None, driver=None) -> torch.Tensor:
    """Return a finite least-squares solution of ``A @ x = B``.

    The requested ``rcond`` and ``driver`` are honored. If the primary solve
    fails or produces non-finite values, an SVD solve is attempted on CPU.
    """
    primary_error = None
    try:
        solution = torch.linalg.lstsq(A, B, rcond=rcond, driver=driver).solution
        if bool(torch.all(torch.isfinite(solution))):
            return solution
    except RuntimeError as error:
        primary_error = error

    try:
        fallback = torch.linalg.lstsq(A.cpu(), B.cpu(), rcond=rcond, driver="gelsd").solution
    except RuntimeError as error:
        if primary_error is not None:
            raise RuntimeError("Both primary and fallback least-squares solves failed") from error
        raise

    if not bool(torch.all(torch.isfinite(fallback))):
        raise RuntimeError("Least-squares solve produced non-finite values")
    return fallback.to(A.device)


def linear_regression(A: torch.Tensor, B: torch.Tensor, rcond=None, driver=None) -> torch.Tensor:
    """Compatibility alias for :func:`solve_least_squares`."""
    return solve_least_squares(A, B, rcond=rcond, driver=driver)


def validate_batch_shape(name: str, x: torch.Tensor, batch_shape) -> None:
    """Validate that the leading dimensions of ``x`` match ``batch_shape``."""
    actual = tuple(x.shape[: len(batch_shape)])
    expected = tuple(batch_shape)
    if actual != expected:
        raise ValueError(f"{name} batch dims {actual} do not match the batch_shape {expected}")


def assert_batch_shape(name: str, x: torch.Tensor, batch_shape) -> None:
    """Compatibility alias for :func:`validate_batch_shape`."""
    validate_batch_shape(name, x, batch_shape)
