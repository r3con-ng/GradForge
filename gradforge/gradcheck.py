"""Numerical gradient checking utilities."""

from __future__ import annotations

from collections.abc import Sequence

from gradforge.engine import Value


def check_gradients(
    objective,
    parameters: Sequence[Value],
    *,
    epsilon: float = 1e-6,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> dict:
    """Compare autodiff gradients with central finite differences.

    objective must be a zero-argument callable that rebuilds and returns a scalar Value.
    Parameter data is restored before returning, including when evaluation raises.
    """
    if epsilon <= 0 or atol < 0 or rtol < 0:
        raise ValueError("epsilon must be positive; tolerances cannot be negative")
    params = list(parameters)
    if len({id(p) for p in params}) != len(params):
        raise ValueError("parameters must not contain duplicates")

    analytic_loss = objective()
    if not isinstance(analytic_loss, Value):
        raise TypeError("objective must return a gradforge.Value")
    analytic_loss.backward()
    analytic = [p.grad for p in params]
    original = [p.data for p in params]
    numeric = []
    try:
        for p, value in zip(params, original, strict=True):
            try:
                p.data = value + epsilon
                plus = objective()
                p.data = value - epsilon
                minus = objective()
                if not isinstance(plus, Value) or not isinstance(minus, Value):
                    raise TypeError("objective must return a gradforge.Value")
                numeric.append((plus.data - minus.data) / (2 * epsilon))
            finally:
                p.data = value
    finally:
        for p, value in zip(params, original, strict=True):
            p.data = value

    rows = []
    for index, (a, n) in enumerate(zip(analytic, numeric, strict=True)):
        error = abs(a - n)
        limit = atol + rtol * abs(n)
        rows.append(
            {
                "index": index,
                "analytic": a,
                "numerical": n,
                "absolute_error": error,
                "passed": error <= limit,
            }
        )
    return {
        "passed": all(row["passed"] for row in rows),
        "max_absolute_error": max((row["absolute_error"] for row in rows), default=0.0),
        "parameters": rows,
    }
