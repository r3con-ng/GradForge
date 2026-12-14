"""Loss functions for scalar predictions."""

from collections.abc import Sequence

from gradforge.engine import Value


def mse(predictions: Sequence[Value], targets: Sequence[float]) -> Value:
    if not predictions or len(predictions) != len(targets):
        raise ValueError("Need equal non-empty predictions and targets")
    return sum(((p - t) ** 2 for p, t in zip(predictions, targets, strict=True)), Value(0)) / len(
        predictions
    )


def binary_cross_entropy(predictions: Sequence[Value], targets: Sequence[float], eps=1e-7) -> Value:
    if not predictions or len(predictions) != len(targets):
        raise ValueError("Need equal non-empty predictions and targets")
    terms = []
    for p, t in zip(predictions, targets, strict=True):
        if t not in (0, 1):
            raise ValueError("BCE targets must be 0 or 1")
        c = Value(min(max(p.data, eps), 1 - eps), (p,), "clip")
        c._backward = lambda p=p, c=c: setattr(
            p, "grad", p.grad + (c.grad if eps < p.data < 1 - eps else 0)
        )
        terms.append(-(t * c.log() + (1 - t) * (1 - c).log()))
    return sum(terms, Value(0)) / len(predictions)
