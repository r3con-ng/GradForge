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
    """Mean BCE for probabilities, clipping each input to ``[eps, 1-eps]``.

    Clipping is part of the forward function. Its derivative is one strictly
    inside the interval and zero at or beyond either clipping boundary.
    """
    if not 0 < eps < 0.5:
        raise ValueError("eps must be between 0 and 0.5")
    if not predictions or len(predictions) != len(targets):
        raise ValueError("Need equal non-empty predictions and targets")
    terms = []
    for p, t in zip(predictions, targets, strict=True):
        if t not in (0, 1):
            raise ValueError("BCE targets must be 0 or 1")
        c = Value(min(max(p.data, eps), 1 - eps), (p,), "clip")
        def backward(record=None, *, p=p, c=c):
            derivative = 1.0 if eps < p.data < 1 - eps else 0.0
            c._apply_grad(0, derivative, record)

        c._backward = backward
        terms.append(-(t * c.log() + (1 - t) * (1 - c).log()))
    return sum(terms, Value(0)) / len(predictions)
