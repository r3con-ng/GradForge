"""Small deterministic datasets for educational training experiments."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class Dataset:
    """Immutable feature rows and scalar targets for ``run_experiment``."""

    name: str
    xs: tuple[tuple[float, ...], ...]
    ys: tuple[float, ...]

    @property
    def features(self) -> int:
        return len(self.xs[0])

    def __len__(self) -> int:
        return len(self.ys)

    def __iter__(self) -> Iterator[tuple[tuple[float, ...], ...] | tuple[float, ...]]:
        yield self.xs
        yield self.ys


_GATE_XS = (
    (0.0, 0.0),
    (0.0, 1.0),
    (1.0, 0.0),
    (1.0, 1.0),
)


def xor() -> Dataset:
    """Two-input XOR: not linearly separable, unlike AND and OR."""
    return Dataset("xor", _GATE_XS, (0.0, 1.0, 1.0, 0.0))


def and_gate() -> Dataset:
    """Two-input logical AND."""
    return Dataset("and", _GATE_XS, (0.0, 0.0, 0.0, 1.0))


def or_gate() -> Dataset:
    """Two-input logical OR."""
    return Dataset("or", _GATE_XS, (0.0, 1.0, 1.0, 1.0))


def linear_regression() -> Dataset:
    """Five points on ``y = 2x + 1`` for MSE training experiments."""
    xs = ((-2.0,), (-1.0,), (0.0,), (1.0,), (2.0,))
    return Dataset("linear_regression", xs, (-3.0, -1.0, 1.0, 3.0, 5.0))
