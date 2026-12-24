"""Deterministic training-lab runner with loss and metric history.

Given identical starting parameters, optimizer state, dataset and configuration
(in particular ``seed``), :func:`run_experiment` produces identical history and
model state. It uses its own seeded RNG and never depends on Python's global
random state.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Sequence
from typing import Any

from gradforge.engine import Value
from gradforge.losses import binary_cross_entropy, mse

_LOSS_FUNCTIONS = {"bce": binary_cross_entropy, "mse": mse}


class TrainingHistory:
    """Per-epoch loss and binary accuracy records from one training run."""

    def __init__(self, records: Sequence[dict[str, Any]], config: dict[str, Any]):
        self._records = tuple(dict(record) for record in records)
        self._config = dict(config)

    @property
    def records(self) -> tuple[dict[str, Any], ...]:
        return self._records

    @property
    def config(self) -> dict[str, Any]:
        return dict(self._config)

    @property
    def losses(self) -> tuple[float, ...]:
        return tuple(record["loss"] for record in self._records)

    @property
    def accuracies(self) -> tuple[float | None, ...]:
        return tuple(record["accuracy"] for record in self._records)

    def __len__(self) -> int:
        return len(self._records)

    def __repr__(self) -> str:
        return f"TrainingHistory(epochs={len(self._records)}, final_loss={self.losses[-1]:.6g})"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable history with schema version 1."""
        return {
            "schema_version": 1,
            "config": self.config,
            "epochs": [dict(record) for record in self._records],
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize the history; non-finite numbers raise ``ValueError``."""
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)


def _require_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _require_finite(value: Any, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must contain finite numeric values")
    return float(value)


def run_experiment(
    model,
    optimizer,
    xs: Sequence[Sequence[float]],
    ys: Sequence[float],
    *,
    epochs: int,
    loss: str = "bce",
    batch_size: int | None = None,
    seed: int | str = 0,
    threshold: float = 0.5,
) -> TrainingHistory:
    """Train ``model`` and record deterministic per-epoch loss and accuracy.

    ``model`` maps one feature vector to a sequence of ``Value`` outputs (as
    returned by ``MLP``); the first output is the scalar prediction.
    ``optimizer`` must expose ``parameters``, ``zero_grad`` and ``step``.
    Each epoch shuffles sample indices with a local RNG seeded by ``seed``, then
    updates on batches of ``batch_size`` (default: one full-batch update).

    ``loss`` selects ``"bce"`` (binary cross-entropy) or ``"mse"``. Accuracy is
    the fraction of samples whose ``prediction >= threshold`` matches a binary
    target of ``1`` (or whose prediction is below ``threshold`` for ``0``); it
    is ``None`` when targets are not binary. Epoch loss is the sample-weighted
    mean of the batch losses evaluated before each update.

    The caller is responsible for constructing a fresh model and optimizer to
    start from a known state; optimizer state is carried across epochs. The
    input sequences are never mutated.
    """
    _require_int(epochs, "epochs")
    if loss not in _LOSS_FUNCTIONS:
        raise ValueError("loss must be 'bce' or 'mse'")
    if not callable(model):
        raise TypeError("model must be callable")
    if not all(hasattr(optimizer, name) for name in ("parameters", "zero_grad", "step")):
        raise TypeError("optimizer must provide parameters, zero_grad and step")
    if isinstance(seed, bool) or not isinstance(seed, (int, str)):
        raise TypeError("seed must be an int or str")
    _require_finite(threshold, "threshold")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1")

    if not xs or len(xs) != len(ys):
        raise ValueError("Need equal non-empty samples and targets")
    features = len(xs[0])
    if features < 1:
        raise ValueError("Samples must have at least one feature")
    for index, row in enumerate(xs):
        if len(row) != features:
            raise ValueError(f"Sample {index} has {len(row)} features; expected {features}")
        for value in row:
            _require_finite(value, "Sample features")
    for target in ys:
        _require_finite(target, "Targets")

    samples = len(xs)
    if batch_size is None:
        batch_size = samples
    else:
        _require_int(batch_size, "batch_size")
        if batch_size > samples:
            raise ValueError("batch_size cannot exceed the number of samples")
    params = list(optimizer.parameters)
    if not params:
        raise ValueError("optimizer has no parameters")

    loss_fn = _LOSS_FUNCTIONS[loss]
    binary_targets = all(target in (0, 1) for target in ys)
    # Deterministic educational shuffling only; never used for security or cryptography.
    rng = random.Random(seed)  # nosec B311
    indices = list(range(samples))
    config = {
        "epochs": epochs,
        "loss": loss,
        "batch_size": batch_size,
        "seed": seed,
        "threshold": threshold,
        "samples": samples,
        "features": features,
        "optimizer": type(optimizer).__name__,
        "learning_rate": getattr(optimizer, "lr", None),
        "initial_parameters": [p.data for p in params],
    }
    records: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        rng.shuffle(indices)
        epoch_loss = 0.0
        correct = 0
        for start in range(0, samples, batch_size):
            batch = indices[start : start + batch_size]
            outputs = [model(xs[i]) for i in batch]
            if any(
                not isinstance(output, Sequence) or not output or not isinstance(output[0], Value)
                for output in outputs
            ):
                raise ValueError("model must return a Value prediction for each sample")
            predictions = [output[0] for output in outputs]
            targets = [ys[i] for i in batch]
            batch_loss = loss_fn(predictions, targets)
            if not isinstance(batch_loss, Value) or not math.isfinite(batch_loss.data):
                raise ValueError("Non-finite loss encountered; reduce the learning rate")
            optimizer.zero_grad()
            batch_loss.backward()
            optimizer.step()
            epoch_loss += batch_loss.data * len(batch)
            if binary_targets:
                correct += sum(
                    (pred.data >= threshold) == (target == 1)
                    for pred, target in zip(predictions, targets, strict=True)
                )
        records.append(
            {
                "epoch": epoch,
                "loss": epoch_loss / samples,
                "accuracy": correct / samples if binary_targets else None,
            }
        )
    return TrainingHistory(records, config)
