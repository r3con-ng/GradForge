import math

import pytest

from gradforge import MLP, SGD
from gradforge.datasets import Dataset, and_gate, linear_regression, or_gate, xor
from gradforge.lab import run_experiment

GATE_XS = (
    (0.0, 0.0),
    (0.0, 1.0),
    (1.0, 0.0),
    (1.0, 1.0),
)


def test_boolean_gate_datasets_are_deterministic():
    expected = {
        "xor": ((0.0, 1.0, 1.0, 0.0), xor),
        "and": ((0.0, 0.0, 0.0, 1.0), and_gate),
        "or": ((0.0, 1.0, 1.0, 1.0), or_gate),
    }
    for name, (targets, factory) in expected.items():
        dataset = factory()
        assert isinstance(dataset, Dataset)
        assert dataset.name == name
        assert dataset.xs == GATE_XS
        assert dataset.ys == targets
        assert dataset.features == 2
        assert len(dataset) == 4
        assert dataset == factory()


def test_linear_regression_matches_documented_line():
    dataset = linear_regression()
    assert dataset.name == "linear_regression"
    assert dataset.features == 1
    assert len(dataset) == 5
    assert all(len(row) == 1 for row in dataset.xs)
    for (x,), y in zip(dataset.xs, dataset.ys, strict=True):
        assert y == pytest.approx(2 * x + 1)


def test_dataset_is_immutable_and_unpackable():
    dataset = xor()
    xs, ys = dataset
    assert xs == dataset.xs
    assert ys == dataset.ys
    assert isinstance(dataset.xs, tuple)
    assert isinstance(dataset.xs[0], tuple)
    with pytest.raises(AttributeError):
        dataset.name = "changed"


def test_linear_regression_trains_deterministically_with_mse():
    dataset = linear_regression()
    first_model = MLP(1, [1], activation="linear", seed=4)
    first_optimizer = SGD(first_model.parameters(), lr=0.05)
    first = run_experiment(
        first_model,
        first_optimizer,
        dataset.xs,
        dataset.ys,
        epochs=120,
        loss="mse",
        seed="regression",
    )
    second_model = MLP(1, [1], activation="linear", seed=4)
    second_optimizer = SGD(second_model.parameters(), lr=0.05)
    second = run_experiment(
        second_model,
        second_optimizer,
        dataset.xs,
        dataset.ys,
        epochs=120,
        loss="mse",
        seed="regression",
    )
    assert first.to_dict() == second.to_dict()
    assert first.config["samples"] == 5
    assert first.config["features"] == 1
    assert first.accuracies == (None,) * 120
    assert all(math.isfinite(value) for value in first.losses)
    assert first.losses[-1] < first.losses[0]
