import json
import math
import random

import pytest

from gradforge import MLP, SGD, Adam, Value
from gradforge.lab import TrainingHistory, run_experiment

XS = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
YS = [0, 1, 1, 0]


def _fresh_xor_run(**kwargs):
    model = MLP(2, [4, 1], seed=7)
    optimizer = Adam(model.parameters(), lr=0.03)
    return model, optimizer, run_experiment(model, optimizer, XS, YS, **kwargs)


def test_run_is_deterministic_and_independent_of_global_random_state():
    random.seed(1)
    model_a, opt_a, history_a = _fresh_xor_run(epochs=12, batch_size=2, seed="lab")
    random.seed(9999)
    model_b, opt_b, history_b = _fresh_xor_run(epochs=12, batch_size=2, seed="lab")

    assert history_a.to_dict() == history_b.to_dict()
    assert [p.data for p in model_a.parameters()] == [p.data for p in model_b.parameters()]
    assert [p.grad for p in opt_a.parameters] == [p.grad for p in opt_b.parameters]
    assert len(history_a) == 12
    assert [r["epoch"] for r in history_a.records] == list(range(1, 13))
    assert history_a.losses == tuple(r["loss"] for r in history_a.records)
    assert history_a.accuracies == tuple(r["accuracy"] for r in history_a.records)


def test_golden_history_and_json_round_trip():
    model = MLP(2, [2, 1], seed=3)
    optimizer = SGD(model.parameters(), lr=0.1)
    history = run_experiment(
        model, optimizer, XS, YS, epochs=3, loss="bce", batch_size=2, seed=5
    )
    assert isinstance(history, TrainingHistory)
    assert history.losses == pytest.approx(
        [4.605655706509918, 0.9149937685411599, 0.9766837726501928]
    )
    assert history.accuracies == (0.5, 0.25, 0.5)
    assert history.to_dict()["schema_version"] == 1
    assert json.loads(history.to_json()) == history.to_dict()
    assert [p.data for p in model.parameters()] == pytest.approx(
        [
            -0.4319986023062956, 0.08839394537531164, 0.09077651330852445,
            -0.5910575975890168, 0.16074784129261657, -0.32889307892084135,
            0.05453134551177071, -0.8501892542936204, 0.32939826193361565,
        ]
    )


def test_batch_shuffle_seed_changes_trajectory_from_identical_start():
    _, _, first = _fresh_xor_run(epochs=4, batch_size=2, seed=1)
    model = MLP(2, [4, 1], seed=7)
    optimizer = Adam(model.parameters(), lr=0.03)
    second = run_experiment(model, optimizer, XS, YS, epochs=4, batch_size=2, seed=2)
    assert first.config["initial_parameters"] == second.config["initial_parameters"]
    assert first.losses != pytest.approx(second.losses)


def test_xor_learning_reduces_loss_and_reaches_full_accuracy():
    _, _, history = _fresh_xor_run(epochs=200, batch_size=2, seed=11)
    assert history.losses[-1] < history.losses[0]
    assert history.accuracies[-1] == 1.0


def test_mse_records_null_accuracy_for_continuous_targets():
    xs = [[0.0], [1.0], [2.0], [3.0]]
    ys = [1.5, 3.0, 4.5, 6.0]
    model = MLP(1, [2, 1], seed=2)
    optimizer = SGD(model.parameters(), lr=0.01)
    history = run_experiment(model, optimizer, xs, ys, epochs=8, loss="mse", seed=4)
    assert history.accuracies == (None,) * 8
    assert history.losses[-1] < history.losses[0]
    assert all(math.isfinite(value) for value in history.losses)
    assert json.loads(history.to_json()) == history.to_dict()


def test_inputs_are_not_mutated():
    xs = [list(row) for row in XS]
    ys = list(YS)
    model = MLP(2, [2, 1], seed=3)
    optimizer = SGD(model.parameters(), lr=0.1)
    run_experiment(model, optimizer, xs, ys, epochs=2, batch_size=2, seed=5)
    assert xs == [list(row) for row in XS]
    assert ys == YS


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epochs": 0},
        {"epochs": True},
        {"epochs": 1.5},
        {"batch_size": 0},
        {"batch_size": 5},
        {"loss": "mae"},
        {"threshold": 0},
        {"threshold": 1},
    ],
)
def test_rejects_invalid_configuration(kwargs):
    model = MLP(2, [2, 1], seed=3)
    optimizer = SGD(model.parameters(), lr=0.1)
    options = {"epochs": 1, **kwargs}
    with pytest.raises(ValueError):
        run_experiment(model, optimizer, XS, YS, **options)


@pytest.mark.parametrize(
    "xs,ys",
    [
        ([], []),
        (XS, YS[:-1]),
        ([[0.0]], [0.0, 1.0]),
        ([[]], [0.0]),
        ([[0.0], [0.0, 1.0]], [0.0, 1.0]),
        ([[0.0, float("nan")]], [0.0]),
        ([[0.0, 0.0]], [float("inf")]),
    ],
)
def test_rejects_invalid_dataset(xs, ys):
    model = MLP(2, [2, 1], seed=3) if xs and len(xs[0]) == 2 else MLP(1, [1], seed=3)
    optimizer = SGD(model.parameters(), lr=0.1)
    with pytest.raises(ValueError):
        run_experiment(model, optimizer, xs, ys, epochs=1)


@pytest.mark.parametrize("seed", [1.5, True, None, [1]])
def test_rejects_invalid_seed(seed):
    model = MLP(2, [2, 1], seed=3)
    optimizer = SGD(model.parameters(), lr=0.1)
    with pytest.raises(TypeError):
        run_experiment(model, optimizer, XS, YS, epochs=1, seed=seed)


def test_rejects_invalid_model_and_optimizer():
    optimizer = SGD([Value(1.0)], lr=0.1)
    with pytest.raises(TypeError):
        run_experiment(42, optimizer, XS, YS, epochs=1)
    with pytest.raises(TypeError):
        run_experiment(lambda x: [Value(0.0)], object(), XS, YS, epochs=1)
    with pytest.raises(ValueError):
        run_experiment(lambda x: [Value(0.0)], SGD([], lr=0.1), XS, YS, epochs=1)
    with pytest.raises(ValueError):
        run_experiment(lambda x: [], optimizer, XS, YS, epochs=1)


def test_rejects_non_finite_loss():
    optimizer = SGD([Value(0.0)], lr=0.1)
    with pytest.raises(ValueError, match="Non-finite loss"):
        run_experiment(
            lambda x: [Value(float("inf"))], optimizer, XS, YS, epochs=1, loss="mse"
        )
