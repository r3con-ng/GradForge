"""Deterministic linear-regression training-lab example using MSE history."""

from gradforge import MLP, SGD
from gradforge.datasets import linear_regression
from gradforge.lab import run_experiment


def main():
    dataset = linear_regression()
    model = MLP(1, [1], activation="linear", seed=4)
    optimizer = SGD(model.parameters(), lr=0.05)
    history = run_experiment(
        model, optimizer, dataset.xs, dataset.ys,
        epochs=120, loss="mse", seed="regression",
    )
    print(
        f"first_loss={history.losses[0]:.5f} "
        f"final_loss={history.losses[-1]:.5f} "
        f"schema_version={history.to_dict()['schema_version']}"
    )


if __name__ == "__main__":
    main()
