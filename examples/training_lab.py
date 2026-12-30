"""Deterministic XOR training-lab example with loss and accuracy history."""

from gradforge import MLP, Adam
from gradforge.datasets import xor
from gradforge.lab import run_experiment


def main():
    dataset = xor()
    model = MLP(2, [4, 1], seed=7)
    optimizer = Adam(model.parameters(), lr=0.03)
    history = run_experiment(
        model, optimizer, dataset.xs, dataset.ys,
        epochs=200, loss="bce", batch_size=2, seed=11,
    )
    checkpoints = sorted({*range(0, len(history), 50), len(history) - 1})
    for index in checkpoints:
        record = history.records[index]
        print(
            f"epoch={record['epoch']:3d} "
            f"loss={record['loss']:.5f} "
            f"accuracy={record['accuracy']:.2f}"
        )
    print("final history JSON length:", len(history.to_json()))


if __name__ == "__main__":
    main()
