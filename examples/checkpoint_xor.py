"""Train XOR, save a model checkpoint, reload, and compare evaluation."""

from pathlib import Path

from gradforge import MLP, Adam
from gradforge.checkpoint import load, save
from gradforge.datasets import xor
from gradforge.lab import run_experiment
from gradforge.losses import binary_cross_entropy


def evaluate(model, dataset):
    predictions = [model(row)[0] for row in dataset.xs]
    loss = binary_cross_entropy(predictions, dataset.ys).data
    accuracy = sum((p.data >= 0.5) == (y == 1) for p, y in zip(
        predictions, dataset.ys, strict=True)) / len(dataset.ys)
    return [p.data for p in predictions], loss, accuracy


def main():
    dataset = xor()
    model = MLP(dataset.features, [4, 1], activation="sigmoid", seed=7)
    optimizer = Adam(model.parameters(), lr=0.03)
    run_experiment(model, optimizer, dataset.xs, dataset.ys,
                   epochs=200, loss="bce", batch_size=2, seed=11)
    before = evaluate(model, dataset)
    path = Path("xor.checkpoint.json")
    save(model, path)
    restored = load(path)
    after = evaluate(restored, dataset)
    if before != after:
        raise AssertionError("checkpoint reload changed predictions, loss or accuracy")
    print(f"checkpoint: {path}")
    print(f"predictions before: {before[0]}")
    print(f"predictions after:  {after[0]}")
    print(f"loss before/after: {before[1]} / {after[1]}")
    print(f"accuracy before/after: {before[2]} / {after[2]}")
    print(f"exact match: {before == after}")


if __name__ == "__main__":
    main()
