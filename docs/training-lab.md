# Deterministic training lab

`gradforge.lab` adds reproducible training runs with per-epoch loss and accuracy
history. It builds only on the existing `Value`, `MLP`, loss and optimizer APIs;
no engine changes and no third-party runtime dependencies are required.

```python
from gradforge import Adam, MLP
from gradforge.datasets import xor
from gradforge.lab import run_experiment

dataset = xor()
model = MLP(2, [4, 1], seed=7)
optimizer = Adam(model.parameters(), lr=0.03)

history = run_experiment(
    model, optimizer, dataset.xs, dataset.ys,
    epochs=200, loss="bce", batch_size=2, seed=11,
)
print(history.records[0], history.records[-1])
with open("history.json", "w") as file:
    file.write(history.to_json())
```

Run `python examples/training_lab.py` for the XOR example, or
`python examples/linear_regression.py` for a deterministic MSE example using a
built-in regression dataset. The history JSON is ready for loss/metric charting:
plot `epochs[*].loss` and `epochs[*].accuracy` with any charting tool, without
executing browser JavaScript. In-browser experiment controls and chart rendering
are not yet implemented.

## Built-in datasets

`gradforge.datasets` provides small immutable datasets that unpack to `(xs, ys)`,
where `xs` is a tuple of feature rows and `ys` is a tuple of scalar targets:

```python
from gradforge.datasets import Dataset, and_gate, linear_regression, or_gate, xor

dataset = xor()  # Dataset(name="xor", xs=..., ys=...)
assert isinstance(dataset, Dataset)
assert dataset.features == 2 and len(dataset) == 4
xs, ys = dataset
```

| Dataset | Samples | Features | Targets | Intended lesson |
| --- | --- | --- | --- | --- |
| `xor()` | 4 | 2 | `0, 1, 1, 0` | Nonlinear decision boundary; use BCE or MSE |
| `and_gate()` | 4 | 2 | `0, 0, 0, 1` | Linearly separable classification |
| `or_gate()` | 4 | 2 | `0, 1, 1, 1` | Linearly separable classification |
| `linear_regression()` | 5 | 1 | `y = 2x + 1` | Continuous regression with MSE |

Datasets are fixed constants and do not read global random state. `Dataset.xs`
and `Dataset.ys` are tuples, so they cannot be mutated and can be passed directly
to `run_experiment`.

## API

`run_experiment(model, optimizer, xs, ys, *, epochs, loss="bce", batch_size=None, seed=0, threshold=0.5)`
returns a `TrainingHistory`.

- `model` maps one feature vector to a sequence of `Value` outputs (as returned
  by `MLP`); `output[0]` is the scalar prediction for that sample.
- `optimizer` must provide `parameters`, `zero_grad()` and `step()` (SGD,
  Momentum and Adam all qualify). Optimizer state carries across epochs.
- `epochs` is a positive integer. `batch_size` defaults to the full dataset;
  otherwise it must be between 1 and the sample count. Each epoch shuffles the
  sample indices, then takes one gradient update per batch in shuffled order.
- `loss` is `"bce"` (binary cross-entropy) or `"mse"`.
- `seed` is an `int` or `str` (default `0`) used only by the runner's local
  `random.Random`; Python's global random state is never read or changed.
- `threshold` (default `0.5`) converts predictions into binary labels for
  accuracy. Accuracy is `None` when targets are not all `0` or `1`.

Each epoch's `loss` is the sample-weighted mean of the batch losses evaluated
before that batch's optimizer step. Input sequences are never mutated.

## History format (schema v1)

`TrainingHistory` exposes `records`, `config`, `losses`, `accuracies`, `__len__`,
`to_dict()` and `to_json()` (`allow_nan=False`). The serialized object contains:

```json
{
  "schema_version": 1,
  "config": {
    "epochs": 200, "loss": "bce", "batch_size": 2, "seed": 11,
    "threshold": 0.5, "samples": 4, "features": 2,
    "optimizer": "Adam", "learning_rate": 0.03,
    "initial_parameters": [ ... ]
  },
  "epochs": [
    {"epoch": 1, "loss": 0.8572882645485231, "accuracy": 0.75}
  ]
}
```

`config.initial_parameters` records the parameter values at the start of the
run so a chart export also documents where training began.

## Determinism contract

With the same model parameters, optimizer state, dataset and `seed`, repeated
runs produce identical `to_dict()` output and identical final parameters and
gradients, regardless of global `random.seed(...)` calls. Changing `seed`
changes the mini-batch order and therefore the trajectory for `batch_size <
samples`. To restart a run, construct a fresh model and optimizer; existing
optimizer moments are not reset by `run_experiment`.

Non-finite losses raise `ValueError` rather than being written to JSON.
Invalid shapes, hyperparameters, targets or model outputs raise `ValueError`
or `TypeError` before training starts.

## Limitations

This is an educational scalar runner:

- One scalar output per sample; binary accuracy is the only metric.
- No validation split, learning-rate schedule, checkpointing/model reload, or
  experiment-history import/validation.
- JSON history is export-only and chart-ready; there are no in-browser
  experiment controls or built-in chart views yet.
- Built-in datasets are small fixed constants; there is no dataset loader,
  shuffling utility outside the runner, or noise/augmentation API.
