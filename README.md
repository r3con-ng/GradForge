# GradForge
**An educational automatic differentiation and neural network framework built from first principles.**

GradForge teaches reverse-mode autodiff, computation graphs, backpropagation, and neural-network training through a compact scalar engine. Inspired by the teaching approach of [Karpathy's Micrograd](https://github.com/karpathy/micrograd), this is an independent implementation with its own code and expanded learning path.

> **Latest release: v0.4.0 — Dataset & Training Lab** · [Release notes](https://github.com/r3con-ng/GradForge/releases/tag/v0.4.0) · [Changelog](CHANGELOG.md) · [Roadmap](ROADMAP.md)
>
> **Unreleased branch feature:** JSON model checkpoints are under review and are not included in the published v0.4.0 release. The source package version is unchanged pending the next release decision.

## Highlights
- Iterative topological traversal instead of recursive graph walking
- Arithmetic, powers, exp/log, ReLU, tanh, sigmoid
- Explicit gradient reset and neural-layer dimension validation
- Reproducible seeded initialization
- SGD, Momentum, Adam, MSE, binary cross entropy
- Central finite-difference gradient checker
- Optional PyTorch reference tests
- Export real computation graphs and versioned forward/backward traces for step-by-step playback
- Deterministic training-lab runner with loss/accuracy history and JSON export
- Deterministic educational datasets (XOR/AND/OR gates and linear regression) with reproducible examples
- Strict, versioned JSON checkpoints for existing MLP and Sequential models
- Live browser training lab with experiment controls, progress, metrics, and SVG loss/accuracy charts
- Test suite, training examples, and GitHub Actions CI

This is an educational project, not a replacement for PyTorch, JAX, or TensorFlow.

## Install
Python 3.10+:
```bash
git clone https://github.com/r3con-ng/GradForge.git
cd GradForge
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```
Optional PyTorch reference checks:
```bash
pip install -e ".[dev,reference]"
pytest tests/test_torch_reference.py
```

## Quick start
```python
from gradforge import Value

x, y = Value(2, label="x"), Value(3, label="y")
loss = (x * y + x).tanh()
loss.backward()
print(loss.data, x.grad, y.grad)
```

## Gradient checking
Use central finite differences to independently validate the gradients produced by autodiff:
```python
from gradforge import Value, check_gradients
x, y = Value(1.7), Value(-0.8)
report = check_gradients(lambda: (x * y + x**2).tanh(), [x, y])
print(report["passed"], report["max_absolute_error"])
```
The objective must rebuild and return a scalar `Value`. Parameter values are restored after the check. See the [beginner walkthrough](docs/gradient-checking.md), including a non-differentiable edge case.

## Train
```python
from gradforge import MLP, Adam
from gradforge.losses import mse
model = MLP(2, [4, 1], seed=7)
optimizer = Adam(model.parameters(), lr=.01)
loss = mse(model([.5, -.2]), [1.0])
optimizer.zero_grad()
loss.backward()
optimizer.step()
```
Run `python examples/xor.py`.

## Model checkpoints (unreleased)

Save and reload supported width-configured MLP models with
`gradforge.checkpoint.save(model, path)` and `load(path)`. Checkpoints are
strict schema-v1 JSON with deterministic parameter order and finite values.
Run `python examples/checkpoint_xor.py` for a deterministic train/save/reload
comparison. See the [checkpoint guide](docs/model-checkpoints.md) for the
schema, validation limits and API. Optimizer state is not saved, so reloading
does not guarantee identical resumed training.

## Deterministic training lab
Record reproducible per-epoch loss and accuracy for charting:
```python
from gradforge import MLP, Adam
from gradforge.datasets import xor
from gradforge.lab import run_experiment

dataset = xor()
model = MLP(2, [4, 1], seed=7)
optimizer = Adam(model.parameters(), lr=0.03)
history = run_experiment(
    model, optimizer, dataset.xs, dataset.ys,
    epochs=200, loss="bce", batch_size=2, seed=11,
)
print(history.losses[-1], history.accuracies[-1])
```
Built-in deterministic datasets are available from `gradforge.datasets` (`xor`, `and_gate`, `or_gate` and `linear_regression`). Run `python examples/training_lab.py` or `python examples/linear_regression.py`, or see the [training lab guide](docs/training-lab.md) for the dataset API, history JSON schema and determinism contract. For live experiments, open `visualizer/index.html` and select the **Training lab** tab: it runs deterministic training entirely in the browser with dataset/model/optimizer controls, progress, metrics and SVG loss/accuracy charts, with schema v1 history and numerical parity verified for the selected Python reference configurations in the [training lab guide](docs/training-lab.md). No server or precomputed results are needed.

## Visualize an actual graph
Create a JSON graph export:
```python
from gradforge import Value

x, y = Value(2, label="x"), Value(3, label="y")
out = (x * y + x) ** 2
out.backward()
with open("graph.json", "w") as file:
    file.write(out.to_json())
```
Open `visualizer/index.html` in a browser and select **Load graph JSON**. The visualizer lays out the exported DAG, displays values and gradients, and lets you inspect nodes. The JSON remains local to your browser.

## Interactive backpropagation

```python
import json
from gradforge import Value
x, y = Value(2, label="x"), Value(3, label="y")
out = (x*y + x)**2
with open("trace.json", "w") as file:
    json.dump(out.backward_trace(), file, indent=2, allow_nan=False)
```

Open the visualizer, choose **Trace sample** or load your exported trace. Use
Previous, Next, Play/Pause, Reset, or the timeline; select a node to inspect the
values and gradients at that step. Playback starts manually, and ordinary graph
exports remain inspectable without a trace. The chain-rule panel displays recorded
upstream gradients, local derivatives and accumulation. See [trace format](docs/trace-format.md).
Browser imports are capped at 2 MB, 500 nodes and 2,000 edges.

## Layout
- `gradforge/engine.py` — scalar autograd engine and graph export
- `gradforge/gradcheck.py` — numerical gradient checker
- `gradforge/nn.py` — neural modules
- `gradforge/optim.py` — optimizers
- `gradforge/losses.py` — loss functions
- `gradforge/datasets.py` — deterministic educational datasets
- `gradforge/lab.py` — deterministic training runner and history
- `gradforge/checkpoint.py` — versioned MLP JSON save and reload
- `visualizer/` — browser-based graph explorer and live training lab
- `tests/` — unit and optional PyTorch reference tests
- `examples/` — runnable experiments
- `docs/releases/` — release-specific notes

## Version history
See [the version history](docs/version-history.md) for how each release builds on the previous one, [CHANGELOG.md](CHANGELOG.md) for detailed changes, and [ROADMAP.md](ROADMAP.md) for planned milestones. Older versions are preserved as Git tags and GitHub Releases.

Core runtime uses only Python's standard library. Each Value represents one scalar; tensor broadcasting and GPU support are not implemented. Micrograd is conceptual inspiration; GradForge is independently implemented and not affiliated with Andrej Karpathy. MIT License.
