# GradForge
**An educational automatic differentiation and neural network framework built from first principles.**

GradForge teaches reverse-mode autodiff, computation graphs, backpropagation, and neural-network training through a compact scalar engine. Inspired by the teaching approach of [Karpathy's Micrograd](https://github.com/karpathy/micrograd), this is an independent implementation with its own code and expanded learning path.

> **Latest release: v0.2.0 — Gradient Intelligence** · [Release notes](https://github.com/r3con-ng/GradForge/releases/tag/v0.2.0) · [Changelog](CHANGELOG.md) · [Roadmap](ROADMAP.md)

## Highlights
- Iterative topological traversal instead of recursive graph walking
- Arithmetic, powers, exp/log, ReLU, tanh, sigmoid
- Explicit gradient reset and neural-layer dimension validation
- Reproducible seeded initialization
- SGD, Momentum, Adam, MSE, binary cross entropy
- Central finite-difference gradient checker
- Optional PyTorch reference tests
- Export real computation graphs to JSON and inspect them in the browser
- Test suite, XOR training example, and GitHub Actions CI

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
The objective must rebuild and return a scalar `Value`. Parameter values are restored after the check.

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

## Layout
- `gradforge/engine.py` — scalar autograd engine and graph export
- `gradforge/gradcheck.py` — numerical gradient checker
- `gradforge/nn.py` — neural modules
- `gradforge/optim.py` — optimizers
- `gradforge/losses.py` — loss functions
- `visualizer/` — browser-based graph explorer
- `tests/` — unit and optional PyTorch reference tests
- `examples/` — runnable experiments
- `docs/releases/` — release-specific notes

## Version history
See [the version history](docs/version-history.md) for how each release builds on the previous one, [CHANGELOG.md](CHANGELOG.md) for detailed changes, and [ROADMAP.md](ROADMAP.md) for planned milestones. Older versions are preserved as Git tags and GitHub Releases.

Core runtime uses only Python's standard library. Each Value represents one scalar; no tensor broadcasting or GPU support in v0.2. Micrograd is conceptual inspiration; GradForge is independently implemented and not affiliated with Andrej Karpathy. MIT License.
