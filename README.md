# GradForge
**An educational automatic differentiation and neural network framework built from first principles.**

GradForge teaches reverse-mode autodiff, computation graphs, backpropagation, and neural-network training through a compact scalar engine. Inspired by the teaching approach of [Karpathy's Micrograd](https://github.com/karpathy/micrograd), this is an independent implementation with its own code and expanded learning path.

> v0.1.0 · Early educational release · Scalar engine

## Highlights
- Iterative topological traversal instead of recursive graph walking
- Arithmetic, powers, exp/log, ReLU, tanh, sigmoid
- Explicit gradient reset and neural-layer dimension validation
- Reproducible seeded initialization
- SGD, Momentum, Adam, MSE, binary cross entropy
- Tests and a runnable XOR example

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

## Quick start
```python
from gradforge import Value

x, y = Value(2, label="x"), Value(3, label="y")
loss = (x * y + x).tanh()
loss.backward()
print(loss.data, x.grad, y.grad)
```

## Train
```python
from gradforge import MLP, Adam
from gradforge.losses import mse

model = MLP(2, [4, 1], seed=7)
opt = Adam(model.parameters(), lr=0.01)
loss = mse(model([0.5, -0.2]), [1.0])
opt.zero_grad()
loss.backward()
opt.step()
```
Run `python examples/xor.py`.

## Graph export
```python
from gradforge import Value

x, y = Value(2, label="x"), Value(3, label="y")
out = (x * y + x) ** 2
out.backward()
open("graph.json", "w").write(out.to_json())
```

## Layout
`gradforge/engine.py` autograd · `nn.py` neural modules · `optim.py` optimizers · `losses.py` losses · `tests/` tests · `examples/` runnable examples.

## Roadmap
- [x] Scalar autograd, iterative graph traversal, common math ops
- [x] Neural modules, seeded initialization, optimizers, losses
- [x] Initial tests and XOR example
- [ ] Finite-difference gradient checker and PyTorch reference tests
- [ ] Interactive JSON graph import and chain-rule step-through
- [ ] Dataset utilities, metrics, checkpoints, benchmarks
- [ ] Experimental tensor support

Core runtime uses only Python's standard library. Each Value represents one scalar; no tensor broadcasting or GPU support in v0.1. Micrograd is conceptual inspiration; GradForge is independently implemented and not affiliated with Andrej Karpathy. MIT License.
