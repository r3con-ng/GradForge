"""Neural-network building blocks."""

import random
from collections.abc import Sequence

from gradforge.engine import Value


class Module:
    def parameters(self):
        raise NotImplementedError

    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0


class Neuron(Module):
    def __init__(self, nin, *, activation="tanh", rng=None):
        if nin < 1:
            raise ValueError("nin must be positive")
        if activation not in {"tanh", "relu", "sigmoid", "linear"}:
            raise ValueError("Unsupported activation")
        rng = rng or random.Random()
        self.w = [Value(rng.uniform(-1, 1), label=f"w{i}") for i in range(nin)]
        self.b, self.activation, self.nin = Value(0, label="bias"), activation, nin

    def __call__(self, x: Sequence[float | Value]):
        if len(x) != self.nin:
            raise ValueError(f"Expected {self.nin} inputs, received {len(x)}")
        z = sum((w * v for w, v in zip(self.w, x, strict=True)), self.b)
        return {"tanh": z.tanh, "relu": z.relu, "sigmoid": z.sigmoid, "linear": lambda: z}[
            self.activation
        ]()

    def parameters(self):
        return [*self.w, self.b]


class Layer(Module):
    def __init__(self, nin, nout, *, activation="tanh", rng=None):
        if nout < 1:
            raise ValueError("nout must be positive")
        rng = rng or random.Random()
        self.neurons = [Neuron(nin, activation=activation, rng=rng) for _ in range(nout)]

    def __call__(self, x):
        return [n(x) for n in self.neurons]

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP(Module):
    def __init__(self, nin, nouts: Sequence[int], *, activation="tanh", seed=None):
        if not nouts:
            raise ValueError("nouts cannot be empty")
        rng = random.Random(seed)
        sizes = [nin, *nouts]
        self.layers = [
            Layer(sizes[i], sizes[i + 1], activation=activation, rng=rng) for i in range(len(nouts))
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return list(x)

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]


class Sequential(MLP):
    """Alias for a width-configured MLP."""
