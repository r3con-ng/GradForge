"""Scalar reverse-mode automatic differentiation engine."""

from __future__ import annotations

import json
import math
from typing import Any


class Value:
    """A scalar in a dynamically constructed computation graph."""

    __slots__ = ("_backward", "_op", "_prev", "data", "grad", "label")

    def __init__(
        self, data: float, _children: tuple[Value, ...] = (), _op: str = "", label: str = ""
    ):
        if not isinstance(data, (int, float)):
            raise TypeError("Value data must be numeric")
        self.data, self.grad = float(data), 0.0
        self._prev, self._op, self.label = tuple(_children), _op, label
        self._backward = lambda: None

    def __repr__(self):
        return f"Value(data={self.data:.6g}, grad={self.grad:.6g})"

    @staticmethod
    def _c(x):
        return x if isinstance(x, Value) else Value(x)

    def __add__(self, x):
        x = self._c(x)
        o = Value(self.data + x.data, (self, x), "+")

        def b():
            self.grad += o.grad
            x.grad += o.grad

        o._backward = b
        return o

    __radd__ = __add__

    def __neg__(self):
        return self * -1

    def __sub__(self, x):
        return self + (-self._c(x))

    def __rsub__(self, x):
        return self._c(x) - self

    def __mul__(self, x):
        x = self._c(x)
        o = Value(self.data * x.data, (self, x), "*")

        def b():
            self.grad += x.data * o.grad
            x.grad += self.data * o.grad

        o._backward = b
        return o

    __rmul__ = __mul__

    def __truediv__(self, x):
        x = self._c(x)
        if x.data == 0:
            raise ZeroDivisionError("Cannot divide by zero")
        return self * x**-1

    def __rtruediv__(self, x):
        return self._c(x) / self

    def __pow__(self, p):
        if not isinstance(p, (int, float)):
            raise TypeError("Exponent must be a real scalar")
        p = float(p)
        o = Value(self.data**p, (self,), f"**{p:g}")
        o._backward = lambda: setattr(self, "grad", self.grad + p * self.data ** (p - 1) * o.grad)
        return o

    def exp(self):
        o = Value(math.exp(self.data), (self,), "exp")
        o._backward = lambda: setattr(self, "grad", self.grad + o.data * o.grad)
        return o

    def log(self):
        if self.data <= 0:
            raise ValueError("log requires a positive value")
        o = Value(math.log(self.data), (self,), "log")
        o._backward = lambda: setattr(self, "grad", self.grad + o.grad / self.data)
        return o

    def relu(self):
        o = Value(max(0, self.data), (self,), "ReLU")
        o._backward = lambda: setattr(
            self, "grad", self.grad + (1.0 if self.data > 0 else 0.0) * o.grad
        )
        return o

    def tanh(self):
        t = math.tanh(self.data)
        o = Value(t, (self,), "tanh")
        o._backward = lambda: setattr(self, "grad", self.grad + (1 - t * t) * o.grad)
        return o

    def sigmoid(self):
        if self.data >= 0:
            z = math.exp(-self.data)
            s = 1 / (1 + z)
        else:
            z = math.exp(self.data)
            s = z / (1 + z)
        o = Value(s, (self,), "sigmoid")
        o._backward = lambda: setattr(self, "grad", self.grad + s * (1 - s) * o.grad)
        return o

    def backward(self, *, reset=True):
        """Iterative reverse-mode pass; graph gradients reset by default."""
        topo = []
        seen = set()
        stack = [(self, False)]
        while stack:
            n, done = stack.pop()
            if done:
                topo.append(n)
                continue
            if n in seen:
                continue
            seen.add(n)
            stack.append((n, True))
            for c in reversed(n._prev):
                if c not in seen:
                    stack.append((c, False))
        if reset:
            for n in topo:
                n.grad = 0.0
        self.grad = 1.0
        for n in reversed(topo):
            n._backward()

    def zero_grad(self):
        stack = [self]
        seen = set()
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            n.grad = 0.0
            stack.extend(n._prev)

    def to_graph(self) -> dict[str, Any]:
        nodes = []
        edges = []
        stack = [self]
        seen = set()
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            nid = str(id(n))
            nodes.append(
                {
                    "id": nid,
                    "label": n.label or n._op or "input",
                    "data": n.data,
                    "grad": n.grad,
                    "op": n._op,
                }
            )
            for c in n._prev:
                edges.append({"from": str(id(c)), "to": nid})
                stack.append(c)
        return {"nodes": nodes, "edges": edges, "root": str(id(self))}

    def to_json(self, indent=2):
        return json.dumps(self.to_graph(), indent=indent)
