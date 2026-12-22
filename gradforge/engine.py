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
        self._backward = lambda record=None: None

    def __repr__(self):
        return f"Value(data={self.data:.6g}, grad={self.grad:.6g})"

    @staticmethod
    def _c(x):
        return x if isinstance(x, Value) else Value(x)

    def _apply_grad(self, slot, local, record=None, *, contribution=None):
        """Accumulate one operand's contribution, optionally recording the actual update."""
        operand = self._prev[slot]
        before = operand.grad
        if contribution is None:
            contribution = local * self.grad
        operand.grad += contribution
        if record is not None:
            record(slot, local, contribution, before, operand.grad)

    def __add__(self, x):
        x = self._c(x)
        o = Value(self.data + x.data, (self, x), "+")

        def b(record=None):
            o._apply_grad(0, 1.0, record)
            o._apply_grad(1, 1.0, record)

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

        def b(record=None):
            o._apply_grad(0, x.data, record)
            o._apply_grad(1, self.data, record)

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
        o._backward = lambda record=None: o._apply_grad(0, p * self.data ** (p - 1), record)
        return o

    def exp(self):
        o = Value(math.exp(self.data), (self,), "exp")
        o._backward = lambda record=None: o._apply_grad(0, o.data, record)
        return o

    def log(self):
        if self.data <= 0:
            raise ValueError("log requires a positive value")
        o = Value(math.log(self.data), (self,), "log")
        o._backward = lambda record=None: o._apply_grad(
            0, 1.0 / self.data, record, contribution=o.grad / self.data
        )
        return o

    def relu(self):
        o = Value(max(0, self.data), (self,), "ReLU")
        o._backward = lambda record=None: o._apply_grad(
            0, 1.0 if self.data > 0 else 0.0, record
        )
        return o

    def tanh(self):
        t = math.tanh(self.data)
        o = Value(t, (self,), "tanh")
        o._backward = lambda record=None: o._apply_grad(0, 1 - t * t, record)
        return o

    def sigmoid(self):
        if self.data >= 0:
            z = math.exp(-self.data)
            s = 1 / (1 + z)
        else:
            z = math.exp(self.data)
            s = z / (1 + z)
        o = Value(s, (self,), "sigmoid")
        o._backward = lambda record=None: o._apply_grad(0, s * (1 - s), record)
        return o

    def _topological_order(self):
        """Return inputs before consumers, with operand order breaking ties."""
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
        return topo

    def backward(self, *, reset=True):
        """Run reverse mode, resetting gradients or accumulating one fresh pass.

        With ``reset=False``, every node keeps its prior gradient plus the
        contributions from a new pass seeded with one at this root. Stored
        intermediate gradients are never reused as upstream signals.
        """
        topo = self._topological_order()
        previous = [n.grad for n in topo] if not reset else None
        for n in topo:
            n.grad = 0.0
        self.grad = 1.0
        try:
            for n in reversed(topo):
                n._backward()
        except Exception:
            if previous is not None:
                for n, grad in zip(topo, previous, strict=True):
                    n.grad = grad
            raise
        if previous is not None:
            for n, grad in zip(topo, previous, strict=True):
                n.grad += grad

    def backward_trace(self) -> dict[str, Any]:
        """Perform a reset backward pass and return a deterministic, versioned trace.

        Forward values are the existing graph's stored values, shown in topological
        order, not a new forward evaluation. Rebuild the graph after changing inputs.
        """
        from gradforge.trace import build_trace

        return build_trace(self)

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
