# Check your first gradient

Automatic differentiation applies the chain rule to the operations that your
program builds. Finite differences instead estimate the slope near a point:
`(f(x + h) - f(x - h)) / (2h)`. Comparing them helps catch derivative mistakes.

## 1. Build an objective and check it

From the project root, with GradForge installed, run:

```python
from gradforge import Value, check_gradients

x = Value(2.0, label="x")
y = Value(3.0, label="y")

def objective():
    return (x * y + x) ** 2

report = check_gradients(objective, [x, y])
for row in report["parameters"]:
    print(row["analytic"], row["numerical"], row["passed"])
assert report["passed"]
```

The analytic gradients should be 64 and 32. The numerical values should be
close, not necessarily exactly equal because of floating-point rounding.
The objective must rebuild the graph at each evaluation; the checker restores
parameter data when finished, even if evaluation fails.

## 2. Understand tolerances

A parameter passes when its absolute error is no greater than
`atol + rtol * abs(numerical)`. Defaults are `epsilon=1e-6`, `atol=1e-5`,
and `rtol=1e-4`. Very small steps can amplify rounding error; large steps
can hide local behavior. A passing check is evidence at the tested point,
not a proof of all behavior.

## 3. Explore a failure case

```python
from gradforge import Value, check_gradients

x = Value(0.0)
report = check_gradients(lambda: x.relu(), [x])
print(report["passed"])  # False: central difference is 0.5, engine chooses 0.
assert not report["passed"]
```

ReLU is not differentiable at zero. The discrepancy is expected, not evidence
that the chosen subgradient is wrong. Check at smooth inputs instead.

To inspect the actual chain rule in the first example, export
`objective().backward_trace()` as JSON and use the visualizer's trace playback.
