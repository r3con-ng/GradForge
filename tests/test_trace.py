import copy
import json
import math
from pathlib import Path

import pytest

from gradforge import Value
from gradforge.trace import validate_trace


def branched():
    x, y = Value(2, label="x"), Value(3, label="y")
    product = x * y
    product.label = "product"
    total = product + x
    total.label = "sum"
    out = total**2
    out.label = "result"
    return out, x, y, product, total


def test_shared_input_trace_matches_engine_and_fixture():
    out, x, y, product, total = branched()
    out.backward()
    expected = {v.label: v.grad for v in (out, x, y, product, total)}
    trace = out.backward_trace()
    assert {n["label"]: n["grad"] for n in trace["nodes"]} == expected
    assert expected == {"x": 64, "y": 32, "product": 16, "sum": 16, "result": 1}
    x_id = next(n["id"] for n in trace["nodes"] if n["label"] == "x")
    events = [e for step in trace["reverse"] for e in step["contributions"] if e["to"] == x_id]
    assert [(e["contribution"], e["before"], e["after"]) for e in events] == [
        (16, 0, 16), (48, 16, 64),
    ]
    assert trace == branched()[0].backward_trace() == out.backward_trace()
    fixture = Path(__file__).resolve().parents[1] / "examples" / "shared-input-trace.json"
    assert json.loads(fixture.read_text()) == trace
    validate_trace(json.loads(json.dumps(trace, allow_nan=False)))
    assert set(out.to_graph()) == {"root", "nodes", "edges"}


def test_repeated_operand_slots():
    x = Value(3, label="x")
    out = x * x
    trace = out.backward_trace()
    events = trace["reverse"][0]["contributions"]
    assert [e["operand"] for e in events] == [0, 1]
    assert events[0]["to"] == events[1]["to"]
    assert [e["after"] for e in events] == [3, 6]
    assert x.grad == 6


def test_trace_math_and_division():
    x = Value(0.7)
    out = x.exp() + x.log() + x.tanh() + x.sigmoid() + x.relu() + x / 2 + x**2 - x
    out.backward()
    expected = x.grad
    trace = out.backward_trace()
    validate_trace(trace)
    assert x.grad == pytest.approx(expected)
    assert math.isfinite(x.grad)


def test_leaf_trace():
    x = Value(5)
    trace = x.backward_trace()
    assert trace["nodes"][0]["grad"] == 1
    assert trace["reverse"][0]["contributions"] == []


@pytest.mark.parametrize("mutation", [
    lambda t: t.update(schema_version=2),
    lambda t: t["reverse"][0]["contributions"][0].update(after=999),
    lambda t: t["reverse"].reverse(),
    lambda t: t["edges"][0].update(operand=5),
    lambda t: t["nodes"][0].update(data=float("nan")),
    lambda t: t["reverse"][0]["contributions"].clear(),
])
def test_invalid_trace_rejected(mutation):
    trace = copy.deepcopy(branched()[0].backward_trace())
    mutation(trace)
    with pytest.raises(ValueError):
        validate_trace(trace)


def test_trace_failure_restores_prior_gradients():
    x = Value(float("inf"))
    y = x + 2
    x.grad, y.grad = 7, 9
    with pytest.raises(ValueError):
        y.backward_trace()
    assert (x.grad, y.grad) == (7, 9)
