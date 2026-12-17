"""Versioned teaching trace for a reset scalar backpropagation pass."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from gradforge.engine import Value


def build_trace(root: Value) -> dict[str, Any]:
    topo = root._topological_order()
    ids = {node: f"n{i}" for i, node in enumerate(topo)}
    previous = [node.grad for node in topo]
    try:
        for node in topo:
            node.grad = 0.0
        root.grad = 1.0
        reverse = []
        for node in reversed(topo):
            contributions = []

            def record(slot, local, contribution, before, after, *, current=node, events=contributions):
                events.append({
                    "operand": slot,
                    "to": ids[current._prev[slot]],
                    "local_derivative": local,
                    "contribution": contribution,
                    "before": before,
                    "after": after,
                })

            upstream = node.grad
            node._backward(record)
            reverse.append({
                "node": ids[node], "upstream_gradient": upstream,
                "contributions": contributions,
            })

        trace = {
            "schema_version": 1,
            "root": ids[root],
            "nodes": [
                {"id": ids[node], "label": node.label or node._op or "input",
                 "data": node.data, "grad": node.grad, "op": node._op}
                for node in topo
            ],
            "edges": [
                {"from": ids[child], "to": ids[node], "operand": slot}
                for node in topo for slot, child in enumerate(node._prev)
            ],
            "forward": [ids[node] for node in topo],
            "seed": {"node": ids[root], "gradient": 1.0},
            "reverse": reverse,
        }
        validate_trace(trace)
        return trace
    except Exception:
        for node, grad in zip(topo, previous):
            node.grad = grad
        raise


def validate_trace(trace: dict[str, Any]) -> None:
    """Reject unsupported versions, malformed graphs or inconsistent gradient replays."""
    def require(condition, message):
        if not condition:
            raise ValueError(message)

    def number(value):
        require(type(value) in (int, float) and math.isfinite(value), "non-finite number")
        return value

    def equal(left, right):
        return math.isclose(number(left), number(right), rel_tol=1e-12, abs_tol=1e-12)

    try:
        require(type(trace["schema_version"]) is int and trace["schema_version"] == 1,
                "unsupported trace version")
        nodes = trace["nodes"]
        ids = [node["id"] for node in nodes]
        require(bool(ids) and all(isinstance(n, str) for n in ids)
                and len(set(ids)) == len(ids), "invalid node identifiers")
        require(trace["forward"] == ids and trace["root"] == ids[-1],
                "invalid forward order or root")
        positions = {node: i for i, node in enumerate(ids)}
        operands = {node: [] for node in ids}
        for node in nodes:
            number(node["data"])
            number(node["grad"])
        for edge in trace["edges"]:
            source, target, slot = edge["from"], edge["to"], edge["operand"]
            require(positions[source] < positions[target], "edge violates forward order")
            require(type(slot) is int and slot == len(operands[target]), "invalid operand slot")
            operands[target].append(source)
        require(trace["seed"]["node"] == trace["root"]
                and equal(trace["seed"]["gradient"], 1), "invalid seed")
        require([step["node"] for step in trace["reverse"]] == ids[::-1],
                "invalid reverse order")
        grads = dict.fromkeys(ids, 0.0)
        grads[trace["root"]] = 1.0
        for step in trace["reverse"]:
            node = step["node"]
            require(equal(step["upstream_gradient"], grads[node]), "invalid upstream gradient")
            require(len(step["contributions"]) == len(operands[node]), "missing contribution")
            for slot, (event, target) in enumerate(zip(step["contributions"], operands[node])):
                require(type(event["operand"]) is int and event["operand"] == slot
                        and event["to"] == target, "invalid contribution target")
                contribution = number(event["contribution"])
                require(equal(contribution, number(event["local_derivative"]) * grads[node]),
                        "invalid chain-rule contribution")
                require(equal(event["before"], grads[target]), "invalid previous gradient")
                grads[target] += contribution
                require(equal(event["after"], grads[target]), "invalid accumulated gradient")
        for node in nodes:
            require(equal(node["grad"], grads[node["id"]]), "invalid final gradient")
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("malformed trace") from exc
