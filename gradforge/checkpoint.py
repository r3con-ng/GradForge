"""Strict, versioned JSON checkpoints for width-configured MLP models."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

from gradforge.engine import Value
from gradforge.nn import MLP, Layer, Neuron, Sequential

MAX_BYTES = 8 * 1024 * 1024
MAX_LAYERS = 64
MAX_PARAMETERS = 100_000
_MAX_JSON_DEPTH = 32
_ACTIVATIONS = frozenset({"tanh", "relu", "sigmoid", "linear"})
_TOP_KEYS = frozenset({"schema_version", "model_kind", "layers", "parameters"})
_LAYER_KEYS = frozenset({"nin", "nout", "activation"})


def _keys(value: Any, expected: frozenset[str], name: str) -> None:
    if type(value) is not dict or value.keys() != expected:
        raise ValueError(f"{name} must have exactly these fields: {', '.join(sorted(expected))}")


def _dimension(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _number(value: Any, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _validate(data: Any) -> tuple[type[MLP], list[dict[str, Any]], list[float]]:
    _keys(data, _TOP_KEYS, "checkpoint")
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValueError("unsupported checkpoint schema_version")
    kinds = {"MLP": MLP, "Sequential": Sequential}
    kind = data["model_kind"]
    if type(kind) is not str or kind not in kinds:
        raise ValueError("unsupported model_kind")
    layers = data["layers"]
    if type(layers) is not list or not 1 <= len(layers) <= MAX_LAYERS:
        raise ValueError(f"layers must contain 1 to {MAX_LAYERS} entries")
    count = 0
    prior = None
    activation = None
    for index, layer in enumerate(layers):
        _keys(layer, _LAYER_KEYS, f"layer {index}")
        nin = _dimension(layer["nin"], f"layer {index} nin")
        nout = _dimension(layer["nout"], f"layer {index} nout")
        current = layer["activation"]
        if type(current) is not str or current not in _ACTIVATIONS:
            raise ValueError(f"layer {index} has unsupported activation")
        if prior is not None and nin != prior:
            raise ValueError(f"layer {index} input width does not match previous output")
        if activation is not None and current != activation:
            raise ValueError("existing MLP requires one activation for all layers")
        activation, prior = current, nout
        count += nout * (nin + 1)
        if count > MAX_PARAMETERS:
            raise ValueError(f"checkpoint exceeds {MAX_PARAMETERS} parameters")
    params = data["parameters"]
    if type(params) is not list or len(params) != count:
        raise ValueError(f"parameters must contain exactly {count} values")
    return kinds[kind], layers, [_number(p, f"parameter {i}") for i, p in enumerate(params)]


def to_dict(model: MLP) -> dict[str, Any]:
    """Capture a supported, unmodified MLP or Sequential as schema v1 data."""
    if type(model) not in (MLP, Sequential):
        raise TypeError("checkpoint supports only exact MLP and Sequential instances")
    if set(vars(model)) != {"layers"} or type(model.layers) is not list:
        raise ValueError("model structure has been modified")
    layers = []
    values = []
    previous = None
    seen = set()
    if not 1 <= len(model.layers) <= MAX_LAYERS:
        raise ValueError("model has an unsupported layer count")
    for layer in model.layers:
        if type(layer) is not Layer or set(vars(layer)) != {"neurons"}:
            raise ValueError("model structure has been modified")
        if type(layer.neurons) is not list or not layer.neurons:
            raise ValueError("model structure has been modified")
        first = layer.neurons[0]
        if (type(first) is not Neuron
                or set(vars(first)) != {"w", "b", "activation", "nin"}
                or type(first.nin) is not int):
            raise ValueError("model structure has been modified")
        nin, nout, activation = first.nin, len(layer.neurons), first.activation
        if previous is not None and nin != previous:
            raise ValueError("model layers are disconnected")
        for neuron in layer.neurons:
            if (type(neuron) is not Neuron or set(vars(neuron)) != {"w", "b", "activation", "nin"}
                    or type(neuron.nin) is not int or neuron.nin != nin
                    or neuron.activation != activation
                    or type(neuron.w) is not list or len(neuron.w) != nin):
                raise ValueError("model structure has been modified")
            for parameter in [*neuron.w, neuron.b]:
                if type(parameter) is not Value or parameter._prev or parameter._op:
                    raise ValueError("model contains a non-leaf parameter")
                if id(parameter) in seen:
                    raise ValueError("model contains shared parameters")
                seen.add(id(parameter))
                values.append(_number(parameter.data, "parameter"))
        layers.append({"nin": nin, "nout": nout, "activation": activation})
        previous = nout
    data = {"schema_version": 1, "model_kind": type(model).__name__,
            "layers": layers, "parameters": values}
    _validate(data)
    return data


def from_dict(data: Any) -> MLP:
    """Validate the entire checkpoint before allocating a fresh model."""
    kind, layers, values = _validate(data)
    model = kind(layers[0]["nin"], [layer["nout"] for layer in layers],
                 activation=layers[0]["activation"], seed=0)
    for parameter, value in zip(model.parameters(), values, strict=True):
        parameter.data = value
    return model


def dumps(model: MLP) -> str:
    """Return deterministic, finite JSON."""
    return json.dumps(to_dict(model), ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _check_depth(text: str) -> None:
    depth = 0
    quoted = escaped = False
    for char in text:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "[{":
            depth += 1
            if depth > _MAX_JSON_DEPTH:
                raise ValueError("checkpoint JSON is too deeply nested")
        elif char in "]}":
            depth -= 1


def loads(text: str) -> MLP:
    """Load bounded JSON without object hooks that instantiate Python objects."""
    if type(text) is not str:
        raise TypeError("checkpoint JSON must be a string")
    try:
        size = len(text.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise ValueError("checkpoint JSON is not valid UTF-8 text") from exc
    if size > MAX_BYTES:
        raise ValueError(f"checkpoint exceeds {MAX_BYTES} bytes")
    _check_depth(text)
    try:
        data = json.loads(text, object_pairs_hook=_unique_pairs,
                          parse_constant=lambda value: (_ for _ in ()).throw(
                              ValueError(f"non-finite JSON constant: {value}")))
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("malformed checkpoint JSON") from exc
    return from_dict(data)


def load(path: str | os.PathLike[str]) -> MLP:
    """Load a checkpoint file with an 8 MiB read limit."""
    with open(path, "rb") as file:
        raw = file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError(f"checkpoint exceeds {MAX_BYTES} bytes")
    try:
        return loads(raw.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise ValueError("checkpoint is not UTF-8") from exc


def save(model: MLP, path: str | os.PathLike[str]) -> None:
    """Atomically replace a checkpoint in the destination directory."""
    payload = dumps(model).encode("utf-8")
    if len(payload) > MAX_BYTES:
        raise ValueError(f"checkpoint exceeds {MAX_BYTES} bytes")
    destination = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", prefix=f".{destination.name}.",
                                         suffix=".tmp", dir=destination.parent, delete=False) as file:
            temporary = Path(file.name)
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
