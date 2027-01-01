import json
from pathlib import Path

import pytest

from gradforge import MLP, Adam, Sequential, Value, checkpoint
from gradforge.checkpoint import (
    MAX_BYTES,
    MAX_LAYERS,
    MAX_PARAMETERS,
    dumps,
    from_dict,
    load,
    loads,
    save,
    to_dict,
)
from gradforge.datasets import xor
from gradforge.lab import run_experiment
from gradforge.losses import binary_cross_entropy
from gradforge.trace import validate_trace


@pytest.mark.parametrize("kind", [MLP, Sequential])
@pytest.mark.parametrize("activation", ["tanh", "relu", "sigmoid", "linear"])
@pytest.mark.parametrize("widths", [[1], [3, 1]])
def test_exact_round_trip(kind, activation, widths, tmp_path):
    model = kind(2, widths, activation=activation, seed=7)
    path = tmp_path / "model.json"
    before = [model(x)[0].data for x in ([0.2, -0.4], [1.0, 0.5])]
    serialized = dumps(model)
    save(model, path)
    restored = load(path)
    assert type(restored) is kind
    assert restored is not model
    assert path.read_text() == serialized
    assert dumps(restored) == serialized
    assert [p.data for p in restored.parameters()] == [p.data for p in model.parameters()]
    assert all(a is not b for a, b in zip(model.parameters(), restored.parameters(), strict=True))
    assert [restored(x)[0].data for x in ([0.2, -0.4], [1.0, 0.5])] == before
    assert all(p.grad == 0 for p in restored.parameters())
    assert loads(serialized).parameters()[0].data == model.parameters()[0].data
    assert from_dict(to_dict(model)).parameters()[-1].data == model.parameters()[-1].data


def test_gradient_and_trace_equivalence():
    model = MLP(2, [2, 1], activation="tanh", seed=3)
    restored = loads(dumps(model))
    first = model([0.3, -0.7])[0]
    second = restored([0.3, -0.7])[0]
    first.backward()
    second.backward()
    assert [p.grad for p in model.parameters()] == [p.grad for p in restored.parameters()]
    trace = first.backward_trace()
    other = second.backward_trace()
    validate_trace(trace)
    validate_trace(other)
    assert trace == other
    restored.parameters()[0].data += 1
    assert model.parameters()[0].data != restored.parameters()[0].data


@pytest.mark.parametrize("assigned", [1, -2, 0.0, 1.25])
def test_assigned_numeric_parameters_are_byte_stable(assigned):
    model = MLP(1, [1], seed=1)
    model.parameters()[0].data = assigned
    before = dumps(model)
    assert dumps(loads(before)) == before
    assert type(to_dict(model)["parameters"][0]) is float


def test_trained_xor_save_reload_evaluation(tmp_path):
    dataset = xor()
    model = MLP(dataset.features, [4, 1], activation="sigmoid", seed=7)
    optimizer = Adam(model.parameters(), lr=0.03)
    run_experiment(model, optimizer, dataset.xs, dataset.ys,
                   epochs=200, loss="bce", batch_size=2, seed=11)

    def evaluate(current):
        predictions = [current(row)[0] for row in dataset.xs]
        return ([p.data for p in predictions],
                binary_cross_entropy(predictions, dataset.ys).data,
                sum((p.data >= 0.5) == (y == 1) for p, y in zip(
                    predictions, dataset.ys, strict=True)) / len(dataset.ys))

    before = evaluate(model)
    path = tmp_path / "trained.json"
    save(model, path)
    restored = load(path)
    assert restored is not model
    assert evaluate(restored) == before
    assert before[2] == 1.0


def test_resource_boundaries(tmp_path):
    base = to_dict(MLP(1, [1], seed=1))
    base["layers"] = [{"nin": 1, "nout": 1, "activation": "tanh"}
                      for _ in range(MAX_LAYERS)]
    base["parameters"] = [0.0] * (2 * MAX_LAYERS)
    assert len(from_dict(base).layers) == MAX_LAYERS
    base["layers"].append({"nin": 1, "nout": 1, "activation": "tanh"})
    with pytest.raises(ValueError, match="layers"):
        from_dict(base)

    base = to_dict(MLP(1, [1], seed=1))
    base["layers"][0]["nout"] = MAX_PARAMETERS // 2
    base["parameters"] = [0.0] * MAX_PARAMETERS
    assert len(from_dict(base).parameters()) == MAX_PARAMETERS
    base["layers"][0]["nout"] += 1
    with pytest.raises(ValueError, match="exceeds"):
        from_dict(base)

    compact = dumps(MLP(1, [1], seed=1))
    exact = compact + " " * (MAX_BYTES - len(compact.encode("utf-8")))
    assert len(exact.encode("utf-8")) == MAX_BYTES
    path = tmp_path / "bounded.json"
    path.write_text(exact)
    assert load(path)([0.5])[0].data == loads(exact)([0.5])[0].data
    with pytest.raises(ValueError, match="exceeds"):
        loads(exact + " ")
    path.write_text(exact + " ")
    with pytest.raises(ValueError, match="exceeds"):
        load(path)


@pytest.mark.parametrize("change", [
    lambda d: d.update(schema_version=2),
    lambda d: d.update(schema_version=True),
    lambda d: d.update(model_kind="Linear"),
    lambda d: d.update(model_kind=None),
    lambda d: d.update(extra=1),
    lambda d: d.pop("parameters"),
    lambda d: d.update(layers=[]),
    lambda d: d["layers"][0].update(nin=True),
    lambda d: d["layers"][0].update(nout=0),
    lambda d: d["layers"][0].update(activation="gelu"),
    lambda d: d["layers"][0].update(extra=1),
    lambda d: d["layers"][1].update(nin=3),
    lambda d: d["layers"][1].update(activation="relu"),
    lambda d: d["parameters"].pop(),
    lambda d: d["parameters"].append(1),
    lambda d: d["parameters"].__setitem__(0, True),
    lambda d: d["parameters"].__setitem__(0, float("nan")),
    lambda d: d["parameters"].__setitem__(0, float("inf")),
    lambda d: d["layers"].__setitem__(0, {"nin": 2}),
    lambda d: d.update(layers=d["layers"] * (MAX_LAYERS + 1)),
    lambda d: d["layers"][0].update(nout=MAX_PARAMETERS),
])
def test_rejects_invalid_schema_before_allocation(change, monkeypatch):
    data = to_dict(MLP(2, [2, 1], seed=1))
    change(data)
    def no_allocation(*args, **kwargs):
        raise AssertionError("allocated before validation")
    monkeypatch.setattr(MLP, "__init__", no_allocation)
    with pytest.raises(ValueError):
        from_dict(data)


@pytest.mark.parametrize("text", [
    '{"schema_version":1,"schema_version":1}',
    '{"schema_version":NaN}',
    '{"schema_version":Infinity}',
    "{bad",
    "[" * 40 + "0" + "]" * 40,
    "0" * (MAX_BYTES + 1),
])
def test_rejects_bad_json(text):
    with pytest.raises(ValueError):
        loads(text)


def test_rejects_duplicate_layer_key():
    text = dumps(MLP(1, [1], seed=1)).replace('"nin":1', '"nin":1,"nin":1')
    with pytest.raises(ValueError, match="duplicate"):
        loads(text)


def test_load_rejects_invalid_utf8_and_oversize(tmp_path):
    path = tmp_path / "model.json"
    path.write_bytes(b"\xff")
    with pytest.raises(ValueError, match="UTF-8"):
        load(path)
    path.write_bytes(b" " * (MAX_BYTES + 1))
    with pytest.raises(ValueError, match="exceeds"):
        load(path)


def test_rejects_subclasses_and_modified_models():
    class Custom(MLP):
        pass
    with pytest.raises(TypeError):
        to_dict(Custom(1, [1]))
    model = MLP(2, [1], seed=1)
    model.layers[0].neurons[0].w[0] = Value(0.1, (Value(0.2),), "+")
    with pytest.raises(ValueError):
        to_dict(model)
    model = MLP(2, [1], seed=1)
    model.layers[0].neurons[0].w[1] = model.layers[0].neurons[0].w[0]
    with pytest.raises(ValueError, match="shared"):
        to_dict(model)
    model = MLP(2, [2, 1], seed=1)
    model.layers[1].neurons[0].nin = 3
    with pytest.raises(ValueError):
        to_dict(model)


def test_atomic_failed_write_preserves_destination_and_cleans_temp(tmp_path, monkeypatch):
    destination = tmp_path / "model.json"
    original = MLP(2, [1], seed=1)
    save(original, destination)
    before = destination.read_bytes()
    replacement = MLP(2, [1], seed=2)
    def fail_replace(source, target):
        assert Path(source).exists()
        assert Path(target).read_bytes() == before
        raise OSError("simulated replace failure")
    monkeypatch.setattr(checkpoint.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failure"):
        save(replacement, destination)
    assert destination.read_bytes() == before
    assert list(tmp_path.iterdir()) == [destination]


def test_atomic_failed_write_cleanup(tmp_path, monkeypatch):
    destination = tmp_path / "model.json"
    save(MLP(1, [1], seed=1), destination)
    before = destination.read_bytes()
    original = checkpoint.tempfile.NamedTemporaryFile
    class FailingFile:
        def __init__(self, wrapped):
            self.wrapped = wrapped
            self.name = wrapped.name
        def __enter__(self):
            self.wrapped.__enter__()
            return self
        def __exit__(self, *args):
            return self.wrapped.__exit__(*args)
        def write(self, payload):
            self.wrapped.write(payload[:5])
            raise OSError("simulated write failure")
    monkeypatch.setattr(checkpoint.tempfile, "NamedTemporaryFile",
                        lambda **kwargs: FailingFile(original(**kwargs)))
    with pytest.raises(OSError, match="write failure"):
        save(MLP(1, [1], seed=2), destination)
    assert destination.read_bytes() == before
    assert list(tmp_path.iterdir()) == [destination]


def test_canonical_json_keys():
    data = json.loads(dumps(MLP(1, [1], seed=1)))
    assert list(data) == ["schema_version", "model_kind", "layers", "parameters"]
