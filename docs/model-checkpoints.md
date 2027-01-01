# Model checkpoints (schema v1)

`gradforge.checkpoint` stores existing width-configured `MLP` and `Sequential`
models as strict JSON. It uses only the Python standard library. The supported
activations are exactly those in `gradforge.nn.Neuron`: `tanh`, `relu`,
`sigmoid`, and `linear`. It does not add modules or change the graph, trace,
training history, or browser training lab schemas.

```python
from gradforge import MLP
from gradforge.checkpoint import save, load

model = MLP(2, [4, 1], activation="sigmoid", seed=7)
# Train model here.
save(model, "model.json")
restored = load("model.json")  # independent model with identical parameters
```

Run `python examples/checkpoint_xor.py` for a deterministic XOR train, save,
reload and evaluate demonstration. It writes `xor.checkpoint.json` in the
current directory. The example checks exact predictions, loss and binary
accuracy after reload. Its evaluation is a fresh forward pass; training-lab
epoch loss is measured before each batch update and is a different quantity.

## API

- `to_dict(model)` and `from_dict(data)` convert between a supported model and
  a validated schema-v1 dictionary. `from_dict` returns a fresh model.
- `dumps(model)` and `loads(text)` convert between a model and deterministic
  compact JSON text. `loads` rejects duplicate keys and malformed JSON.
- `save(model, path)` and `load(path)` work with paths. Save writes and flushes
  a temporary file in the destination directory, then atomically replaces the
  destination; a failed write or replace leaves an existing destination intact
  and removes the temporary file. This is an atomic replacement guarantee, not
  a power-loss durability guarantee: the parent directory is not synced after
  replacement. As with any filesystem write, the directory should be trusted
  and writable.

Only exact `MLP` and width-configured `Sequential` instances are supported.
Subclasses and structurally modified models are rejected. This is a model
snapshot, not a general Python object serialization format.

## JSON format

```json
{
  "schema_version": 1,
  "model_kind": "MLP",
  "layers": [
    {"nin": 2, "nout": 2, "activation": "sigmoid"},
    {"nin": 2, "nout": 1, "activation": "sigmoid"}
  ],
  "parameters": [0.1, 0.2, 0.0, 0.3, 0.4, 0.0, 0.5, 0.6, 0.0]
}
```

All fields are required; unknown fields and unsupported versions are rejected.
`model_kind` is `MLP` or `Sequential`. `layers` is ordered and each layer's
`nin` must match the prior `nout`. Existing MLPs use one activation across all
layers. `parameters` is flat in the existing order: layers, neurons within
each layer, weights then bias. A layer contributes `nout * (nin + 1)` values.
All dimensions are positive integers (booleans are invalid), and parameter
values must be finite numbers. Duplicate JSON keys and nonstandard `NaN` or
`Infinity` constants are rejected. Accepted integer and float parameter values
are normalized to finite JSON floats, matching `Value` semantics.

The 8 MiB limit applies to serialized UTF-8 JSON text and files handled by
`loads`, `load`, and `save`; it does not apply to an already constructed
dictionary passed to `from_dict`. Both input forms enforce 64 layers and
100,000 parameters, plus strict structure and dimensions before model
allocation. JSON nesting depth is capped at 32, and file input is bounded
before decoding. Invalid data raises `ValueError` or `TypeError`; filesystem
failures propagate as `OSError`.

Checkpoints contain no optimizer moments, learning rate, gradient values,
random state, training history, or dataset. Reloaded predictions and gradients
match for the same input, but a checkpoint does **not** guarantee identical
resumed training, especially with stateful optimizers such as Adam and
Momentum. Schema migration and arbitrary module composition are not supported
in v1. Do not load files from an untrusted mutable directory while another
process can replace them.
