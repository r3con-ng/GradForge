const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const { test } = require("node:test");

const Lab = require("../visualizer/lab.js");

const XOR_CONFIG = {
  dataset: "xor",
  lr: 0.03,
  epochs: 12,
  batch_size: 2,
  seed: 11,
  optimizer: "Adam",
  hidden: 4,
  activation: "tanh",
  loss: "bce",
};

function pythonReference(config) {
  const source = `
import json
from gradforge import MLP, SGD, Adam, Momentum
from gradforge.datasets import xor, and_gate, or_gate, linear_regression
from gradforge.lab import run_experiment

datasets = {
    "xor": xor,
    "and": and_gate,
    "or": or_gate,
    "linear_regression": linear_regression,
}
cfg = json.loads(${JSON.stringify(JSON.stringify(config))})
dataset = datasets[cfg["dataset"]]()
hidden = cfg["hidden"]
nouts = [hidden, 1] if hidden > 0 else [1]
model = MLP(dataset.features, nouts, activation=cfg["activation"], seed=cfg["seed"])
optimizer_cls = {"SGD": SGD, "Momentum": Momentum, "Adam": Adam}[cfg["optimizer"]]
optimizer = optimizer_cls(model.parameters(), lr=cfg["lr"])
history = run_experiment(
    model, optimizer, dataset.xs, dataset.ys,
    epochs=cfg["epochs"], loss=cfg["loss"], batch_size=cfg["batch_size"],
    seed=cfg["seed"], threshold=cfg.get("threshold", 0.5),
)
print(history.to_json())
`;
  return JSON.parse(
    execFileSync(process.env.PYTHON || "python", ["-c", source], {
      cwd: require("node:path").join(__dirname, ".."),
      encoding: "utf8",
    }),
  );
}

function assertHistoryMatchesReference(actual, reference) {
  assert.deepEqual(Object.keys(actual), ["schema_version", "config", "epochs"]);
  assert.equal(actual.schema_version, 1);
  assert.deepEqual(Object.keys(actual.config), Object.keys(reference.config));
  assert.deepEqual(actual.config, reference.config);
  assert.equal(actual.epochs.length, reference.epochs.length);
  for (const [index, expected] of reference.epochs.entries()) {
    const record = actual.epochs[index];
    assert.deepEqual(Object.keys(record), Object.keys(expected));
    assert.equal(record.epoch, expected.epoch);
    assert.equal(record.accuracy, expected.accuracy);
    assert.ok(
      Math.abs(record.loss - expected.loss) <=
        Math.max(1e-11, 1e-11 * Math.abs(expected.loss)),
      `loss mismatch at epoch ${expected.epoch}: ${record.loss} vs ${expected.loss}`,
    );
  }
}

test("built-in datasets match the Python training-lab datasets", () => {
  assert.deepEqual(
    Object.keys(Lab.DATASETS),
    ["xor", "and", "or", "linear_regression"],
  );
  assert.deepEqual(Lab.DATASETS.xor.xs, [
    [0, 0], [0, 1], [1, 0], [1, 1],
  ]);
  assert.deepEqual(Lab.DATASETS.xor.ys, [0, 1, 1, 0]);
  assert.deepEqual(Lab.DATASETS.and.ys, [0, 0, 0, 1]);
  assert.deepEqual(Lab.DATASETS.or.ys, [0, 1, 1, 1]);
  assert.deepEqual(Lab.DATASETS.linear_regression.xs, [[-2], [-1], [0], [1], [2]]);
  assert.deepEqual(Lab.DATASETS.linear_regression.ys, [-3, -1, 1, 3, 5]);
  assert.equal(Lab.DATASETS.linear_regression.binary, false);
  assert.ok(Object.isFrozen(Lab.DATASETS.xor.xs));
  assert.ok(Object.isFrozen(Lab.DATASETS.xor.xs[0]));
});

test("configuration validation rejects invalid and unbounded experiment settings", () => {
  const valid = Lab.validateConfig({ ...XOR_CONFIG, threshold: 0.5 });
  assert.equal(valid.epochs, 12);
  assert.equal(valid.threshold, 0.5);

  const cases = [
    [{ epochs: 0 }, "epochs"],
    [{ epochs: Lab.LIMITS.epochs.max + 1 }, "epochs"],
    [{ epochs: 2.5 }, "epochs"],
    [{ lr: 0 }, "lr"],
    [{ lr: Lab.LIMITS.learningRate.max + 0.1 }, "lr"],
    [{ lr: Number.NaN }, "lr"],
    [{ batch_size: 0 }, "batch_size"],
    [{ batch_size: 5 }, "batch_size"],
    [{ seed: -1 }, "seed"],
    [{ seed: Lab.LIMITS.seed.max + 1 }, "seed"],
    [{ seed: 1.2 }, "seed"],
    [{ hidden: -1 }, "hidden"],
    [{ hidden: Lab.LIMITS.hiddenUnits.max + 1 }, "hidden"],
    [{ hidden: 1.5 }, "hidden"],
    [{ dataset: "missing" }, "dataset"],
    [{ optimizer: "RMSProp" }, "optimizer"],
    [{ activation: "gelu" }, "activation"],
    [{ loss: "mae" }, "loss"],
    [{ dataset: "linear_regression", batch_size: 5, loss: "bce" }, "loss"],
    [{ threshold: 0.5, epochs: 1, loss: "mse", optimizer: "SGD" }, null],
  ];
  for (const [patch, field] of cases) {
    if (field === null) {
      const config = Lab.validateConfig({ ...XOR_CONFIG, ...patch });
      assert.equal(config.loss, "mse");
      continue;
    }
    assert.throws(
      () => Lab.validateConfig({ ...XOR_CONFIG, ...patch }),
      error => error instanceof Error && error.field === field,
      JSON.stringify(patch),
    );
  }
  assert.equal(Lab.LIMITS.epochs.max, 400);
});

test("XOR experiment is deterministic and matches the Python reference", () => {
  const first = Lab.runExperiment(XOR_CONFIG);
  const second = Lab.runExperiment(XOR_CONFIG);
  assert.deepEqual(first.toDict(), second.toDict());
  assert.equal(first.toJSON(), second.toJSON());

  const reference = pythonReference(XOR_CONFIG);
  assertHistoryMatchesReference(first.toDict(), reference);
  assert.equal(first.toDict().schema_version, 1);
  assert.equal(JSON.parse(first.toJSON()).schema_version, 1);
});

test("linear-regression MSE experiment matches Python and omits accuracy", () => {
  const config = {
    dataset: "linear_regression",
    lr: 0.05,
    epochs: 20,
    batch_size: 5,
    seed: 0,
    optimizer: "SGD",
    hidden: 0,
    activation: "linear",
    loss: "mse",
  };
  const history = Lab.runExperiment(config);
  const reference = pythonReference(config);
  assertHistoryMatchesReference(history.toDict(), reference);
  assert.ok(history.accuracies.every(value => value === null));
  assert.ok(history.losses.length === 20);
});

test("AND, OR, Momentum and mini-batch ordering match Python", () => {
  const configs = [
    { ...XOR_CONFIG, dataset: "and", epochs: 4, optimizer: "Momentum", lr: 0.04 },
    { ...XOR_CONFIG, dataset: "or", epochs: 4, hidden: 2, activation: "sigmoid" },
    { ...XOR_CONFIG, epochs: 4, batch_size: 3, seed: 99 },
  ];
  for (const config of configs) {
    assertHistoryMatchesReference(Lab.runExperiment(config).toDict(), pythonReference(config));
  }
});

test("runner exposes progress and rejects non-finite training", () => {
  const runner = Lab.createRunner({ ...XOR_CONFIG, epochs: 3 });
  assert.equal(runner.epochsCompleted, 0);
  assert.equal(runner.done, false);
  const seen = [];
  while (!runner.done) seen.push(runner.step().epoch);
  assert.deepEqual(seen, [1, 2, 3]);
  assert.equal(runner.getHistory().losses.length, 3);
  assert.throws(() => runner.step(), /complete/i);

  const explosive = {
    dataset: "linear_regression",
    lr: 1,
    epochs: 400,
    batch_size: 5,
    seed: 0,
    optimizer: "SGD",
    hidden: 8,
    activation: "linear",
    loss: "mse",
  };
  assert.throws(() => Lab.runExperiment(explosive), /Non-finite loss/);
});

test("validateConfig does not mutate the supplied object or datasets", () => {
  const input = { ...XOR_CONFIG };
  const normalized = Lab.validateConfig(input);
  assert.notEqual(normalized, input);
  normalized.batch_size = 1;
  assert.equal(input.batch_size, 2);
  assert.deepEqual(Lab.DATASETS.xor.xs[0], [0, 0]);
});
