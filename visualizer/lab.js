/*
 * Browser-side deterministic scalar training lab.
 * Mirrors gradforge.datasets, MLP, SGD/Momentum/Adam, losses and lab.run_experiment.
 * No dependencies, no network and no precomputed experiment results.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.GradForgeLab = factory();
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const LIMITS = Object.freeze({
    epochs: Object.freeze({ min: 1, max: 400 }),
    learningRate: Object.freeze({ min: 0.0001, max: 1 }),
    seed: Object.freeze({ min: 0, max: 2147483647 }),
    hiddenUnits: Object.freeze({ min: 0, max: 8 }),
  });

  function deepFreeze(value) {
    if (Array.isArray(value)) {
      value.forEach(deepFreeze);
      return Object.freeze(value);
    }
    if (value && typeof value === "object") {
      Object.values(value).forEach(deepFreeze);
      return Object.freeze(value);
    }
    return value;
  }

  function dataset(id, name, label, xs, ys, features, binary, description) {
    return deepFreeze({
      id,
      name,
      label,
      xs: xs.map(row => row.map(Number)),
      ys: ys.map(Number),
      features,
      binary,
      description,
    });
  }

  const DATASETS = deepFreeze({
    xor: dataset(
      "xor",
      "xor",
      "XOR",
      [[0, 0], [0, 1], [1, 0], [1, 1]],
      [0, 1, 1, 0],
      2,
      true,
      "Not linearly separable; a small hidden layer can learn the boundary.",
    ),
    and: dataset(
      "and",
      "and",
      "AND gate",
      [[0, 0], [0, 1], [1, 0], [1, 1]],
      [0, 0, 0, 1],
      2,
      true,
      "Linearly separable: output 1 only when both inputs are 1.",
    ),
    or: dataset(
      "or",
      "or",
      "OR gate",
      [[0, 0], [0, 1], [1, 0], [1, 1]],
      [0, 1, 1, 1],
      2,
      true,
      "Linearly separable: output 1 when either input is 1.",
    ),
    linear_regression: dataset(
      "linear_regression",
      "linear_regression",
      "Linear regression (y = 2x + 1)",
      [[-2], [-1], [0], [1], [2]],
      [-3, -1, 1, 3, 5],
      1,
      false,
      "Continuous targets for MSE training; accuracy is not defined.",
    ),
  });

  const DEFAULT_CONFIGS = deepFreeze({
    xor: {
      dataset: "xor", lr: 0.03, epochs: 200, batch_size: 2, seed: 7,
      optimizer: "Adam", hidden: 4, activation: "tanh", loss: "bce",
    },
    and: {
      dataset: "and", lr: 0.03, epochs: 200, batch_size: 2, seed: 7,
      optimizer: "Adam", hidden: 4, activation: "tanh", loss: "bce",
    },
    or: {
      dataset: "or", lr: 0.03, epochs: 200, batch_size: 2, seed: 7,
      optimizer: "Adam", hidden: 4, activation: "tanh", loss: "bce",
    },
    linear_regression: {
      dataset: "linear_regression", lr: 0.05, epochs: 120, batch_size: 5, seed: 0,
      optimizer: "SGD", hidden: 0, activation: "linear", loss: "mse",
    },
  });

  function defaultConfig(datasetId) {
    if (!Object.hasOwn(DATASETS, datasetId)) {
      const error = new Error("Unknown dataset.");
      error.field = "dataset";
      throw error;
    }
    return { ...DEFAULT_CONFIGS[datasetId] };
  }

  /* CPython random.Random-compatible MT19937 for integer seeds. */
  const MT_N = 624;
  const MT_M = 397;
  const MATRIX_A = 0x9908b0df;
  const UPPER_MASK = 0x80000000;
  const LOWER_MASK = 0x7fffffff;

  class PythonRandom {
    constructor(seed) {
      if (typeof seed !== "number" || !Number.isSafeInteger(seed)) {
        throw new TypeError("seed must be an integer");
      }
      this.mt = new Uint32Array(MT_N);
      this.index = MT_N;
      this._seedInt(seed);
    }

    _seedInt(value) {
      let n = value < 0 ? -value : value;
      const keys = [];
      if (n === 0) keys.push(0);
      else {
        while (n > 0) {
          keys.push(n % 0x100000000);
          n = Math.floor(n / 0x100000000);
        }
      }
      this._initByArray(keys);
    }

    _initGenrand(seed) {
      this.mt[0] = seed >>> 0;
      for (let i = 1; i < MT_N; i++) {
        const prev = this.mt[i - 1];
        this.mt[i] = (Math.imul(1812433253, prev ^ (prev >>> 30)) + i) >>> 0;
      }
      this.index = MT_N;
    }

    _initByArray(key) {
      this._initGenrand(19650218);
      let i = 1;
      let j = 0;
      let k = Math.max(MT_N, key.length);
      for (; k > 0; k--) {
        const prev = this.mt[i - 1];
        const mixed = (this.mt[i] ^ Math.imul(prev ^ (prev >>> 30), 1664525)) >>> 0;
        this.mt[i] = (mixed + key[j] + j) >>> 0;
        i++;
        j++;
        if (i >= MT_N) { this.mt[0] = this.mt[MT_N - 1]; i = 1; }
        if (j >= key.length) j = 0;
      }
      for (let count = MT_N - 1; count > 0; count--) {
        const prev = this.mt[i - 1];
        const mixed = (this.mt[i] ^ Math.imul(prev ^ (prev >>> 30), 1566083941)) >>> 0;
        this.mt[i] = (mixed - i) >>> 0;
        i++;
        if (i >= MT_N) { this.mt[0] = this.mt[MT_N - 1]; i = 1; }
      }
      this.mt[0] = 0x80000000;
      this.index = MT_N;
    }

    _twist() {
      for (let i = 0; i < MT_N; i++) {
        const y = ((this.mt[i] & UPPER_MASK) | (this.mt[(i + 1) % MT_N] & LOWER_MASK)) >>> 0;
        const mag = (y & 1) ? MATRIX_A : 0;
        this.mt[i] = (this.mt[(i + MT_M) % MT_N] ^ (y >>> 1) ^ mag) >>> 0;
      }
      this.index = 0;
    }

    _genrandUint32() {
      if (this.index >= MT_N) this._twist();
      let y = this.mt[this.index++];
      y ^= y >>> 11;
      y ^= (y << 7) & 0x9d2c5680;
      y ^= (y << 15) & 0xefc60000;
      y ^= y >>> 18;
      return y >>> 0;
    }

    random() {
      const a = this._genrandUint32() >>> 5;
      const b = this._genrandUint32() >>> 6;
      return (a * 67108864 + b) * (1 / 9007199254740992);
    }

    uniform(a, b) {
      return a + (b - a) * this.random();
    }

    getrandbits(k) {
      if (k <= 0) return 0;
      return this._genrandUint32() >>> (32 - k);
    }

    randbelow(n) {
      const k = 32 - Math.clz32(n);
      let r = this.getrandbits(k);
      while (r >= n) r = this.getrandbits(k);
      return r;
    }

    shuffle(x) {
      for (let i = x.length - 1; i > 0; i--) {
        const j = this.randbelow(i + 1);
        [x[i], x[j]] = [x[j], x[i]];
      }
    }
  }

  class Value {
    constructor(data, children = [], op = "", label = "") {
      if (typeof data !== "number") throw new TypeError("Value data must be numeric");
      this.data = data;
      this.grad = 0;
      this._prev = children.slice();
      this._op = op;
      this.label = label;
      this._backward = () => {};
    }

    static _c(x) {
      if (x instanceof Value) return x;
      if (typeof x !== "number") throw new TypeError("Expected a Value or number");
      return new Value(x);
    }

    _applyGrad(slot, local) {
      this._prev[slot].grad += local * this.grad;
    }

    add(x) {
      x = Value._c(x);
      const out = new Value(this.data + x.data, [this, x], "+");
      out._backward = () => {
        out._applyGrad(0, 1);
        out._applyGrad(1, 1);
      };
      return out;
    }

    mul(x) {
      x = Value._c(x);
      const out = new Value(this.data * x.data, [this, x], "*");
      out._backward = () => {
        out._applyGrad(0, x.data);
        out._applyGrad(1, this.data);
      };
      return out;
    }

    neg() {
      return this.mul(-1);
    }

    sub(x) {
      return this.add(Value._c(x).neg());
    }

    div(x) {
      x = Value._c(x);
      if (x.data === 0) throw new Error("Cannot divide by zero");
      return this.mul(x.pow(-1));
    }

    pow(p) {
      if (typeof p !== "number") throw new TypeError("Exponent must be a real scalar");
      p = Number(p);
      const out = new Value(this.data ** p, [this], `**${p}`);
      out._backward = () => out._applyGrad(0, p * (this.data ** (p - 1)));
      return out;
    }

    exp() {
      const out = new Value(Math.exp(this.data), [this], "exp");
      out._backward = () => out._applyGrad(0, out.data);
      return out;
    }

    log() {
      if (this.data <= 0) throw new Error("log requires a positive value");
      const out = new Value(Math.log(this.data), [this], "log");
      out._backward = () => out._applyGrad(0, 1 / this.data);
      return out;
    }

    relu() {
      const out = new Value(Math.max(0, this.data), [this], "ReLU");
      out._backward = () => out._applyGrad(0, this.data > 0 ? 1 : 0);
      return out;
    }

    tanh() {
      const t = Math.tanh(this.data);
      const out = new Value(t, [this], "tanh");
      out._backward = () => out._applyGrad(0, 1 - t * t);
      return out;
    }

    sigmoid() {
      let s;
      if (this.data >= 0) {
        const z = Math.exp(-this.data);
        s = 1 / (1 + z);
      } else {
        const z = Math.exp(this.data);
        s = z / (1 + z);
      }
      const out = new Value(s, [this], "sigmoid");
      out._backward = () => out._applyGrad(0, s * (1 - s));
      return out;
    }

    _topologicalOrder() {
      const topo = [];
      const seen = new Set();
      const stack = [[this, false]];
      while (stack.length) {
        const [node, done] = stack.pop();
        if (done) { topo.push(node); continue; }
        if (seen.has(node)) continue;
        seen.add(node);
        stack.push([node, true]);
        for (let i = node._prev.length - 1; i >= 0; i--) {
          const child = node._prev[i];
          if (!seen.has(child)) stack.push([child, false]);
        }
      }
      return topo;
    }

    backward(reset = true) {
      const topo = this._topologicalOrder();
      const previous = reset ? null : topo.map(node => node.grad);
      for (const node of topo) node.grad = 0;
      this.grad = 1;
      try {
        for (let i = topo.length - 1; i >= 0; i--) topo[i]._backward();
      } catch (error) {
        if (previous) topo.forEach((node, i) => { node.grad = previous[i]; });
        throw error;
      }
      if (previous) topo.forEach((node, i) => { node.grad += previous[i]; });
    }
  }

  class Neuron {
    constructor(nin, activation, rng) {
      if (!(nin >= 1)) throw new Error("nin must be positive");
      if (!["tanh", "relu", "sigmoid", "linear"].includes(activation)) {
        throw new Error("Unsupported activation");
      }
      this.w = Array.from({ length: nin }, (_, i) =>
        new Value(rng.uniform(-1, 1), [], "", `w${i}`));
      this.b = new Value(0, [], "", "bias");
      this.activation = activation;
      this.nin = nin;
    }

    call(x) {
      if (x.length !== this.nin) {
        throw new Error(`Expected ${this.nin} inputs, received ${x.length}`);
      }
      let z = this.b;
      for (let i = 0; i < this.nin; i++) z = z.add(this.w[i].mul(x[i]));
      switch (this.activation) {
        case "tanh": return z.tanh();
        case "relu": return z.relu();
        case "sigmoid": return z.sigmoid();
        default: return z;
      }
    }

    parameters() {
      return [...this.w, this.b];
    }
  }

  class Layer {
    constructor(nin, nout, activation, rng) {
      if (!(nout >= 1)) throw new Error("nout must be positive");
      this.neurons = Array.from({ length: nout }, () => new Neuron(nin, activation, rng));
    }

    call(x) {
      return this.neurons.map(neuron => neuron.call(x));
    }

    parameters() {
      return this.neurons.flatMap(neuron => neuron.parameters());
    }
  }

  class MLP {
    constructor(nin, nouts, activation = "tanh", seed = 0) {
      if (!nouts.length) throw new Error("nouts cannot be empty");
      const rng = new PythonRandom(seed);
      const sizes = [nin, ...nouts];
      this.layers = nouts.map((_, index) =>
        new Layer(sizes[index], sizes[index + 1], activation, rng));
    }

    call(x) {
      let values = x;
      for (const layer of this.layers) values = layer.call(values);
      return [...values];
    }

    parameters() {
      return this.layers.flatMap(layer => layer.parameters());
    }
  }

  class Optimizer {
    constructor(parameters, lr) {
      this.parameters = [...parameters];
      if (!(lr > 0)) throw new Error("Learning rate must be positive");
      this.lr = lr;
    }

    zeroGrad() {
      for (const p of this.parameters) p.grad = 0;
    }
  }

  class SGD extends Optimizer {
    step() {
      for (const p of this.parameters) p.data -= this.lr * p.grad;
    }
  }

  class Momentum extends Optimizer {
    constructor(parameters, lr, momentum = 0.9) {
      super(parameters, lr);
      if (!(momentum >= 0 && momentum < 1)) {
        throw new Error("momentum must be in [0,1)");
      }
      this.momentum = momentum;
      this.velocity = this.parameters.map(() => 0);
    }

    step() {
      this.parameters.forEach((p, i) => {
        this.velocity[i] = this.momentum * this.velocity[i] + p.grad;
        p.data -= this.lr * this.velocity[i];
      });
    }
  }

  class Adam extends Optimizer {
    constructor(parameters, lr, beta1 = 0.9, beta2 = 0.999, eps = 1e-8) {
      super(parameters, lr);
      if (!(beta1 >= 0 && beta1 < 1 && beta2 >= 0 && beta2 < 1 && eps > 0)) {
        throw new Error("Invalid Adam hyperparameters");
      }
      this.beta1 = beta1;
      this.beta2 = beta2;
      this.eps = eps;
      this.t = 0;
      this.m = this.parameters.map(() => 0);
      this.v = this.parameters.map(() => 0);
    }

    step() {
      this.t += 1;
      this.parameters.forEach((p, i) => {
        this.m[i] = this.beta1 * this.m[i] + (1 - this.beta1) * p.grad;
        this.v[i] = this.beta2 * this.v[i] + (1 - this.beta2) * p.grad ** 2;
        const mh = this.m[i] / (1 - this.beta1 ** this.t);
        const vh = this.v[i] / (1 - this.beta2 ** this.t);
        p.data -= this.lr * mh / (vh ** 0.5 + this.eps);
      });
    }
  }

  function mse(predictions, targets) {
    if (!predictions.length || predictions.length !== targets.length) {
      throw new Error("Need equal non-empty predictions and targets");
    }
    let total = new Value(0);
    predictions.forEach((p, i) => {
      total = total.add(p.sub(targets[i]).pow(2));
    });
    return total.div(new Value(predictions.length));
  }

  function binaryCrossEntropy(predictions, targets, eps = 1e-7) {
    if (!(eps > 0 && eps < 0.5)) throw new Error("eps must be between 0 and 0.5");
    if (!predictions.length || predictions.length !== targets.length) {
      throw new Error("Need equal non-empty predictions and targets");
    }
    const terms = predictions.map((p, i) => {
      const target = targets[i];
      if (target !== 0 && target !== 1) throw new Error("BCE targets must be 0 or 1");
      const c = new Value(Math.min(Math.max(p.data, eps), 1 - eps), [p], "clip");
      c._backward = () => {
        const derivative = p.data > eps && p.data < 1 - eps ? 1 : 0;
        c._applyGrad(0, derivative);
      };
      const left = c.log().mul(new Value(target));
      const right = new Value(1).sub(c).log().mul(new Value(1 - target));
      return left.add(right).neg();
    });
    let total = new Value(0);
    for (const term of terms) total = total.add(term);
    return total.div(new Value(predictions.length));
  }

  function invalid(field, message) {
    const error = new Error(message);
    error.field = field;
    return error;
  }

  function requireInteger(value, field, label, min, max) {
    if (typeof value !== "number" || !Number.isInteger(value) || value < min || value > max) {
      throw invalid(field, `${label} must be an integer between ${min} and ${max}.`);
    }
    return value;
  }

  function normalizeConfig(config) {
    if (!config || typeof config !== "object") throw invalid("config", "Experiment settings are missing.");
    const datasetId = config.dataset;
    if (typeof datasetId !== "string" || !Object.hasOwn(DATASETS, datasetId)) {
      throw invalid("dataset", "Choose a supported dataset.");
    }
    const dataset = DATASETS[datasetId];
    const lr = config.lr;
    if (
      typeof lr !== "number" || !Number.isFinite(lr) ||
      lr < LIMITS.learningRate.min || lr > LIMITS.learningRate.max
    ) {
      throw invalid(
        "lr",
        `Learning rate must be between ${LIMITS.learningRate.min} and ${LIMITS.learningRate.max}.`,
      );
    }
    const epochs = requireInteger(
      config.epochs, "epochs", "Epochs", LIMITS.epochs.min, LIMITS.epochs.max,
    );
    const batchSize = requireInteger(
      config.batch_size, "batch_size", "Batch size", 1, dataset.xs.length,
    );
    const seed = requireInteger(
      config.seed, "seed", "Seed", LIMITS.seed.min, LIMITS.seed.max,
    );
    if (!["SGD", "Momentum", "Adam"].includes(config.optimizer)) {
      throw invalid("optimizer", "Choose SGD, Momentum or Adam.");
    }
    const hidden = requireInteger(
      config.hidden, "hidden", "Hidden units",
      LIMITS.hiddenUnits.min, LIMITS.hiddenUnits.max,
    );
    if (!["tanh", "relu", "sigmoid", "linear"].includes(config.activation)) {
      throw invalid("activation", "Choose a supported activation.");
    }
    if (!["bce", "mse"].includes(config.loss)) {
      throw invalid("loss", "Choose BCE or MSE loss.");
    }
    if (datasetId === "linear_regression" && config.loss === "bce") {
      throw invalid("loss", "BCE requires binary 0/1 targets; choose MSE for linear regression.");
    }
    const threshold = config.threshold === undefined ? 0.5 : config.threshold;
    if (typeof threshold !== "number" || !Number.isFinite(threshold) || !(threshold > 0 && threshold < 1)) {
      throw invalid("threshold", "Threshold must be between 0 and 1.");
    }
    return {
      dataset: datasetId,
      lr,
      epochs,
      batch_size: batchSize,
      seed,
      optimizer: config.optimizer,
      hidden,
      activation: config.activation,
      loss: config.loss,
      threshold,
    };
  }

  function validateConfig(config) {
    return normalizeConfig(config);
  }

  function assertFinite(value) {
    if (typeof value === "number" && !Number.isFinite(value)) {
      throw new Error("Non-finite number cannot be serialized to JSON.");
    }
    if (Array.isArray(value)) value.forEach(assertFinite);
    else if (value && typeof value === "object") Object.values(value).forEach(assertFinite);
  }

  class TrainingHistory {
    constructor(records, config) {
      this._records = records.map(record => ({ ...record }));
      this._config = {
        ...config,
        initial_parameters: [...config.initial_parameters],
      };
    }

    get records() { return this._records.map(record => ({ ...record })); }
    get config() {
      return { ...this._config, initial_parameters: [...this._config.initial_parameters] };
    }
    get losses() { return this._records.map(record => record.loss); }
    get accuracies() { return this._records.map(record => record.accuracy); }
    get length() { return this._records.length; }

    toDict() {
      return {
        schema_version: 1,
        config: this.config,
        epochs: this.records,
      };
    }

    toJSON(indent = 2) {
      const data = this.toDict();
      assertFinite(data);
      return JSON.stringify(data, null, indent);
    }

    to_dict() { return this.toDict(); }
    to_json(indent = 2) { return this.toJSON(indent); }
  }

  class ExperimentRunner {
    constructor(config) {
      this.config = normalizeConfig(config);
      this.dataset = DATASETS[this.config.dataset];
      const nouts = this.config.hidden > 0 ? [this.config.hidden, 1] : [1];
      this.model = new MLP(
        this.dataset.features, nouts, this.config.activation, this.config.seed,
      );
      const params = this.model.parameters();
      if (!params.length) throw new Error("optimizer has no parameters");
      if (this.config.optimizer === "SGD") this.optimizer = new SGD(params, this.config.lr);
      else if (this.config.optimizer === "Momentum") {
        this.optimizer = new Momentum(params, this.config.lr);
      } else this.optimizer = new Adam(params, this.config.lr);
      this.parameters = this.optimizer.parameters;
      this.rng = new PythonRandom(this.config.seed);
      this.indices = Array.from({ length: this.dataset.xs.length }, (_, i) => i);
      this.lossFn = this.config.loss === "bce" ? binaryCrossEntropy : mse;
      this.binaryTargets = this.dataset.ys.every(target => target === 0 || target === 1);
      this.records = [];
      this.done = false;
      this.historyConfig = {
        epochs: this.config.epochs,
        loss: this.config.loss,
        batch_size: this.config.batch_size,
        seed: this.config.seed,
        threshold: this.config.threshold,
        samples: this.dataset.xs.length,
        features: this.dataset.features,
        optimizer: this.config.optimizer,
        learning_rate: this.optimizer.lr,
        initial_parameters: this.parameters.map(parameter => parameter.data),
      };
    }

    get epochsCompleted() { return this.records.length; }

    step() {
      if (this.done) throw new Error("Experiment is already complete.");
      const { config, dataset } = this;
      this.rng.shuffle(this.indices);
      let epochLoss = 0;
      let correct = 0;
      for (let start = 0; start < dataset.xs.length; start += config.batch_size) {
        const batch = this.indices.slice(start, start + config.batch_size);
        const predictions = batch.map(index => this.model.call(dataset.xs[index])[0]);
        const targets = batch.map(index => dataset.ys[index]);
        const batchLoss = this.lossFn(predictions, targets);
        if (!Number.isFinite(batchLoss.data)) {
          throw new Error("Non-finite loss encountered; reduce the learning rate.");
        }
        this.optimizer.zeroGrad();
        batchLoss.backward();
        this.optimizer.step();
        epochLoss += batchLoss.data * batch.length;
        if (this.binaryTargets) {
          predictions.forEach((prediction, i) => {
            if ((prediction.data >= config.threshold) === (targets[i] === 1)) correct++;
          });
        }
      }
      const record = {
        epoch: this.records.length + 1,
        loss: epochLoss / dataset.xs.length,
        accuracy: this.binaryTargets ? correct / dataset.xs.length : null,
      };
      this.records.push(record);
      if (this.records.length >= config.epochs) this.done = true;
      return { ...record };
    }

    getHistory() {
      return new TrainingHistory(this.records, this.historyConfig);
    }
  }

  function createRunner(config) {
    return new ExperimentRunner(config);
  }

  function runExperiment(config, onEpoch) {
    const runner = createRunner(config);
    while (!runner.done) {
      const record = runner.step();
      if (typeof onEpoch === "function") onEpoch(record, runner);
    }
    return runner.getHistory();
  }

  return {
    LIMITS,
    DATASETS,
    DEFAULT_CONFIGS,
    defaultConfig,
    PythonRandom,
    Value,
    MLP,
    SGD,
    Momentum,
    Adam,
    mse,
    binaryCrossEntropy,
    validateConfig,
    createRunner,
    runExperiment,
    TrainingHistory,
  };
});
