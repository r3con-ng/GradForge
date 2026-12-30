const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { test } = require("node:test");

const Lab = require("../visualizer/lab.js");
const UI = require("../visualizer/lab-ui.js");

const root = join(__dirname, "..");

function element(id) {
  return {
    id,
    attributes: {},
    children: [],
    listeners: {},
    textContent: "",
    value: "",
    max: "",
    min: "",
    disabled: false,
    hidden: false,
    tabIndex: 0,
    append(child) { this.children.push(child); },
    replaceChildren() { this.children = []; },
    setAttribute(name, value) { this.attributes[name] = String(value); },
    removeAttribute(name) { delete this.attributes[name]; },
    getAttribute(name) { return this.attributes[name] ?? null; },
    addEventListener(name, listener) {
      if (!this.listeners[name]) this.listeners[name] = [];
      this.listeners[name].push(listener);
    },
    focus() { this.focused = true; },
  };
}

const IDS = [
  "tab-graph", "tab-lab", "graph-workspace", "lab-workspace",
  "lab-form", "lab-fields",
  "lab-dataset", "lab-lr", "lab-epochs", "lab-batch-size", "lab-seed",
  "lab-optimizer", "lab-hidden", "lab-activation", "lab-loss",
  "lab-run", "lab-reset", "lab-error", "lab-status", "lab-progress",
  "lab-progress-text", "lab-dataset-description",
  "lab-final-loss", "lab-final-accuracy", "lab-best-loss", "lab-schema",
  "lab-loss-chart", "lab-accuracy-chart", "lab-loss-summary",
  "lab-accuracy-summary", "lab-accuracy-card",
  "lab-config-dataset", "lab-config-model", "lab-config-optimizer",
  "lab-config-loss", "lab-config-epochs", "lab-config-batch",
  "lab-config-seed", "lab-config-lr",
];

function makeDom() {
  const elements = new Map(IDS.map(id => [id, element(id)]));
  const document = {
    querySelector(selector) {
      if (!selector.startsWith("#")) throw new Error(`Unexpected selector: ${selector}`);
      const id = selector.slice(1);
      if (!elements.has(id)) throw new Error(`Missing element: ${selector}`);
      return elements.get(id);
    },
    createElementNS(_namespace, tag) {
      return element(tag);
    },
  };
  return { document, elements };
}

function makeScheduler() {
  let next = 0;
  const timers = new Map();
  return {
    setTimeout(fn) {
      const id = ++next;
      timers.set(id, fn);
      return id;
    },
    clearTimeout(id) { timers.delete(id); },
    get size() { return timers.size; },
    flushAll(limit = 500) {
      let runs = 0;
      while (timers.size) {
        if (++runs > limit) throw new Error("Scheduler did not settle.");
        const [id, fn] = timers.entries().next().value;
        timers.delete(id);
        fn();
      }
    },
  };
}

function fire(el, type, event = {}) {
  for (const listener of el.listeners[type] || []) {
    listener({ preventDefault() {}, ...event });
  }
}

function setup() {
  const { document, elements } = makeDom();
  const scheduler = makeScheduler();
  const controller = UI.initTrainingLab(document, Lab, {
    setTimeout: scheduler.setTimeout,
    clearTimeout: scheduler.clearTimeout,
  });
  return { elements, scheduler, controller };
}

function chartLines(svg) {
  return svg.children.filter(child => String(child.attributes.class || "").includes("chart-line"));
}

test("index.html exposes the training lab controls and keeps graph playback intact", () => {
  const html = readFileSync(join(root, "visualizer/index.html"), "utf8");
  for (const id of IDS) assert.match(html, new RegExp(`id="${id}"`), id);
  for (const id of ["graph", "graph-file", "sample", "trace-sample", "previous", "next", "play"]) {
    assert.match(html, new RegExp(`id="${id}"`), id);
  }
  for (const option of ["xor", "and", "or", "linear_regression"]) {
    assert.match(html, new RegExp(`value="${option}"`));
  }
  assert.match(html, /src="lab\.js"/);
  assert.match(html, /src="lab-ui\.js"/);
});

test("dataset selection updates controls, bounds, description and defaults", () => {
  const { elements } = setup();
  assert.equal(elements.get("lab-dataset").value, "xor");
  assert.equal(elements.get("lab-loss").value, "bce");
  assert.equal(elements.get("lab-epochs").value, "200");
  assert.equal(elements.get("lab-batch-size").max, "4");
  assert.match(elements.get("lab-dataset-description").textContent, /Not linearly separable/);

  elements.get("lab-dataset").value = "linear_regression";
  fire(elements.get("lab-dataset"), "change");
  assert.equal(elements.get("lab-loss").value, "mse");
  assert.equal(elements.get("lab-optimizer").value, "SGD");
  assert.equal(elements.get("lab-hidden").value, "0");
  assert.equal(elements.get("lab-activation").value, "linear");
  assert.equal(elements.get("lab-lr").value, "0.05");
  assert.equal(elements.get("lab-batch-size").value, "5");
  assert.equal(elements.get("lab-batch-size").max, "5");
  assert.match(elements.get("lab-dataset-description").textContent, /Continuous targets/);
  assert.match(elements.get("lab-config-dataset").textContent, /Linear regression/);
  assert.match(
    elements.get("lab-accuracy-summary").textContent,
    /not defined for continuous regression targets/i,
  );
  assert.ok(chartLines(elements.get("lab-accuracy-chart")).length === 0);
  assert.equal(elements.get("lab-error").textContent, "");
});

test("tabs switch between graph playback and the training lab", () => {
  const { elements } = setup();
  assert.equal(elements.get("graph-workspace").hidden, false);
  assert.equal(elements.get("lab-workspace").hidden, true);
  fire(elements.get("tab-lab"), "click");
  assert.equal(elements.get("graph-workspace").hidden, true);
  assert.equal(elements.get("lab-workspace").hidden, false);
  assert.equal(elements.get("tab-lab").attributes["aria-selected"], "true");
  fire(elements.get("tab-graph"), "click");
  assert.equal(elements.get("graph-workspace").hidden, false);
  assert.equal(elements.get("lab-workspace").hidden, true);
});

test("validation errors are clear, mark fields and do not start training", () => {
  const { elements, scheduler } = setup();
  elements.get("lab-epochs").value = "0";
  fire(elements.get("lab-run"), "click");
  assert.match(elements.get("lab-error").textContent, /Epochs must be an integer between 1 and 400/);
  assert.equal(elements.get("lab-epochs").attributes["aria-invalid"], "true");
  assert.equal(elements.get("lab-status").textContent, "Check the highlighted setting.");
  assert.equal(scheduler.size, 0);
  assert.equal(elements.get("lab-final-loss").textContent, "—");
  assert.equal(chartLines(elements.get("lab-loss-chart")).length, 0);

  elements.get("lab-epochs").value = "5";
  elements.get("lab-dataset").value = "linear_regression";
  fire(elements.get("lab-dataset"), "change");
  elements.get("lab-loss").value = "bce";
  fire(elements.get("lab-run"), "click");
  assert.match(elements.get("lab-error").textContent, /BCE requires binary 0\/1 targets/);
  assert.equal(elements.get("lab-loss").attributes["aria-invalid"], "true");
  assert.equal(elements.get("lab-epochs").attributes["aria-invalid"], undefined);
  assert.equal(scheduler.size, 0);
});

test("run, metrics, charts, config summary and reset work deterministically", () => {
  const { elements, scheduler } = setup();
  elements.get("lab-epochs").value = "12";
  fire(elements.get("lab-run"), "click");
  assert.equal(elements.get("lab-run").disabled, true);
  assert.equal(elements.get("lab-fields").disabled, true);
  scheduler.flushAll();

  const expected = Lab.runExperiment({
    dataset: "xor", lr: 0.03, epochs: 12, batch_size: 2, seed: 7,
    optimizer: "Adam", hidden: 4, activation: "tanh", loss: "bce",
  });
  const expectedAccuracy = `${Math.round(expected.accuracies.at(-1) * 100)}%`;
  assert.match(elements.get("lab-status").textContent, /^Completed 12 epochs/);
  assert.equal(elements.get("lab-progress").value, 12);
  assert.equal(elements.get("lab-progress-text").textContent, "12 / 12 epochs");
  assert.equal(elements.get("lab-schema").textContent, "v1");
  assert.ok(Math.abs(Number(elements.get("lab-final-loss").textContent) - expected.losses.at(-1)) < 1e-3);
  assert.equal(elements.get("lab-final-accuracy").textContent, expectedAccuracy);
  assert.equal(elements.get("lab-best-loss").textContent.length > 0, true);

  assert.equal(elements.get("lab-config-dataset").textContent, "XOR");
  assert.match(elements.get("lab-config-model").textContent, /MLP 2 → 4 → 1 · tanh/);
  assert.equal(elements.get("lab-config-optimizer").textContent, "Adam");
  assert.equal(elements.get("lab-config-loss").textContent, "BCE");
  assert.equal(elements.get("lab-config-epochs").textContent, "12");
  assert.equal(elements.get("lab-config-batch").textContent, "2");
  assert.equal(elements.get("lab-config-seed").textContent, "7");
  assert.equal(elements.get("lab-config-lr").textContent, "0.03");

  const lossLine = chartLines(elements.get("lab-loss-chart"));
  const accuracyLine = chartLines(elements.get("lab-accuracy-chart"));
  assert.equal(lossLine.length, 1);
  assert.equal(accuracyLine.length, 1);
  assert.match(elements.get("lab-loss-chart").attributes["aria-label"], /Loss by epoch/);
  assert.match(elements.get("lab-accuracy-chart").attributes["aria-label"], /Accuracy by epoch/);
  assert.match(elements.get("lab-loss-summary").textContent, /final/);
  assert.equal(
    elements.get("lab-accuracy-summary").textContent,
    `Final ${expectedAccuracy}`,
  );
  assert.equal(elements.get("lab-run").disabled, false);
  assert.equal(elements.get("lab-fields").disabled, false);
  const lossPath = lossLine[0].attributes.d;

  fire(elements.get("lab-reset"), "click");
  assert.equal(elements.get("lab-progress").value, 0);
  assert.equal(elements.get("lab-final-loss").textContent, "—");
  assert.equal(elements.get("lab-final-accuracy").textContent, "—");
  assert.equal(elements.get("lab-config-epochs").textContent, "200");
  assert.equal(elements.get("lab-status").textContent, "Ready to run a deterministic experiment.");
  assert.equal(chartLines(elements.get("lab-loss-chart")).length, 0);
  assert.equal(elements.get("lab-error").textContent, "");

  elements.get("lab-epochs").value = "12";
  fire(elements.get("lab-run"), "click");
  scheduler.flushAll();
  assert.equal(chartLines(elements.get("lab-loss-chart"))[0].attributes.d, lossPath);
});

test("reset cancels an in-progress run and clears pending work", () => {
  const { elements, scheduler } = setup();
  elements.get("lab-epochs").value = "200";
  fire(elements.get("lab-run"), "click");
  assert.ok(scheduler.size > 0);
  assert.equal(elements.get("lab-run").disabled, true);
  fire(elements.get("lab-reset"), "click");
  assert.equal(scheduler.size, 0);
  assert.equal(elements.get("lab-run").disabled, false);
  assert.equal(elements.get("lab-fields").disabled, false);
  assert.equal(elements.get("lab-status").textContent, "Ready to run a deterministic experiment.");
  assert.equal(elements.get("lab-progress").value, 0);
});

test("regression experiment renders loss but explains omitted accuracy", () => {
  const { elements, scheduler } = setup();
  elements.get("lab-dataset").value = "linear_regression";
  fire(elements.get("lab-dataset"), "change");
  elements.get("lab-epochs").value = "20";
  fire(elements.get("lab-run"), "click");
  scheduler.flushAll();
  assert.match(elements.get("lab-status").textContent, /^Completed 20 epochs/);
  assert.match(elements.get("lab-config-model").textContent, /MLP 1 → 1 · linear/);
  assert.equal(elements.get("lab-config-loss").textContent, "MSE");
  assert.equal(elements.get("lab-final-accuracy").textContent, "N/A (regression)");
  assert.match(
    elements.get("lab-accuracy-summary").textContent,
    /not defined for continuous regression targets/i,
  );
  assert.equal(chartLines(elements.get("lab-loss-chart")).length, 1);
  assert.equal(chartLines(elements.get("lab-accuracy-chart")).length, 0);
  const placeholder = elements.get("lab-accuracy-chart").children.find(
    child => child.textContent &&
      child.textContent.includes("Accuracy is not defined for continuous regression targets."),
  );
  assert.ok(placeholder);
});

test("chartSeries builds finite SVG geometry and handles empty or unavailable data", () => {
  assert.equal(UI.chartSeries([], "loss").points.length, 0);
  const unavailable = UI.chartSeries([{ epoch: 1, loss: 1, accuracy: null }], "accuracy");
  assert.equal(unavailable.unavailable, true);
  assert.equal(unavailable.points.length, 0);
  assert.match(unavailable.message, /not defined/i);

  const single = UI.chartSeries([{ epoch: 1, loss: 0.5, accuracy: 1 }], "accuracy");
  assert.equal(single.points.length, 1);
  assert.equal(single.points[0].x, 66 + (640 - 66 - 16) / 2);
  assert.match(single.path, /^M /);

  const series = UI.chartSeries([
    { epoch: 1, loss: 1.2, accuracy: 0.25 },
    { epoch: 2, loss: 0.6, accuracy: 0.5 },
    { epoch: 3, loss: 0.3, accuracy: 1 },
  ], "loss");
  assert.equal(series.points.length, 3);
  assert.equal(series.points[0].x < series.points[1].x, true);
  assert.equal(series.points.every(point => Number.isFinite(point.x) && Number.isFinite(point.y)), true);
  assert.equal(series.ticks.length >= 2, true);
  assert.match(series.path, /^M .* L /);
});
