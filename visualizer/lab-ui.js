/* Browser controls, progress, metrics and accessible SVG charts for the training lab. */
(function (root) {
  "use strict";

  const Lab = root.GradForgeLab || (
    typeof module === "object" && module.exports ? require("./lab.js") : null
  );

  const CHART_WIDTH = 640;
  const CHART_HEIGHT = 240;
  const CHART_PADDING = Object.freeze({ left: 66, right: 16, top: 18, bottom: 34 });
  const ACCURACY_UNAVAILABLE = "Accuracy is not defined for continuous regression targets.";
  const FIELD_IDS = Object.freeze({
    dataset: "lab-dataset",
    lr: "lab-lr",
    epochs: "lab-epochs",
    batch_size: "lab-batch-size",
    seed: "lab-seed",
    optimizer: "lab-optimizer",
    hidden: "lab-hidden",
    activation: "lab-activation",
    loss: "lab-loss",
  });
  const ELEMENT_IDS = [
    "tab-graph", "tab-lab", "graph-workspace", "lab-workspace",
    "lab-form", "lab-fields", "lab-dataset", "lab-lr", "lab-epochs",
    "lab-batch-size", "lab-seed", "lab-optimizer", "lab-hidden",
    "lab-activation", "lab-loss", "lab-run", "lab-reset", "lab-error",
    "lab-status", "lab-progress", "lab-progress-text",
    "lab-dataset-description", "lab-final-loss", "lab-final-accuracy",
    "lab-best-loss", "lab-schema", "lab-loss-chart", "lab-accuracy-chart",
    "lab-loss-summary", "lab-accuracy-summary", "lab-accuracy-card",
    "lab-config-dataset", "lab-config-model", "lab-config-optimizer",
    "lab-config-loss", "lab-config-epochs", "lab-config-batch",
    "lab-config-seed", "lab-config-lr",
  ];

  function formatMetric(value) {
    if (typeof value !== "number" || !Number.isFinite(value)) return "—";
    return Number(value.toPrecision(5)).toString();
  }

  function formatTick(value) {
    return Number(value.toPrecision(4)).toString();
  }

  function formatPercent(value) {
    if (typeof value !== "number" || !Number.isFinite(value)) return "—";
    return `${Math.round(value * 100)}%`;
  }

  function chartSeries(records, key) {
    const base = {
      width: CHART_WIDTH,
      height: CHART_HEIGHT,
      padding: CHART_PADDING,
      points: [],
      ticks: [],
      path: "",
      min: 0,
      max: 1,
      empty: true,
      unavailable: false,
      message: key === "accuracy"
        ? "Run an experiment to plot accuracy by epoch."
        : "Run an experiment to plot loss by epoch.",
    };
    if (!Array.isArray(records) || records.length === 0) return base;

    const values = records.map(record => record[key]);
    if (key === "accuracy" && values.every(value => value === null || value === undefined)) {
      return { ...base, unavailable: true, message: ACCURACY_UNAVAILABLE };
    }
    if (values.some(value => typeof value !== "number" || !Number.isFinite(value))) {
      throw new Error(`Cannot chart non-finite ${key} values.`);
    }

    const left = CHART_PADDING.left;
    const right = CHART_WIDTH - CHART_PADDING.right;
    const top = CHART_PADDING.top;
    const bottom = CHART_HEIGHT - CHART_PADDING.bottom;
    const plotWidth = right - left;
    const plotHeight = bottom - top;

    let min;
    let max;
    if (key === "accuracy") {
      min = 0;
      max = 1;
    } else {
      const dataMin = Math.min(...values);
      const dataMax = Math.max(...values);
      if (dataMin === dataMax) {
        const pad = Math.max(0.1, Math.abs(dataMin) * 0.1);
        min = Math.max(0, dataMin - pad);
        max = dataMax + pad;
      } else {
        const pad = (dataMax - dataMin) * 0.1;
        min = Math.max(0, dataMin - pad);
        max = dataMax + pad;
      }
    }

    const points = values.map((value, index) => {
      const x = values.length === 1
        ? left + plotWidth / 2
        : left + (index / (values.length - 1)) * plotWidth;
      const y = top + ((max - value) / (max - min)) * plotHeight;
      return { x, y, value, epoch: records[index].epoch };
    });

    let path = points.map((point, index) =>
      `${index === 0 ? "M" : "L"} ${point.x.toFixed(2)} ${point.y.toFixed(2)}`).join(" ");
    if (points.length === 1) path += ` L ${points[0].x.toFixed(2)} ${points[0].y.toFixed(2)}`;

    const ticks = Array.from({ length: 5 }, (_, index) => {
      const value = min + ((max - min) * index) / 4;
      return {
        value,
        y: top + ((max - value) / (max - min)) * plotHeight,
      };
    });

    return {
      ...base,
      points,
      ticks,
      path,
      min,
      max,
      empty: false,
    };
  }

  function svgNode(doc, tag, attributes = {}, text = null) {
    const node = doc.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    if (text !== null) node.textContent = text;
    return node;
  }

  function renderChart(doc, svg, series, options) {
    svg.replaceChildren();
    if (series.empty || series.unavailable) {
      svg.setAttribute("role", "img");
      svg.setAttribute("aria-label", series.message);
      svg.append(svgNode(doc, "text", {
        x: CHART_WIDTH / 2,
        y: CHART_HEIGHT / 2,
        "text-anchor": "middle",
        class: "chart-empty",
      }, series.message));
      return;
    }

    const first = series.points[0];
    const last = series.points[series.points.length - 1];
    const eventLabel = options.eventLabel || options.key;
    const aria = `${options.title} from epoch ${first.epoch} (${formatMetric(first.value)}) to epoch ${last.epoch} (${formatMetric(last.value)}).`;
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", aria);
    svg.append(svgNode(doc, "title", {}, options.title));
    svg.append(svgNode(doc, "desc", {}, aria));

    for (const tick of series.ticks) {
      svg.append(svgNode(doc, "line", {
        x1: series.padding.left,
        x2: series.width - series.padding.right,
        y1: tick.y.toFixed(2),
        y2: tick.y.toFixed(2),
        class: "chart-grid",
      }));
      svg.append(svgNode(doc, "text", {
        x: series.padding.left - 8,
        y: (tick.y + 3).toFixed(2),
        "text-anchor": "end",
        class: "chart-axis-label",
      }, formatTick(tick.value)));
    }

    const axisY = series.height - series.padding.bottom + 18;
    svg.append(svgNode(doc, "text", {
      x: series.padding.left,
      y: axisY,
      "text-anchor": "start",
      class: "chart-axis-label",
    }, `Epoch ${first.epoch}`));
    if (last.epoch !== first.epoch) {
      svg.append(svgNode(doc, "text", {
        x: series.width - series.padding.right,
        y: axisY,
        "text-anchor": "end",
        class: "chart-axis-label",
      }, `Epoch ${last.epoch}`));
    }

    svg.append(svgNode(doc, "path", {
      d: series.path,
      class: `chart-line chart-line-${eventLabel}`,
      fill: "none",
      "stroke-width": "2.5",
      "stroke-linecap": "round",
      "stroke-linejoin": "round",
    }));
    svg.append(svgNode(doc, "circle", {
      cx: last.x.toFixed(2),
      cy: last.y.toFixed(2),
      r: "4",
      class: "chart-point",
    }));
  }

  function renderCharts(els, doc, history, dataset) {
    const records = history ? history.records : [];
    const lossSeries = chartSeries(records, "loss");
    renderChart(doc, els["lab-loss-chart"], lossSeries, {
      title: "Loss by epoch",
      key: "loss",
    });
    els["lab-loss-summary"].textContent = records.length
      ? `Start ${formatMetric(records[0].loss)} → final ${formatMetric(records[records.length - 1].loss)}`
      : "—";

    if (!dataset.binary) {
      const unavailable = records.length
        ? chartSeries(records, "accuracy")
        : { empty: true, unavailable: true, message: ACCURACY_UNAVAILABLE };
      renderChart(doc, els["lab-accuracy-chart"], unavailable, {
        title: "Accuracy by epoch",
        key: "accuracy",
      });
      els["lab-accuracy-summary"].textContent = ACCURACY_UNAVAILABLE;
      els["lab-accuracy-card"].setAttribute("data-available", "false");
      return;
    }

    const accuracySeries = chartSeries(records, "accuracy");
    renderChart(doc, els["lab-accuracy-chart"], accuracySeries, {
      title: "Accuracy by epoch",
      key: "accuracy",
    });
    els["lab-accuracy-card"].setAttribute("data-available", "true");
    els["lab-accuracy-summary"].textContent = records.length
      ? `Final ${formatPercent(records[records.length - 1].accuracy)}`
      : "—";
  }

  function renderMetrics(els, history) {
    if (!history || history.records.length === 0) {
      els["lab-final-loss"].textContent = "—";
      els["lab-final-accuracy"].textContent = "—";
      els["lab-best-loss"].textContent = "—";
      els["lab-schema"].textContent = "v1";
      return;
    }
    const records = history.records;
    const last = records[records.length - 1];
    els["lab-final-loss"].textContent = formatMetric(last.loss);
    els["lab-final-accuracy"].textContent = last.accuracy === null
      ? "N/A (regression)"
      : formatPercent(last.accuracy);
    els["lab-best-loss"].textContent = formatMetric(Math.min(...records.map(record => record.loss)));
    els["lab-schema"].textContent = `v${history.toDict().schema_version}`;
  }

  function modelLabel(config, dataset) {
    return config.hidden > 0
      ? `MLP ${dataset.features} → ${config.hidden} → 1 · ${config.activation}`
      : `MLP ${dataset.features} → 1 · ${config.activation}`;
  }

  function renderConfig(els, config, dataset) {
    els["lab-config-dataset"].textContent = dataset.label;
    els["lab-config-model"].textContent = modelLabel(config, dataset);
    els["lab-config-optimizer"].textContent = config.optimizer;
    els["lab-config-loss"].textContent = config.loss === "bce" ? "BCE" : "MSE";
    els["lab-config-epochs"].textContent = String(config.epochs);
    els["lab-config-batch"].textContent = String(config.batch_size);
    els["lab-config-seed"].textContent = String(config.seed);
    els["lab-config-lr"].textContent = String(config.lr);
  }

  function parseNumberField(input) {
    const raw = String(input.value ?? "").trim();
    return raw === "" ? Number.NaN : Number(raw);
  }

  function readConfig(els) {
    return {
      dataset: els["lab-dataset"].value,
      lr: parseNumberField(els["lab-lr"]),
      epochs: parseNumberField(els["lab-epochs"]),
      batch_size: parseNumberField(els["lab-batch-size"]),
      seed: parseNumberField(els["lab-seed"]),
      optimizer: els["lab-optimizer"].value,
      hidden: parseNumberField(els["lab-hidden"]),
      activation: els["lab-activation"].value,
      loss: els["lab-loss"].value,
    };
  }

  function writeControls(els, config) {
    els["lab-dataset"].value = config.dataset;
    els["lab-lr"].value = String(config.lr);
    els["lab-epochs"].value = String(config.epochs);
    els["lab-batch-size"].value = String(config.batch_size);
    els["lab-seed"].value = String(config.seed);
    els["lab-optimizer"].value = config.optimizer;
    els["lab-hidden"].value = String(config.hidden);
    els["lab-activation"].value = config.activation;
    els["lab-loss"].value = config.loss;
  }

  function initTrainingLab(doc, lab = Lab, options = {}) {
    const els = {};
    for (const id of ELEMENT_IDS) els[id] = doc.querySelector(`#${id}`);
    const schedule = options.setTimeout || ((fn) => root.setTimeout(fn, 0));
    const cancel = options.clearTimeout || ((id) => root.clearTimeout(id));
    const state = {
      token: 0,
      running: false,
      timer: null,
      lastConfig: null,
      lastHistory: null,
    };

    function clearInvalid() {
      for (const id of Object.values(FIELD_IDS)) els[id].removeAttribute("aria-invalid");
    }

    function showError(message, field, statusMessage) {
      clearInvalid();
      els["lab-error"].textContent = message || "The experiment could not run.";
      if (field && FIELD_IDS[field]) {
        const input = els[FIELD_IDS[field]];
        input.setAttribute("aria-invalid", "true");
        if (typeof input.focus === "function") input.focus();
      }
      if (statusMessage) els["lab-status"].textContent = statusMessage;
    }

    function cancelActive() {
      state.token += 1;
      if (state.timer !== null) {
        cancel(state.timer);
        state.timer = null;
      }
      state.running = false;
      els["lab-run"].disabled = false;
      els["lab-fields"].disabled = false;
    }

    function showTab(name, focusTab = false) {
      const graph = name === "graph";
      els["graph-workspace"].hidden = !graph;
      els["lab-workspace"].hidden = graph;
      els["tab-graph"].setAttribute("aria-selected", String(graph));
      els["tab-lab"].setAttribute("aria-selected", String(!graph));
      els["tab-graph"].tabIndex = graph ? 0 : -1;
      els["tab-lab"].tabIndex = graph ? -1 : 0;
      if (focusTab) {
        const target = graph ? els["tab-graph"] : els["tab-lab"];
        if (typeof target.focus === "function") target.focus();
      }
    }

    function resetOutputs(dataset, config) {
      clearInvalid();
      els["lab-error"].textContent = "";
      renderConfig(els, config, dataset);
      renderMetrics(els, null);
      renderCharts(els, doc, null, dataset);
      els["lab-status"].textContent = "Ready to run a deterministic experiment.";
      els["lab-progress"].max = String(config.epochs);
      els["lab-progress"].value = 0;
      els["lab-progress-text"].textContent = `0 / ${config.epochs} epochs`;
    }

    function applyDatasetDefaults(datasetId) {
      if (!Object.hasOwn(lab.DATASETS, datasetId)) {
        const error = new Error("Choose a supported dataset.");
        error.field = "dataset";
        throw error;
      }
      cancelActive();
      const dataset = lab.DATASETS[datasetId];
      const defaults = lab.defaultConfig(datasetId);
      writeControls(els, defaults);
      els["lab-batch-size"].max = String(dataset.xs.length);
      els["lab-batch-size"].setAttribute("max", String(dataset.xs.length));
      els["lab-dataset-description"].textContent = dataset.description;
      state.lastConfig = defaults;
      state.lastHistory = null;
      resetOutputs(dataset, defaults);
      return defaults;
    }

    function resetLab() {
      cancelActive();
      const selected = els["lab-dataset"].value;
      const datasetId = Object.hasOwn(lab.DATASETS, selected) ? selected : "xor";
      applyDatasetDefaults(datasetId);
    }

    function startRun() {
      if (state.running) return;
      clearInvalid();
      els["lab-error"].textContent = "";
      let config;
      try {
        config = lab.validateConfig(readConfig(els));
      } catch (error) {
        showError(error.message, error.field, "Check the highlighted setting.");
        return;
      }

      const dataset = lab.DATASETS[config.dataset];
      let runner;
      try {
        runner = lab.createRunner(config);
      } catch (error) {
        showError(error.message, error.field, "Check the highlighted setting.");
        return;
      }

      cancelActive();
      const token = state.token;
      state.running = true;
      state.timer = null;
      els["lab-run"].disabled = true;
      els["lab-fields"].disabled = true;
      els["lab-progress"].max = String(config.epochs);
      els["lab-progress"].value = 0;
      els["lab-progress-text"].textContent = `0 / ${config.epochs} epochs`;
      els["lab-status"].textContent = `Training… epoch 0 / ${config.epochs}`;
      renderConfig(els, config, dataset);
      renderMetrics(els, null);
      renderCharts(els, doc, runner.getHistory(), dataset);

      const chunkSize = Math.max(1, Math.ceil(config.epochs / 20));

      function work() {
        if (token !== state.token || !state.running) return;
        state.timer = null;
        try {
          for (let index = 0; index < chunkSize && !runner.done; index++) runner.step();
        } catch (error) {
          if (token !== state.token) return;
          state.running = false;
          els["lab-run"].disabled = false;
          els["lab-fields"].disabled = false;
          renderCharts(els, doc, runner.getHistory(), dataset);
          showError(
            error.message || "Training failed.",
            error.field,
            `Training stopped after ${runner.epochsCompleted} epochs.`,
          );
          return;
        }
        if (token !== state.token) return;
        const partial = runner.getHistory();
        const last = partial.records[partial.records.length - 1];
        els["lab-progress"].value = partial.records.length;
        els["lab-progress-text"].textContent = `${partial.records.length} / ${config.epochs} epochs`;
        renderCharts(els, doc, partial, dataset);

        if (runner.done) {
          state.running = false;
          state.lastHistory = partial;
          state.lastConfig = config;
          els["lab-run"].disabled = false;
          els["lab-fields"].disabled = false;
          renderMetrics(els, partial);
          const accuracyText = last.accuracy === null
            ? ""
            : ` · accuracy ${formatPercent(last.accuracy)}`;
          els["lab-status"].textContent =
            `Completed ${config.epochs} epochs · final loss ${formatMetric(last.loss)}${accuracyText}`;
          return;
        }

        const accuracyText = last.accuracy === null
          ? ""
          : ` · accuracy ${formatPercent(last.accuracy)}`;
        els["lab-status"].textContent =
          `Training… epoch ${partial.records.length} / ${config.epochs} · loss ${formatMetric(last.loss)}${accuracyText}`;
        state.timer = schedule(work);
      }

      state.timer = schedule(work);
    }

    els["tab-graph"].addEventListener("click", () => showTab("graph"));
    els["tab-lab"].addEventListener("click", () => showTab("lab"));
    const handleTabKey = (current) => (event) => {
      let next = null;
      if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
        next = current === "graph" ? "lab" : "graph";
      } else if (event.key === "Home") next = "graph";
      else if (event.key === "End") next = "lab";
      if (next) {
        event.preventDefault();
        showTab(next, true);
      }
    };
    els["tab-graph"].addEventListener("keydown", handleTabKey("graph"));
    els["tab-lab"].addEventListener("keydown", handleTabKey("lab"));

    els["lab-dataset"].addEventListener("change", () => {
      const datasetId = els["lab-dataset"].value;
      try {
        applyDatasetDefaults(datasetId);
      } catch (error) {
        showError(error.message, error.field, "Check the highlighted setting.");
      }
    });
    els["lab-reset"].addEventListener("click", resetLab);
    els["lab-run"].addEventListener("click", startRun);
    els["lab-form"].addEventListener("submit", (event) => {
      event.preventDefault();
      startRun();
    });

    showTab("graph");
    applyDatasetDefaults(els["lab-dataset"].value || "xor");

    return {
      elements: els,
      state,
      showTab,
      reset: resetLab,
      run: startRun,
      applyDatasetDefaults,
    };
  }

  const api = {
    chartSeries,
    renderChart,
    formatMetric,
    initTrainingLab,
    ACCURACY_UNAVAILABLE,
  };

  if (typeof module === "object" && module.exports) {
    module.exports = api;
  } else {
    root.GradForgeLabUI = api;
    if (root.document && root.GradForgeLab) {
      const boot = () => api.initTrainingLab(root.document, root.GradForgeLab);
      if (root.document.readyState === "loading") {
        root.document.addEventListener("DOMContentLoaded", boot);
      } else {
        boot();
      }
    }
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
