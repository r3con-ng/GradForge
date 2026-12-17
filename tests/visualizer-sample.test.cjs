const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { test } = require("node:test");
const { runInNewContext } = require("node:vm");

const root = join(__dirname, "..");

function element() {
  return {
    attributes: {},
    children: [],
    listeners: {},
    append(child) { this.children.push(child); },
    replaceChildren() { this.children = []; },
    setAttribute(name, value) { this.attributes[name] = value; },
    addEventListener(name, listener) { this.listeners[name] = listener; },
  };
}

function engineGraph() {
  const source = [
    "from gradforge import Value",
    "x, y = Value(2, label='x'), Value(3, label='y')",
    "mul = x * y; mul.label = '*'",
    "total = mul + x; total.label = '+'",
    "out = total ** 2; out.label = 'square'",
    "out.backward()",
    "print(out.to_json())",
  ].join("\n");
  return JSON.parse(execFileSync(process.env.PYTHON || "python", ["-c", source], {
    cwd: root,
    encoding: "utf8",
  }));
}

test("sample and displayed values match an engine-generated shared-input graph", () => {
  const elements = new Map();
  const document = {
    querySelector(selector) {
      if (!elements.has(selector)) elements.set(selector, element());
      return elements.get(selector);
    },
    createElementNS: element,
  };
  const app = readFileSync(join(root, "visualizer/app.js"), "utf8");
  const sample = runInNewContext(app + "\nsampleGraph();", { document });
  const exported = engineGraph();
  const expected = {
    x: [2, 64], y: [3, 32], "*": [6, 16], "+": [8, 16], square: [64, 1],
  };
  assert.equal(sample.nodes.length, exported.nodes.length);
  assert.equal(sample.edges.length, exported.edges.length);
  const edgeLabels = graph => {
    const labels = new Map(graph.nodes.map(node => [node.id, node.label]));
    return Array.from(graph.edges, edge => labels.get(edge.from) + "->" + labels.get(edge.to)).sort();
  };
  assert.deepEqual(edgeLabels(sample), edgeLabels(exported));

  const inspect = label => {
    const node = elements.get("#graph").children.find(
      child => child.attributes["aria-label"] === "Node " + label,
    );
    assert.ok(node, "Missing graph node: " + label);
    node.listeners.click();
  };

  for (const [label, pair] of Object.entries(expected)) {
    const reference = exported.nodes.find(node => node.label === label);
    const fixture = sample.nodes.find(node => node.label === label);
    assert.ok(reference && fixture, "Missing node: " + label);
    assert.deepEqual([reference.data, reference.grad], pair, label);
    assert.deepEqual([fixture.data, fixture.grad], pair, label);
    inspect(label);
    assert.equal(elements.get("#value").textContent, String(pair[0]));
    assert.equal(elements.get("#gradient").textContent, String(pair[1]));
  }

  elements.get("#sample").listeners.click();
  assert.equal(elements.get("#gradient").textContent, "1");
  inspect("x");
  assert.equal(elements.get("#gradient").textContent, "64");
});
