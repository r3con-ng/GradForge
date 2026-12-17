const svg = document.querySelector("#graph");
const fileInput = document.querySelector("#graph-file");
const errorBox = document.querySelector("#error");
let graph = null;
let selected = null;
let events = [];
let cursor = 0;
let timer = null;
let replay = null;
const controls = Object.fromEntries(["trace-status","reset","previous","play","next",
  "timeline","step-count","contribution"].map(id => [id,document.querySelector("#"+id)]));
const byId = id => graph.nodes.find(n => String(n.id) === id);
function valueAt(node) { return !replay || replay.revealed.has(String(node.id)) ? fmt(node.data) : "—"; }
function gradientAt(node) {
  return !replay ? fmt(node.grad) : replay.revealed.has(String(node.id)) ?
    fmt(replay.gradients.get(String(node.id)) ?? 0) : "—";
}
function stop() {
  if (timer !== null) clearInterval(timer);
  timer = null;
  controls.play.textContent = "Play";
}
function setCursor(value) {
  cursor = Math.max(0, Math.min(events.length, value));
  replay = replayState(events,cursor);
  if (cursor === events.length) stop();
  refreshPlayback();
  render();
  updateInspector();
}
function refreshPlayback() {
  const enabled = events.length > 0;
  controls.reset.disabled = !enabled || cursor === 0;
  controls.previous.disabled = !enabled || cursor === 0;
  controls.next.disabled = !enabled || cursor === events.length;
  controls.play.disabled = !enabled;
  controls.timeline.disabled = !enabled;
  controls.timeline.max = events.length;
  controls.timeline.value = cursor;
  controls["step-count"].textContent = cursor + " / " + events.length;
  const e = replay?.current;
  const label = id => byId(id)?.label || id;
  controls["trace-status"].textContent = !enabled ? "Static graph · load a trace to replay." :
    !e ? "Ready · start the forward pass." :
    "Step " + cursor + " of " + events.length + " · " +
    (e.kind === "forward" ? "Forward: " + label(e.node) :
      e.kind === "seed" ? "Seed output gradient = 1" :
      e.kind === "leaf" ? "Backward: " + label(e.node) + " complete" :
      "Backward: " + label(e.node) + " → " + label(e.to));
  controls.contribution.textContent = !enabled ? "No recorded chain-rule steps in a static graph." :
    e?.kind === "contribution" ?
      label(e.node) + " → " + label(e.to) + " (operand " + (e.operand+1) + "): upstream " +
      fmt(e.upstream) + " × local derivative " + fmt(e.local_derivative) + " = " +
      fmt(e.contribution) + "; gradient " + fmt(e.before) + " + " + fmt(e.contribution) +
      " → " + fmt(e.after) :
      !e ? "Forward values are revealed in graph order; the backward pass begins at the output." :
      e.kind === "forward" ? label(e.node) + " = " + fmt(byId(e.node).data) :
      e.kind === "seed" ? "Output seeded with gradient 1; all other gradients start at 0." :
      "Final accumulated gradient: " + fmt(replay.gradients.get(e.node) ?? 0);
}

const NS = "http://www.w3.org/2000/svg";

function el(tag, attrs = {}) {
  const node = document.createElementNS(NS, tag);
  Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
  return node;
}
function sampleGraph() {
  // For (x * y + x)^2, x receives gradients through both * and +.
  return {
    root: "out",
    nodes: [
      {id:"x",label:"x",data:2,grad:64,op:"input"},
      {id:"y",label:"y",data:3,grad:32,op:"input"},
      {id:"mul",label:"*",data:6,grad:16,op:"*"},
      {id:"sum",label:"+",data:8,grad:16,op:"+"},
      {id:"out",label:"square",data:64,grad:1,op:"**2"}
    ],
    edges: [
      {from:"x",to:"mul"},{from:"y",to:"mul"},
      {from:"mul",to:"sum"},{from:"x",to:"sum"},{from:"sum",to:"out"}
    ]
  };
}
function validate(data) {
  if (!data || !Array.isArray(data.nodes) || !Array.isArray(data.edges) || !data.nodes.length) {
    throw new Error("This file is not a GradForge graph export.");
  }
  if (data.nodes.length > 500 || data.edges.length > 2000) throw new Error("Graph exceeds the browser playback limit (500 nodes / 2000 edges).");
  const ids = new Set(data.nodes.map(n => String(n.id)));
  if (ids.size !== data.nodes.length) throw new Error("Duplicate node identifiers.");
  if (!ids.has(String(data.root ?? data.nodes.at(-1).id))) throw new Error("Unknown graph root.");
  for (const n of data.nodes) {
    if (typeof n.data !== "number" || typeof n.grad !== "number" || !Number.isFinite(n.data) || !Number.isFinite(n.grad)) {
      throw new Error("Graph contains a node with invalid values.");
    }
  }
  for (const e of data.edges) {
    if (!ids.has(String(e.from)) || !ids.has(String(e.to))) throw new Error("Graph contains an edge to an unknown node.");
  }
  return data;
}
function layout(data) {
  const ids = data.nodes.map(n => String(n.id));
  const incoming = new Map(ids.map(id => [id, []]));
  const outgoing = new Map(ids.map(id => [id, []]));
  data.edges.forEach(e => { incoming.get(String(e.to)).push(String(e.from)); outgoing.get(String(e.from)).push(String(e.to)); });
  const depth = new Map(ids.map(id => [id, 0]));
  const indegree = new Map(ids.map(id => [id, incoming.get(id).length]));
  const queue = ids.filter(id => indegree.get(id) === 0);
  let visited = 0;
  while (queue.length) {
    const id = queue.shift(); visited++;
    outgoing.get(id).forEach(next => {
      depth.set(next, Math.max(depth.get(next), depth.get(id) + 1));
      indegree.set(next, indegree.get(next) - 1);
      if (indegree.get(next) === 0) queue.push(next);
    });
  }
  if (visited !== ids.length) throw new Error("The graph contains a cycle and cannot be displayed.");
  const layers = new Map();
  ids.forEach(id => { const d = depth.get(id); if (!layers.has(d)) layers.set(d, []); layers.get(d).push(id); });
  const maxDepth = Math.max(...layers.keys());
  const positions = new Map();
  layers.forEach((items, d) => {
    const gap = 500 / (items.length + 1);
    items.forEach((id, i) => positions.set(id, {x: 65 + d * (850 / Math.max(1, maxDepth)), y: 35 + gap * (i + 1)}));
  });
  return positions;
}
function fmt(value) {
  const n = Number(value);
  return Number.isFinite(n) ? Number(n.toPrecision(5)).toString() : "—";
}
function render() {
  const focused = document.activeElement?.getAttribute?.("data-node-id");
  svg.replaceChildren();
  const positions = layout(graph);
  graph.edges.forEach(edge => {
    const a = positions.get(String(edge.from)), b = positions.get(String(edge.to));
    const startX = a.x + 118, endX = b.x;
    svg.append(el("path", {d:`M ${startX} ${a.y+25} C ${(startX+endX)/2} ${a.y+25}, ${(startX+endX)/2} ${b.y+25}, ${endX} ${b.y+25}`,class:"edge" + (replay?.current?.kind === "contribution" && edge.to === replay.current.node && edge.from === replay.current.to && edge.operand === replay.current.operand ? " active-edge" : "")}));
  });
  graph.nodes.forEach(node => {
    const id = String(node.id), p = positions.get(id);
    const kind = id === String(graph.root) ? "output" : (node.op === "" || node.op === "input" ? "input" : "operation");
    const group = el("g", {class:`node ${kind} ${selected === id ? "selected" : ""} ${replay && !replay.revealed.has(id) ? "unrevealed" : ""} ${replay?.current?.node === id || replay?.current?.to === id ? "active-node" : ""}`, "data-node-id":id,transform:`translate(${p.x},${p.y})`,tabindex:"0",role:"button","aria-label":`Node ${node.label || id}`});
    group.append(el("rect",{width:118,height:50}));
    const label = el("text",{x:59,y:20}); label.textContent = String(node.label || node.op || "Value").slice(0,18); group.append(label);
    const details = el("text",{x:59,y:38,class:"sub"}); details.textContent = `v ${valueAt(node)} · ∇ ${gradientAt(node)}`; group.append(details);
    const choose = () => inspect(id);
    group.addEventListener("click",choose);
    group.addEventListener("keydown",event => {if(event.key==="Enter" || event.key===" "){event.preventDefault();choose();}});
    svg.append(group);
    if (focused === id) group.focus?.();
  });
  document.querySelector("#count").textContent = `${graph.nodes.length} nodes · ${graph.edges.length} edges`;
}
function inspect(id) {
  selected = id;
  updateInspector();
  render();
}
function updateInspector() {
  const id = selected;
  const node = byId(id);
  document.querySelector("#name").textContent = node.label || id;
  document.querySelector("#description").textContent = `Node ID: ${id} · Values and gradients reflect the current playback step.`;
  document.querySelector("#value").textContent = valueAt(node);
  document.querySelector("#gradient").textContent = gradientAt(node);
  document.querySelector("#op").textContent = node.op || "input";
}
function load(data) {
  const candidate = validate(data);
  layout(candidate); // Validate cycles before replacing the current graph.
  const nextEvents = Object.hasOwn(candidate,"schema_version") ? traceEvents(candidate) : [];
  stop();
  events = nextEvents;
  cursor = 0;
  replay = events.length ? replayState(events,0) : null;
  graph = candidate;
  refreshPlayback();
  selected = String(graph.root || graph.nodes[graph.nodes.length - 1].id);
  errorBox.textContent = "";
  inspect(selected);
}
fileInput.addEventListener("change", async event => {
  const file = event.target.files?.[0];
  if (!file) return;
  if (file.size > 2_000_000) { errorBox.textContent = "JSON file exceeds 2 MB."; fileInput.value = ""; return; }
  try { load(JSON.parse(await file.text())); }
  catch (error) { errorBox.textContent = error.message || "Could not read graph JSON."; }
  fileInput.value = "";
});
document.querySelector("#sample").addEventListener("click",() => load(sampleGraph()));
load(sampleGraph());
document.querySelector("#trace-sample").addEventListener("click",() => load(sampleTrace()));
controls.reset.addEventListener("click",() => {stop();setCursor(0);});
controls.previous.addEventListener("click",() => {stop();setCursor(cursor-1);});
controls.next.addEventListener("click",() => {stop();setCursor(cursor+1);});
controls.timeline.addEventListener("input",() => {stop();setCursor(Number(controls.timeline.value));});
controls.play.addEventListener("click",() => {
  if (!events.length) return;
  if (timer !== null) { stop(); return; }
  if (cursor === events.length) setCursor(0);
  controls.play.textContent = "Pause";
  timer = setInterval(() => setCursor(cursor+1), 900);
});
