const svg = document.querySelector("#graph");
const fileInput = document.querySelector("#graph-file");
const errorBox = document.querySelector("#error");
let graph = null;
let selected = null;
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
  const ids = new Set(data.nodes.map(n => String(n.id)));
  for (const n of data.nodes) {
    if (!ids.has(String(n.id)) || !Number.isFinite(Number(n.data)) || !Number.isFinite(Number(n.grad))) {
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
  svg.replaceChildren();
  const positions = layout(graph);
  graph.edges.forEach(edge => {
    const a = positions.get(String(edge.from)), b = positions.get(String(edge.to));
    const startX = a.x + 118, endX = b.x;
    svg.append(el("path", {d:`M ${startX} ${a.y+25} C ${(startX+endX)/2} ${a.y+25}, ${(startX+endX)/2} ${b.y+25}, ${endX} ${b.y+25}`,class:"edge"}));
  });
  graph.nodes.forEach(node => {
    const id = String(node.id), p = positions.get(id);
    const kind = id === String(graph.root) ? "output" : (node.op === "" || node.op === "input" ? "input" : "operation");
    const group = el("g", {class:`node ${kind} ${selected === id ? "selected" : ""}`,transform:`translate(${p.x},${p.y})`,tabindex:"0",role:"button","aria-label":`Node ${node.label || id}`});
    group.append(el("rect",{width:118,height:50}));
    const label = el("text",{x:59,y:20}); label.textContent = String(node.label || node.op || "Value").slice(0,18); group.append(label);
    const details = el("text",{x:59,y:38,class:"sub"}); details.textContent = `v ${fmt(node.data)} · ∇ ${fmt(node.grad)}`; group.append(details);
    const choose = () => inspect(id);
    group.addEventListener("click",choose);
    group.addEventListener("keydown",event => {if(event.key==="Enter" || event.key===" "){event.preventDefault();choose();}});
    svg.append(group);
  });
  document.querySelector("#count").textContent = `${graph.nodes.length} nodes · ${graph.edges.length} edges`;
}
function inspect(id) {
  selected = id;
  const node = graph.nodes.find(n => String(n.id) === id);
  document.querySelector("#name").textContent = node.label || id;
  document.querySelector("#description").textContent = `Node ID: ${id} · Click another node to inspect its local derivative contribution.`;
  document.querySelector("#value").textContent = fmt(node.data);
  document.querySelector("#gradient").textContent = fmt(node.grad);
  document.querySelector("#op").textContent = node.op || "input";
  render();
}
function load(data) {
  graph = validate(data);
  selected = String(graph.root || graph.nodes[graph.nodes.length - 1].id);
  errorBox.textContent = "";
  inspect(selected);
}
fileInput.addEventListener("change", async event => {
  const file = event.target.files?.[0];
  if (!file) return;
  try { load(JSON.parse(await file.text())); }
  catch (error) { errorBox.textContent = error.message || "Could not read graph JSON."; }
  fileInput.value = "";
});
document.querySelector("#sample").addEventListener("click",() => load(sampleGraph()));
load(sampleGraph());
