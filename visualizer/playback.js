/* Validate and replay engine-generated trace v1. No dependencies or network. */
function traceEvents(trace) {
  const fail = () => { throw new Error("Invalid or unsupported GradForge trace."); };
  const finite = v => typeof v === "number" && Number.isFinite(v);
  const close = (a,b) => finite(a) && finite(b) &&
    Math.abs(a-b) <= Math.max(1e-12, 1e-12 * Math.max(Math.abs(a), Math.abs(b)));
  if (trace.schema_version !== 1 || !Array.isArray(trace.nodes) ||
      !Array.isArray(trace.edges) || !Array.isArray(trace.forward) ||
      !Array.isArray(trace.reverse) || !trace.seed) fail();
  const ids = trace.nodes.map(n => n.id);
  if (!ids.length || ids.some(id => typeof id !== "string") || new Set(ids).size !== ids.length ||
      trace.root !== ids.at(-1) || trace.forward.length !== ids.length ||
      trace.forward.some((id,i) => id !== ids[i]) || trace.reverse.length !== ids.length ||
      trace.seed.node !== trace.root || trace.seed.gradient !== 1) fail();
  const positions = new Map(ids.map((id,i) => [id,i]));
  const operands = new Map(ids.map(id => [id,[]]));
  const gradients = new Map(ids.map(id => [id,0]));
  for (const edge of trace.edges) {
    if (!positions.has(edge.from) || !positions.has(edge.to) ||
        positions.get(edge.from) >= positions.get(edge.to) ||
        edge.operand !== operands.get(edge.to).length) fail();
    operands.get(edge.to).push(edge.from);
  }
  const events = ids.map(node => ({kind:"forward",node}));
  events.push({kind:"seed",node:trace.root});
  gradients.set(trace.root,1);
  for (const [i,step] of trace.reverse.entries()) {
    if (step.node !== ids[ids.length-1-i] ||
        !close(step.upstream_gradient,gradients.get(step.node)) ||
        !Array.isArray(step.contributions) ||
        step.contributions.length !== operands.get(step.node).length) fail();
    if (!step.contributions.length) events.push({kind:"leaf",node:step.node});
    for (const [slot,event] of step.contributions.entries()) {
      if (event.operand !== slot || event.to !== operands.get(step.node)[slot] ||
          !close(event.contribution,step.upstream_gradient * event.local_derivative) ||
          !finite(event.local_derivative) || !close(event.before,gradients.get(event.to)) ||
          !close(event.after,event.before + event.contribution)) fail();
      gradients.set(event.to,event.after);
      events.push({...event,kind:"contribution",node:step.node,upstream:step.upstream_gradient});
    }
  }
  for (const node of trace.nodes) {
    if (!finite(node.data) || !close(node.grad,gradients.get(node.id))) fail();
  }
  return events;
}

function replayState(events,cursor) {
  const revealed = new Set();
  const gradients = new Map();
  let current = null;
  for (let i=0;i<cursor;i++) {
    current = events[i];
    if (current.kind === "forward") revealed.add(current.node);
    else if (current.kind === "seed") gradients.set(current.node,1);
    else if (current.kind === "contribution") gradients.set(current.to,current.after);
  }
  return {revealed,gradients,current};
}
if (typeof module !== "undefined") module.exports = {traceEvents,replayState};
