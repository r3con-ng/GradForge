const assert = require("node:assert/strict");
const {test} = require("node:test");
const {readFileSync} = require("node:fs");
const {runInNewContext} = require("node:vm");
const {traceEvents,replayState} = require("../visualizer/playback.js");
const fixture = require("../examples/shared-input-trace.json");

test("browser sample is the exact engine-generated trace", () => {
  const sample = runInNewContext(readFileSync(require.resolve("../visualizer/trace-sample.js"),"utf8")+"\nsampleTrace()");
  assert.deepEqual(JSON.parse(JSON.stringify(sample)),fixture);
});

test("forward values and accumulated gradients emerge in order; reset clears them", () => {
  const steps = traceEvents(fixture);
  assert.equal(replayState(steps,0).revealed.size,0);
  assert.equal(replayState(steps,1).revealed.has("n0"),true);
  assert.equal(replayState(steps,5).gradients.size,0);
  assert.equal(replayState(steps,6).gradients.get("n4"),1);
  const first = steps.findIndex(e=>e.kind==="contribution"&&e.to==="n0");
  assert.equal(replayState(steps,first+1).gradients.get("n0"),16);
  const final = replayState(steps,steps.length);
  for (const node of fixture.nodes) assert.equal(final.gradients.get(node.id)??0,node.grad);
  assert.equal(replayState(steps,0).gradients.size,0);
});

test("reject malformed versions, mismatched edges and incorrect gradient history", () => {
  for (const mutate of [
    t=>t.schema_version=2,t=>t.edges[0].operand=99,
    t=>t.reverse[0].contributions[0].after=123,t=>t.nodes[0].grad=28,
    t=>t.reverse[0].contributions[0].local_derivative="16",
  ]) {
    const copy=structuredClone(fixture);mutate(copy);
    assert.throws(()=>traceEvents(copy),/Invalid/);
  }
});
