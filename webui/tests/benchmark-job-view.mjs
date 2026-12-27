// Run with the project Node. No server, user jobs or project files are read.
import assert from "node:assert/strict";
import { createJobViewStore } from "../src/runtime/useRuntime.js";
import { createJobFilter } from "../src/domain/desk-review.js";

const jobs = Array.from({ length: 10_000 }, (_, i) => ({
  id: "job-" + i, commandId: "train.me", label: "ME 训练",
  state: i % 3 ? "succeeded" : "failed",
  createdAt: new Date(1e12 - i * 1000).toISOString(),
  parameters: { forceModelName: "example-" + i }, sequence: 1,
}));

function measure(label, run) {
  run();
  const samples = Array.from({ length: 7 }, () => {
    const start = performance.now();
    run();
    return +(performance.now() - start).toFixed(3);
  });
  console.log(label, { medianMs: [...samples].sort((a, b) => a - b)[3], samples });
}

const filter = createJobFilter(text => text);
measure("10 searches in 10,000 jobs", () => {
  for (let i = 0; i < 10; i++) assert.ok(filter(jobs, "all", "example-" + i).counts.all > 0);
});
const store = createJobViewStore();
const initial = store.merge(jobs);
const jobId = jobs.at(-1).id;
let sequence = 1;
measure("5,000 terminal events for the last job", () => {
  for (let i = 0; i < 5000; i++) {
    store.apply({ type: "terminal.output", jobId, sequence: ++sequence });
  }
});
assert.equal(store.sequence(jobId), sequence);
assert.equal(store.apply({ type: "job.metric", jobId, sequence: sequence - 1, payload: {} }), initial);
