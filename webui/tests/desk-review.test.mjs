import assert from "node:assert/strict";
import test from "node:test";
import { filterJobs, jobRecoveryHint, matchingArchives, queueGroup, reusableParameters, videoSelectionIssue } from "../src/domain/desk-review.js";

test("only one supported, non-empty video can reach the import confirmation", () => {
  const video = { name: "source.MP4", size: 10 };
  assert.equal(videoSelectionIssue([video]), null);
  for (const input of [[], [video, video], [{ ...video, size: 0 }], [{ ...video, name: "a.mp4.txt" }]]) {
    assert.ok(videoSelectionIssue(input));
  }
});

test("material history search combines original names, dates and recovery tokens", () => {
  const items = [{ originalName: "Alice.mkv", token: "100-abcd", archivedAt: "2026-12-13" }, { originalName: "older.mp4" }];
  assert.deepEqual(matchingArchives(items, "  ALICE  12-13  abcd"), [items[0]]);
  assert.deepEqual(matchingArchives(null, "a"), []);
});

test("queue filters cover all records, with normal stops distinct from unconfirmed exits", () => {
  const jobs = Array.from({ length: 35 }, (_, i) => ({ id: "job-" + i, label: "任务", state: "succeeded" }));
  jobs.push({ id: "broken", state: "failed", parameters: { forceModelName: "ChildA" }, error: "not enough space" },
    { state: "waiting_input" }, { state: "running" }, { state: "queued" }, { state: "cancelled", stopReason: "safe-stop" });
  assert.deepEqual(filterJobs(jobs, "all", "").counts, { all: 40, active: 2, attention: 2, finished: 36 });
  assert.equal(filterJobs(jobs, "attention", "childa space").matched[0].id, "broken");
  assert.equal(filterJobs(jobs, "finished", "job-32").matched.length, 1);
  assert.equal(queueGroup({ state: "cancelled", stopReason: "force-kill" }), "attention");
  assert.equal(jobRecoveryHint({ state: "cancelled", stopReason: "safe-stop" }), null);
  assert.ok(jobRecoveryHint({ exitUnconfirmed: true }));
});

test("reconfiguration never replays destructive flags, hidden approvals or stale parameters", () => {
  const commands = [{ id: "sample", parameters: [{ id: "dryRun" }, { id: "resetOptimizer" },
    { id: "approval", hidden: true }, { id: "forceModelName" }, { id: "size" }] }];
  const job = { state: "failed", commandId: "sample", parameters: {
    size: 512, dryRun: false, resetOptimizer: true, approval: true, removed: "invalid",
  } };
  assert.deepEqual(reusableParameters(job, commands), { dryRun: true, forceModelName: "", size: 512 });
  for (const change of [{ exitUnconfirmed: true }, { state: "running" }, { commandId: "old" }]) {
    assert.equal(reusableParameters({ ...job, ...change }, commands), null);
  }
});
