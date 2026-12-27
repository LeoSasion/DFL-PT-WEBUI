import assert from "node:assert/strict";
import test from "node:test";
import { createJobFilter, filterJobs, jobRecoveryHint, jobReviewTarget, jobSettings, matchingArchives, queueGroup, restoredOutput, reusableParameters, videoSelectionIssue } from "../src/domain/desk-review.js";
import { buildCommand, getCommandDefinition, validateCommandParameters } from "../server/command-registry.mjs";
import { createTaskConfiguration } from "../src/domain/task-configuration.js";

test("queue search reuses immutable rows, invalidates changed records and isolates languages", () => {
  let translated = 0;
  const select = createJobFilter(() => { translated++; return "localized"; });
  const jobs = [{ id: "1", state: "running" }, { id: "2", state: "failed" }];
  assert.equal(select(jobs, "all", "").matched.length, 2);
  assert.equal(translated, 0);
  assert.equal(select(jobs, "all", "localized").matched.length, 2);
  assert.equal(select(jobs, "attention", "failed").matched.length, 1);
  assert.equal(translated, 2);
  assert.equal(select([jobs[0], { ...jobs[1], state: "running" }], "all", "failed").matched.length, 0);
  assert.equal(translated, 3);
  select.release();
  assert.equal(select(jobs, "all", "").matched, jobs);
  assert.equal(select(jobs, "all", "localized").matched.length, 2);
  assert.equal(translated, 5);
  assert.equal(createJobFilter(() => "其他")(jobs, "all", "localized").matched.length, 0);
});

test("restored face jobs expose their own output and cannot open the original aligned dataset", () => {
  for (const side of ["src", "dst"]) {
    const command = getCommandDefinition(side + ".extract_restored");
    const job = { commandId: command.id, state: "succeeded", parameters: { restorationTaskId: "rst-verified" } };
    assert.equal(jobReviewTarget(job), null);
    assert.equal(restoredOutput(job, command), "data_" + side + "/aligned_restored/rst-verified");
    for (const change of [{ state: "failed" }, { exitUnconfirmed: true }, { parameters: {} }]) {
      assert.equal(restoredOutput({ ...job, ...change }, command), null);
    }
  }
});

test("reconfiguring a saved ME creation uses its own checkpoint and discards old initialization", () => {
  const command = getCommandDefinition("train.me");
  const saved = { type: "ME", name: "child", format: "me-pytorch", files: ["me.pt"],
    config: { resolution: 128, batch_size: 2 } };
  const job = { commandId: command.id, state: "succeeded", parameters: { forceModelName: "child",
    silentStart: false, initializeFrom: "parent", resolution: 256, batchSize: 8, gpuIndexes: "1",
    resetDataState: true, resetOptimizer: true, allowConfigChange: true } };
  const models = [{ ...saved, name: "parent" }, saved];
  for (const missing of [undefined, null, {}]) {
    assert.equal(reusableParameters(job, [command], missing), null);
  }
  assert.equal(reusableParameters(job, [command], []).silentStart, false);
  const inputs = reusableParameters(job, [command], models);
  const wizard = createTaskConfiguration(command, inputs, models);
  assert.equal(wizard.newModel, false);
  const p = validateCommandParameters(command.id, wizard.parameters, "guided");
  assert.deepEqual([p.forceModelName, p.silentStart, p.initializeFrom, p.resolution, p.batchSize, p.gpuIndexes],
    ["child", true, "", 128, 2, "1"]);
  assert.deepEqual([p.resetDataState, p.resetOptimizer, p.allowConfigChange, p.debugSamples], [false, false, false, false]);
  for (const other of [{ ...saved, name: "parent" }, { ...saved, restorePending: true }, { ...saved, type: "TAE" }]) {
    const fresh = reusableParameters(job, [command], [other]);
    assert.equal(fresh.silentStart, false);
    assert.equal(fresh.initializeFrom, "parent");
  }
});

test("reconfiguring a sample check after a same-name ME save stays sample-only through launch", () => {
  const command = getCommandDefinition("train.me");
  const models = [{ type: "ME", name: "child", format: "me-pytorch", files: ["me.pt"],
    config: { resolution: 128, batch_size: 2 } }];
  const job = { commandId: command.id, state: "succeeded", parameters: {
    forceModelName: "child", silentStart: false, initializeFrom: "parent", debugSamples: true,
    stopAtTarget: true, targetIterations: 1000, allowConfigChange: true, resetOptimizer: true, resetDataState: true,
  } };
  const wizard = createTaskConfiguration(command, reusableParameters(job, [command], models), models);
  const parameters = validateCommandParameters(command.id, wizard.parameters, "guided");
  const { args } = buildCommand(command, { parameters }).launch;
  assert.ok(args.includes("--debug-samples"));
  assert.ok(args.includes("--resume"));
  assert.ok(args.includes("--target-iterations"));
  assert.equal(args[args.indexOf("--target-iterations") + 1], "1000");
  for (const flag of ["--initialize-from", "--reset-optimizer", "--reset-data-state", "--allow-config-change"]) {
    assert.ok(!args.includes(flag), flag);
  }
});

test("queue search follows the visible status and settings only show recorded public fields", () => {
  const job = { id: "clip", state: "succeeded", exitUnconfirmed: true,
    parameters: { format: "png", fps: 0, debug: false, hidden: "secret", extra: "unused", path: "", options: {} } };
  const t = value => ({ "退出未确认": "Exit unconfirmed", "否": "No" })[value] ?? value;
  assert.deepEqual(filterJobs([job], "attention", "clip UNCONFIRMED", t).matched, [job]);
  assert.deepEqual(filterJobs([job], "finished", "clip", t).matched, []);
  const parameters = [{ id: "format", label: "Format", options: [{ value: "png", label: "PNG" }] },
    ...["fps", "debug", "path", "options", "hidden"].map(id => ({ id, label: id, hidden: id === "hidden" }))];
  assert.deepEqual(jobSettings(job, { category: "extract", parameters }, t).map(item => item.display), ["PNG", "0", "No"]);
  assert.deepEqual(jobSettings(job, { category: "train", parameters }, t), []);
  assert.deepEqual(jobSettings(job, undefined, t), []);
});

test("only completed, confirmed tasks link to reviewable results and previews retain their job ID", () => {
  const job = { state: "succeeded", id: "sample", commandId: "merge.preview_tae" };
  assert.equal(jobReviewTarget(job).previewId, "sample");
  for (const [commandId, nav] of [["merge.me", "tools"], ["encode.quality", "export"], ["src.sort_faces", "src"],
    ["dst.extract_faces", "dst"], ["xseg.apply_src", "src"], ["xseg.dst_apply_builtin", "dst"]]) {
    const target = jobReviewTarget({ ...job, commandId });
    assert.equal(target.nav, nav);
    assert.equal(target.previewId, undefined);
  }
  for (const change of [{ exitUnconfirmed: true }, { state: "failed" }, { state: "running" }, { parameters: { dryRun: true } },
    { commandId: "train.tae" }, { commandId: "xseg.train" }, { commandId: "src.faces_pack" }]) {
    assert.equal(jobReviewTarget({ ...job, ...change }), null);
  }
});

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
