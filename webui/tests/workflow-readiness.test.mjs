import assert from "node:assert/strict";
import test from "node:test";
import { getNextWorkflowStep, getUsageReadiness, getWorkflowArtifactState, getTrainingSaveStatus } from "../src/domain/workflow-readiness.js";

const datasets = (srcFrames = 0, dstFrames = 0, srcFaces = 0, dstFaces = 0) => ({ srcFrames: { count: srcFrames }, dstFrames: { count: dstFrames }, srcFaces: { count: srcFaces }, dstFaces: { count: dstFaces } });
const roles = { src: { current: true }, dst: { current: true } };

test("first use waits for authoritative workspace then names the missing material", () => {
  assert.equal(getNextWorkflowStep(null).pending, true);
  assert.equal(getNextWorkflowStep({ materials: {}, datasets: datasets() }).label, "导入 SRC / DST 素材");
  assert.equal(getNextWorkflowStep({ materials: { src: {} }, datasets: datasets() }).label, "导入 DST 素材");
});

test("existing per-side datasets do not require their original videos again", () => {
  const existing = { materials: { dst: {} }, datasets: datasets(0, 0, 5, 0) };
  assert.equal(getNextWorkflowStep(existing).commandId, "dst.extract_frames");
  const next = getNextWorkflowStep({ datasets: datasets(0, 3, 5, 0) });
  assert.equal(next.commandId, "dst.extract_faces");
  assert.equal(getNextWorkflowStep({ datasets: datasets(0, 0, 5, 5) }).target, "roles");
});

test("a missing tool environment stops command recommendations after import", () => {
  const workspace = { materials: { src: {}, dst: {} }, datasets: datasets() };
  const next = getNextWorkflowStep(workspace, 0, false, { toolsReady: false });
  assert.equal(next.target, "settings");
  assert.equal(next.commandId, undefined);
});

test("training setup is deliberate and a known failed GPU check directs to settings", () => {
  const workspace = { datasets: datasets(0, 0, 5, 5), roles };
  const next = getNextWorkflowStep(workspace);
  assert.equal(next.commandId, "train.me");
  assert.equal(next.label, "配置 ME 并检查训练条件");
  const blocked = getNextWorkflowStep(workspace, 0, false, { trainingReady: false });
  assert.equal(blocked.target, "settings");
  assert.equal(blocked.commandId, undefined);
});

test("service, entry points and GPU telemetry remain separate evidence", () => {
  const state = getUsageReadiness({ serviceState: "online", health: { runtime: { pythonAvailable: true, currentAvailable: true, pytorchAvailable: true } }, telemetry: { available: true, gpus: [{ index: 0 }] } });
  assert.equal(state.webReady, true);
  assert.equal(state.toolsReady, true);
  assert.equal(state.toolsVerified, false);
  assert.equal(state.gpuDetected, true);
  assert.equal(state.trainingReady, null);
  const checked = getUsageReadiness({ serviceState: "online", release: { readiness: { toolsReady: true, trainingReady: false } } });
  assert.equal(checked.toolsVerified, true);
  assert.equal(checked.trainingReady, false);
});

test("an active evaluation session and existing exports retain their workflow", () => {
  assert.equal(getNextWorkflowStep({ readiness: { faces: true, me: true } }, 0, true).target, "diagnostics");
  assert.equal(getNextWorkflowStep({ readiness: { faces: true, me: true, merged: true, encoded: true } }, 2).target, "export");
});

test("existing merged and encoded outputs take precedence over missing snapshots and old inputs", () => {
  assert.equal(getNextWorkflowStep({ readiness: { encoded: true } }, 0, false).target, "export");
  assert.equal(getNextWorkflowStep({ readiness: { me: true, merged: true } }, 0, true).commandId, "encode.quality");
  assert.equal(getNextWorkflowStep({ readiness: { me: true } }, 0, false).commandId, "merge.me");
  assert.equal(getNextWorkflowStep({ outputs: [{ name: "result.mp4" }] }).target, "export");
});

test("unequal discovered merge and mask counts lead to repair rather than encode", () => {
  const partial = { datasets: { merged: { count: 5 }, mergedMask: { count: 3 } }, readiness: { merged: true } };
  assert.equal(getWorkflowArtifactState(partial).exportConfiguredReady, false);
  assert.equal(getNextWorkflowStep(partial).commandId, "merge.me");
  assert.equal(getWorkflowArtifactState({ datasets: { merged: { count: 5 }, mergedMask: { count: 5 } } }).exportConfiguredReady, true);
  assert.equal(getWorkflowArtifactState({ outputs: [{ name: "result_mask.mp4" }] }).encodedAvailable, false);
});

test("automatic target exit requires a matching checkpoint written during this run", () => {
  const job = {
    commandId: "train.me", state: "succeeded", exitCode: 0,
    parameters: { forceModelName: "Demo64", stopAtTarget: true, targetIterations: 128 },
    startedAt: "2026-12-12T02:52:28.769Z", endedAt: "2026-12-12T02:53:08.547Z",
    health: { phase: "finished", iteration: 128, heartbeatAt: "2026-12-12T02:53:07.719256Z" },
    latestMetric: { iteration: 128, targetIterations: 128 },
  };
  const model = { name: "Demo64", type: "ME", ready: true, iteration: 128, modifiedAt: "2026-12-12T02:53:07.680Z" };
  const status = getTrainingSaveStatus(job, model);
  assert.equal(status.saveState, "confirmed");
  assert.doesNotMatch(status.historyLabel + status.detail, /历史|安全停止|收到/);
  const health = { ...job.health, savedAt: "2026-12-12T02:53:07.690Z", savedIteration: 128 };
  assert.equal(getTrainingSaveStatus({ ...job, health, latestMetric: null }, model).saveState, "confirmed");
  assert.equal(getTrainingSaveStatus({ ...job, health, commandId: "train.tae" }, { ...model, type: "TAE" }).saveState, "confirmed");
  for (const patch of [
    { modifiedAt: job.startedAt }, { modifiedAt: job.endedAt }, { modifiedAt: null },
    { name: "other" }, { type: "TAE" }, { iteration: 127 }, { ready: false }, { restorePending: true },
  ]) assert.notEqual(getTrainingSaveStatus(job, { ...model, ...patch }).saveState, "confirmed", JSON.stringify(patch));
  for (const patch of [
    { state: "cancelled" }, { state: "cancelled", stopReason: "safe-stop-unconfirmed" },
    { exitCode: 1 }, { signal: "SIGINT" }, { exitUnconfirmed: true }, { stopRequestedAt: job.startedAt },
    { parameters: { ...job.parameters, stopAtTarget: false } }, { endedAt: null }, { latestMetric: null },
    { health: null }, { health: { ...health, phase: "saving" } }, { health: { ...health, iteration: 127 } },
    { health: { ...health, savedAt: job.startedAt } }, { health: { ...health, savedIteration: 127 } },
    { health: { ...job.health, savedIteration: 128 } },
  ]) assert.notEqual(getTrainingSaveStatus({ ...job, ...patch }, model).saveState, "confirmed", JSON.stringify(patch));
});

test("historical checkpoint presence does not confirm a latest timed out or failed save", () => {
  const model = { name: "old", ready: true };
  const unconfirmed = getTrainingSaveStatus({ commandId: "train.me", state: "cancelled", stopReason: "safe-stop-timeout" }, model);
  assert.equal(unconfirmed.historyAvailable, true);
  assert.equal(unconfirmed.saveState, "unconfirmed");
  assert.equal(getTrainingSaveStatus({ commandId: "train.me", state: "succeeded" }, model).saveState, "unknown");
  assert.equal(getTrainingSaveStatus({ commandId: "train.me", state: "cancelled", stopReason: "safe-stop" }, model).saveState, "confirmed");
  assert.equal(getTrainingSaveStatus({ commandId: "xseg.train", state: "cancelled", stopReason: "safe-stop" }, model).saveState, "unknown");
  assert.equal(getTrainingSaveStatus({ state: "stopping" }, model).saveState, "pending");
});
