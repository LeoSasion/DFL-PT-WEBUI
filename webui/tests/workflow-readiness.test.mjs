import assert from "node:assert/strict";
import test from "node:test";
import { workflowAttention, hasCurrentJobOutput, getNextWorkflowStep, getUsageReadiness, getWorkflowArtifactState, getTrainingSaveStatus } from "../src/domain/workflow-readiness.js";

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

test("workflow groups and individual steps share an attention order", () => {
  assert.equal(workflowAttention(["review", "active", "input", "unconfirmed"]), "unconfirmed");
  assert.equal(workflowAttention(["done", "active", "input"]), "input");
  assert.equal(workflowAttention(["active", "failed", "delivery"]), "active");
  assert.equal(workflowAttention(["delivery", "failed"]), "delivery");
  assert.equal(workflowAttention(["review", "failed"]), "failed");
  assert.equal(workflowAttention(["done", "available", "waiting"]), undefined);
});

test("recommend the missing or stale person before training", () => {
  for (const side of ["src", "dst"]) {
    const workspace = { datasets:datasets(3, 4, 2, 3), roles:{ ...roles, [side]:null } };
    for (const label of [null, {current:false, name:"old"}]) {
      workspace.roles[side] = label;
      const next = getNextWorkflowStep(workspace);
      assert.equal(next.target, "roles");
      assert.equal(next.side, side);
      assert.ok(next.label.includes(side.toUpperCase()));
      assert.equal(next.commandId, undefined);
    }
  }
});

test("a single saved model prioritizes changed DST evidence before a preview", () => {
  for (const type of ["ME", "TAE"]) {
    const workspace = {models:[{type,ready:true,name:"test"}], datasets:datasets(0, 5, 0, 4)};
    const next = getNextWorkflowStep(workspace);
    assert.equal(next.target, "preview");
    assert.equal(next.commandId, "merge.preview_" + type.toLowerCase());
    assert.equal(getNextWorkflowStep({...workspace, datasets:datasets(0, 5)}).commandId, "dst.extract_faces");
    assert.equal(getNextWorkflowStep({...workspace, roles:{dst:{current:false}}}).target, "roles");
    for (const status of ["stale", "incomplete"]) {
      const issue = getNextWorkflowStep({...workspace, lineage:{dstFaces:{ status }, merged:{ status:"stale" }}});
      assert.equal(issue.target, "workspace");
      assert.equal(issue.cleaning.side, "dst");
      assert.equal(issue.commandId, undefined);
    }
  }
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
  assert.equal(next.commandId, undefined);
  assert.equal(next.target, "choose-training");
  for(const family of ["ME","TAE"]) assert.equal(getNextWorkflowStep(workspace,0,false,{},{family}).commandId,"train."+family.toLowerCase());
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
  assert.equal(getNextWorkflowStep({ readiness: { me: true, merged: true } }, 0, true).commandId, "encode.mp4");
  assert.equal(getNextWorkflowStep({ readiness: { me: true } }, 0, false).commandId, "merge.preview_me");
  assert.equal(getNextWorkflowStep({ outputs: [{ name: "result.mp4" }] }).target, "export");
});

test("unequal discovered merge and mask counts lead to repair rather than encode", () => {
  const partial = { datasets: { merged: { count: 5 }, mergedMask: { count: 3 } }, readiness: { merged: true } };
  assert.equal(getWorkflowArtifactState(partial).exportConfiguredReady, false);
  assert.equal(getNextWorkflowStep(partial).target, "merge-review");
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

test("job completion is historical until all current outputs match the exact job", () => {
  const job = { id:"job-1", state:"succeeded", commandId:"encode.quality" };
  const current = { status:"current", jobId:job.id };
  const lineage = { "encoded-mp4":current, "encoded-nut":current };
  assert.equal(hasCurrentJobOutput(job,{lineage}), true);
  for (const master of [null, { ...current,status:"stale" }, { ...current,jobId:"old" }]) {
    assert.equal(hasCurrentJobOutput(job,{lineage:{ ...lineage, "encoded-nut":master }}), false);
  }
  assert.equal(hasCurrentJobOutput({...job,exitUnconfirmed:true},{lineage}), false);
});

test("unreadable or changed sources do not suggest overwriting current files", () => {
  const old = {lineage:null,readiness:{merged:true,encoded:true},outputs:[{name:"result.mp4"}]};
  assert.equal(getNextWorkflowStep(old).target,"refresh");
  assert.equal(getWorkflowArtifactState(old).exportConfiguredReady,false);
  assert.equal(getNextWorkflowStep({datasets:datasets(4,5,5,5),lineage:{dstFaces:{status:"stale"}}}).target,"workspace");
  assert.equal(getNextWorkflowStep({ ...old,lineage:{
    "encoded-mp4":{status:"stale"}, merged:{status:"stale"},
  }}).target,"workspace");
});

test("a saved model does not substitute for missing DST frames", () => {
  const workspace = {readiness:{tae:true}, datasets:datasets()};
  assert.equal(getNextWorkflowStep(workspace).label,"导入 DST 素材");
  assert.equal(getNextWorkflowStep({...workspace, materials:{dst:{}}}).commandId,"dst.extract_frames");
  assert.equal(getNextWorkflowStep({...workspace, datasets:datasets(0,4,0,3)}).commandId,"merge.preview_tae");
});

test("an interrupted model generation is reviewed before choosing an alternative model", () => {
  const project = { models: [], pendingSaves:[{ name:"interrupted" }], readiness:{} };
  assert.equal(getNextWorkflowStep(project,0,false,{}, {state:"missing"}).target, "pending-save");
});
