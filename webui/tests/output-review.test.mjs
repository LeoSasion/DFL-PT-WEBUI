import assert from "node:assert/strict";
import test from "node:test";
import { blockingExport, canSharePosition, isMask, matchingOutput, selectOutput, outputFormats } from "../src/domain/output-review.js";
import { getNextWorkflowStep, getWorkflowArtifactState } from "../src/domain/workflow-readiness.js";

const file = name => ({ name, extension: name.slice(name.lastIndexOf(".")), width: 1920, height: 1080, durationSeconds: 12 });
const video = file("result.mp4");
const mask = file("result_mask.mp4");
const master = file("result.nut");
const masterMask = file("result_mask.nut");

test("gallery and comparison prioritize a current pair over a stale MP4, but still allow explicit review", () => {
  const avi = file("result.avi"), aviMask = file("result_mask.avi");
  const files = [video,mask,master,masterMask,avi,aviMask];
  const lineage = { "encoded-mp4":{status:"stale"}, "encoded-avi":{status:"current"} };
  assert.equal(selectOutput(files,null,lineage),avi);
  assert.equal(selectOutput(files,video.name,lineage),video);
  assert.deepEqual(outputFormats(files,lineage).map(row=>[row.extension,row.status]),
    [["avi","current"],["nut","unknown"],["mp4","stale"]]);
  assert.equal(selectOutput([video,avi,aviMask],null,{"encoded-mp4":{status:"current"}}),avi);
  assert.equal(outputFormats([video,mask],null)[0].status,"unavailable");
  assert.equal(outputFormats([mask],lineage)[0].status,"incomplete");
});

test("only live or unconfirmed encoders prevent another export", () => {
  const unrelated = { commandId: "merge.me", state: "running" };
  const done = { commandId: "encode.mp4", state: "succeeded" };
  const lost = { commandId: "encode.master", state: "orphaned", exitUnconfirmed: true };
  assert.equal(blockingExport([unrelated, done, { ...lost, exitUnconfirmed: false }]), undefined);
  assert.equal(blockingExport([done, lost]), lost);
  for (const state of ["queued", "starting", "running", "waiting_input", "stopping"]) {
    const job = { commandId: "encode.quality", state };
    assert.equal(blockingExport([unrelated, done, job]), job);
  }
});

test("review prioritizes the MP4 and only pairs matching result and mask formats", () => {
  const files = [master, mask, masterMask, video];
  assert.equal(selectOutput(files), video);
  assert.equal(selectOutput(files, masterMask.name), masterMask);
  assert.equal(selectOutput([mask, master], video.name), master);
  assert.equal(selectOutput([mask]), mask);
  assert.equal(isMask(masterMask), true);
  assert.equal(matchingOutput(files, master), masterMask);
  assert.equal(matchingOutput(files, mask), video);
  assert.equal(matchingOutput([video, masterMask], video), undefined);
});

test("playback position is shared only for a compatible pair with known metadata", () => {
  assert.ok(canSharePosition(video, mask));
  assert.ok(canSharePosition(video, { ...mask, durationSeconds: 12.01 }));
  for (const other of [null, masterMask, { ...mask, width: 1280 }, { ...mask, height: 720 },
    { ...mask, durationSeconds: 8 }, { ...mask, durationSeconds: null }, { ...mask, durationSeconds: NaN }]) {
    assert.equal(canSharePosition(video, other), false);
  }
  assert.equal(canSharePosition(master, masterMask), false);
  assert.equal(canSharePosition({ ...video, width: null }, { ...mask, width: null }), false);
});

test("interrupted publication takes precedence over stale outputs and format suggestions", () => {
  for (const commandId of ["encode.master", null]) {
    const workspace = { outputs: [video, mask], videoDeliveryPending: { commandId }, readiness: { encoded: true, merged: true } };
    assert.equal(getWorkflowArtifactState(workspace).encodedAvailable, false);
    const next = getNextWorkflowStep(workspace);
    assert.equal(next.target, "export");
    assert.equal(next.commandId, undefined);
  }
});

test("missing reference video blocks new encoding but not review of an existing file", () => {
  const workspace = { materials: { dst: null }, readiness: { merged: true } };
  assert.equal(getNextWorkflowStep(workspace).target, "workspace");
  assert.equal(getNextWorkflowStep({ ...workspace, outputs: [video] }).target, "export");
  const ready={ ...workspace, materials: { dst: {} } };
  assert.equal(getNextWorkflowStep(ready).commandId, "encode.mp4");
  assert.equal(getNextWorkflowStep(ready,0,false,{},undefined,"encode.quality").commandId,"encode.quality");
});
