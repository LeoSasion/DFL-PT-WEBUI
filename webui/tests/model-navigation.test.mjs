import assert from "node:assert/strict";
import test from "node:test";
import { getCommandDefinition } from "../server/command-registry.mjs";
import { createTaskConfiguration } from "../src/domain/task-configuration.js";
import { evaluationContext, getSavedTrainingContext, isReadyFaceModel, modelNavigation, resolveModelAction,
  resumeModelParameters, selectTrainingJob } from "../src/domain/training-context.js";
import { getNextWorkflowStep, getWorkflowArtifactState } from "../src/domain/workflow-readiness.js";

const me = { type: "ME", name: "actor", ready: true };
const tae = { type: "TAE", name: "actor", ready: true };
const sibling = { ...tae, name: "other" };
const history = { id: "old", commandId: "train.me", state: "cancelled", parameters: { forceModelName: me.name } };
const trained = { id: "new", commandId: "train.tae", state: "succeeded", parameters: { forceModelName: tae.name } };

test("TAE-only projects retain their model through training inputs, merge, preview and DFM", () => {
  const selection = modelNavigation([{ type: "XSeg", ready: true }, tae]);
  assert.equal(selection.family, "TAE");
  for (const [id, commandId] of [["train", "train.tae"], ["merge", "merge.tae"],
    ["merge.preview_tae", "merge.preview_tae"], ["export.dfm_tae", "export.dfm_tae"]]) {
    const parameters = { dstFaceset: "reviewed/copy", maskMode: 10 };
    assert.deepEqual(resolveModelAction(id, parameters, selection),
      { commandId, parameters: { ...parameters, forceModelName: tae.name } });
  }
  assert.equal(getNextWorkflowStep({ models: [tae] }, 0, true).commandId, "merge.preview_tae");
  assert.deepEqual(resolveModelAction("train.me", null, selection), { commandId: "train.me", parameters: null });
});

test("two families require a choice until the user selects a checkpoint or a matching job", () => {
  const models = [me, sibling, tae];
  const context = modelNavigation(models);
  assert.equal(context.family, null);
  assert.equal(resolveModelAction("train", null, context).choose, true);
  assert.equal(getNextWorkflowStep({ models }).target, "choose-merge");
  assert.equal(resolveModelAction("merge", null, modelNavigation([tae, sibling])).choose, true);
  assert.equal(selectTrainingJob([history, trained], history, tae), trained);
  assert.equal(selectTrainingJob([history, trained], history, sibling), null);
  const selected = modelNavigation(models, null, sibling);
  assert.equal(selected.model, sibling);
  assert.equal(getNextWorkflowStep({ models }, 0, true, {}, selected).commandId, "merge.preview_tae");
  assert.equal(resolveModelAction("merge", null, selected).parameters.forceModelName, sibling.name);
  assert.equal(resolveModelAction("export.dfm_tae", { forceModelName: tae.name }, selected).parameters.forceModelName, tae.name);
  const live = { ...history, state: "running" };
  assert.equal(selectTrainingJob([trained, live], trained, sibling), live);
  assert.equal(modelNavigation(models, live, sibling).model, me);
});

test("TAE diagnostics keep their own catalog after job archival and cannot borrow a same-name ME history", () => {
  const selected = { ...tae, evaluationModelKey: "actor-tae" };
  const old = { ...history, evaluation: { enabled: true, modelKey: "actor-me" } };
  const job = { commandId: "evaluate.tae", state: "succeeded", latestEvaluationSnapshotId: "latest",
    parameters: { forceModelName: selected.name }, evaluation: { enabled: true, modelClass: "TAE", modelKey: "actor-tae" } };
  const wrong = [
    old, { ...job, parameters: { forceModelName: sibling.name } },
    { ...job, evaluation: { ...job.evaluation, modelClass: "ME" } },
    { ...job, evaluation: { ...job.evaluation, modelKey: "other-tae" } },
  ];
  assert.deepEqual(evaluationContext(wrong, null, selected), { modelKey: "actor-tae", job: null });
  assert.deepEqual(evaluationContext([...wrong, job], trained, selected), { modelKey: "actor-tae", job });
  assert.deepEqual(evaluationContext([old, job], old, me), { modelKey: "actor-me", job: old });
  assert.deepEqual(evaluationContext([old, job], trained, null), { modelKey: null, job: null });
  assert.deepEqual(evaluationContext([job], null, { ...selected, restorePending: true }), { modelKey: null, job: null });
  const params = { forceModelName: selected.name, manifestId: "set-1", evaluationMode: "identity" };
  assert.deepEqual(resolveModelAction("evaluate.tae", params, modelNavigation([me, tae], old)),
    { commandId: "evaluate.tae", parameters: params });
  assert.equal(resolveModelAction("evaluate.tae", {}, modelNavigation([me, tae], trained)).parameters.forceModelName, tae.name);
});

test("missing or recovering explicit models never resolve to a sibling or same-name foreign checkpoint", () => {
  for (const missing of [null, { ...tae, ready: false }, { ...tae, restorePending: true }]) {
    const models = [me, sibling, ...(missing ? [missing] : [])];
    const context = modelNavigation(models, null, tae);
    assert.equal(context.state, missing?.restorePending ? "recovery" : "missing");
    assert.equal(context.model, null);
    assert.equal(context.family, "TAE");
    assert.equal(resolveModelAction("train", null, context).choose, true);
    assert.equal(resolveModelAction("merge", null, context).choose, true);
    for (const id of ["train.tae", "merge.tae", "merge.preview_tae", "export.dfm_tae"]) {
      assert.equal(resolveModelAction(id, null, context).parameters.forceModelName, "");
    }
    assert.equal(getNextWorkflowStep({ models }, 0, false, {}, context).target,
      missing?.restorePending ? "workspace" : "choose-merge");
    assert.equal(isReadyFaceModel(missing), false);
  }
  const pending = { ...tae, restorePending: true };
  assert.equal(getSavedTrainingContext([pending], trained).state, "recovery");
  assert.equal(getWorkflowArtifactState({ models: [pending], readiness: { tae: true } }).taeAvailable, false);
  assert.equal(resumeModelParameters(trained, pending), null);
});

test("resume clears the initialization receipt but retains an expired cutoff for preflight", () => {
  const parameters = resumeModelParameters({ ...trained, parameters: { forceModelName: tae.name,
    initializeFrom: "parent", initializeSha256: "a".repeat(64), stopAtUtc: "2000-01-01T00:00:00Z",
    maxMinutes: 600, stopAtTarget: true, resetDataState: true, srcFaceset: "selected/src", gpuIndexes: "1" } }, tae);
  assert.equal(parameters.silentStart, true);
  assert.equal(parameters.initializeFrom, "");
  assert.equal(parameters.initializeSha256, "");
  assert.equal(parameters.stopAtUtc, "2000-01-01T00:00:00Z");
  const saved = { ...tae, format: "tae-liae-pytorch", files: ["tae.pt"] };
  const wizard = createTaskConfiguration(getCommandDefinition("train.tae"), parameters, [saved]);
  assert.equal(wizard.parameters.maxMinutes, 600);
  assert.equal(wizard.parameters.stopAtUtc, parameters.stopAtUtc);
  assert.equal(parameters.stopAtTarget, false);
  assert.equal(parameters.resetDataState, false);
  assert.equal(parameters.srcFaceset, "selected/src");
  assert.equal(parameters.gpuIndexes, "1");
  assert.equal(Object.hasOwn(parameters, "debugSamples"), false);
  const other = resumeModelParameters({ ...trained, parameters }, me);
  assert.equal(other.forceModelName, me.name);
  assert.equal(Object.hasOwn(other, "initializeSha256"), false);
  assert.equal(Object.hasOwn(other, "stopAtUtc"), false);
  assert.equal(Object.hasOwn(other, "srcFaceset"), false);
});

test("resume keeps a future absolute deadline with its timezone and original duration cap", () => {
  const stopAtUtc = "2099-01-01T08:00:00+08:00";
  const previous = { forceModelName: tae.name, stopAtUtc, maxMinutes: 600, backupKeep: 5 };
  const params = resumeModelParameters({ ...trained, parameters: previous }, tae);
  assert.equal(params.stopAtUtc, stopAtUtc);
  assert.equal(params.maxMinutes, 600);
  assert.equal(params.backupKeep, 5);
  assert.equal(resumeModelParameters({ ...trained, parameters: previous }, sibling).stopAtUtc, "");
});

test("resume uses restored checkpoint settings even when the selected job ran another stage", () => {
  for (const [job, model, saved, stale] of [
    [trained, { ...tae, format: "tae-liae-pytorch", files: ["tae.pt"], training_mode: "pretraining",
      pretraining_data: "pool/original.pak", vae_weights: "encoder.safetensors" },
      { batch_size: 4, precision: "fp32", decoder_mode: "frozen", learning_rate: 0.00005, random_warp: false },
      { batchSize: 32, precision: "bf16", decoder_mode: "full", learning_rate: 0.001, random_warp: true,
        vae_weights: "old.safetensors", pretrainingDataDir: "pool/stale.pak" }],
    [history, { ...me, format: "me-pytorch", files: ["me.pt"] },
      { batch_size: 2, resolution: 128, use_bf16: false }, { batchSize: 8, resolution: 256, use_bf16: true }],
  ]) {
    const command = getCommandDefinition(job.commandId);
    const checkpoint = { ...model, config: saved };
    const parameters = { ...stale, forceModelName: model.name, gpuIndexes: "1", dstFaceset: "custom/dst" };
    const resume = resumeModelParameters({ ...job, parameters }, checkpoint);
    const wizard = createTaskConfiguration(command, resume, [checkpoint]);
    assert.equal(wizard.newModel, false);
    assert.equal(wizard.parameters.gpuIndexes, "1");
    assert.equal(wizard.parameters.dstFaceset, "custom/dst");
    for (const [key, value] of Object.entries(saved)) {
      const schema = command.parameters.find(item => item.configKey === key);
      assert.equal(wizard.parameters[schema.id], value, key);
    }
    if (model.type === "TAE") {
      assert.equal(wizard.parameters.pretraining, true);
      assert.equal(wizard.parameters.pretrainingDataDir, model.pretraining_data);
      assert.equal(wizard.parameters.vae_weights, model.vae_weights);
    }
  }
});
