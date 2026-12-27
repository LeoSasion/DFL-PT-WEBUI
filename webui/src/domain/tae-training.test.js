import assert from "node:assert/strict";
import test from "node:test";
import { TAE_CONFIG_PARAMETERS } from "../../shared/tae-training-options.mjs";
import { commandModelFamily, createTaskConfiguration, selectTaskModel, taskModels, taskOutputLocations } from "./task-configuration.js";
import { getSavedTrainingModelState, resolveSavedTrainingModel, selectTrainingJob } from "./training-context.js";
import { getNextWorkflowStep, getTrainingSaveStatus } from "./workflow-readiness.js";
import { confirmedTAEParent, trainingModelFamily } from "./tae-training-configuration.js";
import { buildTrainingPoseRegression } from "./training-pose-regression.js";

const command = { id: "train.tae", category: "training", parameters: [
  { id: "forceModelName", default: "" }, { id: "silentStart", default: false },
  { id: "initializeFrom", default: "" }, { id: "initializeSha256", default: "" },
  { id: "vae_weights", default: "" }, { id: "maxMinutes", default: 60 },
  { id: "resetDataState", default: false }, ...TAE_CONFIG_PARAMETERS,
  { id: "pretraining", default: false }, { id: "pretrainingDataDir", default: "" },
] };
const h3 = { name: "shared-name", type: "TAE", format: "tae-liae-pytorch", files: ["tae.pt"],
  config: { resolution: 448, batch_size: 2, random_flip: false, half_resolution_probability: 0 },
  vae_weights: "E:\\models\\TAE-int8.safetensors" };
const me = { name: "shared-name", type: "ME", format: "me-pytorch", files: ["me.pt"], config: { resolution: 128 } };

test("a pretraining source fixes structure only and never auto-resumes the sole saved model", () => {
  const parent = { ...h3, ready: true, training_mode: "pretraining", config: { ...h3.config, inter_dims: 384 } };
  const options = { initializeFrom: parent.name, initializeSha256: "a".repeat(64), resolution: 832, pretraining: true,
    pretrainingDataDir: "old", silentStart: true, resetDataState: true };
  const { parameters: p, newModel } = createTaskConfiguration(command, options, [parent]);
  assert.equal(newModel, true);
  assert.deepEqual([p.forceModelName, p.silentStart, p.initializeSha256, p.pretraining, p.pretrainingDataDir, p.resetDataState],
    ["", false, "", false, "", false]);
  assert.equal(p.resolution, 448);
  assert.equal(p.inter_dims, 384);
  assert.equal(p.batchSize, TAE_CONFIG_PARAMETERS.find(item => item.id === "batchSize").default);
  const init = { kind: "tae-pretraining", model_name: parent.name, iteration: 45, checkpoint_sha256: "b".repeat(64) };
  assert.equal(confirmedTAEParent(p, { training: { initialization: init } }), init);
  for (const change of [{ kind: "me" }, { model_name: "other" }, { iteration: -1 }, { checkpoint_sha256: "a" }]) {
    assert.equal(confirmedTAEParent(p, { training: { initialization: { ...init, ...change } } }), null);
  }
  const resumed = selectTaskModel(command, { ...p, initializeSha256: init.checkpoint_sha256 }, parent.name, [parent]);
  assert.equal(resumed.parameters.silentStart, true);
  assert.equal(resumed.parameters.initializeFrom, "");
  assert.equal(resumed.parameters.initializeSha256, "");
});

test("missing resume targets and interrupted restores are never silently replaced", () => {
  const missing = createTaskConfiguration(command, { forceModelName: "missing", silentStart: true }, [h3]);
  assert.equal(missing.newModel, false);
  assert.equal(missing.parameters.forceModelName, "missing");
  assert.equal(createTaskConfiguration(command, { forceModelName: "" }, [h3]).parameters.forceModelName, "");
  const preview = { id: "merge.preview_tae" };
  assert.deepEqual(taskModels(preview, [me, h3, { ...h3, restorePending: true }]), [h3]);
  assert.equal(taskOutputLocations(preview).note, "independent-merge-preview");
});

test("TAE comparison rejects mixed modes, absent metrics and ME history", () => {
  const report = { comparisonKey: "a".repeat(64), mode: "fixed", nonComparableMetrics: [] };
  const baseline = { modelSignature: { modelClass: "TAE" }, modelKey: "tae", metricSchemaVersion: 1,
    manifestId: "b".repeat(24), evaluation: report };
  const compare = (change, options = {}) => buildTrainingPoseRegression({
    baseline, current: { ...baseline, ...change }, ...options,
  }).comparable;
  assert.equal(compare({}), true);
  assert.equal(compare({ modelSignature: { modelClass: "ME" } }), false);
  assert.equal(compare({ evaluation: null }), false);
  assert.equal(compare({ evaluation: { ...report, comparisonKey: "c".repeat(64) } }), false);
  assert.equal(compare({ evaluation: { ...report, mode: "pretraining-holdout" } }), false);
  const partial = { evaluation: { ...report, nonComparableMetrics: ["reconstruction.dst.maskedMse", "masks.swapDice"] } };
  assert.equal(compare(partial), false);
  assert.equal(compare(partial, { channel: "swap", metricKey: "maskDice" }), false);
  assert.equal(compare(partial, { channel: "swap", metricKey: "sharpnessRatio" }), true);
});

test("TAE model family and checkpoint selection never cross into ME", () => {
  assert.equal(commandModelFamily(command), "TAE");
  assert.equal(commandModelFamily({ id: "merge.tae" }), "TAE");
  assert.deepEqual(taskModels(command, [me, h3]), [h3]);
  assert.deepEqual(taskModels({ id: "train.me" }, [me, h3]), [me]);
  assert.deepEqual(taskModels(command, [{ ...h3, files: ["me.pt"] }]), []);
  assert.deepEqual(taskModels(command, [{ ...h3, type: "TAE" }]), [{ ...h3, type: "TAE" }]);
  assert.equal(trainingModelFamily(null, { ...h3, type: "TAE" }), "TAE");
});

test("TAE resume locks persisted configuration and permits base asset relocation", () => {
  const resumed = createTaskConfiguration(command, { resolution: 832, maxMinutes: 90 }, [me, h3]);
  assert.equal(resumed.newModel, false);
  assert.equal(resumed.parameters.resolution, 448);
  assert.equal(resumed.parameters.batchSize, 2);
  assert.equal(resumed.parameters.random_flip, false);
  assert.equal(resumed.parameters.half_resolution_probability, 0);
  assert.equal(resumed.parameters.training_mask_mode, 'face');
  assert.equal(resumed.parameters.vae_weights, h3.vae_weights);
  assert.equal(resumed.parameters.maxMinutes, 90);
  assert.equal(resumed.parameters.silentStart, true);
  const relocated = createTaskConfiguration(command, { vae_weights: "E:\\moved\\same-h3.safetensors" }, [h3]);
  assert.equal(relocated.parameters.vae_weights, "E:\\moved\\same-h3.safetensors");
  assert.equal(relocated.parameters.resolution, 448);
});

test('TAE restores the recorded mask mode and exposes it as resume-mutable', () => {
  const schema = TAE_CONFIG_PARAMETERS.find(item => item.id === 'training_mask_mode');
  assert.equal(schema.resumeMutable, true);
  assert.deepEqual(schema.options.map(item => item.value), ['face', 'expanded_feather', 'full']);
  const saved = { ...h3, config: { ...h3.config, training_mask_mode: 'expanded_feather' } };
  const restored = selectTaskModel(command, {}, saved.name, [saved]);
  assert.equal(restored.parameters.training_mask_mode, 'expanded_feather');
});

test("creating a fresh TAE resets previous checkpoint settings", () => {
  const next = selectTaskModel(command, { resolution: 832, resetDataState: true, vae_weights: "wrong" }, "__new__", [h3]);
  assert.equal(next.newModel, true);
  assert.equal(next.parameters.forceModelName, "");
  assert.equal(next.parameters.resolution, 256);
  assert.equal(next.parameters.resetDataState, false);
  assert.equal(next.parameters.vae_weights, "");
  assert.deepEqual(taskOutputLocations(command, {}, { forceModelName: "new-h3" }).paths, ["model/new-h3"]);
});

test("active TAE owns controls even when an old ME terminal is selected", () => {
  const old = { id: "old", commandId: "train.me", state: "cancelled" };
  const live = { id: "live", commandId: "train.tae", state: "running", parameters: { forceModelName: "shared-name" } };
  assert.equal(selectTrainingJob([old, live], old), live);
  assert.equal(resolveSavedTrainingModel([me, h3], live), h3);
  assert.equal(resolveSavedTrainingModel([me], live), null);
  assert.equal(getSavedTrainingModelState([me], live), "missing");
  assert.equal(trainingModelFamily(live, h3), "TAE");
});

test("TAE-only inventory is resumable and routes to the TAE merger", () => {
  assert.equal(resolveSavedTrainingModel([h3]), h3);
  assert.equal(resolveSavedTrainingModel([h3, me]), null);
  assert.equal(getSavedTrainingModelState([h3, me]), "ambiguous");
  assert.equal(trainingModelFamily(null, h3), "TAE");
  assert.equal(getNextWorkflowStep({ models: [h3] }).commandId, "merge.preview_tae");
});

test("TAE safe stop confirmation still requires the acknowledged terminal state", () => {
  const job = { commandId: "train.tae", state: "cancelled", stopReason: "safe-stop" };
  assert.equal(getTrainingSaveStatus(job, h3).saveState, "confirmed");
  assert.equal(getTrainingSaveStatus({ ...job, stopReason: "safe-stop-unconfirmed" }, h3).saveState, "unconfirmed");
  assert.equal(getTrainingSaveStatus({ ...job, state: "stopping" }, h3).saveState, "pending");
});

test("TAE resumes the saved pretraining mode and pool and resets both for a fresh model", () => {
  const base = { ...h3, training_mode: "pretraining", pretraining_data: "data_dst/facesetR2.pak" };
  const resumed = createTaskConfiguration(command, {}, [base]);
  assert.equal(resumed.parameters.pretraining, true);
  assert.equal(resumed.parameters.pretrainingDataDir, base.pretraining_data);
  const fresh = selectTaskModel(command, resumed.parameters, "__new__", [base]);
  assert.equal(fresh.parameters.pretraining, false);
  assert.equal(fresh.parameters.pretrainingDataDir, "");
});
