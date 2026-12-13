import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { buildCommand, prepareCommand, validateCommandParameters } from "../server/command-registry.mjs";
import { JobManager } from "../server/job-manager.mjs";
import { PATHS } from "../server/paths.mjs";
import { TAE_VAE_SHA256 } from "../server/tae-weights.mjs";
import { TrainingEvaluationManager, createTrainingModelKey } from "../server/training-evaluation-manager.mjs";
import { TAE_DEFAULT_CONFIG } from "../shared/tae-training-options.mjs";

const isolated = Boolean(process.env.DFLSN_ISOLATED_TEST_ROOT)
  && PATHS.workspaceRoot.startsWith(path.resolve(process.env.DFLSN_ISOLATED_TEST_ROOT) + path.sep);
const hash = value => createHash("sha256").update(value).digest("hex");
function canonical(value) {
  if (Array.isArray(value)) return "[" + value.map(canonical).join(",") + "]";
  if (value && typeof value === "object") return "{" + Object.keys(value).sort()
    .map(key => JSON.stringify(key) + ":" + canonical(value[key])).join(",") + "}";
  return JSON.stringify(value);
}
const argument = (launch, flag) => launch.args[launch.args.indexOf(flag) + 1];
const json = (file, value) => writeFile(file, JSON.stringify(value));

async function fixture(t, pretraining = false) {
  const parent = path.join(PATHS.workspaceRoot, "model");
  await mkdir(parent, { recursive: true });
  const directory = await mkdtemp(path.join(parent, "eval-test-"));
  const name = path.basename(directory);
  const samples = await mkdtemp(path.join(PATHS.workspaceRoot, "eval-samples-"));
  const key = createTrainingModelKey(name, "TAE");
  t.after(async () => {
    for (const owned of [directory, samples, path.join(PATHS.trainingEvaluationsRoot, key)])
      await rm(owned, { recursive: true, force: true });
  });
  for (const side of ["src", "dst"]) {
    await mkdir(path.join(samples, side));
    await writeFile(path.join(samples, side, "face.jpg"), "synthetic " + side);
  }
  const vae_weights = path.join(directory, "fixture.safetensors");
  await writeFile(vae_weights, "placeholder for a mocked runner");
  await writeFile(path.join(directory, "tae.pt"), "fixture");
  const metadata = { name, model_class: "TAE", checkpoint: "tae.pt", iteration: 7, version: 1,
    format: "tae-liae-pytorch", config: TAE_DEFAULT_CONFIG, vae_weights, vae_sha256: TAE_VAE_SHA256 };
  if (pretraining) {
    Object.assign(metadata, { training_mode: "pretraining", pretraining_data: path.join(samples, "src") });
    for (const entry of ["pretraining-data.json", "pretraining-manifest.jsonl"]) await writeFile(path.join(directory, entry), "{}");
  }
  await json(path.join(directory, "metadata.json"), metadata);
  return { key, directory, samples, parameters: { forceModelName: name, vae_weights,
    evaluationSrcFaceset: path.basename(samples) + "/src", evaluationDstFaceset: path.basename(samples) + "/dst" } };
}

async function publish(manager, job, launch) {
  const { modelKey, mode, iteration, checkpointSha256, vaeSha256 } = job.evaluation;
  const datasets = { src: { fingerprint: hash("src") }, dst: { fingerprint: hash("dst") } };
  const samples = ["src", "dst"].map(side => ({ id: side + "-p0-y0-01", side, cellId: "p0-y0", yaw: 0, pitch: 0 }));
  const manifest = { schemaVersion: 1, modelKey, modelClass: "TAE", modelName: job.parameters.forceModelName,
    evaluationMode: mode, identityIndependentHoldoutVerified: false, datasets, samples };
  const manifestId = hash(canonical(manifest)).slice(0, 24);
  const modelSignature = { modelClass: "TAE", vaeSha256 };
  const report = { mode, identityIndependentHoldoutVerified: false, checkpointSha256, nonComparableMetrics: [],
    comparisonKey: hash(canonical([modelKey, manifestId, modelSignature, 1, mode])) };
  const summary = { schemaVersion: 1, manifestId, iteration, modelKey, metricSchemaVersion: 1, modelSignature,
    integrityVersion: 1, integrityNonce: "1234567890abcdef", createdAt: "2026-12-12T00:00:00Z", evaluation: report,
    samples: samples.map(sample => ({ ...sample, metrics: {}, variants: ["input"], variantSha256: { input: hash("image") } })) };
  const snapshotId = "iter-00000007-" + hash("ME-evaluation-snapshot-v1\0" + canonical(summary)).slice(0, 24);
  const target = manager.snapshotDirectory(modelKey, snapshotId);
  await mkdir(target, { recursive: true });
  const file = manager.manifestPath(modelKey, manifestId);
  await mkdir(path.dirname(file), { recursive: true });
  await json(file, { ...manifest, manifestId });
  const receipt = { modelKey, manifestId, iteration, checkpointSha256 };
  await json(path.join(target, "summary.json"), { ...summary, snapshotId });
  await json(path.join(target, "attestation.json"), { schemaVersion: 1, ...receipt, modelClass: "TAE", vaeSha256, datasets, evaluationMode: mode });
  await json(argument(launch, "--result-file"), { ...receipt, snapshotId });
  return { snapshotId, manifestId, target };
}

test("stopped TAE evaluation registers only its own complete result and pins fixed replays", { skip: !isolated }, async t => {
  const { key, parameters, directory } = await fixture(t);
  let launch;
  const manager = new TrainingEvaluationManager();
  const jobs = new JobManager({ trainingEvaluationManager: manager,
    runnerFactory: options => { launch = options; return { pid: 12345, onData() {}, onExit() {}, dispose() {} }; },
    meRunnerFactory() { throw new Error("Evaluation must never invoke training"); } });
  t.after(async () => {
    for (const job of jobs.jobs.values()) {
      if (job.runner) await jobs.handleExit(job, 1, null);
      await jobs.flushJob(job);
      await rm(job.directory, { recursive: true, force: true });
    }
  });
  const options = { launchMode: "guided", parameters };
  const job = await jobs.start("evaluate.tae", options);
  assert.notEqual(key, createTrainingModelKey(parameters.forceModelName, "ME"));
  assert.equal(job.evaluation.modelKey, key);
  assert.equal(job.parameters.checkpointSha256, hash("fixture"));
  assert.equal(launch.args[1], "evaluate");
  assert.ok(launch.args.includes("--create-manifest"));
  assert.equal(argument(launch, "--timeout-seconds"), "120");
  assert.equal(argument(launch, "--device"), "cpu");
  assert.equal(argument(launch, "--checkpoint-sha256"), hash("fixture"));
  assert.equal(job.workspaceAccess.length, 2);
  await assert.rejects(jobs.start("evaluate.tae", options), { code: "RESOURCE_LOCKED" });
  const { snapshotId, manifestId, target } = await publish(manager, job, launch);
  await jobs.handleExit(jobs.getInternal(job.id), 0, null);
  const completed = jobs.getInternal(job.id);
  assert.equal(completed.state, "succeeded", completed.error);
  assert.equal(completed.latestEvaluationSnapshotId, snapshotId);
  assert.equal(completed.evaluation.manifestId, manifestId);
  assert.equal((await manager.listManifests(key)).activeManifestId, manifestId);
  assert.equal((await manager.listSnapshots(key)).snapshots[0].modelClass, "TAE");
  const replay = await prepareCommand("evaluate.tae", { launchMode: "guided", parameters: completed.parameters });
  const next = buildCommand(replay.definition, { ...replay, jobId: "evaluation-replay" }).launch;
  assert.equal(argument(next, "--manifest"), manager.manifestPath(key, manifestId));
  assert.ok(!next.args.includes("--create-manifest"));
  const proof = path.join(target, "attestation.json");
  const original = JSON.parse(await readFile(proof, "utf8"));
  await json(proof, { ...original, modelClass: "ME" });
  assert.equal((await manager.listSnapshots(key)).invalidSnapshots[0].code, "SNAPSHOT_INTEGRITY_INVALID");
  await json(proof, { ...original, checkpointSha256: hash("other") });
  await assert.rejects(manager.getSnapshot(key, snapshotId), { code: "SNAPSHOT_INTEGRITY_INVALID" });
  await writeFile(path.join(directory, "tae.pt"), "changed");
  await assert.rejects(prepareCommand("evaluate.tae", { launchMode: "guided", parameters: completed.parameters }),
    { code: "EVALUATION_CHECKPOINT_CHANGED" });
});

test("pretraining evaluation locks only the recorded pool and refuses pending restores", { skip: !isolated }, async t => {
  const { directory, samples, parameters } = await fixture(t, true);
  const manager = new JobManager();
  const options = { launchMode: "guided", checkAccess: manager.checkAccess.bind(manager), parameters:
    { ...parameters, evaluationMode: "pretraining-holdout", cpuOnly: false, gpuIndexes: "0", timeoutSeconds: 30 } };
  const context = await prepareCommand("evaluate.tae", options);
  const launch = buildCommand(context.definition, { ...context, jobId: "evaluation-holdout" }).launch;
  assert.ok(launch.args.includes("--pretraining-holdout"));
  assert.equal(argument(launch, "--pool"), path.join(samples, "src"));
  assert.equal(argument(launch, "--device"), "cuda:0");
  assert.ok(!launch.args.includes("--dst") && !launch.args.includes("--src"));
  assert.deepEqual(context.access.paths.map(item => item.path), [parameters.evaluationSrcFaceset.toLowerCase()]);
  await writeFile(path.join(directory, ".tae-restore.json"), "{}");
  await assert.rejects(prepareCommand("evaluate.tae", options), { code: "TAE_RESTORE_PENDING" });
  assert.throws(() => validateCommandParameters("evaluate.tae", { timeoutSeconds: 0 }, "guided"), { code: "PARAMETER_OUT_OF_RANGE" });
  await assert.rejects(prepareCommand("evaluate.tae", { ...options, parameters: { ...parameters, manifestId: "../unsafe" } }),
    { code: "PARAMETER_INVALID" });
});
