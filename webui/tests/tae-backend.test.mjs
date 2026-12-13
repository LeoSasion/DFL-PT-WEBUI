import assert from "node:assert/strict";
import test from "node:test";
import { spawnSync } from "node:child_process";
import { mkdir, mkdtemp, readFile, readdir, rm, stat, truncate, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { TAE_RESOLUTIONS, TAE_CONFIG_PARAMETERS, TAE_DEFAULT_CONFIG, TAE_STRUCTURAL_PARAMETERS,
  TAE_RESUME_MUTABLE_KEYS, configFromTaeParameters, parametersFromTaeConfig, validateTaeConfig } from "../shared/tae-training-options.mjs";
import { createTaskConfiguration } from "../src/domain/task-configuration.js";
import { buildCommand, getCommandDefinition, prepareCommand, validateCommandParameters } from "../server/command-registry.mjs";
import { discoverModels, inspectWorkspace } from "../server/workspace-manager.mjs";
import { inspectTaeWeights } from "../server/tae-weights.mjs";
import { JobManager } from "../server/job-manager.mjs";
import { PATHS } from "../server/paths.mjs";
import { verifyTaeDependencies } from "../server/tae-dependencies.mjs";

const isolated = { skip: process.env.DFLSN_ISOLATED_TEST_ROOT ? false : "requires isolated fixture" };
const sha = "6578b31cc5e336233a2c842eba61b56425bbcac97c7088705f7c7db93291887e";
const value = (launch, flag) => launch.args[launch.args.indexOf(flag) + 1];
async function temporary(t) {
  const directory = await mkdtemp(path.join(os.tmpdir(), "tae-backend-test-"));
  t.after(() => rm(directory, { recursive: true, force: true }));
  return directory;
}
async function model(directory, name, config = TAE_DEFAULT_CONFIG, weights = "") {
  const destination = path.join(directory, "model", name);
  await mkdir(destination, { recursive: true });
  await writeFile(path.join(destination, "tae.pt"), "synthetic checkpoint metadata fixture");
  await writeFile(path.join(destination, "metadata.json"), JSON.stringify({ format: "tae-liae-pytorch", version: 1,
    model_class: "TAE", modelClass: "TAE", checkpoint: "tae.pt", name, iteration: 2, config,
    vae_weights: weights, vae_sha256: sha }));
  return destination;
}

test("TAE preflight directs interrupted restores to retry before validating primary files", isolated, async t => {
  const models = path.join(PATHS.workspaceRoot, "model");
  await mkdir(models, { recursive: true });
  const directory = await mkdtemp(path.join(models, "tae-recovery-"));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const marker = path.join(directory, ".tae-restore.json");
  await writeFile(marker, "{");
  for (const silentStart of [true, false]) {
    const parameters = { forceModelName: path.basename(directory), silentStart, cpuOnly: true };
    await assert.rejects(prepareCommand("train.tae", { launchMode: "guided", parameters }),
      error => error.code === "TAE_RESTORE_PENDING" && /重试恢复/.test(error.message));
  }
  assert.equal(await readFile(marker, "utf8"), "{");
});

test("TAE identity derivation binds the reviewed stopped parent to launch and retry", isolated, async t => {
  const weights = path.join(await temporary(t), "base.safetensors");
  await writeFile(weights, "synthetic fixture for the inspector stub");
  const name = "source-" + Date.now();
  const config = { ...TAE_DEFAULT_CONFIG, resolution: 512, inter_dims: 384, hidden_dims: 64,
    face_type: "head", batch_size: 8, decoder_mode: "tail" };
  const parent = await model(PATHS.workspaceRoot, name, config, weights);
  t.after(() => rm(parent, { recursive: true, force: true }));
  const metadataFile = path.join(parent, "metadata.json");
  const metadata = { ...JSON.parse(await readFile(metadataFile, "utf8")), training_mode: "pretraining" };
  await writeFile(metadataFile, JSON.stringify(metadata));
  const child = name + "-child";
  const destination = path.join(PATHS.workspaceRoot, "model", child);
  const parameters = { forceModelName: child, initializeFrom: name, cpuOnly: true, decoder_mode: "full" };
  let report = { model_name: name, iteration: 2, checkpoint_sha256: "a".repeat(64), vae_sha256: sha, config };
  let locked = false;
  let inspections = 0;
  const runTaeInspection = async (exe, args) => {
    inspections++;
    assert.equal(exe, PATHS.python);
    assert.deepEqual(args, [PATHS.taeMain, "inspect-pretraining", "--model", parent, "--vae-weights", weights]);
    return locked ? { code: 1, stderr: "Model in use or unavailable for exclusive writing" }
      : { code: 0, stdout: JSON.stringify(report) };
  };
  const prepare = (changes = {}) => prepareCommand("train.tae", { launchMode: "guided",
    parameters: { ...parameters, ...changes }, runTaeInspection });
  for (const changes of [{ pretraining: true }, { silentStart: true }, { resetDataState: true },
    { forceModelName: name.toUpperCase() }, { initializeSha256: "guessed" }, { initializeFrom: "../outside" }]) {
    await assert.rejects(prepare(changes), { code: "PARAMETER_INVALID" });
  }
  for (const changes of [{ resolution: 256 }, { face_type: "f" }, { inter_dims: 128 }, { hidden_dims: 32 }]) {
    await assert.rejects(prepare(changes), { code: "MODEL_CONFIG_INCOMPATIBLE" });
  }
  const occupied = await mkdtemp(path.join(path.dirname(parent), "occupied-"));
  t.after(() => rm(occupied, { recursive: true, force: true }));
  await assert.rejects(prepare({ forceModelName: path.basename(occupied) }), { code: "MODEL_EXISTS" });
  for (const mismatch of [{ training_mode: "identity" }, { modelClass: "ME" }, { vae_sha256: "0".repeat(64) }]) {
    await writeFile(metadataFile, JSON.stringify({ ...metadata, ...mismatch }));
    await assert.rejects(prepare(), { code: "MODEL_INVALID" });
  }
  await writeFile(metadataFile, JSON.stringify(metadata));
  await writeFile(path.join(parent, "me.pt"), "conflict");
  await assert.rejects(prepare(), { code: "MODEL_INVALID" });
  await rm(path.join(parent, "me.pt"));
  assert.equal(inspections, 0);
  locked = true;
  await assert.rejects(prepare(), { code: "MODEL_LOCKED", status: 409 });
  locked = false;
  const valid = report;
  for (const mismatch of [{ iteration: 3 }, { model_name: child }, { vae_sha256: "0".repeat(64) },
    { checkpoint_sha256: "" }, { config: { ...config, resolution: 256 } }]) {
    report = { ...valid, ...mismatch };
    await assert.rejects(prepare(), { code: "MODEL_INVALID" });
  }
  report = valid;
  const prepared = await prepare();
  const training = prepared.preflight.training;
  assert.equal(training.initializeFrom, parent);
  assert.deepEqual(training.initialization, { kind: "tae-pretraining", model_name: name, iteration: 2,
    checkpoint_sha256: report.checkpoint_sha256, vae_sha256: sha });
  assert.equal(training.pretraining, false);
  assert.equal(training.resumed, false);
  assert.equal(training.config.batch_size, TAE_DEFAULT_CONFIG.batch_size);
  assert.equal(training.config.decoder_mode, "full");
  for (const key of ["resolution", "face_type", "inter_dims", "hidden_dims"]) {
    assert.equal(training.config[key], config[key]);
    assert.equal(prepared.parameters[key], config[key]);
  }
  assert.equal(prepared.parameters.initializeSha256, report.checkpoint_sha256);
  const launch = buildCommand(prepared.definition, prepared).launch;
  assert.equal(value(launch, "--initialize-from"), parent);
  assert.equal(value(launch, "--initialize-sha256"), report.checkpoint_sha256);
  assert.equal(value(launch, "--name"), child);
  assert.equal(value(launch, "--model"), destination);
  assert.ok(!launch.args.includes("--resume") && !launch.args.includes("--pretraining"));
  let launched = 0;
  const manager = new JobManager({ runTaeInspection, meRunnerFactory() {
    launched++;
    return { pid: 12345, onData() {}, onExit() {}, dispose() {} };
  } });
  t.after(async () => {
    for (const job of manager.jobs.values()) {
      if (job.runner) await manager.handleExit(job, 1, null);
      await manager.flushJob(job);
      await rm(job.directory, { recursive: true, force: true });
    }
  });
  await assert.rejects(manager.start("train.tae", { launchMode: "guided", parameters }),
    { code: "TAE_PARENT_CONFIRMATION_REQUIRED" });
  const job = await manager.start("train.tae", { launchMode: "guided", parameters: prepared.parameters });
  await manager.handleExit(manager.getInternal(job.id), 1, null);
  report = { ...valid, checkpoint_sha256: "b".repeat(64) };
  await assert.rejects(manager.retry(job.id), { code: "TAE_PARENT_CHANGED", status: 409 });
  assert.equal(launched, 1);
  assert.deepEqual(await readdir(parent), ["metadata.json", "tae.pt"]);
  assert.equal(await readFile(metadataFile, "utf8"), JSON.stringify(metadata));
  assert.equal(await readFile(path.join(parent, "tae.pt"), "utf8"), "synthetic checkpoint metadata fixture");
  await assert.rejects(stat(destination), { code: "ENOENT" });
});

function pythonTaeContract(launches, cases) {
  // Use the real parser and checkpoint policy. Parsing never calls main or loads an engine.
  const source = [
    "import json, runpy, sys",
    "from pathlib import Path",
    "sys.path.insert(0, sys.argv[1])",
    "from tae.config import TrainConfig, IDENTITY_FIELDS, TAE_RESOLUTIONS",
    "parser = runpy.run_path(str(Path(sys.argv[1]) / 'tae.py'))['parser']()",
    "request = json.load(sys.stdin)",
    "defaults = TrainConfig()",
    "cli = vars(parser.parse_args(['web-train', '--src', 'src', '--dst', 'dst', '--model', 'model']))",
    "launches = [vars(parser.parse_args(args)) for args in request['launches']]",
    "for args in launches:",
    "    args['config'] = TrainConfig.from_dict(json.loads(args.pop('config_json'))).to_dict()",
    "def accepts(config):",
    "    try: TrainConfig.from_dict(config)",
    "    except (ValueError, TypeError): return False",
    "    return True",
    "print(json.dumps(dict(defaults=defaults.to_dict(), structural=IDENTITY_FIELDS, resolutions=TAE_RESOLUTIONS,",
    "    mutable=sorted(set(defaults.to_dict()) - set(defaults.resume_contract())), cli=cli, launches=launches,",
    "    accepted=[accepts(config) for config in request['cases']])))",
  ].join("\n");
  const result = spawnSync(PATHS.python, ["-B", "-X", "utf8", "-c", source, PATHS.currentDflRoot], {
    input: JSON.stringify({ launches, cases }), encoding: "utf8", timeout: 30000,
  });
  assert.equal(result.status, 0, result.stderr);
  return JSON.parse(result.stdout);
}

test("TAE shared config, UI and actual Node launches agree with Python CLI and checkpoint policy", () => {
  const command = getCommandDefinition("train.tae");
  const fields = command.parameters.filter(item => item.configKey);
  const launch = supplied => {
    const form = createTaskConfiguration(command, { forceModelName: "contract-model", ...supplied }).parameters;
    const parameters = validateCommandParameters(command.id, form, "guided");
    return buildCommand(command, { parameters }).launch.args.slice(1);
  };
  const cases = [{}, { archi: "liae-ud" }, { rgb_weight: 0, dssim_weight: 0, edge_weight: 0 }];
  for (const item of fields) {
    const values = item.type === "select" ? [...item.options.map(option => option.value), "invalid"]
      : item.type === "boolean" ? [true, false, 1]
        : [item.min, item.min > 0 ? 0 : -1, ...(item.max === undefined ? [] : [item.max, item.max + 1]),
          ...(item.integer ? [item.min + .5] : [])];
    for (const value of values) cases.push({ [item.configKey]: value });
  }
  const python = pythonTaeContract([launch({}), launch({ cpuOnly: true, batchSize: 4, resolution: 512,
    saveIntervalMinutes: 15, backupKeep: 8, backupEvery: 30, stopAtTarget: true, targetIterations: 42 })], cases);
  assert.deepEqual(python.defaults, TAE_DEFAULT_CONFIG);
  assert.deepEqual(python.resolutions, TAE_RESOLUTIONS);
  assert.deepEqual([...TAE_RESUME_MUTABLE_KEYS].sort(), python.mutable);
  assert.deepEqual(TAE_STRUCTURAL_PARAMETERS.map(item => item.configKey).sort(), python.structural.sort());
  assert.deepEqual(fields.map(item => item.configKey).sort(), Object.keys(python.defaults).sort());
  for (const item of fields) {
    assert.equal(item.default, python.defaults[item.configKey], item.id);
    assert.equal(Boolean(item.resumeMutable), python.mutable.includes(item.configKey), item.id);
    assert.equal(Boolean(item.structural), python.structural.includes(item.configKey), item.id);
  }
  for (const [index, partial] of cases.entries()) {
    if (python.accepted[index]) assert.doesNotThrow(() => validateTaeConfig(partial), JSON.stringify(partial));
    else assert.throws(() => validateTaeConfig(partial), JSON.stringify(partial));
  }
  const [normal, custom] = python.launches;
  assert.deepEqual(normal.config, python.defaults);
  for (const key of ["device", "steps", "seed", "threads", "target_iterations", "max_minutes", "preview_every",
    "backup_keep", "backup_every", "save_interval_minutes", "save_every", "resume", "reset_data_state",
    "pretraining", "initialize_from", "initialize_sha256", "stop_at_utc", "resolution", "batch_size"]) {
    assert.equal(normal[key], python.cli[key], key);
  }
  assert.deepEqual(custom.config, { ...python.defaults, resolution: 512, batch_size: 4 });
  assert.deepEqual([custom.device, custom.target_iterations, custom.save_interval_minutes,
    custom.save_every, custom.backup_every, custom.backup_keep], ["cpu", 42, 15, null, 30, 8]);
});

function nondefaultTaeConfig() {
  return validateTaeConfig({ resolution: 512, face_type: "head", inter_dims: 384, hidden_dims: 64,
    decoder_mode: "tail", decoder_lr_multiplier: .05, precision: "fp32", batch_size: 3, learning_rate: .0002,
    warmup_steps: 12, weight_decay: 0, grad_clip: .5, random_warp: false, random_flip: false, ct_mode: "lct",
    half_resolution_probability: .5, source_balanced: false, training_mask_mode: "full",
    rgb_weight: .5, dssim_weight: .5, edge_weight: .2, eyes_mouth_weight: 2, mask_weight: .25 });
}

test("TAE UI rehydrates exactly the locked checkpoint fields and inherits only the parent structure", () => {
  const command = getCommandDefinition("train.tae");
  const config = nondefaultTaeConfig();
  const saved = { name: "source", type: "TAE", ready: true, files: ["tae.pt"], format: "tae-liae-pytorch", config };
  const resumed = createTaskConfiguration(command, { ...parametersFromTaeConfig(TAE_DEFAULT_CONFIG),
    forceModelName: saved.name, silentStart: true }, [saved]);
  const child = createTaskConfiguration(command, { forceModelName: "child", initializeFrom: saved.name },
    [{ ...saved, training_mode: "pretraining" }]);
  const restored = configFromTaeParameters(resumed.parameters);
  const derived = configFromTaeParameters(child.parameters);
  for (const { configKey, resumeMutable, structural } of TAE_CONFIG_PARAMETERS) {
    assert.notEqual(config[configKey], TAE_DEFAULT_CONFIG[configKey], "fixture must vary " + configKey);
    assert.equal(restored[configKey], (resumeMutable ? TAE_DEFAULT_CONFIG : config)[configKey], configKey);
    assert.equal(derived[configKey], (structural ? config : TAE_DEFAULT_CONFIG)[configKey], configKey);
  }
});

test("TAE shared config roundtrips and excludes old ME architecture settings", () => {
  assert.equal(new Set(TAE_CONFIG_PARAMETERS.map(item => item.id)).size, TAE_CONFIG_PARAMETERS.length);
  assert.deepEqual(configFromTaeParameters(parametersFromTaeConfig(TAE_DEFAULT_CONFIG)), TAE_DEFAULT_CONFIG);
  assert.throws(() => validateTaeConfig({ ...TAE_DEFAULT_CONFIG, archi: "liae-ud" }), /不支持/);
  assert.throws(() => validateTaeConfig({ ...TAE_DEFAULT_CONFIG, resolution: 80 }), /无效/);
  for (const key of ["inter_dims", "hidden_dims"]) {
    assert.throws(() => validateTaeConfig({ ...TAE_DEFAULT_CONFIG, [key]: 3 }), /无效/);
    assert.doesNotThrow(() => validateTaeConfig({ ...TAE_DEFAULT_CONFIG, [key]: 4 }));
  }
  assert.throws(() => validateTaeConfig({ ...TAE_DEFAULT_CONFIG, rgb_weight: 0, edge_weight: 0, dssim_weight: 0 }), /监督/);
});

test("TAE exposes the supported resolution presets and rejects arbitrary API values", () => {
  const schema = getCommandDefinition("train.tae").parameters.find(item => item.id === "resolution");
  assert.equal(schema.type, "select");
  assert.deepEqual(schema.options.map(option => option.value), [256, 448, 512, 640, 832]);
  assert.equal(getCommandDefinition("train.tae").label, "训练 TAEQI2.1");
  assert.equal(getCommandDefinition("merge.tae").label, "合成 TAEQI2.1 人脸");
  for (const resolution of TAE_RESOLUTIONS) {
    assert.equal(validateCommandParameters("train.tae", { resolution }, "guided").resolution, resolution);
    assert.doesNotThrow(() => validateTaeConfig({ ...TAE_DEFAULT_CONFIG, resolution }));
  }
  for (const resolution of [64, 128, 320, 648, 672, 800, 1024]) {
    assert.throws(() => validateCommandParameters("train.tae", { resolution }, "guided"), { code: "PARAMETER_INVALID" });
    assert.throws(() => validateTaeConfig({ ...TAE_DEFAULT_CONFIG, resolution }));
  }
});

test("TAE dependency preflight detects missing modules with an actionable repair path", async () => {
  assert.deepEqual(await verifyTaeDependencies(), { missing: [] });
  await assert.rejects(verifyTaeDependencies({ run: async () => ({ code: 0,
    stdout: JSON.stringify({ missing: ["safetensors"] }) }) }), error =>
    error.code === "TAE_DEPENDENCY_MISSING" && /requirements-tae\.txt/.test(error.message));
  await assert.rejects(verifyTaeDependencies({ run: async () => ({ code: 1, stdout: "" }) }),
    { code: "TAE_RUNTIME_INVALID" });
});

test("TAE registry isolates training, merger and controls from ME and DFM", () => {
  const parameters = validateCommandParameters("train.tae", { forceModelName: "h3-new", batchSize: 2,
    learning_rate: 2e-4, vae_weights: path.join(os.tmpdir(), "TAE asset.safetensors"), maxMinutes: 3,
    gpuIndexes: "0", resetDataState: true, stopAtTarget: true, targetIterations: 4,
    ct_mode: "lct", training_mask_mode: "expanded_feather", random_warp: false,
    stopAtUtc: "2099-01-01T00:00:00Z" }, "guided");
  const launch = buildCommand(getCommandDefinition("train.tae"), { parameters }).launch;
  assert.equal(launch.args[0], PATHS.taeMain);
  assert.equal(launch.args[1], "web-train");
  assert.equal(value(launch, "--max-minutes"), "3");
  assert.equal(value(launch, "--target-iterations"), "4");
  assert.equal(value(launch, "--vae-weights"), parameters.vae_weights);
  const config = JSON.parse(value(launch, "--config-json"));
  assert.equal(config.batch_size, 2);
  assert.equal(config.learning_rate, 2e-4);
  assert.equal(config.ct_mode, "lct");
  assert.equal(config.training_mask_mode, "expanded_feather");
  assert.equal(config.random_warp, false);
  assert.equal(value(launch, "--stop-at-utc"), "2099-01-01T00:00:00Z");
  assert.equal(Object.hasOwn(config, "vae_weights"), false);
  assert.deepEqual(getCommandDefinition("train.tae").controls, ["save", "backup", "preview", "close"]);
  assert.equal(getCommandDefinition("export.dfm_tae").id, "export.dfm_tae");
  assert.equal(getCommandDefinition("train.me").parameters.find(item => item.configKey === "archi").default, "liae-ud");
  const mergeParameters = validateCommandParameters("merge.tae", { forceModelName: "h3-new", vae_weights: parameters.vae_weights }, "guided");
  const merge = buildCommand(getCommandDefinition("merge.tae"), { parameters: mergeParameters }).launch;
  assert.equal(value(merge, "--model"), "TAE");
  assert.equal(merge.env.TAE_VAE_WEIGHTS, parameters.vae_weights);
  assert.throws(() => validateCommandParameters("train.tae", { archi: "liae-ud" }, "guided"), { code: "PARAMETER_NOT_ALLOWED" });
});

test("TAE save cadence and backup retention are runtime options, not checkpoint configuration", () => {
  const validate = values => validateCommandParameters("train.tae", { forceModelName: "cadence", ...values }, "guided");
  const launch = values => buildCommand(getCommandDefinition("train.tae"), { parameters: validate(values) }).launch;
  const normal = launch({});
  assert.equal(value(normal, "--backup-keep"), "3");
  for (const flag of ["--save-every", "--save-interval-minutes", "--backup-every"]) {
    assert.equal(normal.args.includes(flag), false);
  }
  const minutes = launch({ saveIntervalMinutes: "1440", backupEvery: 7, backupKeep: 32 });
  assert.equal(value(minutes, "--save-interval-minutes"), "1440");
  assert.equal(value(minutes, "--backup-every"), "7");
  assert.equal(value(minutes, "--backup-keep"), "32");
  assert.equal(minutes.args.includes("--save-every"), false);
  const steps = launch({ saveEvery: 1, backupKeep: 2 });
  assert.equal(value(steps, "--save-every"), "1");
  assert.equal(steps.args.includes("--save-interval-minutes"), false);
  assert.equal(value(steps, "--config-json"), value(minutes, "--config-json"));
  for (const params of [{ saveEvery: 1, saveIntervalMinutes: 10 }, { saveIntervalMinutes: 1441 },
    { saveEvery: 0 }, { backupEvery: 0 }, { backupKeep: 1 }, { backupKeep: 33 }, { saveIntervalMinutes: 0 },
    { backupEvery: 0.5 }, { saveEvery: true }, { saveIntervalMinutes: [15] }, { backupKeep: null }]) {
    assert.throws(() => validate(params), error => /^PARAMETER_(INVALID|OUT_OF_RANGE)$/.test(error.code));
  }
  assert.throws(() => validateCommandParameters("train.me", { saveIntervalMinutes: 5 }, "guided"),
    { code: "PARAMETER_NOT_ALLOWED" });
});

test("TAE first use reports the pinned source, verifies only on request and retries changed files", isolated, async t => {
  const directory = await temporary(t);
  const weights = path.join(directory, "relocated.safetensors");
  const original = process.env.TAE_VAE_WEIGHTS;
  process.env.TAE_VAE_WEIGHTS = weights;
  t.after(() => {
    if (original === undefined) delete process.env.TAE_VAE_WEIGHTS;
    else process.env.TAE_VAE_WEIGHTS = original;
  });
  const provenance = JSON.parse(await readFile(path.join(PATHS.currentDflRoot, "tae", "_vendor", "PROVENANCE.json"), "utf8"));
  const pinned = provenance.files.find(item => item.name === "taeqi2_1.safetensors");
  const missing = (await inspectWorkspace()).taeWeights;
  assert.deepEqual(missing, { sourceUrl: pinned.url, targetPath: PATHS.taeWeights, path: weights,
    expectedSha256: pinned.sha256, expectedBytes: pinned.bytes, status: "missing", sha256: null, bytes: null });
  await writeFile(weights, "truncated");
  assert.equal((await inspectTaeWeights()).status, "invalid");
  await truncate(weights, pinned.bytes);
  assert.equal((await inspectTaeWeights()).status, "unverified");
  const wrong = await inspectTaeWeights(weights, { verify: true });
  assert.equal(wrong.status, "invalid");
  assert.match(wrong.sha256, /^[a-f0-9]{64}$/);
  // Simulate the result of hashing an authentic file without using a real VAE.
  const verified = await inspectTaeWeights(weights, { verify: true, hash: async () => pinned.sha256 });
  assert.equal(verified.status, "verified");
  assert.equal(verified.sha256, pinned.sha256);
  const changed = await inspectTaeWeights(weights, { verify: true, hash: async () => {
    await truncate(weights, 1);
    return pinned.sha256;
  } });
  assert.equal(changed.status, "invalid");
  assert.equal(changed.sha256, null);
  const name = "relocated-" + Date.now();
  const recorded = path.join(directory, "old.safetensors");
  const location = await model(PATHS.workspaceRoot, name, TAE_DEFAULT_CONFIG, recorded);
  t.after(() => rm(location, { recursive: true, force: true }));
  const parameters = { forceModelName: name, cpuOnly: true, silentStart: true };
  const prepared = await prepareCommand("train.tae", { launchMode: "guided", parameters });
  assert.equal(prepared.preflight.training.vae_weights, weights);
  const resumed = await prepareCommand("train.tae", { launchMode: "guided", parameters: {
    ...parameters, vae_weights: recorded,
  } });
  assert.equal(resumed.preflight.training.vae_weights, weights);
  await assert.rejects(prepareCommand("train.tae", { launchMode: "guided", parameters: {
    ...parameters, vae_weights: path.join(directory, "missing.safetensors"),
  } }), { code: "TAE_VAE_MISSING" });
});

test("TAE and ME discovery preserves origin, keeps pending recovery visible and excludes mixed models", async t => {
  const root = await temporary(t);
  const tae = await model(root, "child");
  const file = path.join(tae, "metadata.json");
  const initialization = { kind: "tae-pretraining", model_name: "base", iteration: 10,
    checkpoint_sha256: "a".repeat(64), vae_sha256: sha };
  await writeFile(file, JSON.stringify({ ...JSON.parse(await readFile(file, "utf8")),
    initialization: { ...initialization, unrelated: "must not escape" } }));
  const onlyTae = (await discoverModels(root)).models;
  assert.equal(onlyTae.length, 1);
  assert.deepEqual(onlyTae[0].initialization, initialization);
  const me = path.join(root, "model", "identity");
  await mkdir(me);
  await writeFile(path.join(me, "me.pt"), "synthetic ME");
  await writeFile(path.join(me, "metadata.json"), JSON.stringify({ format: "me-pytorch", version: 1,
    model_class: "ME", name: "identity", checkpoint: "me.pt", iteration: 2, config: {} }));
  const mixed = await model(root, "mixed");
  await writeFile(path.join(mixed, "me.pt"), "synthetic ME");
  await writeFile(path.join(tae, ".tae-restore.json"), "{}");
  const inventory = await discoverModels(root);
  assert.equal(inventory.models.length, 2);
  assert.equal(inventory.models.find(item => item.type === "TAE").restorePending, true);
  assert.equal(inventory.models.find(item => item.type === "TAE").ready, false);
  assert.equal(inventory.models.find(item => item.type === "ME").ready, true);
  await rm(path.join(tae, "tae.pt"));
  assert.deepEqual((await discoverModels(root)).models.map(item => item.name), ["identity"]);
});

test("TAE model discovery preserves family, VAE metadata and separate checkpoints", async t => {
  const root = await temporary(t);
  await model(root, "h3-ready", TAE_DEFAULT_CONFIG, "C:/local/h3.safetensors");
  await model(root, "bad-config", { ...TAE_DEFAULT_CONFIG, archi: "liae" });
  const wrong = await model(root, "wrong-checkpoint");
  await rm(path.join(wrong, "tae.pt"));
  await writeFile(path.join(wrong, "me.pt"), "old ME file");
  const inventory = await discoverModels(root);
  assert.equal(inventory.models.length, 1);
  assert.equal(inventory.models[0].type, "TAE");
  assert.equal(inventory.models[0].format, "tae-liae-pytorch");
  assert.equal(inventory.models[0].vae_sha256, sha);
  assert.equal(inventory.models[0].vae_weights, "C:/local/h3.safetensors");
  assert.equal(inventory.taeStats.count, 1);
  assert.equal(inventory.meStats.count, 0);
  const metadataFile = path.join(root, "model", "h3-ready", "metadata.json");
  const renamed = JSON.parse(await readFile(metadataFile, "utf8"));
  await writeFile(metadataFile, JSON.stringify({ ...renamed, model_class: "TAE", modelClass: "TAE" }));
  assert.equal((await discoverModels(root)).models[0].type, "TAE");
});

test("TAE pretraining routes both domains to one project pool without changing model config", () => {
  const parameters = validateCommandParameters("train.tae", { forceModelName: "rtm2-base",
    pretraining: true, pretrainingDataDir: "data_dst/facesetR2.pak", resolution: 512,
    inter_dims: 384, batchSize: 4, srcFaceset: "unused-src", dstFaceset: "unused-dst" }, "guided");
  const launch = buildCommand(getCommandDefinition("train.tae"), { parameters }).launch;
  assert.ok(launch.args.includes("--pretraining"));
  assert.equal(value(launch, "--src"), path.join(PATHS.workspaceRoot, "data_dst", "facesetR2.pak"));
  assert.equal(value(launch, "--src"), value(launch, "--dst"));
  const config = JSON.parse(value(launch, "--config-json"));
  assert.equal(config.resolution, 512);
  assert.equal(config.inter_dims, 384);
  assert.equal(config.batch_size, 4);
  assert.equal(config.pretraining, undefined);
  assert.throws(() => buildCommand(getCommandDefinition("train.tae"), {
    parameters: { ...parameters, pretrainingDataDir: "../outside.pak" },
  }), { code: "PARAMETER_INVALID" });
});

test("TAE resume rejects an accidental change between identity and pretraining", isolated, async t => {
  const weightsRoot = await temporary(t);
  const weights = path.join(weightsRoot, "fixture.safetensors");
  await writeFile(weights, "path-only fixture");
  const directory = await model(PATHS.workspaceRoot, "tae-pretrain-fixture", TAE_DEFAULT_CONFIG, weights);
  t.after(() => rm(directory, { recursive: true, force: true }));
  const file = path.join(directory, "metadata.json");
  const metadata = JSON.parse(await readFile(file, "utf8"));
  await writeFile(file, JSON.stringify({ ...metadata, training_mode: "pretraining", pretraining_data: "data_src/aligned" }));
  const parameters = { forceModelName: "tae-pretrain-fixture", silentStart: true, cpuOnly: true };
  const ready = await prepareCommand("train.tae", { launchMode: "guided", parameters });
  assert.equal(ready.preflight.training.pretraining, true);
  assert.equal(ready.preflight.training.srcFaceset, ready.preflight.training.dstFaceset);
  assert.ok(buildCommand(ready.definition, ready).launch.args.includes("--pretraining"));
  await assert.rejects(prepareCommand("train.tae", { launchMode: "guided", parameters: {
    ...parameters, pretraining: false,
  } }), { code: "MODEL_CONFIG_INCOMPATIBLE" });
});

test("TAE sparse resume retries preserve resolved settings, pool and explicit VAE path", isolated, async t => {
  const relocated = path.join(await temporary(t), "relocated.safetensors");
  await writeFile(relocated, "path-only fixture");
  const name = "tae-retry-" + Date.now();
  const saved = { ...TAE_DEFAULT_CONFIG, resolution: 448, batch_size: 3, precision: "fp32",
    inter_dims: 384, random_warp: false, decoder_mode: "tail", learning_rate: .001 };
  const folder = await model(PATHS.workspaceRoot, name, saved);
  t.after(() => rm(folder, { recursive: true, force: true }));
  const file = path.join(folder, "metadata.json");
  const metadata = JSON.parse(await readFile(file, "utf8"));
  for (const pretraining of [false, true]) {
    await writeFile(file, JSON.stringify({ ...metadata, training_mode: pretraining ? "pretraining" : "identity",
      pretraining_data: pretraining ? "data_src/aligned" : null }));
    const parameters = { forceModelName: name, silentStart: true, cpuOnly: true,
      vae_weights: relocated, backupKeep: 5, ...(pretraining && { batchSize: 2 }) };
    const first = await prepareCommand("train.tae", { launchMode: "guided", parameters });
    // JobManager.retry passes the first prepared parameters back as explicit values.
    const retry = await prepareCommand("train.tae", { launchMode: "guided", parameters: first.parameters });
    const expected = pretraining ? { ...saved, batch_size: 2 } : saved;
    assert.deepEqual(retry.preflight.training.config, expected);
    assert.deepEqual(retry.preflight.training.changes, pretraining ? ["batch_size"] : []);
    assert.equal(retry.preflight.training.newOptimizationStage, pretraining);
    assert.equal(retry.parameters.pretraining, pretraining);
    assert.equal(retry.parameters.batchSize, expected.batch_size);
    assert.equal(retry.parameters.pretrainingDataDir, pretraining ? path.join("data_src", "aligned") : "");
    assert.equal(retry.parameters.vae_weights, relocated);
    assert.equal(retry.parameters.backupKeep, 5);
    assert.equal(retry.parameters.initializeSha256, "");
    assert.deepEqual(buildCommand(retry.definition, retry).launch.args, buildCommand(first.definition, first).launch.args);
  }
});

test("TAE preflight accepts every stage field together and rejects each locked field", isolated, async t => {
  const weights = path.join(await temporary(t), "base.safetensors");
  await writeFile(weights, "path-only fixture");
  const name = "tae-stage-" + Date.now();
  const directory = await model(PATHS.workspaceRoot, name, TAE_DEFAULT_CONFIG, weights);
  t.after(() => rm(directory, { recursive: true, force: true }));
  const prepare = overrides => prepareCommand("train.tae", { launchMode: "guided", parameters: {
    forceModelName: name, silentStart: true, cpuOnly: true, ...overrides,
  } });
  const alternate = nondefaultTaeConfig();
  const mutable = Object.fromEntries(TAE_RESUME_MUTABLE_KEYS.map(key => [key, alternate[key]]));
  const adapted = await prepare(parametersFromTaeConfig(mutable));
  assert.deepEqual(adapted.preflight.training.config, { ...TAE_DEFAULT_CONFIG, ...mutable });
  assert.deepEqual(adapted.preflight.training.changes.sort(), [...TAE_RESUME_MUTABLE_KEYS].sort());
  for (const { id, configKey, resumeMutable } of TAE_CONFIG_PARAMETERS) {
    if (!resumeMutable) await assert.rejects(prepare({ [id]: alternate[configKey] }),
      { code: "MODEL_CONFIG_INCOMPATIBLE" }, configKey);
  }
});

test("TAE resume preserves config, rejects cross-family and validates local weights", isolated, async t => {
  const weightsRoot = await temporary(t);
  const weights = path.join(weightsRoot, "fixture.safetensors");
  await writeFile(weights, "only path validation; Python verifies SHA before TAE load");
  const directory = await model(PATHS.workspaceRoot, "h3-resume-fixture", { ...TAE_DEFAULT_CONFIG, resolution: 448 }, weights);
  t.after(() => rm(directory, { recursive: true, force: true }));
  const parameters = { forceModelName: "h3-resume-fixture", silentStart: true, cpuOnly: true };
  const ready = await prepareCommand("train.tae", { launchMode: "guided", parameters });
  for (const decoder_mode of ['tail', 'full', 'frozen']) {
    const changed = await prepareCommand('train.tae', { launchMode: 'guided', parameters: { ...parameters, decoder_mode, decoder_lr_multiplier: .05 } });
    assert.equal(changed.preflight.training.newOptimizationStage, true);
    assert.equal(changed.preflight.training.config.decoder_mode, decoder_mode);
    assert.equal(changed.preflight.training.config.decoder_lr_multiplier, .05);
  }
  assert.equal(ready.preflight.training.config.resolution, 448);
  assert.equal(ready.preflight.training.newOptimizationStage, false);
  for (const training_mask_mode of ['expanded_feather', 'full']) {
    const changed = await prepareCommand('train.tae', { launchMode: 'guided', parameters: { ...parameters, training_mask_mode } });
    assert.equal(changed.preflight.training.newOptimizationStage, true);
    assert.equal(changed.preflight.training.config.training_mask_mode, training_mask_mode);
    assert.equal(JSON.parse(value(buildCommand(changed.definition, changed).launch, '--config-json')).training_mask_mode, training_mask_mode);
  }
  // Checkpoints written before the setting existed retain face-only training.
  const legacyFile = path.join(directory, 'metadata.json');
  const legacy = JSON.parse(await readFile(legacyFile, 'utf8'));
  delete legacy.config.training_mask_mode;
  await writeFile(legacyFile, JSON.stringify(legacy));
  const legacyReady = await prepareCommand('train.tae', { launchMode: 'guided', parameters });
  assert.equal(legacyReady.preflight.training.config.training_mask_mode, 'face');
  assert.equal(legacyReady.preflight.training.newOptimizationStage, false);
  assert.equal(ready.preflight.training.vae_weights, weights);
  assert.equal(ready.preflight.evaluation.enabled, false);
  const mergeReady = await prepareCommand("merge.tae", { launchMode: "guided", parameters: {
    forceModelName: "h3-resume-fixture", cpuOnly: true, maskMode: 4 } });
  assert.equal(mergeReady.preflight.vae_weights, weights);
  assert.equal(buildCommand(mergeReady.definition, mergeReady).launch.env.TAE_VAE_WEIGHTS, weights);
  await assert.rejects(prepareCommand("train.tae", { launchMode: "guided", parameters: { ...parameters, resolution: 256 } }), { code: "MODEL_CONFIG_INCOMPATIBLE" });
  await assert.rejects(prepareCommand("train.tae", { launchMode: "guided", parameters: { ...parameters, gpuIndexes: "0,1" } }), { code: "PARAMETER_INVALID" });
  await assert.rejects(prepareCommand("train.tae", { launchMode: "guided", parameters: { ...parameters, vae_weights: "relative.safetensors" } }), { code: "TAE_VAE_MISSING" });
  await assert.rejects(prepareCommand("train.me", { launchMode: "guided", parameters }), { code: "MODEL_MISSING" });
  await assert.rejects(prepareCommand("train.tae", { launchMode: "guided", parameters: { forceModelName: "H3-RESUME-FIXTURE", cpuOnly: true, vae_weights: weights } }), { code: "MODEL_EXISTS" });
});

test("TAE jobs use detached heartbeat runner and require matching safe-stop acknowledgement", isolated, async t => {
  const weightsRoot = await temporary(t);
  const weights = path.join(weightsRoot, "fixture.safetensors");
  await writeFile(weights, "path-only fixture; no TAE execution");
  let launch, onExit;
  const manager = new JobManager({ runnerFactory() { throw new Error("TAE must use detached runner"); },
    meRunnerFactory(options) { launch = options; return { pid: 12345, onData() {}, onState() {},
      onExit(callback) { onExit = callback; }, dispose() {}, async kill() {} }; } });
  let exitHandled;
  const handleExit = manager.handleExit.bind(manager);
  manager.handleExit = (...args) => { exitHandled = handleExit(...args); return exitHandled; };
  t.after(async () => { await manager.flushAll(); for (const job of manager.jobs.values()) {
    if (job.previewTimer) clearInterval(job.previewTimer); if (job.healthTimer) clearInterval(job.healthTimer);
    if (job.stopTimer) clearTimeout(job.stopTimer); await rm(job.directory, { recursive: true, force: true });
  } });
  const running = await manager.start("train.tae", { launchMode: "guided", parameters: {
    forceModelName: "h3-job-fixture", cpuOnly: true, vae_weights: weights, maxMinutes: 1 } });
  assert.equal(running.runtimeIndependent, true);
  assert.ok(launch.env.DFL_WEB_HEARTBEAT_FILE.endsWith("trainer-heartbeat.json"));
  assert.equal(launch.args[0], PATHS.taeMain);
  await assert.rejects(manager.control(running.id, "evaluate"), { code: "CONTROL_NOT_SUPPORTED" });
  await manager.control(running.id, "backup");
  await manager.control(running.id, "close");
  const job = manager.getInternal(running.id);
  const [backup, request] = (await readFile(job.controlFile, "utf8")).trim().split("\n").map(line => JSON.parse(line));
  assert.equal(backup.operation, "backup");
  assert.equal(request.operation, "close");
  const at = new Date().toISOString();
  await writeFile(path.join(job.directory, "trainer-heartbeat.json"), JSON.stringify({
    at, pid: job.pid, phase: "finished", iteration: 70, savedAt: at, savedIteration: 70,
    backupIteration: 60, backupError: "simulated failure", wallIterationsPerHour: 456,
    lastLoadSeconds: 0, lastStepSeconds: 0.1, lastPreviewSeconds: 0.4, lastSaveSeconds: 1, lastBackupSeconds: 2,
  }));
  await writeFile(job.controlAckFile, JSON.stringify({ operation: "close", status: "completed",
    requestedAt: request.requestedAt, checkpoint: path.join(PATHS.workspaceRoot, "model", "h3-job-fixture", "tae.pt") }));
  onExit({ exitCode: 0, signal: null });
  await exitHandled;
  assert.equal(manager.get(running.id).stopReason, "safe-stop");
  const health = manager.get(running.id).health;
  assert.equal(health.savedIteration, 70);
  assert.equal(health.savedAt, at);
  assert.equal(health.backupIteration, 60);
  assert.equal(health.backupError, "simulated failure");
  assert.equal(health.wallIterationsPerHour, 456);
  assert.equal(health.lastLoadSeconds, 0);
  assert.equal(health.lastStepSeconds, 0.1);
  assert.equal(health.lastPreviewSeconds, 0.4);
  assert.equal(health.lastSaveSeconds, 1);
  assert.equal(health.lastBackupSeconds, 2);
  assert.equal(manager.get(running.id).state, "cancelled");
  assert.equal(manager.locks.has("workspace:model"), false);
  const unconfirmed = await manager.start("train.tae", { launchMode: "guided", parameters: {
    forceModelName: "h3-job-unconfirmed-fixture", cpuOnly: true, vae_weights: weights, maxMinutes: 1 } });
  await manager.control(unconfirmed.id, "close");
  const secondJob = manager.getInternal(unconfirmed.id);
  await writeFile(secondJob.controlAckFile, JSON.stringify({ operation: "close", status: "completed",
    requestedAt: "a different request", checkpoint: "tae.pt" }));
  onExit({ exitCode: 0, signal: null });
  await exitHandled;
  assert.equal(manager.get(unconfirmed.id).stopReason, "safe-stop-unconfirmed");
});
