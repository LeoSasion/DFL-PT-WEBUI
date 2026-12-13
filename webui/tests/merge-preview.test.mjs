import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdir, writeFile, readdir, unlink, rmdir, rm } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { buildCommand, getCommandDefinition, prepareCommand, validateCommandParameters } from "../server/command-registry.mjs";
import { inspectMergePreview, mergePreviewDirectory, resolveMergePreviewAsset } from "../server/merge-preview-manager.mjs";
import { PATHS } from "../server/paths.mjs";
import { TAE_VAE_SHA256 } from "../server/tae-weights.mjs";
import { TAE_DEFAULT_CONFIG } from "../shared/tae-training-options.mjs";

const isolated = process.env.DFLSN_ISOLATED_TEST_ROOT &&
  PATHS.workspaceRoot.startsWith(path.resolve(process.env.DFLSN_ISOLATED_TEST_ROOT) + path.sep);

test("bounded preview command retains final merge parameters and directs both outputs away from final sequence", () => {
  const params = validateCommandParameters("merge.preview_me", { forceModelName: "qa", frameStart: 2, frameCount: 3, mode: "hist-match", maskMode: 11, colorTransfer: "robust-lab" }, "guided");
  const preview = buildCommand(getCommandDefinition("merge.preview_me"), { jobId: "preview-test-qa", parameters: params, launchMode: "guided" }).launch;
  const { frameStart, frameCount, ...final } = params;
  const full = buildCommand(getCommandDefinition("merge.me"), { parameters: final, launchMode: "guided" }).launch;
  assert.equal(preview.env.DFL_WEB_MERGE_CONFIG, full.env.DFL_WEB_MERGE_CONFIG);
  assert.equal(preview.args[preview.args.indexOf("--preview-frame-count") + 1], "3");
  assert.equal(preview.args[preview.args.indexOf("--preview-frame-start") + 1], "2");
  for (const flag of ["--output-dir", "--output-mask-dir"]) {
    const target = preview.args[preview.args.indexOf(flag) + 1];
    assert.ok(target.startsWith(mergePreviewDirectory("preview-test-qa")));
    assert.notEqual(target, full.args[full.args.indexOf(flag) + 1]);
  }
  assert.throws(() => validateCommandParameters("merge.preview_me", { frameCount: 21 }, "guided"), { code: "PARAMETER_OUT_OF_RANGE" });
  assert.throws(() => mergePreviewDirectory("../escape"));
});

test("preview receipt binds source, aligned, model and results; altered input is rejected", { skip: !isolated }, async t => {
  const jobId = "preview-fixture-qa";
  const directory = mergePreviewDirectory(jobId);
  const alignedDir = path.join(PATHS.workspaceRoot, "data_dst", "preview-aligned");
  const modelDir = path.join(PATHS.workspaceRoot, "model", "preview-model");
  t.after(async () => {
    // Delete only this test's known files, then its empty owned directories;
    // unrelated fixture media and later tests retain their original inventory.
    for (const file of [path.join(PATHS.workspaceRoot, "data_dst", "preview-source.png"), path.join(alignedDir, "face.jpg"), path.join(modelDir, "me.pt"), path.join(directory, "merged", "preview-source.png"), path.join(directory, "merged_mask", "preview-source.png"), path.join(directory, "merged", "merge.audit.json")]) {
      await unlink(file).catch(error => { if (error.code !== "ENOENT") throw error; });
    }
    for (const dir of [alignedDir, modelDir, path.join(directory, "merged"), path.join(directory, "merged_mask"), directory]) {
      await rmdir(dir).catch(error => { if (error.code !== "ENOENT") throw error; });
    }
  });
  await Promise.all([mkdir(path.join(directory, "merged"), { recursive: true }), mkdir(path.join(directory, "merged_mask"), { recursive: true }), mkdir(alignedDir, { recursive: true }), mkdir(modelDir, { recursive: true })]);
  const hash = data => createHash("sha256").update(data).digest("hex");
  const source = Buffer.from("source fixture"), aligned = Buffer.from("aligned fixture"), model = Buffer.from("model fixture"), merged = Buffer.from("merged fixture"), mask = Buffer.from("mask fixture");
  await Promise.all([writeFile(path.join(PATHS.workspaceRoot, "data_dst", "preview-source.png"), source), writeFile(path.join(alignedDir, "face.jpg"), aligned), writeFile(path.join(modelDir, "me.pt"), model), writeFile(path.join(directory, "merged", "preview-source.png"), merged), writeFile(path.join(directory, "merged_mask", "preview-source.png"), mask)]);
  const frameNames = (await readdir(path.join(PATHS.workspaceRoot, "data_dst"), { withFileTypes: true })).filter(entry => entry.isFile() && /\.(png|jpe?g|tiff?)$/i.test(entry.name)).map(entry => entry.name).sort();
  const audit = { kind: "merge-quality-audit", status: "complete", configuration: { mode: "overlay" }, preview: { kind: "bounded-independent-preview", frameStart: frameNames.indexOf("preview-source.png") + 1, frameCount: 1, totalSourceFrames: frameNames.length, sourceFrameInventorySha256: hash(frameNames.join("\n")), modelName: "preview-model", modelSha256: hash(model), alignedPath: "data_dst/preview-aligned" }, frames: [{ file: "preview-source.png", sourceSha256: hash(source), outputSha256: hash(merged), outputMaskSha256: hash(mask), alignments: [{ file: "face.jpg", sha256: hash(aligned), storage: "plain" }] }] };
  await writeFile(path.join(directory, "merged", "merge.audit.json"), JSON.stringify(audit));
  const legacy = await inspectMergePreview(jobId);
  assert.equal(legacy.completeCount, 1);
  assert.equal(legacy.preview.modelClass, "ME");
  assert.equal(legacy.preview.checkpoint, "me.pt");
  assert.deepEqual((await resolveMergePreviewAsset(jobId, "merged", "preview-source.png")).bytes, merged);
  await assert.rejects(resolveMergePreviewAsset(jobId, "merged", "not-member.png"), { code: "MERGE_PREVIEW_MEMBER_MISSING" });
  await writeFile(path.join(alignedDir, "face.jpg"), "changed input");
  await assert.rejects(inspectMergePreview(jobId), { code: "MERGE_PREVIEW_SOURCE_CHANGED" });
});

test("TAEQI2.1 preview and full merge share guided options and use only the TAE adapter", () => {
  const definition = getCommandDefinition("merge.preview_tae");
  const weights = path.join(PATHS.repositoryRoot, "local-fixture.safetensors");
  const raw = { forceModelName: "preview-tae", vae_weights: weights, frameStart: 5, frameCount: 20, gpuIndexes: "0" };
  const parameters = validateCommandParameters(definition.id, raw, "guided");
  const jobId = "preview-tae-bounded";
  const preview = buildCommand(definition, { launchMode: "guided", parameters, jobId }).launch;
  const { frameStart, frameCount, ...full } = parameters;
  const final = validateCommandParameters("merge.tae", { ...full, previewJobId: jobId }, "guided");
  const launch = buildCommand(getCommandDefinition("merge.tae"), { parameters: final, launchMode: "guided" }).launch;
  assert.equal(final.previewJobId, jobId);
  assert.equal(preview.env.DFL_WEB_MERGE_CONFIG, launch.env.DFL_WEB_MERGE_CONFIG);
  assert.equal(preview.env.TAE_VAE_WEIGHTS, weights);
  assert.equal(preview.args[preview.args.indexOf("--model") + 1], "TAE");
  assert.equal(preview.args[preview.args.indexOf("--preview-frame-start") + 1], "5");
  assert.equal(preview.args[preview.args.indexOf("--preview-frame-count") + 1], "20");
  for (const flag of ["--output-dir", "--output-mask-dir"]) {
    assert.equal(path.dirname(preview.args[preview.args.indexOf(flag) + 1]), mergePreviewDirectory(jobId));
    assert.notEqual(preview.args[preview.args.indexOf(flag) + 1], launch.args[launch.args.indexOf(flag) + 1]);
  }
  for (const invalid of [{ frameCount: 21 }, { frameStart: 0 }, { frameCount: 0 }])
    assert.throws(() => validateCommandParameters(definition.id, { ...raw, ...invalid }, "guided"), { code: "PARAMETER_OUT_OF_RANGE" });
  assert.throws(() => validateCommandParameters(definition.id, { ...raw, previewJobId: jobId }, "guided"), { code: "PARAMETER_NOT_ALLOWED" });
});

test("TAE preview binds family, checkpoint, encoder, material, device and settings before reuse", { skip: !isolated }, async t => {
  const jobId = "preview-tae-audit", name = "preview-tae-fixture";
  const directory = mergePreviewDirectory(jobId);
  const source = path.join(PATHS.workspaceRoot, "data_dst");
  const aligned = path.join(source, name);
  const model = path.join(PATHS.workspaceRoot, "model", name);
  const frame = name + ".png";
  const weights = path.join(model, "fixture.safetensors");
  const file = path.join(directory, "merged", "merge.audit.json");
  const hash = data => createHash("sha256").update(data).digest("hex");
  await Promise.all([mkdir(path.join(directory, "merged"), { recursive: true }), mkdir(path.join(directory, "merged_mask"), { recursive: true }),
    mkdir(aligned, { recursive: true }), mkdir(model, { recursive: true })]);
  t.after(async () => {
    await unlink(path.join(source, frame));
    for (const owned of [directory, aligned, model]) await rm(owned, { recursive: true, force: true });
  });
  const metadata = { modelClass: "TAE", model_class: "TAE", format: "tae-liae-pytorch", version: 1,
    name, checkpoint: "tae.pt", iteration: 8, vae_sha256: TAE_VAE_SHA256, config: TAE_DEFAULT_CONFIG };
  await Promise.all([writeFile(path.join(source, frame), "source"), writeFile(path.join(aligned, "face.jpg"), "face"),
    writeFile(path.join(model, "tae.pt"), "tae"), writeFile(path.join(model, "metadata.json"), JSON.stringify(metadata)),
    writeFile(weights, "not genuine weights"), writeFile(path.join(directory, "merged", frame), "merged"),
    writeFile(path.join(directory, "merged_mask", frame), "mask")]);
  const names = (await readdir(source, { withFileTypes: true })).filter(entry => entry.isFile() && /\.(png|jpe?g|tiff?)$/i.test(entry.name)).map(entry => entry.name).sort();
  const frameStart = names.indexOf(frame) + 1;
  const options = { forceModelName: name, dstFaceset: "data_dst/" + name, cpuOnly: true, maskMode: 4, vae_weights: weights };
  const request = { ...options, frameStart, frameCount: 1 };
  const context = await prepareCommand("merge.preview_tae", { launchMode: "guided", parameters: request });
  assert.equal(context.preflight.preview, true);
  assert.equal(context.preflight.vae_weights, weights);
  await assert.rejects(prepareCommand("merge.preview_tae", { launchMode: "guided", parameters: { ...request, frameStart: names.length + 1 } }),
    { code: "PARAMETER_OUT_OF_RANGE" });
  const launch = buildCommand(context.definition, { ...context, jobId }).launch;
  const preview = { kind: "bounded-independent-preview", modelClass: "TAE", modelName: name, checkpoint: "tae.pt",
    checkpointIteration: 8, modelSha256: hash("tae"), vaeSha256: TAE_VAE_SHA256, frameStart, frameCount: 1,
    totalSourceFrames: names.length, sourceFrameInventorySha256: hash(names.join("\n")),
    alignedPath: options.dstFaceset, alignedInventorySha256: hash("face.jpg"), device: { cpuOnly: true, gpuIndexes: "" },
    requestedParameters: JSON.parse(launch.env.DFL_WEB_MERGE_CONFIG) };
  const audit = { kind: "merge-quality-audit", status: "complete", preview, frames: [
    { file: frame, sourceSha256: hash("source"), outputSha256: hash("merged"), outputMaskSha256: hash("mask"),
      alignments: [{ file: "face.jpg", sha256: hash("face"), storage: "plain" }] }] };
  await writeFile(file, JSON.stringify(audit));
  await context.definition.postflight({ ...context, jobId });
  assert.equal((await inspectMergePreview(jobId)).preview.modelClass, "TAE");
  assert.equal((await resolveMergePreviewAsset(jobId, "mask", frame)).bytes.toString(), "mask");
  for (const changes of [{ mode: "hist-match" }, { cpuOnly: false }, { forceModelName: "other" }]) {
    await assert.rejects(context.definition.postflight({ ...context, jobId, parameters: { ...context.parameters, ...changes } }),
      { code: "MERGE_PREVIEW_CONFIG_CHANGED" });
  }
  await assert.rejects(getCommandDefinition("merge.preview_me").postflight({ ...context, jobId }), { code: "MERGE_PREVIEW_CONFIG_CHANGED" });
  await assert.rejects(prepareCommand("merge.tae", { launchMode: "guided", parameters: { ...options, previewJobId: jobId } }),
    error => error.code === "MERGE_PREVIEW_CONFIG_CHANGED" && /编码器/.test(error.message));
  for (const changed of [{ modelClass: "ME" }, { checkpoint: "me.pt" }, { vaeSha256: hash("other") },
    { checkpointIteration: 9 }, { alignedInventorySha256: hash("changed") }, { frameStart: names.length + 1 }]) {
    await writeFile(file, JSON.stringify({ ...audit, preview: { ...preview, ...changed } }));
    await assert.rejects(inspectMergePreview(jobId), error => error.code?.startsWith("MERGE_PREVIEW_"));
  }
  await writeFile(file, JSON.stringify(audit));
  for (const [target, original] of [[path.join(model, "metadata.json"), JSON.stringify(metadata)],
    [path.join(model, "tae.pt"), "tae"], [path.join(source, frame), "source"], [path.join(aligned, "face.jpg"), "face"],
    [path.join(directory, "merged_mask", frame), "mask"], [path.join(directory, "merged", frame), "merged"]]) {
    await writeFile(target, "changed");
    await assert.rejects(inspectMergePreview(jobId), { code: "MERGE_PREVIEW_SOURCE_CHANGED" });
    await writeFile(target, original);
  }
  await writeFile(path.join(aligned, "extra.jpg"), "added");
  await assert.rejects(inspectMergePreview(jobId), { code: "MERGE_PREVIEW_SOURCE_CHANGED" });
});
