import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { cp, mkdir, mkdtemp, readFile, rm, utimes, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { Writable } from "node:stream";
import { fileURLToPath, pathToFileURL } from "node:url";
import test from "node:test";
import { getWorkflowArtifactState } from "../src/domain/workflow-readiness.js";

const repository = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const slots = {
  srcFrames: "data_src", dstFrames: "data_dst",
  srcFaces: "data_src/aligned", dstFaces: "data_dst/aligned",
  merged: "data_dst/merged", mergedMask: "data_dst/merged_mask",
};
// Actual encoded 2x2 RGB images. BMP is deliberately outside core.pathex's
// get_image_paths format list, even though it is a valid image container.
const png = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEklEQVR4nGPkCVjAwMDAxAAGAAtmAQDbRngkAAAAAElFTkSuQmCC", "base64");
const jpeg = Buffer.from("/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAACAAIDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDhKKKK+tPmz//Z", "base64");
const tiff = Buffer.from("SUkqAAgAAAAKAAABBAABAAAAAgAAAAEBBAABAAAAAgAAAAIBAwADAAAAhgAAAAMBAwABAAAAAQAAAAYBAwABAAAAAgAAABEBBAABAAAAjAAAABUBAwABAAAAAwAAABYBBAABAAAAAgAAABcBBAABAAAADAAAABwBAwABAAAAAQAAAAAAAAAIAAgACAAMUKAMUKAMUKAMUKA=", "base64");
const bmp = Buffer.from("Qk1GAAAAAAAAADYAAAAoAAAAAgAAAAIAAAABABgAAAAAABAAAADEDgAAxA4AAAAAAAAAAAAAoFAMoFAMAACgUAygUAwAAA==", "base64");
const images = { "00001.JPG": jpeg, "00002.jpeg": jpeg, "00003.png": png, "00004.tif": tiff, "00005.TIFF": tiff };

async function fixture(t, { sequence = false } = {}) {
  const root = await mkdtemp(path.join(os.tmpdir(), "dfl-workspace-image-stats-"));
  assert.equal(path.dirname(root), path.resolve(os.tmpdir()));
  assert.ok(path.basename(root).startsWith("dfl-workspace-image-stats-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  await cp(path.join(repository, "webui/server"), path.join(root, "webui/server"), { recursive: true });
  await cp(path.join(repository, "webui/shared"), path.join(root, "webui/shared"), { recursive: true });
  await cp(path.join(repository, "release"), path.join(root, "release"), { recursive: true });
  if (sequence) {
    for (const file of [".venv/Scripts/python.exe", ".venv/pyvenv.cfg", "_internal/DeepFaceLab/core/merge_sequence.py",
      "_internal/DeepFaceLab/main.py"]) {
      await cp(path.join(repository, file), path.join(root, file));
    }
  }
  const workspace = path.join(root, "workspace");
  await Promise.all(Object.values(slots).map(slot => mkdir(path.join(workspace, slot), { recursive: true })));
  const manager = await import(pathToFileURL(path.join(root, "webui/server/workspace-manager.mjs")));
  return { root, workspace, inspect: manager.inspectWorkspace, listMergeReview: manager.listMergeReview,
    resolveArtifact: manager.resolveWorkspaceArtifact };
}

test("workspace image statistics ignore merge audits and dataset sidecars across all six slots", async (t) => {
  const { workspace, inspect } = await fixture(t);
  const imageDate = new Date("2026-01-01T00:00:00.000Z");
  const helperDate = new Date("2026-02-01T00:00:00.000Z");
  const audit = JSON.stringify({ schemaVersion: 1, frames: 5, completed: true });
  for (const slot of Object.values(slots)) {
    const directory = path.join(workspace, slot);
    for (const [name, bytes] of Object.entries(images)) {
      const target = path.join(directory, name);
      await writeFile(target, bytes);
      await utimes(target, imageDate, imageDate);
    }
    for (const [name, bytes] of Object.entries({
      "merge.audit.json": audit, "metadata.json": "{}", "sample.npy": Buffer.alloc(32),
      "sequence.media.json": "{}", "notes.txt": "sidecar", "unsupported.bmp": bmp,
      "frame.png.tmp": png, ".hidden.png": png,
    })) {
      const target = path.join(directory, name);
      await writeFile(target, bytes);
      await utimes(target, helperDate, helperDate);
    }
    const nested = path.join(directory, "nested");
    await mkdir(nested);
    await writeFile(path.join(nested, "nested.png"), png);
  }
  const result = await inspect();
  const expectedBytes = Object.values(images).reduce((sum, bytes) => sum + bytes.length, 0);
  for (const key of Object.keys(slots)) {
    assert.deepEqual(result.datasets[key], { count: 5, bytes: expectedBytes, modifiedAt: imageDate.toISOString() }, key);
  }
  assert.equal(getWorkflowArtifactState(result).exportConfiguredReady, true);
  assert.equal(getWorkflowArtifactState(result).partialMerge, false);
  assert.equal(await readFile(path.join(workspace, "data_dst/merged/merge.audit.json"), "utf8"), audit);
});

test("auxiliary-only datasets stay unready without changing ME model discovery", async (t) => {
  const { workspace, inspect } = await fixture(t);
  for (const slot of Object.values(slots)) {
    await writeFile(path.join(workspace, slot, "merge.audit.json"), "{}");
    await writeFile(path.join(workspace, slot, "landmarks.npy"), Buffer.alloc(32));
  }
  const model = path.join(workspace, "model", "fixture-me");
  await mkdir(model, { recursive: true });
  await writeFile(path.join(model, "me.pt"), "nonempty checkpoint discovery fixture");
  await writeFile(path.join(model, "metadata.json"), JSON.stringify({ format: "me-pytorch", version: 1,
    model_class: "ME", name: "fixture-me", checkpoint: "me.pt", iteration: 1, config: {} }));
  await writeFile(path.join(model, "notes.json"), "{}");
  const result = await inspect();
  for (const key of Object.keys(slots)) assert.deepEqual(result.datasets[key], { count: 0, bytes: 0, modifiedAt: null }, key);
  assert.equal(result.readiness.frames, false);
  assert.equal(result.readiness.faces, false);
  assert.equal(result.readiness.merged, false);
  assert.equal(getWorkflowArtifactState(result).exportConfiguredReady, false);
  assert.equal(result.readiness.me, true);
  assert.equal(result.models[0].name, "fixture-me");
  assert.equal(result.models[0].fileCount, 3);
});

test("merge review keeps natural frame order and matching masks across pages", async (t) => {
  const { workspace, listMergeReview } = await fixture(t, { sequence: true });
  for (const name of ["frame10.jpg", "frame2.jpg", "frame1.jpg"]) {
    await writeFile(path.join(workspace, "data_dst", name), jpeg);
    await writeFile(path.join(workspace, "data_dst/merged", name), jpeg);
  }
  await writeFile(path.join(workspace, "data_dst/merged_mask/frame2.jpg"), jpeg);
  const first = await listMergeReview({ offset: 0, limit: 2 });
  assert.deepEqual(first.items.map(item => item.name), ["frame1.jpg", "frame2.jpg"]);
  assert.equal(first.total, 3);
  assert.equal(first.completeCount, 1);
  assert.equal(first.items[0].complete, false);
  assert.equal(first.items[1].complete, true);
  assert.equal(first.sequenceVerification.provenance, "invalid");
  const next = await listMergeReview({ offset: 2, limit: 2 });
  assert.deepEqual(next.items.map(item => item.name), ["frame10.jpg"]);
});

test("JPG frames, PNG results and PNG masks share a verified sequence across review and every encode command", async t => {
  const { root, workspace, listMergeReview, inspect } = await fixture(t, { sequence: true });
  const { getCommandDefinition } = await import(pathToFileURL(path.join(root, "webui/server/command-registry.mjs")));
  const { workspaceAccess, conflictingAccess } = await import(pathToFileURL(path.join(root, "webui/server/job-workspace-access.mjs")));
  const source = path.join(workspace, "data_dst");
  const mask = path.join(source, "merged_mask/00001.png");
  const audit = path.join(source, "merged/merge.audit.json");
  const hash = buffer => createHash("sha256").update(buffer).digest("hex");
  await writeFile(path.join(workspace, "data_dst.mp4"), "synthetic video");
  await writeFile(path.join(source, "00001.JPG"), jpeg);
  await writeFile(path.join(source, "merged/00001.png"), png);
  await writeFile(mask, png);
  const legacy = await listMergeReview();
  assert.equal(legacy.sequenceVerification.provenance, "unverified");
  assert.equal(legacy.completeCount, 1);
  assert.match(legacy.items[0].sourceUrl, /dst-frame\/00001\.JPG$/);
  assert.match(legacy.items[0].mergedUrl, /merged\/00001\.png$/);
  assert.match(legacy.items[0].maskUrl, /mask\/00001\.png$/);
  assert.equal((await inspect()).readiness.frameIdsMatch, true);
  await assert.rejects(getCommandDefinition("merge.me").postflight(), { code: "MERGE_SEQUENCE_INVALID" });
  await writeFile(audit, JSON.stringify({ schemaVersion: 1, kind: "merge-quality-audit", status: "complete",
    timeline: { status: "missing-timeline", motionDisabled: true },
    frames: [{ file: "00001.JPG", timing: null, sourceSha256: hash(jpeg), outputSha256: hash(png), outputMaskSha256: hash(png) }] }));
  const verified = (await listMergeReview()).sequenceVerification;
  assert.equal(verified.provenance, "verified");
  for (const id of ["merge.me", "merge.tae"]) await getCommandDefinition(id).postflight();
  const commands = ["mp4", "mp4_lossless", "avi", "mov_lossless", "master", "quality"].map(name => getCommandDefinition("encode." + name));
  for (const command of commands) assert.deepEqual((await command.preflight()).sequenceVerification, verified);
  assert.ok(conflictingAccess(await workspaceAccess(commands[0]), await workspaceAccess({ id: "dst.denoise_frames", side: "dst" })));
  await writeFile(mask, "tampered");
  assert.equal((await listMergeReview()).sequenceVerification.provenance, "invalid");
  for (const command of commands) await assert.rejects(command.preflight(), { code: "MERGE_SEQUENCE_INVALID" });
  await rm(mask);
  await writeFile(path.join(source, "merged_mask/00002.png"), png);
  const shifted = await inspect();
  assert.equal(shifted.readiness.merged, false);
  assert.equal(getWorkflowArtifactState(shifted).exportConfiguredReady, false);
  assert.equal((await listMergeReview()).missingMaskCount, 1);
});

test("pending video deliveries hide mixed outputs and receipts but still permit the original export", async t => {
  const { root, workspace, inspect, resolveArtifact } = await fixture(t, { sequence: true });
  const { getCommandDefinition } = await import(pathToFileURL(path.join(root, "webui/server/command-registry.mjs")));
  const source = path.join(workspace, "data_dst");
  await writeFile(path.join(workspace, "data_dst.mp4"), "synthetic video");
  for (const dir of ["", "merged", "merged_mask"]) await writeFile(path.join(source, dir, "00001.png"), png);
  const pending = path.join(workspace, ".video-delivery-pending.json");
  await writeFile(pending, JSON.stringify({ mode: "standard" }));
  for (const name of ["result.mp4", "result_mask.mp4", "result.mp4.media.json", "result_mask.mp4.media.json"]) {
    await writeFile(path.join(workspace, name), "pending");
    assert.throws(() => resolveArtifact(name), { code: "VIDEO_DELIVERY_PENDING" });
  }
  const state = await inspect();
  assert.equal(state.readiness.encoded, false);
  assert.equal(state.videoDeliveryPending.commandId, "encode.mp4");
  assert.deepEqual(state.outputs, []);
  const command = getCommandDefinition("encode.mp4");
  assert.equal((await command.preflight()).sequenceVerification.provenance, "unverified");
  await assert.rejects(command.postflight(), { code: "VIDEO_DELIVERY_PENDING" });
  await writeFile(pending, "{partial");
  assert.throws(() => resolveArtifact("result.mp4"), { code: "VIDEO_DELIVERY_PENDING" });
  await rm(pending);
  assert.equal(resolveArtifact("result.mp4"), path.join(workspace, "result.mp4"));
  await command.postflight();
  await rm(path.join(workspace, "result_mask.mp4.media.json"));
  await assert.rejects(command.postflight(), /result_mask\.mp4\.media\.json/);
});

test("aligned poster still selects the first English natural-order image", async (t) => {
  const { workspace } = await fixture(t);
  const { streamAlignedPoster } = await import(pathToFileURL(
    path.join(path.dirname(workspace), "webui/server/asset-manager.mjs"),
  ));
  await writeFile(path.join(workspace, "data_src/aligned/frame10.png"), png);
  await writeFile(path.join(workspace, "data_src/aligned/frame2.jpg"), jpeg);
  const chunks = [];
  const response = new Writable({ write(chunk, _encoding, callback) { chunks.push(Buffer.from(chunk)); callback(); } });
  response.writeHead = (status, headers) => {
    assert.equal(status, 200);
    assert.equal(headers["Content-Type"], "image/jpeg");
    assert.equal(headers["Content-Length"], jpeg.length);
  };
  await streamAlignedPoster(response, "src");
  assert.deepEqual(Buffer.concat(chunks), jpeg);
});
