import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { cp, mkdir, mkdtemp, readFile, rename, rm, utimes, writeFile } from "node:fs/promises";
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
  if (!sequence && process.platform==="win32") {
    for (const file of [".venv/Scripts/python.exe",".venv/pyvenv.cfg"])
      await cp(path.join(repository,file),path.join(root,file));
  }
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

test("large inventories match the fallback and reflect in-place changes and renames", async t => {
  const { root, workspace, inspect } = await fixture(t, { sequence: true });
  const directory = path.join(workspace, slots.srcFaces);
  const count = 6144;
  for (let base = 0; base < count; base += 32) {
    await Promise.all(Array.from({ length: 32 }, (_, i) =>
      writeFile(path.join(directory, `人物 ${base + i}.JpG`), "x")));
  }
  await writeFile(path.join(directory, ".hidden.jpg"), "ignored");
  await writeFile(path.join(directory, "metadata.json"), "{}");
  for (const key of ["dstFrames", "merged", "mergedMask"]) {
    await writeFile(path.join(workspace, slots[key], "片段01_1.png"), png);
  }
  const fallback = await inspect();
  assert.equal(fallback.datasets.srcFaces.count, count);
  assert.equal(fallback.readiness.frameIdsMatch, true);
  const helper = "webui/python/directory_stats.py";
  await cp(path.join(repository, helper), path.join(root, helper));
  const batch = await inspect();
  assert.deepEqual(batch.datasets, fallback.datasets);
  assert.equal(batch.readiness.frameIdsMatch, true);

  const changed = path.join(directory, "人物 27.JpG");
  await writeFile(changed, "changed");
  const later = new Date(Date.parse(batch.datasets.srcFaces.modifiedAt) + 60_000);
  later.setMilliseconds(0);
  await utimes(changed, later, later);
  const mask = path.join(workspace, slots.mergedMask);
  await rename(path.join(mask, "片段01_1.png"), path.join(mask, "片段01_01.png"));
  const refreshed = await inspect();
  assert.deepEqual(refreshed.datasets.srcFaces, { count, bytes: count + 6, modifiedAt: later.toISOString() });
  assert.equal(refreshed.readiness.frameIdsMatch, false, "padding changed despite equal counts");
});

test("duplicate numeric IDs in otherwise matching folders keep merge readiness false", async t => {
  const { workspace, inspect } = await fixture(t);
  for (const key of ["dstFrames", "merged", "mergedMask"]) {
    const folder = path.join(workspace, slots[key]);
    await writeFile(path.join(folder, "frame1.jpg"), jpeg);
    await writeFile(path.join(folder, "Frame01.png"), png);
  }
  assert.equal((await inspect()).readiness.frameIdsMatch, false);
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

test("all encoders refuse an obsolete merged pair after edits, including after approval until a fresh merge", async t => {
  const {root, workspace} = await fixture(t, {sequence:true});
  const load = name => import(pathToFileURL(path.join(root,"webui/server",name + ".mjs")));
  const {getCommandDefinition} = await load("command-registry");
  const {workspaceAccess,conflictingAccess} = await load("job-workspace-access");
  const {projectStamp, saveState, checkEncodeSource, inspectLineage} = await load("lineage");
  const {inspectWorkspaceImages} = await load("workspace-image-inventory");
  const {trackAlignedEdit} = await load("cleaning");
  const {WorkflowManager} = await load("workflow-manager");
  const dst = path.join(workspace,"data_dst"), face = path.join(dst,"aligned","face.jpg");
  await writeFile(path.join(workspace,"data_dst.mp4"),"synthetic video");
  for (const dir of ["","merged","merged_mask"]) await writeFile(path.join(dst,dir,"00001.png"),png);
  await writeFile(face,jpeg);
  const initial = await projectStamp();
  const merge = stamp => saveState("origin-merged.json",{version:stamp.merged,jobId:"merge",
    inputs:{dstFrames:stamp.dstFrames,dstFaces:stamp.dstFaces}});
  await saveState("origin-dstFaces.json",{inputs:{dstFrames:initial.dstFrames},version:initial.dstFaces,jobId:"extract"});
  await merge(initial);
  const commands = ["mp4","mp4_lossless","avi","mov_lossless","master","quality"].map(id=>getCommandDefinition("encode."+id));
  assert.ok(conflictingAccess(await workspaceAccess(commands[0]),await workspaceAccess(getCommandDefinition("dst.sort_faces"))));
  const token = (await commands[0].preflight()).encodeSource;
  const workflow = new WorkflowManager({});
  const kinds = ["annotation","alignment","alignment-restore"];
  for (const kind of kinds) {
    const {cleaning} = await trackAlignedEdit("dst",face,kind,async stage=>{
      await writeFile(stage,kind);
      await utimes(stage,1700000000,1700000000);
      return {preparedSha256:createHash("sha256").update(kind).digest("hex")};
    });
    assert.equal(cleaning.verified,true);
    assert.equal(cleaning.after.count,cleaning.before.count);
    assert.notEqual(cleaning.before.version,cleaning.after.version);
  }
  const current = await workflow.read();
  const pending = current.cleaning[0].pending;
  assert.deepEqual(pending.map(row=>row.kind),kinds);
  const approval = {action:"confirm-cleaning", confirm:true, revision:current.revision,
    side:"dst", jobId:"extract", cleaningId:pending.at(-1).id};
  await writeFile(face,"x".repeat(kinds.at(-1).length));
  await utimes(face,1700000000,1700000000);
  await assert.rejects(workflow.action(approval),/清洗记录/);
  await writeFile(face,kinds.at(-1));
  await utimes(face,1700000000,1700000000);
  await workflow.action(approval);
  await assert.rejects(workflow.action(approval),/重新读取/);
  assert.equal((await new WorkflowManager({}).read()).cleaning[0].approved,approval.cleaningId);
  const approved = await inspectLineage(await inspectWorkspaceImages(workspace));
  assert.equal(approved.dstFaces.status,"current");
  assert.equal(approved.merged.status,"stale");
  for (const command of commands) await assert.rejects(command.preflight(),{code:"MERGE_SOURCE_STALE"});
  await merge(await projectStamp());
  await assert.rejects(checkEncodeSource(await projectStamp(),token),{code:"MERGE_SOURCE_CHANGED"});
  assert.notEqual((await commands[0].preflight()).encodeSource,token);
  const unsafe = await trackAlignedEdit("dst",face,"annotation",async stage=>{
    await writeFile(stage,"another edit");
    await writeFile(path.join(dst,"aligned","external.jpg"),jpeg);
    return {preparedSha256:createHash("sha256").update("another edit").digest("hex")};
  });
  assert.equal(unsafe.cleaning.verified,false);
  assert.deepEqual((await workflow.read()).cleaning[0].pending,[]);
  await assert.rejects(commands[0].preflight(),{code:"MERGE_SOURCE_STALE"});
});

test("confirmation rechecks restored bytes after an edit, a split quarantine and a separate approval", async t => {
  const {root,workspace} = await fixture(t);
  const load = name => import(pathToFileURL(path.join(root,"webui/server",name+".mjs")));
  const {projectStamp,saveState} = await load("lineage");
  const {trackAlignedEdit,editsMatch} = await load("cleaning");
  const {quarantineAlignedImages,restoreAlignedImage,previewAlignedRestore,restoreBatch} = await load("asset-manager");
  const {WorkflowManager} = await load("workflow-manager");
  const workflow = new WorkflowManager({});
  const dst = path.join(workspace,"data_dst");
  await writeFile(path.join(dst,"00001.png"),png);
  const image = name => path.join(dst,"aligned",name);
  async function write(name, value) {
    await writeFile(image(name),value);
    await utimes(image(name),1700000000,1700000000);
  }
  for (const name of ["a.jpg","b.jpg","other.jpg"]) await write(name,"prior");
  const stamp = await projectStamp();
  await saveState("origin-dstFaces.json",{inputs:{dstFrames:stamp.dstFrames},version:stamp.dstFaces,jobId:"extract"});
  for (const name of ["a.jpg","b.jpg"])
    await trackAlignedEdit("dst",image(name),"annotation",async stage=>{
      await writeFile(stage,"saved");
      await utimes(stage,1700000000,1700000000);
      return {preparedSha256:createHash("sha256").update("saved").digest("hex")};
    });
  const {token} = await quarantineAlignedImages("dst",["a.jpg","b.jpg"]);
  const first = await restoreAlignedImage("dst",token,"a.jpg",await previewAlignedRestore("dst",token,"a.jpg"));
  const action = (revision,row) => ({action:"confirm-cleaning",revision,confirm:true,jobId:"extract",side:"dst",cleaningId:row.id});
  const approve = action(0,first.cleaning);
  const chain = (await workflow.read()).cleaning[0].pending;
  assert.deepEqual(chain.map(row=>row.kind),["annotation","annotation","quarantine","restore"]);
  const legacy = chain.map(({names,...row})=>row);
  assert.equal(await editsMatch("dst",legacy),true);
  assert.equal(await editsMatch("dst",[...chain.slice(0,-1),{...chain.at(-1),token:"other"}]),false);
  await write("a.jpg","wrong");
  assert.equal(await editsMatch("dst",legacy),false);
  await assert.rejects(workflow.action(approve),/清洗记录/);
  assert.equal((await workflow.read()).revision,0);
  await write("a.jpg","saved");
  assert.equal((await workflow.action(approve)).cleaning[0].status,"current");
  const second = await restoreBatch({...await restoreBatch({side:"dst",token}),names:["b.jpg"],apply:true});
  assert.deepEqual(second.cleaning.names,["b.jpg"]);
  const approveRest = action(1,second.cleaning);
  await write("b.jpg","wrong");
  await assert.rejects(workflow.action(approveRest),/清洗记录/);
  await write("b.jpg","saved");
  assert.equal((await workflow.action(approveRest)).cleaning[0].status,"current");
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
