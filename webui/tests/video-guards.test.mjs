import assert from "node:assert/strict";
import { mkdir, readFile, writeFile, readdir, realpath, rename, link } from "node:fs/promises";
import path from "node:path";
import { Readable } from "node:stream";
import { randomUUID } from "node:crypto";
import test from "node:test";
import { PATHS } from "../server/paths.mjs";
import * as manager from "../server/workspace-manager.mjs";
import { materialReceipt, pendingMaterials } from "../server/material-guard.mjs";
import { JobManager } from "../server/job-manager.mjs";
import { getCommandDefinition, preflightCommand } from "../server/command-registry.mjs";

const isolated = { skip: !process.env.DFLSN_ISOLATED_TEST_ROOT };
const active = path.join(PATHS.workspaceRoot, "data_src.mp4");
const root = path.join(PATHS.archiveRoot, "materials");
if (!isolated.skip) {
  const tmp = process.env.DFLSN_ISOLATED_TEST_ROOT;
  assert.match(path.basename(tmp),/^dflsn-webui-tests-/);
  assert.equal(await realpath(PATHS.workspaceRoot),await realpath(path.join(tmp,"repo","workspace")));
}
test("broken modern manifest cannot consume an ambiguous archive or its siblings", isolated, async () => {
  const token = "20261212121212-aaaaaaaabb";
  const directory = path.join(root,"src",token);
  await mkdir(directory,{recursive:true});
  for (const name of ["data_src.mp4","data_src.avi","notes.txt","manifest.json"])
    await writeFile(path.join(directory,name),"broken");
  const original = await readFile(active);
  await assert.rejects(manager.restoreWorkspaceMaterial("src",token),{code:"MATERIAL_ARCHIVE_INVALID"});
  assert.equal((await readdir(directory)).length,4);
  assert.deepEqual(await readFile(active),original);
});

test("upload cannot replace a changed target even after same-size external edit", isolated, async () => {
  const current = await manager.findMaterial("src");
  const newer = Buffer.alloc(current.bytes, 7);
  const request = Readable.from((async function* () {
    yield Buffer.from("part");
    await writeFile(active,newer);
    yield Buffer.from("two");
  })());
  request.headers = {"content-length":"7"};
  await assert.rejects(manager.importWorkspaceVideo("src",request,{
    encodedFileName:"a.mp4",replace:true,expected:current.revision,requestId:randomUUID(),
  }), {code:"MATERIAL_CHANGED"});
  assert.deepEqual(await readFile(active),newer);
});

const record = async token => (await manager.listWorkspaceMaterialArchives("src")).find(row=>row.token === token);
test("legacy recovery requires one exact name, fresh confirmation and no sibling", isolated, async () => {
  const token = "20220202121212", directory = path.join(root,token);
  await mkdir(directory,{recursive:true});
  const file = path.join(directory,"data_src.mp4");
  const note = path.join(directory,"keep.txt");
  await writeFile(file,"original");
  await writeFile(note,"preserve");
  await assert.rejects(manager.restoreWorkspaceMaterial("src",token),{code:"MATERIAL_ARCHIVE_INVALID"});
  assert.equal(await readFile(note,"utf8"),"preserve");
  await rename(note,path.join(PATHS.runtimeRoot,"kept.txt"));
  const row = await record(token);
  const options = { requestId:randomUUID(), expected:(await manager.findMaterial("src")).revision, archiveRevision:row.revision };
  await writeFile(file,"modified");
  await assert.rejects(manager.restoreWorkspaceMaterial("src",token,options),{code:"MATERIAL_CHANGED"});
  const restored = await manager.restoreWorkspaceMaterial("src",token,{...options,archiveRevision:(await record(token)).revision});
  assert.equal(await readFile(active,"utf8"),"modified");
  assert.equal((await materialReceipt(options.requestId)).undoToken,restored.undoToken);
  const undo = await record(restored.undoToken);
  const undoFile = path.join(root,"src",restored.undoToken,undo.originalName);
  await writeFile(undoFile,Buffer.alloc(undo.bytes,8));
  await assert.rejects(manager.restoreWorkspaceMaterial("src",undo.token,{
    requestId:randomUUID(),expected:restored.revision,archiveRevision:(await record(undo.token)).revision,
  }),{code:"MATERIAL_ARCHIVE_INVALID"});
  assert.equal(await readFile(active,"utf8"),"modified");
});

test("modern records bind project, side, name, token, size and digest; aliases are refused", isolated, async () => {
  const token = "20261212121212-aaaaaaaaaa", directory = path.join(root,"src",token);
  const file = path.join(directory,"data_src.mp4");
  await mkdir(directory,{recursive:true});
  await writeFile(file,"test");
  assert.equal((await record(token)).invalid,true);
  const row = {schemaVersion:2,projectId:PATHS.activeProject.id,side:"src",token,bytes:4,
    archivedAt:new Date().toISOString(),originalName:"data_src.mp4",sha256:"d".repeat(64)};
  for (const changes of [{projectId:"other"},{side:"dst"},{token:"other"},{originalName:"data_src.avi"},{bytes:3},{sha256:"bad"}]) {
    await writeFile(path.join(directory,"manifest.json"),JSON.stringify({...row,...changes}));
    assert.equal((await record(token)).invalid,true);
  }
  await writeFile(path.join(directory,"manifest.json"),JSON.stringify(row));
  assert.equal((await record(token)).originalName,"data_src.mp4");
  await link(file,path.join(PATHS.runtimeRoot,"alias"));
  assert.equal((await record(token)).invalid,true);
});

test("multiple active candidates or occupied media never accept a new upload", isolated, async () => {
  const current = await manager.findMaterial("src");
  const extra = path.join(PATHS.workspaceRoot,"data_src.mov");
  await writeFile(extra,"other",{flag:"wx"});
  await assert.rejects(manager.findMaterial("src"),{code:"MATERIAL_AMBIGUOUS"});
  for (const id of ["video.cut_src","src.extract_frames"])
    await assert.rejects(preflightCommand(id),{code:"MATERIAL_AMBIGUOUS"});
  await rename(extra,path.join(PATHS.runtimeRoot,"other.mov"));
  const request = Readable.from(["test"]);
  request.headers = {"content-length":"4"};
  let checks = 0;
  await assert.rejects(manager.importWorkspaceVideo("src",request,{
    encodedFileName:"new.mp4",replace:true,expected:current.revision,requestId:randomUUID(),
    assertIdle(){if (++checks > 1) throw new Error("busy");}
  }),/busy/);
  assert.equal((await manager.findMaterial("src")).revision,current.revision);
  assert.deepEqual(await readdir(path.join(PATHS.runtimeRoot,"imports")),[]);
});

test("frame commands bind the supported file; pending intent blocks cut, extraction and delivery", isolated, async () => {
  const other = path.join(PATHS.workspaceRoot,"data_dst.abc");
  await writeFile(other,"ignore",{flag:"wx"});
  const command = getCommandDefinition("dst.extract_frames");
  const { args } = command.build({parameters:{}});
  assert.equal(args[args.indexOf("--input-file")+1],path.join(PATHS.workspaceRoot,"data_dst.mp4"));
  const journal = path.join(PATHS.runtimeRoot,"material-intent-dst.json");
  await writeFile(journal,"{}",{flag:"wx"});
  try {
    assert.deepEqual(await pendingMaterials(),[{side:"dst",status:"damaged"}]);
    await assert.rejects(new JobManager().checkAccess(getCommandDefinition("dst.denoise_frames"),{}),
      {code:"MATERIAL_PENDING",status:409});
    for (const id of ["video.cut_dst","dst.extract_frames","encode.quality"])
      await assert.rejects(preflightCommand(id),{code:"MATERIAL_PENDING"});
  } finally {
    await rename(journal,path.join(PATHS.runtimeRoot,"journal-checked.json"));
    await rename(other,path.join(PATHS.runtimeRoot,"ignored.abc"));
  }
});
