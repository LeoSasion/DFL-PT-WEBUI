import assert from "node:assert/strict";
import { test } from "node:test";
import path from "node:path";
import { writeFile, readFile, mkdtemp, rm, realpath } from "node:fs/promises";
import os from "node:os";
import { assess, readState, recordOrigin, projectStamp, inspectLineage, saveState } from "../server/lineage.mjs";
import { inspectWorkspaceImages } from "../server/workspace-image-inventory.mjs";
import { getWorkflowArtifactState } from "../src/domain/workflow-readiness.js";
import { PATHS } from "../server/paths.mjs";
import { OperationManager } from "../server/operation-manager.mjs";
import { WorkflowManager, validateRecipe } from "../server/workflow-manager.mjs";
import { invalidateViews } from "../server/view-cache.mjs";
import { listAlignedAssets, quarantineAlignedImage, quarantineAlignedImages, restoreAlignedImage, previewAlignedRestore, restoreBatch } from "../server/asset-manager.mjs";
import { preserveDelivery, versionAsset } from "../server/delivery-center.mjs";
import { steps } from "../shared/workflow-steps.mjs";
import { getCommandDefinition } from "../server/command-registry.mjs";
import { JobManager } from "../server/job-manager.mjs";
import { randomUUID } from "node:crypto";
import { inspectAlignedAnnotation, saveAlignedAnnotation, previewAlignedRepair, applyAlignedRepair,
  previewRepairRestore, restoreAlignedRepair } from "../server/asset-manager.mjs";

const isolated = {skip: !process.env.DFLSN_ISOLATED_TEST_ROOT};
async function guard() {
  assert.equal(await realpath(PATHS.workspaceRoot), await realpath(path.join(process.env.DFLSN_ISOLATED_TEST_ROOT,"repo","workspace")));
}
test("stale state follows only downstream dependencies, including historical output fallback", () => {
  const lineage = assess({srcFrames:"a",dstFrames:"a",dstVideo:"new",dstFaces:"b",merged:"m","encoded-mp4":"out"}, {
    dstFrames:{inputs:{dstVideo:"old"},version:"a"},
  });
  assert.equal(lineage.srcFrames.status,"unknown");
  for (const key of ["dstFrames","dstFaces","merged","encoded-mp4"]) assert.equal(lineage[key].status,"stale");
  const status = getWorkflowArtifactState({lineage,outputs:[{name:"result.mp4"}],datasets:{merged:{count:1},mergedMask:{count:1}}});
  assert.equal(status.exportConfiguredReady,false);
  assert.equal(status.encodedAvailable,false);
});
test("operation history bounded under 1000 completions with active work and disk lookup", async t => {
  const root = await mkdtemp(path.join(os.tmpdir(),"desk-op-"));
  t.after(() => rm(root,{recursive:true,force:true}));
  const manager = new OperationManager({root});
  await manager.initialize();
  let finish;
  const gate = new Promise(resolve => {finish=resolve;});
  const active = await manager.start("hold",()=>gate);
  let first;
  for (let i=0;i<1000;i++) {
    const item = await manager.start("short",async () => i);
    first ??= item.id;
    await manager.wait(item.id);
  }
  assert.equal(manager.list().length,101);
  assert.equal((await manager.lookup(first)).result,0);
  assert.equal(manager.get(active.id).status,"running");
  finish(); await manager.wait(active.id);
  assert.equal(manager.list().length,100);
});
const recipe = {name:"准备",steps:[{id:"src.extract_frames"},{id:"src.extract_faces"}]};
test("guided recipe uses the fixed catalog and never exposes arbitrary jobs", () => {
  for (const id of Object.keys(steps)) assert.equal(getCommandDefinition(id).id,id);
  assert.equal(validateRecipe(recipe).steps[0].parameters.outputExt,"png");
  for (const id of ["train.me","train.tae","merge.me","constructor","__proto__","cmd.exe"])
    assert.throws(() => validateRecipe({name:"a",steps:[{id}]}));
  assert.throws(() => validateRecipe({name:"a",steps:[{id:"src.extract_frames",parameters:{args:[]}}]}));
  assert.throws(() => validateRecipe({...recipe,steps:[...recipe.steps].reverse()}));
});
test("durable cursor, stale POST, checked resume and interrupted restart",isolated,async () => {
  await guard();
  let starts = 0, status = "succeeded";
  const submitted = [];
  const server = {jobManager:{start:async (commandId,{submissionId}) => {
    const job = {id:"job-"+ ++starts,commandId,submissionId};
    submitted.push(job);
    return job;
  },get:id=>({...submitted.find(job=>job.id===id),state:status}),list:()=>submitted.map(job=>({...job,state:status}))},
    withWorkspaceMutation:async (_,run) => run()};
  const stamp = {srcVideo:"a",srcFrames:"b",srcFaces:"c"};
  const make = () => new WorkflowManager(server,{stamp:async()=>({...stamp}),storage:async()=>({ready:true}),
    audit:async()=>({items:[{}],total:1})});
  const m = make();
  m.schedule = () => {};
  const saved = await m.action({action:"save",revision:0,recipe});
  const start = {action:"start",confirm:true,revision:saved.revision,name:recipe.name};
  const run = await m.action(start);
  await assert.rejects(m.action(start),/重新读取/);
  assert.equal((await make().read()).run.status,"interrupted");
  assert.equal(starts,1);
  await saveState("origin-srcFrames.json", { version: "b", jobId: "other-job" });
  await assert.rejects(m.advance(run,stamp), /无法确认当前产物/);
  assert.equal(starts,1);
  await saveState("origin-srcFrames.json", { version: "b", jobId: "job-1" });
  await m.advance(run,stamp);
  assert.equal(starts,2);
  assert.equal(run.run.index,1);
  status = "failed";
  await assert.rejects(m.advance(run,stamp),/未成功/);
  await m.fail(run,new Error("failed"));
  const resume = {action:"resume",confirm:true,revision:run.revision};
  stamp.srcVideo = "new";
  await assert.rejects(m.action(resume),/已变动/);
  stamp.srcVideo = "a";
  const retry = await m.action(resume);
  assert.notEqual(submitted[2].submissionId,submitted[1].submissionId);
  status = "succeeded";
  await saveState("origin-srcFaces.json", { version: "c", jobId: "job-3" });
  await m.advance(retry,stamp);
  assert.equal((await m.read()).run.status,"complete");
  assert.equal(starts,3);
});
test("a persisted step attempt locates one original job after a lost response and never relaunches", isolated, async () => {
  await guard();
  const previous = await readState("workflow.json");
  const origin = await readState("origin-srcFrames.json");
  try {
    const jobs = [];
    let interrupted;
    const server = { jobManager:{
      async start(commandId, options) {
        interrupted = await readState("workflow.json");
        assert.equal(interrupted.run.attemptId,options.submissionId);
        assert.equal(interrupted.run.jobId,null);
        jobs.push({commandId,id:"step-job",submissionId:options.submissionId,state:"succeeded"});
        throw Error("lost response");
      },
      list:()=>jobs, get:()=>jobs[0],
    }, withWorkspaceMutation:async (_,work)=>work() };
    const make = () => new WorkflowManager(server,{stamp:async()=>({srcVideo:"a",srcFrames:"b"}),storage:async()=>({ready:true})});
    const template = {name:"one",steps:[recipe.steps[0]]};
    await saveState("workflow.json",{revision:0,templates:[template],run:null});
    await make().action({action:"start",revision:0,name:template.name,confirm:true});
    assert.equal((await make().read()).run.jobId,jobs[0].id);
    await saveState("workflow.json",interrupted);
    const restarted = make();
    restarted.schedule = () => {};
    jobs.push({...jobs[0],id:"duplicate"});
    assert.equal((await restarted.read()).run.resumeBlocked,true);
    jobs.pop();
    const run = await restarted.read();
    assert.equal(run.run.jobId,jobs[0].id);
    await saveState("origin-srcFrames.json",{version:"b",jobId:jobs[0].id});
    const checked = await restarted.action({action:"resume",revision:run.revision,confirm:true});
    await restarted.advance(checked,checked.run.before);
    assert.equal(checked.run.status,"complete");
    assert.equal(jobs.length,1);
  } finally {
    await saveState("workflow.json",previous);
    await saveState("origin-srcFrames.json",origin);
  }
});
test("an interruption before the job id was saved cannot replay a launch", isolated, async () => {
  await guard();
  const previous = await readState("workflow.json");
  try {
    await saveState("workflow.json", { revision: 5, templates: [], run: {
      ...recipe, status: "launching", index: 0, id: "crash-window", results: [], jobId: null,
    } });
    const m = new WorkflowManager({ jobManager: { start: () => assert.fail("duplicate launch") } });
    const interrupted = await m.read();
    assert.equal(interrupted.run.status, "interrupted");
    assert.equal(interrupted.run.resumeBlocked, true);
    await assert.rejects(m.action({ action: "resume", revision: 5, confirm: true }), /避免重复操作/);
    await assert.rejects(m.action({ action: "end", revision: 5 }), /复核状态/);
    const ended = await m.action({ action: "end", revision: 5, confirm: true });
    await assert.rejects(m.action({action:"end",revision:ended.revision,confirm:true}), /复核状态/);
    assert.equal(ended.run.status, "ended");
  } finally { await saveState("workflow.json", previous); }
});

// The isolated suite shares one generated workspace. Fake job stamps must have
// matching input receipts even if earlier API tests recorded real extractions.
async function syntheticDst(t) {
  const inputs = {
    dstFrames:{inputs:{dstVideo:"d"}, version:"f", jobId:"fixture-frames"},
    dstFaces:{inputs:{dstFrames:"f"}, version:"faces", jobId:"fixture-faces"},
    merged:{inputs:{dstFrames:"f",dstFaces:"faces"}, version:"m", jobId:"fixture-merge"},
  };
  for (const [key, receipt] of Object.entries(inputs)) {
    const name = "origin-" + key + ".json";
    const previous = await readState(name);
    t.after(() => saveState(name, previous));
    await saveState(name, receipt);
  }
  return {dstVideo:"d",dstFrames:"f",dstFaces:"faces",merged:"m"};
}

test("quality delivery checks both versions and pauses before replacing even one mask", isolated, async t => {
  await guard();
  const files = ["workflow.json", "origin-encoded-mp4.json", "origin-encoded-nut.json"];
  const previous = await Promise.all(files.map(name => readState(name)));
  try {
    const item = { id: "encode.quality" };
    const run = { name: "双版本", id: "pair", index: 1, steps: [{id:"src.extract_frames"}, item],
      results: [{ versions: {srcFrames:"f"} }] };
    let starts = 0;
    const stamp = {srcFrames:"f", ...await syntheticDst(t), "result_mask.nut":"old"};
    let locked = false;
    const operationManager = new OperationManager({root:path.join(PATHS.runtimeRoot,"test-workflow-checks")});
    const server = { operationManager, jobManager: {
      start: async () => ({ id:"quality-" + ++starts }),
      get: id => ({id,state:"succeeded",commandId:item.id}),
    }, withWorkspaceMutation: async (_, run) => {
      assert.equal(locked, false);
      locked = true;
      try { return await run(); } finally { locked = false; }
    }};
    const checked = [];
    const m = new WorkflowManager(server, {stamp:async()=>({...stamp}),storage:async()=>({ready:true}),
      check:async (ext,{signal,report}) => {
        assert.equal(locked, false);
        assert.equal(signal.aborted, false);
        await report({percent:50});
        checked.push(ext);
        return {extension:ext, integrity:"review", video:{name:"result.nut"}, issues:["需核对"]};
      }});
    m.schedule = () => {};
    const review = await m.launch({revision:0, run, templates:[]},false);
    assert.equal(review.run.status,"review");
    assert.equal(starts,0);
    const state = await m.action({action:"resume",revision:review.revision,confirm:true});
    for (const ext of ["mp4","nut"]) {
      if (ext === "nut") await assert.rejects(m.advance(state,stamp), /无法确认当前产物/);
      stamp["encoded-"+ext] = ext;
      await saveState("origin-encoded-"+ext+".json", { version:ext,jobId:"quality-1" });
    }
    await m.advance(state,stamp);
    assert.deepEqual(checked,["quality"]);
    assert.equal(operationManager.list().length,1);
    assert.ok(operationManager.list().every(op => op.status === "succeeded" &&
      op.kind === "delivery-check" && op.resultTarget.workflowId === run.id));
    assert.equal(state.run.status,"complete");
    assert.deepEqual(state.run.results[1].delivery.issues,["需核对"]);
    assert.equal(state.run.results[1].delivery.integrity,"review");
    assert.equal(state.run.results[1].versions["encoded-nut"],"nut");
  } finally { await Promise.all(files.map((name, i) => saveState(name,previous[i]))); }
});

test("preview blocks final merge until human confirmation and binds exact job",isolated,async t => {
  await guard();
  await saveState("workflow.json",{revision:0,templates:[],run:null});
  const calls = [];
  const server = {jobManager:{start:async (id,args) => {calls.push({id,args});return {id:"job-"+calls.length};},get:id=>({id,state:"succeeded",commandId:id==="job-1"?"merge.preview_me":"merge.me"})},
    withWorkspaceMutation:async (_,run) => run()};
  const stamp = await syntheticDst(t);
  delete stamp.merged;
  const m = new WorkflowManager(server,{stamp:async()=>stamp,storage:async()=>({ready:true})});
  m.schedule = () => {};
  const saved = await m.action({action:"save",revision:(await m.read()).revision,recipe:{name:"demo",
    steps:["merge.preview_me","merge.me"].map(id=>({id,parameters:{forceModelName:"demo"}}))}});
  const start = {action:"start",name:"demo",revision:saved.revision,confirm:true};
  stamp.dstFaces = "unknown-edit";
  await assert.rejects(m.action(start), /当前输入已失效/);
  assert.equal(calls.length,0);
  stamp.dstFaces = "faces";
  const run = await m.action(start);
  await m.advance(run,stamp);
  assert.equal(run.run.status,"review");
  assert.equal(calls.length,1);
  const workflow=await readState("workflow.json");
  for(const invalid of [{jobId:""}, {jobId:" "}, {jobId:"wrong"}, {id:"merge.preview_tae"},
                        {versions:{}}, {versions:undefined}]) {
    const record=structuredClone(workflow);
    Object.assign(record.run.results[0],invalid);
    await saveState("workflow.json",record);
    await assert.rejects(m.action({action:"resume",revision:run.revision,confirm:true}));
    assert.equal(calls.length,1,"failed preview cannot start a job");
  }
  await saveState("workflow.json",workflow);
  m.storage=async()=>({ready:false,shortfallBytes:1});
  await assert.rejects(m.action({action:"resume",revision:run.revision,confirm:true}),/磁盘空间/);
  assert.equal(calls.length,1,"space fell below reserve during manual review");
  m.storage=async()=>({ready:true});
  await m.action({action:"resume",revision:run.revision,confirm:true});
  assert.equal(calls[1].args.parameters.previewJobId,"job-1");
  const restarted = new WorkflowManager(server,{stamp:async()=>stamp});
  restarted.schedule = () => {};
  const interrupted = await restarted.read();
  assert.equal(interrupted.run.status,"interrupted");
  server.jobManager.list = () => [{ id:"job-2",commandId:"merge.me",state:"succeeded",submissionId:calls[1].args.submissionId }];
  const previous = await readState("origin-merged.json");
  try {
    stamp.merged = "m";
    await saveState("origin-merged.json",{version:"m",jobId:"job-2"});
    const checked = await restarted.action({action:"resume",revision:interrupted.revision,confirm:true});
    assert.equal(checked.run.status,"checking");
    await restarted.advance(checked,checked.run.before);
    assert.equal(checked.run.status,"complete");
    assert.equal(calls.length,2);
  } finally { await saveState("origin-merged.json", previous); }
});
test("metadata versions track same-name replacement and thumbnail changes",isolated,async () => {
  await guard();
  const file = path.join(PATHS.workspaceRoot,"data_src.mp4");
  const backup = await readFile(file).catch(e => { if (e.code !== "ENOENT") throw e; });
  if (!backup) await writeFile(file,"test video",{flag:"wx"});
  const images = await inspectWorkspaceImages(PATHS.workspaceRoot);
  const inputStamp = await projectStamp(images);
  const key = "origin-srcFrames.json";
  const previous = await readState(key);
  try {
    await recordOrigin({commandId:"src.extract_frames",inputStamp,id:"unchanged",state:"succeeded"});
    assert.notEqual((await readState(key))?.jobId,"unchanged","an old output must never be claimed by a later job");
    await recordOrigin({commandId:"src.extract_frames",inputStamp:{...inputStamp,srcFrames:null},id:"test",state:"succeeded"});
    assert.equal((await inspectLineage(images)).srcFrames.status,"current");
    await writeFile(file,Buffer.alloc(backup?.length ?? 10,42));
    assert.equal((await inspectLineage(images)).srcFrames.status,"stale");
    const page = await listAlignedAssets("src");
    assert.match(page.items[0].thumbnail,/^data:image\/jpeg/);
    const img = path.join(PATHS.workspaceRoot,"data_src","aligned",page.items[0].name);
    const bytes = await readFile(img);
    try {
      await writeFile(img,Buffer.concat([bytes,Buffer.from([0])]));
      await new Promise(resolve=>setTimeout(resolve,100));
      assert.notEqual((await listAlignedAssets("src")).items[0].revision,page.items[0].revision);
    } finally {await writeFile(img,bytes);}
  } finally {invalidateViews(); if (backup) await writeFile(file,backup); else await rm(file); await saveState(key,previous);}
});
test("version copy checks current output and fixed name, batch recovery blocks conflicts",isolated,async () => {
  await guard();
  await assert.rejects(versionAsset("../invalid","result.mp4"));
  await assert.rejects(preserveDelivery({extension:"../../bad"}));
  const files = (await listAlignedAssets("src")).items.slice(0,2).map(i=>i.name);
  invalidateViews();
  const {token} = await quarantineAlignedImages("src",files);
  const preview = await restoreBatch({side:"src",token});
  assert.deepEqual(preview.files,files);
  await assert.rejects(restoreBatch({side:"src",token,names:[],apply:true}));
  assert.equal((await restoreBatch({...preview,names:files,apply:true})).restored,files.length);
});

test("real annotation, repair and undo receipts resume the same extraction and block obsolete encode retries", isolated, async t => {
  await guard();
  const files = ["workflow.json", "origin-dstFrames.json", "origin-dstFaces.json", "origin-merged.json", "cleaning-dst.json"];
  const previous = await Promise.all(files.map(name => readState(name,name.startsWith("cleaning")?[]:null)));
  const name = "000000_0.jpg", target = path.join(PATHS.workspaceRoot,"data_dst","aligned",name);
  const bytes = await readFile(target);
  t.after(async () => {
    await writeFile(target,bytes);
    await Promise.all(files.map((name,i)=>saveState(name,previous[i])));
    invalidateViews();
  });
  const initial = await projectStamp();
  const versions = {dstFrames:initial.dstFrames,dstFaces:initial.dstFaces};
  await saveState(files[0],{revision:1,templates:[],run:{status:"review",index:1,id:"fixture",
    results:[{id:"dst.extract_faces",jobId:"faces",versions}]}});
  await saveState(files[1],{inputs:{dstVideo:initial.dstVideo},version:initial.dstFrames,jobId:"frames"});
  await saveState(files[2],{inputs:{dstFrames:initial.dstFrames},version:initial.dstFaces,jobId:"faces"});
  await saveState(files[3],{inputs:versions,version:initial.merged,jobId:"merge"});
  const jobManager = new JobManager({runnerFactory:()=>assert.fail("stale encoder must not launch")});
  jobManager.jobs.set("old",{id:"old",commandId:"encode.mp4",state:"failed",launchMode:"guided",parameters:{}});
  const manager = new WorkflowManager({jobManager});
  const annotation = await inspectAlignedAnnotation("dst",name);
  const requestId = randomUUID();
  const payload = {requestId,revision:annotation.revision,polygons:[{type:"include",points:[[45,45],[150,56],[79,121]]}]};
  await saveAlignedAnnotation("dst",name,payload);
  const saved = await inspectAlignedAnnotation("dst",name,requestId);
  assert.equal(saved.recovered,true);
  await assert.rejects(saveAlignedAnnotation("dst",name,payload),{code:"ALIGNED_IMAGE_CHANGED"});
  assert.equal((await manager.read()).cleaning.find(row=>row.side==="dst").pending.length,1);
  const repair = {revision:saved.revision,landmarks:annotation.landmarks.map(([x,y])=>[x*1.5+65,y*1.5+48])};
  const {sourceRevision} = await previewAlignedRepair("dst",name,repair);
  const applied = await applyAlignedRepair("dst",name,{...repair,sourceRevision});
  const reviewed = await previewRepairRestore("dst",applied.token,name);
  const restored = await restoreAlignedRepair("dst",applied.token,name,reviewed);
  assert.equal(restored.cleaning.updated,saved.revision);
  const {pending} = (await manager.read()).cleaning.find(row=>row.side==="dst");
  assert.deepEqual(pending.map(row=>row.kind),["annotation","alignment","alignment-restore"]);
  const approved = await manager.action({action:"confirm-cleaning",revision:1,side:"dst",confirm:true,
    jobId:"faces",cleaningId:restored.cleaning.id});
  assert.equal(approved.run.results[0].versions.dstFaces,restored.cleaning.after.version);
  await assert.rejects(jobManager.retry("old"),{code:"MERGE_SOURCE_STALE"});
  await saveState(files[3],{inputs:approved.run.results[0].versions,version:initial.merged,jobId:"new"});
  await assert.rejects(jobManager.start("encode.mp4",{encodeSource:"expired"}),{code:"MERGE_SOURCE_CHANGED"});
  assert.equal(jobManager.locks.size,0);
});

test("only a reviewed chain updates the exact extraction, new downstream receipts become current", isolated, async () => {
  await guard();
  const files = ["workflow.json", "origin-dstFrames.json", "origin-dstFaces.json", "origin-merged.json", "cleaning-dst.json"];
  const previous = await Promise.all(files.map(name => readState(name, name.startsWith("cleaning") ? [] : null)));
  const initial = await projectStamp();
  const state = async () => inspectLineage(await inspectWorkspaceImages(PATHS.workspaceRoot));
  const side = "dst", face = "000000_0.jpg", other = "000001_0.jpg";
  const aligned = path.join(PATHS.workspaceRoot, "data_dst", "aligned");
  const otherBytes = await readFile(path.join(aligned, other));
  const starts = [];
  const manager = new WorkflowManager({ jobManager: {
    start: async commandId => { starts.push(commandId); return { id:"preview" }; },
  } }, { storage:async () => ({ready:true}) });
  manager.schedule = () => {};
  const recipe = { name:"clean", steps:[{id:"dst.extract_frames"}, {id:"dst.extract_faces"},
    {id:"merge.preview_me", parameters:{forceModelName:"demo"}}] };
  const frames = { id:"dst.extract_frames", jobId:"frames",
    versions:{dstFrames:initial.dstFrames, dstVideo:initial.dstVideo} };
  const faces = { id:"dst.extract_faces", jobId:"faces", audit:{total:3, sampled:3},
    versions:{dstFrames:initial.dstFrames, dstFaces:initial.dstFaces} };
  const review = (row, revision) => ({ action:"confirm-cleaning", revision, side, confirm:true,
    cleaningId:row.id, jobId:row.jobId });
  try {
    await saveState(files[0], {revision:10, templates:[], run:{...recipe, id:"test", status:"review", index:2,
      results:[frames, faces]}});
    await saveState(files[1], {inputs:{dstVideo:initial.dstVideo}, version:initial.dstFrames, jobId:"frames"});
    await saveState(files[2], {inputs:{dstFrames:initial.dstFrames}, version:initial.dstFaces, jobId:"faces"});
    await saveState(files[3], {inputs:faces.versions, version:initial.merged, jobId:"old"});
    assert.equal((await state()).merged.status, "current");
    const first = await quarantineAlignedImage(side, face);
    assert.equal(first.cleaning.before.version, initial.dstFaces);
    assert.equal(first.cleaning.after.count, 2);
    const resume = { action:"resume", confirm:true, revision:10 };
    await assert.rejects(manager.action(resume), /已变动/);
    assert.equal((await state()).merged.status, "stale");
    const restore = await restoreAlignedImage(side, first.token, face,await previewAlignedRestore(side,first.token,face));
    assert.equal(restore.cleaning.token, first.token);
    assert.equal(restore.cleaning.after.count, 3);
    assert.notEqual(restore.cleaning.after.version, initial.dstFaces);
    await assert.rejects(manager.action(review(first.cleaning, 10)), /清洗记录/);
    const batch = await quarantineAlignedImages(side, [face, other]);
    const approval = review(batch.cleaning, 10);
    const current = (await manager.read()).cleaning.find(item => item.side === side);
    assert.deepEqual(current.pending.map(row => row.kind), ["quarantine","restore","quarantine"]);
    await assert.rejects(manager.action({...approval, confirm:false}), /清洗记录/);
    await assert.rejects(manager.action({...approval, jobId:"wrong"}), /清洗记录/);
    const confirmed = await manager.action(approval);
    assert.deepEqual(confirmed.run.results[0], frames);
    assert.deepEqual(confirmed.run.results[1].audit, faces.audit);
    assert.equal(confirmed.run.results[1].cleaning.count, 1);
    assert.equal(confirmed.run.results[1].versions.dstFaces, batch.cleaning.after.version);
    assert.equal((await readState(files[2])).version, initial.dstFaces);
    await assert.rejects(manager.action(approval), /重新读取/);
    assert.equal((await state()).dstFaces.status, "current");
    assert.equal((await state()).merged.status, "stale");
    await recordOrigin({ commandId:"merge.me", inputStamp:{...await projectStamp(),merged:null},
      id:"new",state:"succeeded" });
    assert.equal((await state()).merged.status, "current");
    const receipt = await restoreBatch({...await restoreBatch({side,token:batch.token}), names:[face,other], apply:true});
    assert.equal(receipt.cleaning.count, 2);
    assert.equal(receipt.cleaning.verified, true);
    await manager.action(review(receipt.cleaning, 11));
    assert.equal((await state()).merged.status, "stale");
    assert.deepEqual(starts, []);
    await manager.action({...resume, revision:12});
    assert.deepEqual(starts, ["merge.preview_me"]);
    manager.active = null;
    await saveState(files[0], {...await readState(files[0]), run:{...confirmed.run, status:"review"}});
    const moved = await quarantineAlignedImage(side, face);
    await writeFile(path.join(aligned, other), Buffer.concat([otherBytes, Buffer.from("external edit")]));
    const revision = (await manager.read()).revision;
    await assert.rejects(manager.action(review(moved.cleaning, revision)), /清洗记录/);
    const restored = await restoreAlignedImage(side, moved.token, face,{...await previewAlignedRestore(side,moved.token,face),confirmImport:true});
    await assert.rejects(manager.action(review(restored.cleaning, revision)), /清洗记录/);
    await assert.rejects(manager.action({...resume, revision}), /已变动/);
    assert.deepEqual(starts, ["merge.preview_me"]);
  } finally {
    await writeFile(path.join(aligned, other), otherBytes);
    await Promise.all(files.map((name,i) => saveState(name,previous[i])));
    invalidateViews();
  }
});
