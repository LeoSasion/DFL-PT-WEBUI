import assert from "node:assert/strict";
import test from "node:test";
import { mkdir, readFile, realpath, rm, stat, utimes, writeFile } from "node:fs/promises";
import path from "node:path";
import { PATHS } from "../server/paths.mjs";
import { sha256File } from "../server/hash-file.mjs";
import { JobManager } from "../server/job-manager.mjs";
import { captureMergeSource, verifyMergeSource } from "../server/merge-source.mjs";
import { checkEncodeSource, projectStamp, readState, saveState } from "../server/lineage.mjs";
import { getCommandDefinition } from "../server/command-registry.mjs";
import { workspaceAccess } from "../server/job-workspace-access.mjs";

const tmp = process.env.DFLSN_ISOLATED_TEST_ROOT;
const isolated = tmp && path.basename(tmp).startsWith("dflsn-webui-tests-") &&
  await realpath(PATHS.workspaceRoot) === await realpath(path.join(tmp,"repo","workspace"));
const stale = { code:"MERGE_SOURCE_STALE" };
const custom = "reviewed selection";
const set = path.join(PATHS.workspaceRoot,custom);
const image = path.join(set,"face.jpg");
const put = async (target,value) => { await writeFile(target,value); await utimes(target,1700000000,1700000000); };

test("source commitment covers only direct DFL images and detects archive substitution", {skip:!isolated}, async t => {
  await mkdir(set);
  t.after(()=>rm(set,{recursive:true,force:true}));
  await put(image,"face-A");
  const {source} = await captureMergeSource(custom);
  assert.equal(source.count,1);
  await put(path.join(set,"notes.txt"),"outside");
  await mkdir(path.join(set,"sub"));
  await put(path.join(set,"sub","face.jpg"),"outside");
  await verifyMergeSource(source);
  await assert.rejects(verifyMergeSource({...source,path:"../outside"}),stale);
  for (const ext of ["zip","pak"]) {
    const file = path.join(set,"faceset."+ext);
    await put(file,"data-a");
    await assert.rejects(verifyMergeSource(source),stale);
    const archive = await captureMergeSource(custom);
    assert.equal(archive.source.kind,"archive");
    await put(file,"data-b");
    await assert.rejects(verifyMergeSource(archive.source),stale);
  }
});

test("formal merge binds the selected directory before launch, validates on exit and guards all export paths",
  {skip:!isolated},async t => {
    const name = "synthetic-origin", model = path.join(PATHS.workspaceRoot,"model",name);
    const dst = path.join(PATHS.workspaceRoot,"data_dst");
    const ordinary = path.join(dst,"aligned","000000_0.jpg");
    const audit = path.join(dst,"merged","merge.audit.json");
    const output = path.join(dst,"merged","000000.png");
    const timestamps = await stat(output);
    const alignedTime = await stat(ordinary);
    const original = await readFile(ordinary);
    const mutable = ["origin-srcFrames","origin-srcFaces","origin-dstFrames","origin-dstFaces","origin-merged",
      "origin-encoded-mp4","origin-encoded-nut","origin-encoded-avi","origin-encoded-mov","merge-source"];
    const previous = await Promise.all(mutable.map(key=>readState(key+".json")));
    const oldAudit = await readFile(audit).catch(error=>{ if (error.code!=="ENOENT") throw error; });
    await mkdir(set);
    await mkdir(model);
    let starts = 0;
    const manager = new JobManager({runnerFactory:()=>{ starts++; return {onData(){},onExit(){},dispose(){}}; }});
    t.after(async () => {
      for (const job of manager.jobs.values()) {
        await manager.flushJob(job);
        await rm(job.directory,{recursive:true,force:true});
      }
      await Promise.all(mutable.map((key,i)=>saveState(key+".json",previous[i])));
      if (oldAudit) await writeFile(audit,oldAudit); else await rm(audit,{force:true});
      await writeFile(ordinary,original);
      await utimes(ordinary,alignedTime.atime,alignedTime.mtime);
      await utimes(output,timestamps.atime,timestamps.mtime);
      for (const dir of [set,model]) await rm(dir,{recursive:true,force:true});
    });
    for (const id of ["origin-dstFrames","origin-dstFaces"]) await saveState(id+".json",null);
    await put(image,"face-A");
    await put(ordinary,original);
    await writeFile(path.join(model,"me.pt"),"metadata fixture only");
    await writeFile(path.join(model,"metadata.json"),JSON.stringify({format:"me-pytorch",version:1,model_class:"ME",name,checkpoint:"me.pt"}));
    const frames = [];
    for (const file of ["000000.png","000001.png","000002.png"]) {
      const digest = folder => sha256File(path.join(dst,folder,file));
      frames.push({file,sourceSha256:await digest(""),outputSha256:await digest("merged"),outputMaskSha256:await digest("merged_mask")});
    }
    await writeFile(audit,JSON.stringify({schemaVersion:1,kind:"merge-quality-audit",status:"complete",
      timeline:{status:"missing-timeline"},frames}));
    const merge = async (dstFaceset, mutate) => {
      const row = await manager.start("merge.me",{launchMode:"guided",parameters:{forceModelName:name,dstFaceset}});
      const job = manager.getInternal(row.id);
      const inventory = JSON.parse(await readFile(path.join(job.directory,"merge-source.json")));
      assert.equal(inventory.source.path,dstFaceset);
      await utimes(output,1700000000+starts,1700000000+starts);
      await mutate?.();
      await manager.handleExit(job,0,null);
      return job;
    };
    const encoders = ["mp4","mp4_lossless","avi","mov_lossless","quality","master"].map(id=>getCommandDefinition("encode."+id));
    const first = await merge(custom,()=>put(image,"face-B"));
    assert.equal(first.state,"failed");
    assert.match(first.error,/DST/);
    await assert.rejects(encoders[0].preflight(),stale);
    const second = await merge(custom);
    assert.equal(second.state,"succeeded",second.error);
    assert.ok((await workspaceAccess(encoders[0])).some(x=>x.path===custom));
    const key = (await encoders[0].preflight()).encodeSource;
    await put(ordinary,"another directory");
    assert.equal((await encoders[0].preflight()).encodeSource,key);
    await put(image,"face-C");
    await assert.rejects(checkEncodeSource(await projectStamp(),key),stale);
    for (const entry of encoders) await assert.rejects(entry.preflight(),stale);
    await put(ordinary,original);
    const third = await merge("data_dst/aligned");
    assert.equal(third.state,"succeeded",third.error);
    const before = await projectStamp();
    await put(ordinary,Buffer.alloc(original.length));
    assert.equal((await projectStamp()).dstFaces,before.dstFaces);
    for (const entry of encoders) await assert.rejects(entry.preflight(),stale);
    assert.equal(starts,3);
  });
