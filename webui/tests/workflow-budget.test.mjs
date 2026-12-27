import test from "node:test";
import assert from "node:assert/strict";
import path from "node:path";
import {mkdtemp,readFile,writeFile,rm} from "node:fs/promises";
import {tmpdir} from "node:os";
import {workflowBudget} from "../shared/workflow-budget.mjs";
import {requireStepSpace} from "../server/workflow-storage.mjs";
import {inspectStorage} from "../server/system-diagnostics.mjs";

test("raw estimates do not block compressed video but existing versions require real free bytes",async t=>{
  const dir=await mkdtemp(path.join(tmpdir(),"dflsn-budget-"));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const files=["result.nut","result_mask.mp4","result_mask.mp4.media.json","result.mov"];
  for(const name of files)await writeFile(path.join(dir,name),"abc",{flag:"wx"});
  const sample=(free)=>(root,options)=>inspectStorage(root,{...options,reserveBytes:10,
    readStatfs:async()=>({bsize:1n,blocks:100n,bavail:BigInt(free)})});
  assert.equal((await requireStepSpace("encode.quality",sample(19),dir)).requiredBytes,9);
  assert.equal((await requireStepSpace("encode.mp4",sample(16),dir)).requiredBytes,6);
  await assert.rejects(requireStepSpace("encode.quality",sample(18),dir),{code:"WORKSPACE_STORAGE_INSUFFICIENT"});
  for (const name of files)assert.equal(await readFile(path.join(dir,name),"utf8"),"abc");
  for(const id of ["merge.preview_tae","merge.me","src.extract_frames","dst.extract_faces"])
    await assert.rejects(requireStepSpace(id,sample(9),dir),{code:"WORKSPACE_STORAGE_INSUFFICIENT"});
  const data={materials:{dst:{durationSeconds:2,frameRate:"30/1",width:32,height:16}},outputs:files.map(name=>({name,bytes:3}))};
  assert.equal(workflowBudget({id:"dst.extract_frames"},data).raw,60*32*16*3);
  assert.equal(workflowBudget({id:"merge.me"},data).raw,60*32*16*4);
  assert.deepEqual(workflowBudget({id:"encode.quality"},data),{raw:60*32*16*8,previous:6});
  assert.equal(workflowBudget({id:"merge.me"},{}).raw,null);
});
