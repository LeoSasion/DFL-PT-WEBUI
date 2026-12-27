import test from "node:test";
import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";
import { PATHS } from "../server/paths.mjs";
import { readState,saveState,stateFile } from "../server/project-state.mjs";
import { hasEditToken,listPendingEdits,reviewChain,findCleaningByToken,editsMatch } from "../server/cleaning.mjs";
import { listPendingRestores } from "../server/quarantine-restore.mjs";
import { listUnconfirmedSubmissions } from "../server/job-submissions.mjs";
import { workflowPage,WorkflowManager } from "../server/workflow-manager.mjs";

const tmp=process.env.DFLSN_ISOLATED_TEST_ROOT;
const enabled=tmp && /^dflsn-webui-tests-/.test(path.basename(tmp)) &&
  await fs.realpath(PATHS.workspaceRoot)===await fs.realpath(path.join(tmp,"repo","workspace"));
test("the 10000-row review sends bounded details and rejects stale pages",()=>{
  const rows=Array.from({length:10000},(_,i)=>({side:"dst",id:randomUUID(),name:i+".jpg",
    names:Array(500).fill("image.jpg"),before:{count:i},after:{count:i+1}}));
  const view={revision:15,cleaning:[{side:"dst",history:rows.slice(-20),pending:rows}]};
  const first=workflowPage(view);
  assert.ok(Buffer.byteLength(JSON.stringify(first))<256*1024);
  assert.equal(first.cleaning[0].pendingCount,rows.length);
  assert.equal(first.cleaning[0].pending.length,30);
  const options={side:"dst",last:rows.at(-1).id,revision:view.revision,offset:9990};
  const last=workflowPage(view,options).cleaning[0];
  assert.equal(last.pending.length,10);
  assert.equal(last.pending[0].name,"9990.jpg");
  assert.equal(last.pendingFirst.count,0);
  assert.equal(last.pendingLast.id,rows.at(-1).id);
  assert.equal(view.cleaning[0].pending[0].names.length,500);
  for (const patch of [{revision:14},{last:rows[0].id},{offset:-1},{offset:2},{offset:10020}])
    assert.throws(()=>workflowPage(view,{...options,...patch}),{code:"WORKFLOW_INVALID"});
});

test("replacing an archive prefix rebuilds the token index and a hit must still exist on disk",{skip:!enabled},async t=>{
  const log="cleaning-src.json";
  const saved=await readState(log,[]);
  const files=[];
  t.after(async()=>{
    await saveState(log,saved);
    for (const f of files) await fs.unlink(f);
  });
  async function replace(){
    const id=randomUUID(),token=randomUUID();
    const name="cleaning-src-page-"+id+".json";
    await saveState(name,[{id,token}]);
    files.push(await stateFile(name));
    await saveState(log,{schema:2,pages:[id],rows:[{id:randomUUID()}]});
    return token;
  }
  const first=await replace();
  assert.equal(await hasEditToken("src",first),true);
  const second=await replace();
  assert.equal(await hasEditToken("src",first),false);
  assert.equal(await hasEditToken("src",second),true);
  const [last]=JSON.parse(await fs.readFile(files.at(-1),"utf8"));
  const restoredToken=randomUUID();
  await fs.writeFile(files.at(-1),JSON.stringify([{...last,token:restoredToken}]));
  assert.equal(await hasEditToken("src",restoredToken),true);
  await fs.writeFile(files.at(-1),"[");
  await assert.rejects(hasEditToken("src",second));
});

test("the settled-task display cache observes same-length replacements with restored mtime",{skip:!enabled},async t=>{
  const requestId=randomUUID(), manager={list:()=>[]};
  const dir=path.join(PATHS.runtimeRoot,"job-submissions");
  await fs.mkdir(dir,{recursive:true});
  const file=path.join(dir,requestId+".json");
  const text=JSON.stringify({requestId,projectId:PATHS.activeProject.id,jobId:randomUUID(),status:"accepted",
    createdAt:new Date().toISOString(),digest:"a".repeat(64)});
  t.after(()=>fs.rm(file,{force:true}));
  await fs.writeFile(file,text,{flag:"wx"});
  const find=async()=>(await listUnconfirmedSubmissions(manager)).find(r=>r.requestId===requestId);
  const stat=await fs.stat(file);
  assert.equal(await find(),undefined);
  assert.equal(await find(),undefined);
  await fs.writeFile(file+".new","x"+text.slice(1));
  await fs.utimes(file+".new",stat.atime,stat.mtime);
  await fs.rename(file+".new",file);
  assert.equal((await find()).status,"damaged");
  await fs.writeFile(file,JSON.stringify({...JSON.parse(text),status:"pending",jobId:undefined}));
  assert.equal((await find()).status,"unknown");
});

test("a null intent is visible as damaged while the directory is blocked",{skip:!enabled},async t=>{
  for (const kind of ["edit","restore"]) {
    const file=await stateFile(kind+"-intent-src.json");
    await fs.writeFile(file,"null",{flag:"wx"});
    t.after(()=>fs.rm(file,{force:true}));
  }
  for (const list of [listPendingEdits,listPendingRestores])
    assert.equal((await list()).find(row=>row.side==="src").status,"damaged");
});

test("approval needs a bound extraction or the original quarantine in the same chain",()=>{
  const before={count:2,version:"v0"},middle={count:1,version:"v1"},after={count:2,version:"v2"};
  const stamp={dstFaces:"v2",dstFrames:"frames"};
  const origin={jobId:"j",version:"v0",inputs:{dstFrames:"frames"}};
  const row={side:"dst",count:1,token:"legacy",verified:true,jobId:"j"};
  const isolated={...row,kind:"quarantine",before,after:middle};
  const restored={...row,kind:"restore",before:middle,after};
  assert.equal(reviewChain([isolated,restored],origin,stamp,"dst").length,2);
  assert.deepEqual(reviewChain([restored],{...origin,version:"v1"},stamp,"dst"),[]);
  assert.deepEqual(reviewChain([isolated,{...restored,source:{jobId:"other"}}],origin,stamp,"dst"),[]);
});

test("sealed ranges cross old page boundaries, a damaged SRC page never approves or traps a DST cursor",{skip:!enabled},async t=>{
  const keys=["cleaning-src.json","origin-srcFaces.json","origin-srcFrames.json","workflow.json"];
  const files=new Map();
  for(const name of keys) {
    const file=await stateFile(name);
    files.set(file,await fs.readFile(file).catch(e=>{if(e.code!=="ENOENT")throw e;}));
  }
  t.after(async()=>{
    for(const [file,data] of files) {
      if(data) await fs.writeFile(file,data);
      else await fs.rm(file,{force:true});
    }
  });
  const rows=Array.from({length:95},(_,i)=>({id:randomUUID(),token:randomUUID(),time:"2026-12-20",
    jobId:"source",side:"src",kind:"annotation",name:i+".jpg",count:1,verified:true,updated:"u",original:"o",
    before:{version:"v"+i,count:1},after:{version:"v"+(i+1),count:1}}));
  const pages=[];
  for(const chunk of [rows.slice(0,12),rows.slice(12,55),rows.slice(55,85)]){
    const id=chunk.at(-1).id, name="cleaning-src-page-"+id+".json";
    files.set(await stateFile(name),null);
    await saveState(name,chunk);
    pages.push(id);
  }
  await saveState(keys[0],{schema:2,pages,rows:rows.slice(85)});
  await saveState(keys[1],{version:"v3",jobId:"source",inputs:{srcFrames:"f"}});
  await saveState(keys[2],{version:"f",inputs:{}});
  await saveState(keys[3],{revision:7,templates:[],run:{status:"review",index:0,steps:[{id:"dst.extract_frames"}],results:[]}});
  const wf=new WorkflowManager({},{stamp:async()=>({srcFrames:"f",srcFaces:"v95"})});
  const first=await wf.read({summary:true});
  assert.equal(first.cleaning[0].pendingCount,92);
  assert.deepEqual(first.cleaning[0].history,rows.slice(-20));
  const query={summary:true,side:"src",last:rows.at(-1).id,revision:7};
  for(const offset of [30,60,90,0]){
    const view=await wf.read({...query,offset});
    assert.deepEqual(view.cleaning[0].pending,rows.slice(3+offset,33+offset));
    assert.equal(view.cleaning[0].pendingFirst.version,"v3");
  }
  await assert.rejects(wf.read({...query,offset:120}),{code:"WORKFLOW_INVALID"});
  assert.equal((await findCleaningByToken("src",rows[2].token)).id,rows[2].id);
  await saveState("cleaning-src-page-"+pages[0]+".json",{malformed:true});
  const broken=await wf.read({summary:true});
  assert.equal(broken.cleaning[0].status,"damaged");
  assert.equal(broken.cleaning[0].damagedPage,pages[0]);
  assert.equal(broken.cleaning[0].blocked,false);
  assert.equal((await wf.readRun()).status,"review");
  await assert.rejects(wf.action({action:"confirm-cleaning",confirm:true,side:"src",revision:7,
    jobId:"source",cleaningId:rows.at(-1).id}),{code:"WORKFLOW_INVALID"});
  assert.equal((await wf.action({action:"end",confirm:true,revision:7})).run.status,"ended");
  assert.equal((await readState(keys[3])).acceptedCleaning,undefined);
});

test("verification rejects replacement after hashing and handles cancellation before commit",{skip:!enabled},async t=>{
  const name=randomUUID()+".jpg";
  const file=path.join(PATHS.workspaceRoot,"data_src","aligned",name);
  await fs.writeFile(file,"abc",{flag:"wx"});
  t.after(()=>fs.unlink(file));
  const chain=[{kind:"annotation",name,updated:"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}];
  const controller=new AbortController();
  await assert.rejects(editsMatch("src",chain,{signal:controller.signal,report:()=>controller.abort()}),{name:"AbortError"});
  assert.equal(await editsMatch("src",chain,{report:async({stage})=>{
    if(stage==="正在复核文件身份")await fs.writeFile(file,"xyz");
  }}),false);
});
