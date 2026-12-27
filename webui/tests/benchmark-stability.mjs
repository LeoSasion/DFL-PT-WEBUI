import assert from "node:assert/strict";
import path from "node:path";
import fs from "node:fs/promises";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { createHash } from "node:crypto";
import { PATHS } from "../server/paths.mjs";
import { RuntimeServer } from "../server/app-server.mjs";
import { JobManager } from "../server/job-manager.mjs";
import { ThumbnailReader } from "../server/thumbnail-reader.mjs";
import { activeHelperProcesses } from "../server/helper-process.mjs";
import { roleDatasetSnapshot, listAlignedAssets } from "../server/asset-manager.mjs";
import { issueRoleWindow,reviewProgress } from "../server/review-progress.mjs";
import * as role from "../server/role-assignment-manager.mjs";
import { seed,id } from "./history-fixture.mjs";

const root=process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(root),/^dflsn-webui-tests-/);
assert.equal(await fs.realpath(PATHS.workspaceRoot),await fs.realpath(path.join(root,"repo","workspace")));
const mode=process.env.DFL_STABILITY_CASE;
const reference=process.env.DFL_STABILITY_REFERENCE==="1";
const round=x=>+x.toFixed(2), mib=x=>round(x/1048576);
const dir=side=>path.join(PATHS.workspaceRoot,"data_"+side,"aligned");
const file=i=>String(i).padStart(6,"0")+"_0.jpg";
const digest=data=>createHash("sha256").update(data).digest("hex");
const stats=arr=>{
  const sorted=arr.slice().sort((a,b)=>a-b);
  return {n:arr.length,total:round(arr.reduce((x,y)=>x+y,0)),median:round(sorted[Math.floor((arr.length-1)/2)]),p95:round(sorted[Math.ceil(arr.length*.95)-1])};
};
async function group(n,action){
  for(let i=0;i<n;i+=16) await Promise.all(Array.from({length:Math.min(16,n-i)},(_,j)=>action(i+j)));
}
async function images() {
  const templates=await Promise.all([0,1,2].map(i=>fs.readFile(path.join(dir("src"),file(i)))));
  await group(9997,async i=>{
    const n=i+3, sample=Buffer.from(templates[n%3]);
    const k=sample.indexOf(file(n%3).slice(0,6)+".png");
    assert.ok(k>0);
    sample.write(file(n).slice(0,6),k);
    await fs.writeFile(path.join(dir("src"),file(n)),sample,{flag:"wx"});
  });
}
async function measure(part,fn,pid) {
  let monitor, memory="";
  if(pid) {
    monitor=spawn(PATHS.python,["-I","-B","-u","-c",[
      "import psutil,sys,time,threading",
      "p=psutil.Process(int(sys.argv[1]))","done=threading.Event()",
      "threading.Thread(target=lambda:(sys.stdin.readline(),done.set()),daemon=True).start()",
      "peak=0","print('ready')","while True:",
      " rss=sum(c.memory_info().rss for c in [p,*p.children(recursive=True)])"," peak=max(peak,rss)"," if done.wait(.1):break",
      "print(peak,rss)"].join("\n"),String(pid)],{windowsHide:true});
    monitor.stdout.on("data",chunk=>memory+=chunk);
    monitor.stderr.pipe(process.stderr);
    await once(monitor.stdout,"data");
  }
  global.gc();
  const rssStart=mib(process.memoryUsage.rss());
  let high=process.memoryUsage.rss();
  const timer=setInterval(()=>{high=Math.max(high,process.memoryUsage.rss());},50);
  const start=performance.now();
  let data;
  try { data=await fn(); }
  catch(error) { monitor?.stdin.end("\n");throw error; }
  finally { clearInterval(timer); }
  const elapsed=round(performance.now()-start);
  const rssPeak=mib(Math.max(high,process.memoryUsage.rss()));
  global.gc();
  const {rss,heapUsed}=process.memoryUsage();
  if(monitor) {
    monitor.stdin.end("\n");
    const [code]=await once(monitor,"close");
    assert.equal(code,0);
    const [max,last]=memory.trim().split(/\s+/).slice(1).map(Number);
    assert.ok(max && last);
    data.workerPeak=mib(max);data.workerEnd=mib(last);
  }
  console.log("RESULT",JSON.stringify({part,reference,elapsed,rssStart,rssPeak,rssEnd:mib(rss),heapEnd:mib(heapUsed),...data}));
}
async function pages(sequential=false){
  const reader=new ThumbnailReader();
  try {
    for(const offset of [0,5000,9940]) await listAlignedAssets("src",{offset,limit:60,first:true},reader);
    const pid=activeHelperProcesses()[0]?.pid;
    assert.ok(pid);
    await measure(sequential ? "sequential" : "pages",async()=>{
      const times=[],hash=createHash("sha256");
      let retries=0;
      const count=sequential ? 167*3 : 5000;
      for(let i=0;i<count;i++){
        const offset=(sequential ? i%167 : i*73%166)*60;
        const start=performance.now();
        let page;
        try {page=await listAlignedAssets("src",{offset,limit:60,first:true},reader);}
        catch(error) {
          if(error.code!=="PAGE_CHANGED")throw error;
          retries++;
          page=await listAlignedAssets("src",{offset,limit:60},reader);
        }
        times.push(performance.now()-start);
        assert.equal(page.total,10000);assert.equal(page.items.length,Math.min(60,10000-offset));
        for(const [j,item] of page.items.entries())assert.equal(item.name,file(offset+j));
        if(i<(sequential?167:166))hash.update(JSON.stringify(page.items));
        if(i%1000===999)console.log("Pages",i+1,stats(times),mib(process.memoryUsage.rss()));
      }
      assert.equal(activeHelperProcesses()[0].pid,pid);
      return {read:stats(times),retries,sha:hash.digest("hex")};
    },pid);
  }finally{await reader.close();}
}
async function marks(){
  const {fingerprint:version}=await roleDatasetSnapshot("src");
  const scope={kind:"similarity",side:"src",threshold:0.86,mode:"batch",version,total:10000};
  let {revision}=await reviewProgress({scope});
  const helpers=await import("../server/asset-manager.mjs");
  const reader=new ThumbnailReader();
  await reader.read({side:"src",offset:0,limit:1,first:true});
  const pid=activeHelperProcesses()[0]?.pid;
  const check=side=>helpers.roleReviewSnapshot ? helpers.roleReviewSnapshot(side,reader,version) : roleDatasetSnapshot(side);
  try { await measure("review",async()=>{
    const times=[];
    for(let i=0;i<100;i++){
      const start=performance.now();
      const change={revision,mark:String(i%20*500),checked:Math.floor(i/20)%2===0};
      const next=await reviewProgress({scope,change},check);
      times.push(performance.now()-start);
      assert.equal(next.rows.includes(change.mark),change.checked);
      revision=next.revision;
    }
    const saved=await reviewProgress({scope});
    assert.equal(saved.rows.length,20);
    return {mark:stats(times),sha:digest(JSON.stringify(saved.rows))};
  },pid); } finally {await reader.close();}
}
if(mode==="pages"){await images();await pages();await marks();}
else if(mode==="sequential"){await images();await pages(true);}
else if(mode==="marks"){await images();await marks();}
else if(mode==="roles"){await images();await roles();}
else if(mode==="jobs"){await jobs();}
else if(mode==="client"){await client();}
else if(mode==="desk"){await desk();}
else throw new Error("Set DFL_STABILITY_CASE to sequential, pages, marks, jobs, client, desk or roles");

async function client(){
  // Feed identical short deltas into the UI store to separate merge cost from
  // transfer size, rendering, and the server's choice of response window.
  const {createJobViewStore}=await import("../src/runtime/useRuntime.js");
  const store=createJobViewStore();
  const row=i=>({id:id(i),commandId:"src.sort_faces",state:"succeeded",sequence:37,
    createdAt:new Date(1700000000000+i).toISOString(),parameters:{order:"name",index:i}});
  const initial=store.merge(Array.from({length:10000},(_,i)=>row(i)));
  const first=initial.at(-1);
  await measure("client",async()=>{
    const times=[];
    let jobs=initial;
    for(let i=0;i<100;i++){
      const batch=Array.from({length:10},(_,j)=>row(10000+10*i+j));
      const start=performance.now();
      jobs=store.merge(batch);
      times.push(performance.now()-start);
      assert.equal(jobs.length,10000+10*(i+1));
      assert.equal(jobs[0].id,batch.at(-1).id);
      assert.equal(jobs.at(-1),first);
    }
    return {merge:stats(times),sha:digest(JSON.stringify(jobs.map(x=>x.id)))};
  });
}

function shortTaskManager(){
  return new JobManager({isProcessAlive:()=>false,runnerFactory:()=>({
    pid:7654,onData(){},onExit(){},dispose(){}
  })});
}
async function shortTask(manager,i) {
  const {id}=await manager.start("src.sort_faces",{launchMode:"guided"});
  const job=manager.getInternal(id);
  for(let n=0;n<32;n++)manager.record(job,"terminal.output",{data:"line "+n+" "+String(i).padStart(100,"x")});
  await manager.handleExit(job,0,null);
  assert.equal(job.state,"succeeded",job.error);
  return id;
}

async function jobs(){
  await seed();
  const manager=shortTaskManager();
  const server=new RuntimeServer({jobManager:manager});
  const {port}=await server.start({port:0});
  let version;
  const view=new Set();
  async function poll(){
    const t=performance.now();
    const res=await fetch("http://127.0.0.1:"+port+"/api/jobs",{headers:{
      "X-DFL-Job-Window":"all","X-DFL-Instance":server.instanceId,"X-DFL-Project":PATHS.activeProject.id,
      ...(version&&{"X-DFL-History-Version":version})
    }});
    assert.equal(res.status,200);
    const raw=await res.text(),{data}=JSON.parse(raw);
    const ms=performance.now()-t;
    if(!data.retained)view.clear();
    for(const item of data.jobs)view.add(item.id);
    assert.equal(view.size,data.total);
    version=data.version;
    return {ms,bytes:Buffer.byteLength(raw),rows:data.jobs.length};
  }
  try {
    assert.equal((await poll()).rows,10000);
    await measure("jobs",async()=>{
      const changed=[],quiet=[],short=[];
      let last,first;
      for(let i=0;i<1000;i++){
        const t=performance.now();
        last=await shortTask(manager,i);
        first??=last;
        short.push(performance.now()-t);
        if(i%50===49 || i===0) {
          changed.push(await poll());
          assert.ok(view.has(last));
          quiet.push(await poll());
          if(i%250===249) console.log("Jobs",i+1,changed.at(-1),quiet.at(-1));
        }
      }
      assert.equal(view.size,11000);
      assert.equal((await manager.eventsAfter(id(0)))[0].jobId,id(0));
      assert.ok((await manager.eventsAfter(first)).length>=33);
      assert.ok((await manager.eventsAfter(last)).length>=33);
      const summarize=a=>({ms:stats(a.map(x=>x.ms)),bytes:stats(a.map(x=>x.bytes)),lastRows:a.at(-1).rows});
      return {tasks:stats(short),changed:summarize(changed),idle:summarize(quiet),
        firstChanged:changed[0].rows,events:[...manager.jobs.values()].reduce((n,j)=>n+(j.events?.length||0),0)};
    });
  }finally{await server.stop();}
}

async function roles(){
  const snapshot=await roleDatasetSnapshot("src");
  const before=await roleDatasetSnapshot("dst");
  const scope={kind:"roles",side:"src",version:snapshot.fingerprint,total:10000,threshold:0.5};
  let {revision}=await reviewProgress({scope});
  for(let offset=0;offset<10000;offset+=2000){
    const names=snapshot.names.slice(offset,offset+2000);
    const {ticket}=issueRoleWindow(scope,offset,names,{groups:[{members:names.map(name=>({name}))}],invalid:[]});
    const change={ticket,revision,keep:names.map((_,i)=>offset+i)};
    ({revision}=await reviewProgress({scope,change},roleDatasetSnapshot));
  }
  let assignmentToken;
  await measure("roles",async()=>{
    const options={name:"测试角色",targetSide:"dst",fingerprint:snapshot.fingerprint,review:{threshold:0.5,revision}};
    const start=performance.now();
    if(role.previewRoleAssignment)options.targetRevision=(await role.previewRoleAssignment("src",options)).targetRevision;
    const apply=performance.now();
    const result=await role.assignRole("src",options);
    assignmentToken=result.assignmentToken;
    assert.equal(result.keptCount,10000);
    return {preview:round(apply-start),apply:round(performance.now()-apply)};
  });
  assert.deepEqual((await roleDatasetSnapshot("dst")).names,snapshot.names);
  await group(10000,async i=>{
    const [src,dst]=await Promise.all(["src","dst"].map(side=>fs.readFile(path.join(dir(side),file(i)))));
    assert.ok(src.equals(dst));
  });
  assert.deepEqual(await roleDatasetSnapshot("src"),snapshot);
  await measure("undo",async()=>{await role.restoreRoleAssignment(assignmentToken,await role.previewRoleRestore?.(assignmentToken));return {};});
  assert.deepEqual(await roleDatasetSnapshot("dst"),before);
  console.log("Verified 10000 independent image contents and restored destination");
}


async function desk(){
  assert.ok(process.env.DFL_STABILITY_DESK_BUILD==="1","The desk experiment requires --build");
  const {chromium}=await import("playwright");
  await seed();
  const manager=shortTaskManager();
  const server=new RuntimeServer({jobManager:manager});
  const {port}=await server.start({port:0});
  const origin="http://127.0.0.1:"+port;
  const errors=[];
  let browser,page;
  try{
    for(const channel of ["chrome","msedge",undefined]){
      try{browser=await chromium.launch({channel,headless:true,args:["--enable-precise-memory-info"]});break;}
      catch(error){if(!channel)throw error;}
    }
    page=await browser.newPage({viewport:{width:1366,height:768}});
    page.on("pageerror",error=>errors.push(error.message));
    page.on("console",message=>{if(["warning","error"].includes(message.type()))errors.push(message.text());});
    await page.route("**/*",route=>route.request().url().startsWith(origin+"/")?route.continue():route.abort());
    page.setDefaultTimeout(15000);
    await page.goto(origin+"/?lang=zh");
    await page.getByRole("button",{name:"任务队列",exact:true}).click();
    const dialog=page.getByRole("dialog",{name:"任务队列与恢复"});
    const settle=async total=>{
      await dialog.locator(".queue-filters button").first().getByText(String(total),{exact:true}).waitFor();
      await dialog.getByRole("button",{name:"刷新",exact:true}).waitFor();
      return page.evaluate(async()=>{
        await new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)));
        return performance.memory.usedJSHeapSize;
      });
    };
    await dialog.getByRole("button",{name:/载入全部历史/}).click();
    const startHeap=await settle(10000);
    console.log("Opened",await page.title(),browser.version(),mib(startHeap));
    await measure("desk",async()=>{
      const times=[],heap=[startHeap];
      let last;
      for(let i=0;i<1000;i++){
        last=await shortTask(manager,i);
        if(i%50!==49)continue;
        const start=performance.now();
        await dialog.getByRole("button",{name:"刷新",exact:true}).click();
        heap.push(await settle(10000+i+1));
        times.push(performance.now()-start);
        if(i%250===249) console.log("Queue",10001+i,stats(times));
      }
      const search=dialog.getByRole("searchbox");
      for(const key of [id(0),last]){
        await search.fill(key);
        await dialog.locator(".queue-results small").filter({hasText:key}).first().waitFor();
      }
      assert.equal(await page.locator("vite-error-overlay").count(),0);
      assert.deepEqual(errors,[]);
      return {refresh:stats(times),browser:browser.version(),heapSamples:heap.length,
        jsHeapStart:mib(startHeap),jsHeapPeak:mib(Math.max(...heap)),jsHeapEnd:mib(heap.at(-1))};
    });
  }catch(error){
    console.error(errors,(await page?.locator("body").innerText())?.slice(-650));
    throw error;
  }finally{
    await browser?.close(); await server.stop();
  }
}
