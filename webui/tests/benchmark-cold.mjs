// A new Node process per observation. No reuse of module, directory or journal caches.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { PATHS } from "../server/paths.mjs";
import { RuntimeServer } from "../server/app-server.mjs";
import { projectStamp,saveState } from "../server/lineage.mjs";

const temp=process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(temp),/^dflsn-webui-tests-/);
assert.equal(await fs.realpath(PATHS.workspaceRoot),await fs.realpath(path.join(temp,"repo","workspace")));
const dir=path.join(PATHS.workspaceRoot,"data_src","aligned");
const name=i=>"review-"+String(i).padStart(5,"0")+".jpg";
const jobs=1000;
async function setup() {
  let uid=0;
  const nextId=()=>"789abcde-abcd-4567-a123-"+String(++uid).padStart(12,"0");
  const bytes=await fs.readFile(path.join(dir,"000001_0.jpg"));
  const sha=createHash("sha256").update(bytes).digest("hex");
  let cursor=0;
  async function populate(){
    while(cursor<10000) await fs.writeFile(path.join(dir,name(cursor++)),bytes,{flag:"wx"});
  }
  await Promise.all(Array.from({length:12},populate));
  await fs.writeFile(path.join(dir,"..","review-frame.jpg"),bytes,{flag:"wx"});
  const stamp=await projectStamp();
  assert.ok(stamp.srcFrames && stamp.srcFaces);
  const jobId="extract-reviewed";
  let version="original";
  await saveState("origin-srcFaces.json",{version,jobId,inputs:{srcFrames:stamp.srcFrames}});
  const pages=[],count=(await fs.readdir(dir)).length;
  let rows=[];
  for(let i=0;i<50000;i++){
    if(rows.length===128) {
      const last=rows.at(-1).id;
      await saveState("cleaning-src-page-"+last+".json",rows);
      pages.push(last);
      rows=[];
    }
    const id=nextId(),after=(i===49999?stamp.srcFaces:"change")+"/"+id;
    rows.push({id,jobId,side:"src",kind:"annotation",name:name(i%10000),original:sha,updated:sha,
      token:nextId(),count:1,verified:true,before:{count,version},after:{count,version:after},
      time:new Date(1700000000000+i).toISOString()});
    version=after;
  }
  await saveState("cleaning-src.json",{schema:2,pages,rows});
  await fs.mkdir(PATHS.jobsRoot,{recursive:true});
  let job=0;
  async function writeJobs(){
    while(job<jobs){
      const i=job++, id=nextId();
      const directory=path.join(PATHS.jobsRoot,id);
      const createdAt=new Date(1700000000000+i).toISOString();
      await fs.mkdir(directory);
      const metadata={id,commandId:"src.extract_faces",label:"SRC",createdAt,startedAt:createdAt,
        endedAt:createdAt,state:"succeeded",exitCode:0,sequence:1,parameters:{},locks:[],workspaceAccess:[]};
      await fs.writeFile(path.join(directory,"metadata.json"),JSON.stringify(metadata));
      await fs.writeFile(path.join(directory,"events.ndjson"),JSON.stringify({sequence:1,type:"exit",exitCode:0})+"\n");
    }
  }
  await Promise.all(Array.from({length:12},writeJobs));
}
const elapsed=t=>+(performance.now()-t).toFixed(2);
async function browserTrial(){
  const {chromium}=await import("playwright");
  let browser;
  for(const channel of ["chrome","msedge",undefined]){
    try { browser=await chromium.launch({channel,headless:true}); break; }
    catch(error){ if(!channel) throw error; }
  }
  const page=await browser.newPage({viewport:{width:1360,height:940}});
  const errors=[];
  page.on("pageerror",error=>errors.push(error.message));
  page.setDefaultTimeout(15000);
  const start=performance.now(),server=new RuntimeServer();
  try {
    const {port}=await server.start({port:0});
    const origin="http://127.0.0.1:"+port;
    await page.route("**/*",route=>new URL(route.request().url()).origin===origin?route.continue():route.abort());
    let reads=0;
    page.on("request",r=>{ if(r.url().endsWith("/api/desk/workflow")) reads++; });
    const inventory=page.waitForResponse(r=>r.url().endsWith("/api/workspace"));
    const list=page.waitForResponse(r=>r.url().endsWith("/api/jobs"));
    await page.goto(origin+"/?lang=zh");
    await page.locator(".sidebar").getByRole("button",{name:"素材管理",exact:true}).click();
    const tab=page.locator(".project-desk").getByRole("button",{name:"项目流程",exact:true});
    await tab.waitFor();
    const workspace=(await (await inventory).json()).data, history=(await (await list).json()).data;
    assert.ok(workspace.datasets.srcFaces.count>=10000);
    assert.equal(history.length,jobs);
    const desk=elapsed(start);
    assert.equal(reads,0,"unexpected workflow preload");
    await tab.evaluate(el=>el.addEventListener("click",()=>performance.mark("history-click"),{once:true}));
    await tab.click();
    const review=await page.waitForFunction(()=>{
      const group=document.querySelector('.project-desk [aria-label="核对清洗批次"]');
      if(!group?.getClientRects().length || !group.textContent.includes("50000")) return false;
      const rows=group.querySelectorAll("li");
      return rows.length===30 && rows[0].textContent.includes("review-00000.jpg")
        && rows[29].textContent.includes("review-00029.jpg")
        && performance.measure("history-visible","history-click").duration;
    });
    assert.deepEqual(errors,[]);
    return {desk,review:+(await review.jsonValue()).toFixed(2)};
  } catch(error) {
    console.error(errors,(await page.locator("body").innerText()).slice(-800));
    throw error;
  } finally { await browser.close(); await server.stop(); }
}
async function trial(mode){
  if(mode==="browser") return browserTrial();
  const start=performance.now(),server=new RuntimeServer();
  try {
    const {port}=await server.start({port:0});
    const ready=elapsed(start);
    const get=async route=>{
      const res=await fetch("http://127.0.0.1:"+port+"/api/"+route,{headers:{
        "X-DFL-Project":PATHS.activeProject.id,"X-DFL-Instance":server.instanceId}});
      const body=await res.json();
      assert.equal(res.status,200,JSON.stringify(body.error));
      return body.data;
    };
    const t=performance.now();
    if(mode==="history"){
      const {cleaning:[result]}=await get("desk/workflow");
      const first=elapsed(t);
      assert.equal(result.pendingCount,50000);
      assert.equal(result.pending.length,30);
      assert.equal(result.pending[0].name,name(0));
      assert.equal(result.pending.at(-1).name,name(29));
      return {first};
    }
    const [workspace,list]=await Promise.all([get("workspace"),get("jobs")]);
    const total=elapsed(start);
    assert.equal(list.length,jobs);
    assert.ok(workspace.datasets.srcFaces.count>=10000);
    return {ready,total};
  } finally {await server.stop();}
}
function fresh(mode){
  const r=spawnSync(process.execPath,[process.argv[1],mode],{encoding:"utf8",timeout:60000});
  assert.equal(r.status,0,r.stderr+" "+r.stdout);
  return JSON.parse(r.stdout.trim().split("\n").at(-1));
}
function distribution(values){
  const sorted=values.toSorted((a,b)=>a-b), n=sorted.length;
  return {median:+((sorted[(n-1)>>1]+sorted[n>>1])/2).toFixed(2),p95:sorted[Math.ceil(.95*n)-1],values};
}
if(process.argv[2]) console.log(JSON.stringify(await trial(process.argv[2])));
else {
  await setup();
  const runs=Number(process.env.DFL_COLD_RUNS??(process.env.DFL_COLD_BROWSER==="1" ? 9 : 20)), samples=[];
  assert.ok(Number.isInteger(runs)&&runs>0&&runs<=50);
  for(let i=0;i<runs;i++){
    samples.push(process.env.DFL_COLD_BROWSER==="1" ? fresh("browser") : {...fresh("history"),...fresh("project")});
    console.log("trial",i+1,samples.at(-1));
  }
  const metrics=Object.fromEntries(Object.keys(samples[0]).map(k=>[k,distribution(samples.map(s=>s[k]))]));
  console.log("COLD "+JSON.stringify({reference:process.env.DFL_COLD_REFERENCE==="1",runs,
    jobs,aligned:(await fs.readdir(dir)).length,edits:50000,ms:metrics}));
}
