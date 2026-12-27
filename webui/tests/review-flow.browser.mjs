// Production HTTP, WebUI and disk verification. Only the extraction/edit
// receipts and file contents are synthetic. No requests leave loopback.
import assert from "node:assert/strict";
import { createHash,randomUUID } from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";
import { chromium,request } from "playwright";
import { PATHS } from "../server/paths.mjs";
import { RuntimeServer } from "../server/app-server.mjs";
import { projectStamp,saveState,readState } from "../server/lineage.mjs";

const temp=process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(temp),/^dflsn-webui-tests-/);
assert.equal(await fs.realpath(PATHS.workspaceRoot),await fs.realpath(path.join(temp,"repo","workspace")));
const dir=path.join(PATHS.workspaceRoot,"data_src","aligned");
const bytes=await fs.readFile(path.join(dir,"000001_0.jpg"));
const sha=createHash("sha256").update(bytes).digest("hex");
const name=i=>"review-"+String(i).padStart(5,"0")+".jpg";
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
  const id=randomUUID(),after=(i===49999?stamp.srcFaces:"change")+"/"+id;
  rows.push({id,jobId,side:"src",kind:"annotation",name:name(i%10000),original:sha,updated:sha,
    token:randomUUID(),count:1,verified:true,before:{count,version},after:{count,version:after},
    time:new Date().toISOString()});
  version=after;
}
await saveState("cleaning-src.json",{schema:2,pages,rows});
const server=new RuntimeServer();
let browser,page;
if (process.env.DFL_REVIEW_HTTP==="1") {
  try {
    const {port}=await server.start({port:0});
    const url="http://127.0.0.1:"+port+"/api/desk/workflow";
    const times=[];
    for(let i=0;i<=40;i++){
      const query=i ? "?"+new URLSearchParams({side:"src",last:rows.at(-1).id,revision:0,offset:i*30}) : "";
      const started=performance.now();
      const response=await fetch(url+query,{headers:{"X-DFL-Project":PATHS.activeProject.id,"X-DFL-Instance":server.instanceId}});
      const body=await response.json();
      times.push(+(performance.now()-started).toFixed(2));
      assert.equal(response.status,200,JSON.stringify(body.error));
      assert.equal(body.data.cleaning[0].pendingCount,50000);
      assert.equal(body.data.cleaning[0].pending[0].name,name(i*30));
    }
    // Also measure the complete synchronous API, including a fresh inventory,
    // all journal/byte checks, atomic approval, reloading and response parsing.
    const client=await request.newContext({baseURL:new URL(url).origin});
    try {
      assert.ok((await client.get("/api/health")).ok());
      const started=performance.now();
      const response=await client.post(url,{headers:{Origin:new URL(url).origin,
        "X-DFL-Project":PATHS.activeProject.id,"X-DFL-Instance":server.instanceId},timeout:120000,
        data:{projectId:PATHS.activeProject.id,revision:0,action:"confirm-cleaning",side:"src",
          jobId,cleaningId:rows.at(-1).id,confirm:true}});
      const body=await response.json();
      const elapsed=+(performance.now()-started).toFixed(2);
      assert.equal(response.status(),200,JSON.stringify(body.error));
      assert.equal(body.data.acceptedCleaning.srcFaces.id,rows.at(-1).id);
      assert.equal(body.data.cleaning[0].status,"current");
      console.log("APPROVE-HTTP "+JSON.stringify({elapsed,edits:50000,files:10000}));
    } finally { await client.dispose(); }
    const sorted=times.slice(1).sort((a,b)=>a-b);
    console.log("REVIEW-HTTP "+JSON.stringify({first:times[0],p50:(sorted[19]+sorted[20])/2,p95:sorted[37],times}));
  } finally { await server.stop(); }
} else try {
  for(const channel of ["chrome","msedge",undefined]){
    try { browser=await chromium.launch({channel,headless:true}); break; }
    catch(error){if(!channel) throw error;}
  }
  const {port}=await server.start({port:0});
  const origin="http://127.0.0.1:"+port;
  page=await browser.newPage({viewport:{width:1360,height:960}});
  page.setDefaultTimeout(30000);
  const errors=[];
  page.on("pageerror",e=>errors.push(e.message));
  await page.route("**/*",route=>route.request().url().startsWith(origin+"/")?route.continue():route.abort());
  const press=(label,scope=page)=>scope.getByRole("button",{name:label,exact:true}).click();
  await page.goto(origin+"/?lang=zh");
  await press("素材管理",page.locator(".sidebar"));
  const desk=page.locator(".project-desk");
  await press("项目流程",desk);
  const group=desk.getByRole("group",{name:"核对清洗批次"});
  await group.getByText(/全部 50000 条，当前显示 1–30/).waitFor();
  await press("下一页",group);
  await group.getByText(name(30),{exact:true}).waitFor();
  assert.equal(await group.locator("li").count(),30);
  await press("上一页",group);
  await group.getByText(name(0),{exact:true}).waitFor();
  await press("核对清洗批次",group);
  const start=async()=>{
    const response=page.waitForResponse(r=>r.request().method()==="POST" && r.url().endsWith("/api/desk/workflow"));
    await press("确认采用清洗后版本",group);
    const result=await response;
    assert.equal(result.status(),202);
    return (await result.json()).data.id;
  };
  const first=await start();
  await desk.getByText(/已核对 .*10000 个文件/).waitFor();
  await press("取消校验",desk);
  assert.equal((await server.operationManager.wait(first)).status,"cancelled");
  assert.equal((await readState("workflow.json"))?.acceptedCleaning,undefined);
  const recent=page.locator(".background-results-inline");
  await press("训练总览",page.locator(".sidebar"));
  await recent.getByText("已取消，可检查已完成部分 · SRC", { exact: true }).waitFor();
  await recent.getByRole("button",{name:/最近结果/}).click();
  await press("查看并继续",recent);
  await group.getByText(/SRC 待核对/).waitFor();
  await desk.getByText(/本批未匹配当前批准记录/).waitFor();
  assert.equal(await desk.getByRole("button",{name:"确认采用清洗后版本"}).count(),0);
  await press("核对清洗批次",group);
  const second=await start();
  await press("训练总览",page.locator(".sidebar"));
  const success=await server.operationManager.wait(second);
  assert.equal(success.status,"succeeded",JSON.stringify(success.error));
  await recent.getByText(/处理完成.*SRC/).waitFor();
  await press("查看结果",recent);
  await desk.getByText(/本批已核对/).waitFor();
  await desk.locator("details[open] > summary").filter({hasText:"SRC 清洗记录"}).waitFor();
  await group.waitFor({state:"hidden"});
  assert.equal((await readState("workflow.json")).acceptedCleaning.srcFaces.id,rows.at(-1).id);
  assert.deepEqual(errors,[]);
  console.log("PASS 50000 real history rows, page navigation, progress, cancellation without approval, 10000 files rechecked and approved");
} catch(error) {
  console.error("Review diagnostics",(await page?.locator("body").innerText())?.slice(-1600));
  throw error;
} finally {
  await browser?.close();
  await server.stop();
}
