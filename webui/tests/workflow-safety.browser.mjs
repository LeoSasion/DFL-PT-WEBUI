import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";
import { mkdir,readFile,realpath,writeFile } from "node:fs/promises";
import path from "node:path";
import { chromium } from "playwright";
import { PATHS } from "../server/paths.mjs";
import { RuntimeServer } from "../server/app-server.mjs";
import { inspectStorage } from "../server/system-diagnostics.mjs";

const root=process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(root),/^dflsn-webui-tests-/);
assert.equal(await realpath(PATHS.workspaceRoot),await realpath(path.join(root,"repo","workspace")));
const file=path.join(PATHS.runtimeRoot,"workflow.json");
const server=new RuntimeServer(),errors=[];
let browser,page,attempts=0;
try {
  const {port}=await server.start({port:0});
  const origin="http://127.0.0.1:"+port;
  for(const channel of ["chrome","msedge",undefined]){
    try {browser=await chromium.launch({channel,headless:true});break;}
    catch(error){if(!channel) throw error;}
  }
  page=await browser.newPage({viewport:{width:1366,height:768}});
  page.setDefaultTimeout(30000);
  page.on("pageerror",e=>errors.push(e.message));
  page.on("console",m=>{
    if(["warning","error"].includes(m.type()) && !m.text().includes("409 (Conflict)"))errors.push(m.text());
  });
  await page.route("**/*",r=>r.request().url().startsWith(origin+"/")?r.continue():r.abort());
  const panel=page.locator(".project-desk");
  const button=name=>panel.getByRole("button",{name,exact:true});
  async function open(steps,results){
    const id=randomUUID();
    const record=JSON.stringify({revision:1,templates:[],projectId:"default",run:{
      id,name:"隔离流程",index:results.length,steps,results,status:"review"}});
    await writeFile(file,record);
    await page.goto(origin+"/?lang=zh");
    await page.locator(".release-strip .flow-alert button").click();
    await panel.getByText(id,{exact:true}).waitFor();
    assert.ok(page.url().startsWith(origin+"/") && await page.title());
    return record;
  }
  // Stop before any runner even if the application accidentally admits this job.
  server.jobManager.start=()=>{attempts++;throw new Error("unexpected admission");};
  const proceed="复核后从当前步继续";
  const original=await open([{id:"src.extract_frames"}],[]);
  await button(proceed).click();
  await panel.getByText(/扣除预留后可用/).waitFor();
  let checks=0;
  server.workflow.storage=(root,args)=>inspectStorage(root,{...args,readStatfs:async()=>{
    checks++;return {bsize:1n,blocks:10n**11n,bavail:0n};
  }});
  const response=page.waitForResponse(r=>r.url().endsWith("/api/desk/workflow") && r.request().method()==="POST");
  await button("确认执行").click();
  const blocked=await response;
  assert.equal(blocked.status(),409);
  const detail=await blocked.json();
  assert.equal(detail.error.code,"WORKSPACE_STORAGE_INSUFFICIENT",JSON.stringify(detail));
  assert.equal(checks,1);
  await page.getByText(/可用磁盘空间低于预留值/).first().waitFor();
  assert.equal(await readFile(file,"utf8"),original);
  console.log("PASS space exhausted between confirmation and admission, no cursor or job changes");
  const corrupted=await open(["merge.preview_me","merge.me"].map(id=>({id,parameters:{forceModelName:"synthetic"}})),
    [{id:"merge.preview_me",jobId:"",versions:{dstFrames:"a",dstFaces:"b"}}]);
  await panel.getByText(/小样记录不完整/).waitFor();
  assert.ok(await button(proceed).isDisabled());
  assert.equal(await readFile(file,"utf8"),corrupted);
  assert.equal(attempts,0);
  assert.equal(server.jobManager.list().length,0);
  assert.equal(await page.locator("vite-error-overlay").count(),0);
  assert.deepEqual(errors,[]);
  console.log("PASS empty preview ID blocked in browser, no dispatch");

  // Real job directories and archive endpoints. No merge or training process.
  const seed = async (commandId,state="succeeded")=>{
    const id=randomUUID(), directory=path.join(PATHS.jobsRoot,id);
    const meta={id,commandId,label:commandId,state,sequence:0,submissionId:"flow-"+randomUUID(),
      createdAt:new Date().toISOString(),endedAt:new Date().toISOString(),parameters:{},locks:[],workspaceAccess:[]};
    await mkdir(directory);
    await writeFile(path.join(directory,"metadata.json"),JSON.stringify(meta));
    await server.jobManager.restoreJob({...meta,directory});
    return id;
  };
  const sample=await seed("merge.preview_me");
  const unrelated=await seed("merge.preview_me");
  const archive="/api/jobs/archive-completed";
  const preview=async()=> (await (await page.request.get(origin+archive)).json()).data;
  const stale=await preview();
  assert.ok(stale.jobIds.includes(sample));
  const steps=["merge.preview_me","merge.me"].map(id=>({id,parameters:{forceModelName:"synthetic"}}));
  const flow={revision:2,templates:[],run:{id:randomUUID(),name:"复核保护",steps,results:[],
    index:0,status:"running",jobId:sample}};
  server.workflow.storage=inspectStorage;
  server.workflow.active=flow.run.id;
  const stamp=await server.workflow.stamp();
  await server.workflow.advance(flow,stamp);
  assert.equal(flow.run.status,"review");
  assert.equal(flow.run.jobId,null);
  assert.deepEqual((await preview()).jobIds,[unrelated]);
  const obsolete=await page.request.post(origin+archive,{data:stale,headers:{
    Origin:origin,"X-DFL-Project":PATHS.activeProject.id,"X-DFL-Instance":server.instanceId}});
  assert.equal((await obsolete.json()).error.code,"ARCHIVE_STALE");
  // A failed full merge needs both the current attempt and its preview for retry.
  const failed=await seed("merge.me","failed");
  Object.assign(flow.run,{status:"failed",jobId:failed});
  await server.workflow.write(flow);
  await page.route("**/api/tools/merge-preview/"+sample,route=>route.fulfill({json:{ok:true,data:{
    jobId:sample,status:"complete",preview:{frameStart:1},items:[{name:"000001.png"}],completeCount:1
  }}}));
  await page.reload();
  if (!await page.locator(".workspace-manager").isVisible())
    await page.locator(".sidebar").getByRole("button",{name:"素材管理",exact:true}).click();
  await page.locator(".workspace-archive-row button").click();
  const dialog=page.locator(".workspace-action-dialog");
  await dialog.locator("summary").click();
  await dialog.getByText(unrelated,{exact:true}).waitFor();
  for (const id of [sample,failed]) assert.equal(await dialog.getByText(id,{exact:true}).count(),0);
  const posted=page.waitForResponse(r=>r.request().method()==="POST" && r.url().endsWith(archive));
  await dialog.getByText("确认操作").click();
  assert.equal((await (await posted).json()).data.archived,1);
  assert.deepEqual(server.jobManager.list().map(job=>job.id).sort(),[sample,failed].sort());
  let resumed;
  server.jobManager.start=(id,options)=>{
    resumed=[id,options.parameters.previewJobId];
    throw Object.assign(new Error("fixture: stop before launch"),{status:409});
  };
  await dialog.waitFor({state:"hidden"});
  await button("项目流程").click();
  const confirmFlow=async action=>{
    await button(action).click();
    const response=page.waitForResponse(r=>r.request().method()==="POST" && r.url().endsWith("/api/desk/workflow"));
    await button("确认执行").click();
    const reply=await response;
    assert.equal(reply.status(),200,await reply.text());
  };
  await confirmFlow("已复核小样，继续正式合成");
  assert.deepEqual(resumed,["merge.me",sample]);
  await confirmFlow("结束流程");
  assert.deepEqual((await preview()).jobIds.sort(),[sample,failed].sort());
  assert.deepEqual(errors,[]);
  console.log("PASS sample protected during review, stale preview rejected, failed merge retried with original ID, ended flow released");
} catch(error){
  console.error(errors,(await page?.locator("body").innerText())?.slice(-1100));throw error;
} finally{
  await browser?.close();await server.stop();
}
