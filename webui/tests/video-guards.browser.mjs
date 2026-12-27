import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFile, realpath, readdir, rename, writeFile } from "node:fs/promises";
import { randomUUID } from "node:crypto";
import path from "node:path";
import { chromium } from "playwright";
import { RuntimeServer } from "../server/app-server.mjs";
import { PATHS } from "../server/paths.mjs";
import { listDeliveries } from "../server/delivery-center.mjs";

const tmp = process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(tmp),/^dflsn-webui-tests-/);
assert.equal(await realpath(PATHS.workspaceRoot),await realpath(path.join(tmp,"repo","workspace")));
const source = path.join(PATHS.workspaceRoot,"data_src.mp4");
const upload = path.join(tmp,"upload.mp4");
for (const [file,pattern] of [[source,"color=red"],[path.join(PATHS.workspaceRoot,"data_dst.mp4"),"testsrc2=size=512x512"],[upload,"color=blue"]]) {
  execFileSync(PATHS.ffmpeg,["-nostdin","-v","error","-y","-f","lavfi","-i",pattern+":rate=10",
    "-frames:v","3","-c:v","libx264","-pix_fmt","yuv420p",file],{windowsHide:true});
}
const dualAudio = process.env.DFL_TEST_DUAL_AUDIO === "1";
if (dualAudio) {
  // The first track matches all three frames. Only the second ends early.
  execFileSync(PATHS.ffmpeg,["-nostdin","-v","error","-y",
    "-f","lavfi","-i","testsrc2=size=512x512:rate=10:duration=0.3",
    "-f","lavfi","-i","anullsrc=r=48000:d=0.3","-f","lavfi","-i","anullsrc=r=48000:d=0.08",
    "-map","0:v","-map","1:a","-map","2:a","-c:v","libx264","-pix_fmt","yuv420p","-c:a","aac",
    path.join(PATHS.workspaceRoot,"data_dst.mp4")],{windowsHide:true});
}
const original = await readFile(source);
// The generated DFL fixture starts at zero. Native reference PTS requires 1..N.
for (const slot of ["","merged","merged_mask"]) {
  const frame = n=>path.join(PATHS.workspaceRoot,"data_dst",slot,String(n).padStart(6,"0")+".png");
  for (const index of [2,1,0]) await rename(frame(index),frame(index+1));
}
const server = new RuntimeServer();
let browser, page;
const deliveryWrites = [];
const deliveryTrace = [];
try {
  const {port} = await server.start({port:0});
  const origin = "http://127.0.0.1:"+port;
  for (const channel of ["chrome","msedge",undefined]) {
    try { browser = await chromium.launch({channel,headless:true}); break; }
    catch (error) { if (!channel) throw error; }
  }
  const errors = [];
  async function open() {
    const tab = await browser.newPage({viewport:{width:1360,height:920}});
    tab.setDefaultTimeout(16000);
    tab.on("pageerror",error=>errors.push(error.message));
    await tab.route("**/*",route=>new URL(route.request().url()).origin === origin ? route.continue() : route.abort());
    await tab.goto(origin+"/?lang=zh");
    await tab.locator(".sidebar").getByRole("button",{name:"素材管理",exact:true}).click();
    await tab.locator(".material-slot").first().waitFor();
    return tab;
  }
  page = await open();
  page.on("request", request => {
    const route = new URL(request.url()).pathname;
    if (request.method() === "POST" && ["/api/desk/check","/api/desk/preserve"].includes(route)) deliveryWrites.push(route);
  });
  const button = (name,scope=page)=>scope.getByRole("button",{name,exact:true});
  const desk = page.locator(".project-desk");
  await button("项目流程",desk).click();
  await button("移除此步",desk).last().click();
  await desk.getByLabel("第1步",{exact:true}).selectOption("encode.quality");
  await desk.getByLabel("模板名称").fill("合成交付测试");
  await button("保存模板",desk).click();
  await button("准备执行",desk).click();
  await button("确认执行",desk).click();
  await desk.getByText("交付待复核",{exact:true}).or(desk.getByText(/合成交付测试 · 失败/)).waitFor({timeout:40000});
  const run = await server.workflow.readRun();
  assert.equal(run.status,"complete");
  assert.equal(run.results[0].delivery.integrity,"review");
  assert.equal(run.results[0].delivery.streams.length,4);
  assert.equal(run.results[0].delivery.batchVerified,true);
  assert.equal(server.operationManager.list().filter(op=>op.resultTarget?.workflowId === run.id).length,1);
  const streams = run.results[0].delivery.streams;
  assert.deepEqual(streams.map(r => r.audioCount),dualAudio ? [2,0,2,0] : [0,0,0,0]);
  console.log("PASS UI -> encode.quality -> four videos and receipts, audio counts", streams.map(r => r.audioCount));
  await button("成片对比与检查",desk).click();
  const format = desk.getByLabel("当前成片",{exact:true});
  const left = desk.getByLabel("左侧版本"), right = desk.getByLabel("右侧版本");
  const assertPair = async ext=>{
    assert.equal(await left.inputValue(),ext+"-0");
    assert.equal(await right.inputValue(),ext+"-1");
    const src = await desk.locator(".desk-pair video").evaluateAll(items=>items.map(video=>new URL(video.src).pathname.split("/").pop()));
    assert.deepEqual(src,["result."+ext,"result_mask."+ext]);
  };
  await format.selectOption("nut");
  await assertPair("nut");
  await format.selectOption("quality");
  await assertPair("mp4");
  await right.selectOption("nut-0");
  await desk.getByText(/自选对比/).waitFor();
  assert.equal(await format.inputValue(),"quality");
  await button("回到当前成片与遮罩",desk).click();
  await assertPair("mp4");
  await button("检查帧数、时长和音轨",desk).click();
  await desk.getByText(/NUT \+ MP4 · 交付待复核/).waitFor();
  if (dualAudio) {
    await desk.getByText(/音视频起点或时长偏差超出容差/).first().waitFor();
    assert.equal(await desk.locator("p").filter({hasText:/2 条音轨/}).count(),2);
    const result=desk.locator("div[role='status']").filter({hasText:/NUT \+ MP4 · 交付待复核/});
    await result.getByText(/第 2 条音轨时长 0\.0/).first().waitFor();
    await page.getByRole("button",{name:/取消后台任务.*检查视频交付/}).waitFor({state:"hidden"});
    if (process.env.DFL_SCREENSHOTS) await result.screenshot({path:path.join(process.env.DFL_SCREENSHOTS,"delivery-dual-audio.png")});
    console.log("PASS browser warns about short second audio track on a real native batch");
  }
  await desk.getByLabel("成片版本名称").fill("联合留存");
  const preserve = desk.getByRole("button",{name:/整套保留 8 件/});
  const fault = process.env.DFL_TEST_DELIVERY_FAULT;
  let injected = 0;
  if (fault === "lost" || fault === "stuckpost") await page.route("**/api/desk/preserve",async route=>{
    const res = await route.fetch();
    assert.ok(res.ok());
    injected++;
    if (fault === "lost") await route.abort();
  },{times:1});
  if (fault === "progress") await page.route("**/api/operations/*",async route=>{
    injected++;
    await route.abort();
  },{times:1});
  if (["stale","stall","versions"].includes(fault)) await page.route("**/api/desk/versions",async route=>{
    injected++;
    if (fault === "stall") return;
    if (fault === "stale") return route.fulfill({json:{ok:true,data:[]}});
    await route.abort();
  },{times:1});
  const timing = process.env.DFL_RETENTION_BENCH === "1";
  if (!timing) {
    const start = performance.now();
    const trace = (request,event) => {
      const url = new URL(request.url());
      if (/^\/api\/(desk\/(preserve|versions)|operations(\/op-[^/]+)?)$/.test(url.pathname))
        deliveryTrace.push([Math.round(performance.now()-start),url.pathname,event]);
    };
    page.on("request",req=>trace(req,req.method()));
    page.on("response",res=>trace(res.request(),res.status()));
    page.on("requestfailed",req=>trace(req,"failed"));
  }
  const cdp = timing && await page.context().newCDPSession(page);
  const heap = async () => {
    await cdp.send("HeapProfiler.collectGarbage");
    return Math.round((await cdp.send("Runtime.getHeapUsage")).usedSize / 10485.76)/100;
  };
  // Locator.waitFor polls at widening intervals. Measure the actual DOM
  // transition independently so a 500 ms poll does not mask a faster receipt.
  if (timing) await preserve.evaluate(button=>{
    button.addEventListener("click",()=>{
      const start = performance.now();
      const desk = button.closest(".project-desk");
      const observer = new MutationObserver(()=>{
        if (![...desk.querySelectorAll("summary")].some(el=>el.innerText.includes("已保留 1 个版本"))) return;
        window.__retentionUiMs = performance.now()-start;
        observer.disconnect();
      });
      observer.observe(desk,{subtree:true,childList:true,characterData:true});
    },{once:true,capture:true});
  });
  const startMiB = timing && await heap();
  let peakMiB = startMiB, sampling = false;
  const sample = timing && setInterval(async () => {
    if (sampling) return;
    sampling = true;
    try {
      const { usedSize } = await cdp.send("Runtime.getHeapUsage");
      peakMiB = Math.max(peakMiB, Math.round(usedSize / 10485.76) / 100);
    } finally { sampling = false; }
  },50);
  const tick = performance.now();
  let retainMs, requestIdSent;
  try {
    const [sent] = await Promise.all([
      page.waitForRequest(r=>r.url().endsWith("/api/desk/preserve") && r.method()==="POST"),
      preserve.click(),
    ]);
    requestIdSent = sent.postDataJSON().requestId;
    await desk.locator("summary").filter({hasText:"已保留 1 个版本"}).waitFor();
  } finally {
    clearInterval(sample);
    retainMs = Math.round(performance.now()-tick);
    if (!timing) console.log("Delivery trace",JSON.stringify(deliveryTrace));
    console.log("retain",fault || "normal","ms",retainMs,"injected",injected,
      "disk",(await listDeliveries()).map(row=>row.status),"writes",deliveryWrites.length);
  }
  if (fault) assert.equal(injected,1);
  if (timing) {
    const uiMs = await page.evaluate(()=>window.__retentionUiMs);
    assert.ok(uiMs>0 && uiMs<=retainMs+2);
    const op = server.operationManager.list().find(row=>row.resultTarget?.requestId===requestIdSent);
    const copyMs = Date.parse(op.finishedAt)-Date.parse(op.createdAt);
    assert.ok(Number.isFinite(copyMs));
    const metrics={uiMs:Math.round(uiMs),copyMs,retainMs,startMiB,peakMiB,endMiB:await heap()};
    await writeFile(process.env.DFL_RECOVERY_OUTPUT,JSON.stringify({before:process.env.DFL_RECOVERY_BEFORE==="1",metrics}));
  }
  assert.deepEqual(deliveryWrites, ["/api/desk/check","/api/desk/preserve"]);
  await page.locator(".background-results-inline > span").filter({hasText:/^处理完成$/}).waitFor();
  const versions = await listDeliveries();
  assert.equal(versions.length,1);
  const [saved] = versions;
  assert.equal(saved.status,"ready");
  assert.equal(saved.id,requestIdSent);
  assert.equal(saved.urls.length,4);
  await right.selectOption(saved.id+"-2");
  await desk.getByText(/自选对比/).waitFor();
  await format.selectOption("mp4");
  await assertPair("mp4");
  console.log("PASS current targets, player synchronization, manual comparison and saved set");
  const other = await open();
  for (const tab of [page,other]) {
    await tab.getByLabel("选择 SRC 视频文件").setInputFiles(upload);
    await button("确认操作",tab).waitFor();
  }
  let lost, posts = 0;
  await page.route("**/api/workspace/import/src*", async route=>{
    posts++;
    // Playwright's intercepted request omits the body of a file-backed XHR.
    const response = await route.fetch({postData:await readFile(upload)});
    lost = await response.json();
    await route.abort();
  });
  await button("确认操作").click();
  await button("刷新并核对结果").waitFor();
  assert.equal(lost.data?.status,"committed",JSON.stringify(lost.error));
  await button("刷新并核对结果").click();
  await page.locator(".workspace-action-dialog").waitFor({state:"hidden"});
  assert.equal(posts,1);
  assert.deepEqual(await readFile(source),await readFile(upload));
  const stale = other.waitForResponse(response=>response.url().includes("/workspace/import/src"));
  await button("确认操作",other).click();
  assert.equal((await stale).status(),409);
  assert.equal((await readdir(path.join(PATHS.archiveRoot,"materials","src"))).length,1);
  await other.close();
  await page.locator(".material-history-trigger").first().click();
  await button("恢复",page.locator(".material-history-drawer")).click();
  const restored = page.waitForResponse(response=>response.url().endsWith("/restore"));
  await button("确认操作").click();
  const result = (await (await restored).json()).data;
  assert.equal(result.status,"committed");
  assert.equal(result.token,lost.data.undoToken);
  assert.deepEqual(await readFile(source),original);
  console.log("PASS lost committed upload response -> lookup, stale second window 409, one archive, byte-exact restore");
  await page.locator(".workspace-action-dialog").waitFor({state:"hidden"});
  const requestId = randomUUID();
  const marker = path.join(PATHS.runtimeRoot,"material-intent-src.json");
  const journal = JSON.stringify({side:"src",projectId:PATHS.activeProject.id,requestId});
  await writeFile(marker,journal,{flag:"wx"});
  await page.reload();
  if (!await page.locator(".workspace-manager").isVisible()) await button("素材管理",page.locator(".sidebar")).click();
  await button("空间与恢复",desk).click();
  const row = desk.locator(".pending-review-row").filter({hasText:requestId});
  await button("查看恢复历史",row).click();
  const restore = button("恢复",page.locator(".material-history-drawer")).first();
  await restore.waitFor();
  assert.ok(await restore.isDisabled());
  assert.equal(await readFile(marker,"utf8"),journal);
  console.log("PASS interrupted video appears in pending review and links to read-only history");
  assert.deepEqual(errors,[]);
} catch (error) {
  console.error("Delivery submissions",deliveryWrites);
  console.log((await page?.locator(".project-desk").innerText().catch(()=>""))?.slice(0,800));
  console.log(server.jobManager.list().map(job=>[job.commandId,job.state,job.error]));
  for (const job of server.jobManager.list()) if (job.state === "failed")
    console.log((await server.jobManager.eventsAfter(job.id)).map(event => event.payload?.text ?? event.payload?.data).join("").slice(-2500));
  throw error;
} finally {
  await browser?.close();
  await server.stop();
}
