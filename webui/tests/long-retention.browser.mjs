// Paired production WebUI measurements, only in the isolated test runner.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { copyFile, readFile, realpath, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { chromium } from "playwright";
import { workspace, versions } from "./delivery-fixture.mjs";
import { RuntimeServer } from "../server/app-server.mjs";
import { listDeliveries } from "../server/delivery-center.mjs";

const fixture = await realpath(process.env.DFL_LONG_FIXTURE);
const size = path.basename(fixture);
assert.ok(["1080p","4k"].includes(size));
assert.equal(path.dirname(path.dirname(fixture)),await realpath(os.tmpdir()));
assert.match(path.basename(path.dirname(fixture)),/^dfl-delivery-samples-[\w-]+$/);
const { proof, sha } = JSON.parse(await readFile(path.join(fixture,"retention-proof.json"),"utf8"));
const native = proof.nativeReceipts !== false;
const pair = ["result.mp4","result_mask.mp4"];
const names = native ? pair.flatMap(file=>[file,file+".media.json"]) : pair;
assert.deepEqual(Object.keys(sha).sort(), names.toSorted());
for (const name of names) await copyFile(path.join(fixture,name),path.join(workspace,name));
const server = new RuntimeServer();
const errors=[], posts=[];
server.jobManager.start=()=>{ errors.push("Unexpected job"); throw Error(errors.at(-1)); };
let browser;
const mib = bytes=>+(bytes/2**20).toFixed(3);
try {
  const {port} = await server.start({port:0});
  const origin="http://127.0.0.1:"+port;
  for (const channel of ["chrome","msedge",undefined]) {
    try { browser=await chromium.launch({channel,headless:true}); break; }
    catch(error) { if (!channel) throw error; }
  }
  const page=await browser.newPage({viewport:{width:1440,height:1000}});
  page.setDefaultTimeout(60000);
  page.on("pageerror",error=>errors.push(error.message));
  page.on("request",request=>{
    if (request.method()==="POST" && request.url().endsWith("/api/desk/preserve"))
      posts.push(request.postDataJSON().requestId);
  });
  const cdp=await page.context().newCDPSession(page);
  await page.goto(origin+"/?lang=zh");
  const button=(scope,name)=>scope.getByRole("button",{name,exact:true});
  await button(page.locator(".sidebar"),"素材管理").click();
  const desk=page.locator(".project-desk");
  await button(desk,"成片对比与检查").click();
  await desk.getByLabel("当前成片",{exact:true}).selectOption("mp4");
  const summary=desk.locator("summary").filter({hasText:/已保留 1 个版本/});
  const save=desk.getByRole("button",{name:/保留视频与遮罩副本/});
  await desk.getByLabel("成片版本名称").fill(size+" long");
  await save.click({trial:true});
  await page.waitForFunction(()=>[...document.querySelectorAll(".desk-pair video")].filter(v=>v.readyState>=1).length===2);
  await save.evaluate(button=>{
    button.addEventListener("click",()=>{
      const start=performance.now(), root=button.closest(".project-desk");
      const observer=new MutationObserver(()=>{
        if (!Array.from(root.querySelectorAll("summary")).some(el=>el.innerText.includes("已保留 1 个版本"))) return;
        window.retentionMs=performance.now()-start;
        observer.disconnect();
      });
      observer.observe(root,{childList:true,subtree:true,characterData:true});
    },{once:true,capture:true});
  });
  await cdp.send("HeapProfiler.collectGarbage");
  const heap=async()=>mib((await cdp.send("Runtime.getHeapUsage")).usedSize);
  const jsStart=await heap();
  global.gc();
  const initial=process.memoryUsage();
  let peak=initial.rss, buffers=initial.arrayBuffers, jsPeak=jsStart, sampling;
  function sample() {
    const memory=process.memoryUsage();
    peak=Math.max(peak,memory.rss);
    buffers=Math.max(buffers,memory.arrayBuffers);
  }
  const nodeTimer=setInterval(sample,5);
  const browserTimer=setInterval(()=>{
    if (!sampling) sampling=heap().then(m=>{jsPeak=Math.max(jsPeak,m);}).finally(()=>{sampling=null;});
  },50);
  try {
    await save.click();
    await page.waitForFunction(()=>window.retentionMs>0);
  } finally {
    clearInterval(nodeTimer);
    clearInterval(browserTimer);
    await sampling;
    sample();
  }
  await summary.waitFor();
  assert.equal(posts.length,1);
  const op=server.operationManager.list().find(row=>row.resultTarget?.requestId===posts[0]);
  assert.equal(op.status,"succeeded");
  const [saved,...others]=await listDeliveries();
  assert.equal(others.length,0);
  assert.equal(saved.id,posts[0]);
  assert.equal(saved.status,"ready");
  const metrics={uiMs:Math.round(await page.evaluate(()=>window.retentionMs)),
    serviceMs:Date.parse(op.finishedAt)-Date.parse(op.createdAt),bytes:saved.bytes,
    nodeBaseMiB:mib(initial.rss),nodePeakMiB:mib(peak),nodeGrowthMiB:mib(peak-initial.rss),
    buffersMiB:mib(buffers),jsStartMiB:jsStart,jsPeakMiB:jsPeak};
  console.log(size,JSON.stringify(metrics));
  await summary.click();
  await button(desk,"核对保留副本").click();
  await desk.getByText("本地内容已核对",{exact:true}).first().waitFor();
  await desk.getByText(native ? "批次与角色已核对" : "缺少批次证明",{exact:true}).first().waitFor();
  const [checked]=await listDeliveries();
  assert.equal(checked.batchVerified,native);
  assert.equal(checked.integrity,"verified");
  await button(desk,"预览副本与遮罩").click();
  await page.waitForFunction(id=>[...document.querySelectorAll(".desk-pair video")]
    .filter(v=>v.currentSrc.includes(id) && v.readyState>=1).length===2,saved.id);
  const middle=proof.seconds/2;
  await desk.locator(".desk-pair video").evaluateAll((players,t)=>players.forEach(v=>{v.currentTime=t;}),middle);
  await page.waitForFunction(({t,size})=>[...document.querySelectorAll(".desk-pair video")].filter(v=>
    v.readyState>=2 && !v.seeking && Math.abs(v.currentTime-t)<0.06 && v.videoWidth+"x"+v.videoHeight===size
    && Math.abs(v.duration-2*t)<0.1).length===2,{t:middle,size:proof.size});
  // Independent byte checks outside the timed interval, including unchanged originals.
  for (const name of names) for (const dir of [workspace,path.join(versions,saved.id)]) {
    const digest=createHash("sha256");
    for await (const chunk of createReadStream(path.join(dir,name))) digest.update(chunk);
    assert.equal(digest.digest("hex"),sha[name]);
  }
  assert.deepEqual(errors,[]);
  assert.equal(posts.length,1);
  await writeFile(process.env.DFL_LONG_RESULT,JSON.stringify({size,metrics,version:browser.version(),
    before:process.env.DFL_RECOVERY_BEFORE==="1",posts:posts.length,verified:checked.integrity,
    seekSeconds:middle,hashesMatched:names.length,originalsUnchanged:true}),{flag:"wx"});
  console.log("PASS retained, verified, played and compared");
} catch (error) {
  console.error(errors,server.operationManager.list().map(op=>[op.status,op.error]));
  throw error;
} finally {
  await browser?.close();
  await server.stop();
}
