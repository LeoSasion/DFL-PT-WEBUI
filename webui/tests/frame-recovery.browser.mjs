import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { randomUUID } from "node:crypto";
import { readFile, realpath, readdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { chromium } from "playwright";
import { RuntimeServer } from "../server/app-server.mjs";
import { PATHS } from "../server/paths.mjs";
import { pendingFrames } from "../server/frame-transaction.mjs";

const tmp = process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(tmp),/^dflsn-webui-tests-/);
assert.equal(await realpath(PATHS.workspaceRoot),await realpath(path.join(tmp,"repo","workspace")));
for (const side of ["src","dst"]) execFileSync(PATHS.ffmpeg,
  ["-nostdin","-v","error","-y","-f","lavfi","-i","testsrc2=size=96x64:rate=10:duration=1","-c:v","libx264",
    path.join(PATHS.workspaceRoot,"data_"+side+".mp4")],{windowsHide:true});
const src = path.join(PATHS.workspaceRoot,"data_src");
const video = path.join(PATHS.workspaceRoot,"data_dst.mp4");
const original = await readFile(video);
const inventory = async()=>Promise.all((await readdir(src)).filter(f=>f.endsWith(".png")).sort().map(f=>readFile(path.join(src,f))));
const frames = await inventory();
const errors = [];
let browser,server,origin;
const start = async()=>{
  server = new RuntimeServer();
  origin = "http://127.0.0.1:"+(await server.start({port:0})).port;
};
const button = (tab,name)=>tab.getByRole("button",{name,exact:true});
async function open(label) {
  const tab = await browser.newPage({viewport:{width:1440,height:980}});
  tab.setDefaultTimeout(20000);
  tab.on("pageerror",error=>errors.push(error.message));
  tab.on("dialog",dialog=>dialog.accept());
  await tab.route("**/*",route=>new URL(route.request().url()).origin===origin ? route.continue() : route.abort());
  await tab.goto(origin+"/?lang=zh");
  await button(tab.locator(".sidebar"),label).click();
  if (label==="工具") {
    const picker = tab.locator(".tool-picker");
    await picker.waitFor({state:"attached"});
    if (await picker.isVisible()) await picker.selectOption("video");
    else await button(tab.locator(".tool-lab-tabs"),"视频时间线").click();
    await button(tab,"添加分段").waitFor();
  }
  return tab;
}
async function submit(tab,label,suffix,status) {
  const wait = tab.waitForResponse(res=>res.url().endsWith(suffix));
  await button(tab,label).click();
  const response = await wait;
  assert.equal(response.status(),status,await response.text());
}
try {
  for (const channel of ["chrome","msedge",undefined]) {
    try { browser = await chromium.launch({channel,headless:true}); break; }
    catch (error) { if (!channel) throw error; }
  }
  await start();
  const a = await open("工具"), b = await open("工具");
  await button(a,"添加分段").click();
  for (let i=0;i<2;i++) await button(b,"添加分段").click();
  await submit(a,"保存分段清单","/segments",200);
  const manifest = path.join(PATHS.runtimeRoot,"video","src-segments.json");
  const saved = await readFile(manifest);
  await submit(b,"保存分段清单","/segments",409);
  await button(b,"放弃草稿并载入最新清单").waitFor();
  assert.equal(await b.locator(".segment-list article").count(),2);
  assert.deepEqual(await readFile(manifest),saved);
  await button(b,"放弃草稿并载入最新清单").click();
  await b.locator(".segment-list article").nth(1).waitFor({state:"detached"});
  await submit(a,"保存分段清单","/segments",200);
  await submit(b,"提取选中分段","/extract-segments",409);
  assert.deepEqual(await inventory(),frames);
  const source = path.join(PATHS.workspaceRoot,"data_src.mp4");
  const before = await readFile(source);
  const changed = Buffer.from(before);
  changed[changed.length-1] ^= 1;
  await writeFile(source,changed);
  await submit(a,"保存分段清单","/segments",409);
  assert.equal(await a.locator(".segment-list article").count(),1);
  await writeFile(source,before);
  console.log("PASS two live windows reject stale save and extraction without dropping draft or modifying frames");
  await button(a,"放弃草稿并载入最新清单").click();
  await button(a,"放弃草稿并载入最新清单").waitFor({state:"hidden"});
  let posts=0,receipt;
  await a.route("**/api/tools/video/src/extract-segments",async route=>{
    posts++;
    receipt = await (await route.fetch()).json();
    await route.abort();
  });
  await button(a,"提取选中分段").click();
  await button(a,"按原编号核对").waitFor({timeout:60000});
  assert.equal(receipt?.data?.frameCount,10,JSON.stringify(receipt?.error));
  await button(a,"按原编号核对").click();
  const archive = a.locator(".segment-archives button").filter({hasText:receipt.data.token});
  await archive.click();
  await archive.waitFor({state:"detached"});
  assert.equal(posts,1);
  assert.deepEqual(await inventory(),frames);
  console.log("PASS dropped extraction response -> original receipt -> byte-exact undo without duplicate submission");
  for (const tab of [a,b]) await tab.close();
  await server.stop();
  server = null;
  function kill(...args) {
    const result = spawnSync(process.execPath,["tests/frame-fault.mjs",...args],{encoding:"utf8",windowsHide:true,timeout:60000});
    assert.ifError(result.error);
    assert.doesNotMatch(result.stderr,/Error/);
    assert.ok(result.signal==="SIGKILL" || result.status===1);
  }
  kill("extract","src","-","unlink",".png","4");
  const [{id}] = await pendingFrames();
  const requestId = randomUUID();
  kill("material","dst",requestId,"unlink",".mp4","1");
  await start();
  const tab = await open("素材管理");
  const desk = tab.locator(".project-desk");
  await button(desk,"空间与恢复").click();
  for (const token of [id,requestId]) {
    const row = desk.locator(".pending-review-row").filter({hasText:token});
    const check = tab.waitForResponse(res=>res.url().endsWith("/"+token));
    await button(row,"按原编号核对").click();
    const proposal = await check;
    assert.equal((await proposal.json()).data?.action,"rolled-back");
    const run = tab.waitForResponse(res=>res.url().endsWith("/"+token) && res.request().method()==="POST");
    await button(row,"确认核对").click();
    const response = await run;
    assert.equal(response.status(),200,await response.text());
    await row.waitFor({state:"detached"});
  }
  assert.deepEqual(await inventory(),frames);
  assert.deepEqual(await readFile(video),original);
  assert.deepEqual(errors,[]);
  console.log("PASS killed extraction and material replacement, fresh server, explicit read-only review then rollback by original id");
} finally {
  await browser?.close();
  await server?.stop();
}
