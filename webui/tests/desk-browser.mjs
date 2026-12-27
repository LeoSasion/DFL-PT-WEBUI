import { chromium } from "playwright";
import { spawn, spawnSync } from "node:child_process";
import { randomUUID } from "node:crypto";
import assert from "node:assert/strict";
import path from "node:path";
import { mkdir, realpath, copyFile, readFile } from "node:fs/promises";
import { PATHS } from "../server/paths.mjs";
import { RuntimeServer } from "../server/app-server.mjs";

const tmp = process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(tmp), /^dflsn-webui-tests-/);
assert.equal(await realpath(PATHS.workspaceRoot), await realpath(path.join(tmp,"repo","workspace")));
const guide = process.env.DFL_GUIDE;
await mkdir(guide, {recursive:true});
const server = new RuntimeServer();
const address = await server.start({port:0});
const origin = "http://127.0.0.1:"+address.port;
let browser;
try {
  if (!process.env.DFL_DESK_ONLY) {
    const status = await new Promise(resolve => spawn(process.execPath, ["--test","tests/browser-e2e.mjs"],
      {stdio:"inherit",env:{...process.env,DFL_WEBUI_ORIGIN:origin,DFL_E2E_MUTATING:"0"}}).on("exit",resolve));
    if (status !== 0) process.exitCode = 1;
  }
  for (const mask of [false,true]) {
    const args = ["-v","error","-f","lavfi","-i",mask ? "color=gray:s=320x180:r=25" : "testsrc2=s=320x180:r=25"];
    if (!mask) args.push("-f","lavfi","-i","sine=frequency=440");
    const result = spawnSync(PATHS.ffmpeg, [...args,"-t","1","-c:v","libx264","-pix_fmt","yuv420p",
      path.join(PATHS.workspaceRoot,mask ? "result_mask.mp4" : "result.mp4")],{encoding:"utf8"});
    assert.equal(result.status,0,result.stderr);
  }
  for (const side of ["src","dst"]) await copyFile(path.join(PATHS.workspaceRoot,"result.mp4"),
    path.join(PATHS.workspaceRoot,"data_"+side+".mp4"));
  for (const channel of [undefined,"chrome","msedge"]) {
    try { browser = await chromium.launch({ channel,headless:true }); break; }
    catch (error) { if (channel==="msedge") throw error; }
  }
  const page = await browser.newPage({viewport:{width:1440,height:1100}});
  const errors = [];
  page.on("pageerror", e => {errors.push(e); console.log(e.message);});
  page.on("response", response => { if(response.url().includes("/api/desk/") && response.status()>=400) console.log(response.status(),response.url()); });
  page.setDefaultTimeout(12000);
  const button = name => page.getByRole("button",{name,exact:true});
  const shot = async name => {
    await page.locator(".project-desk").scrollIntoViewIfNeeded();
    await page.screenshot({path:path.join(guide,name+".png"),animations:"disabled",
      style: ".project-header [title*='workspace']{visibility:hidden}"});
  };
  await page.goto(origin + "/?lang=zh");
  await page.locator(".sidebar").getByRole("button",{name:"素材管理",exact:true}).click();
  await page.locator(".project-desk [data-state=unknown]").first().waitFor();
  await button("项目流程").click();
  await button("保存模板").click();
  await button("准备执行").click();
  await button("确认执行").waitFor();
  await shot("workflow");
  await button("空间与恢复").click();
  await page.getByText(/隔离区 ·/).first().waitFor();
  await shot("recovery");
  await button("成片对比与检查").click();
  await button("检查帧数、时长和音轨").click();
  await page.getByText(/25 帧 ·/).first().waitFor();
  await page.getByLabel("成片版本名称").fill("样片 A");
  await page.getByRole("button",{name:/保留视频与遮罩副本/}).click();
  await page.locator("option").filter({hasText:"样片 A"}).first().waitFor({state:"attached"});
  await page.waitForFunction(() => [...document.querySelectorAll(".desk-pair video")].every(video => video.readyState>0));
  await shot("delivery");
  await page.locator(".project-desk summary").filter({hasText:"已保留 1 个版本"}).click();
  await button("核对保留副本").click();
  await page.getByText("本地内容已核对",{exact:true}).waitFor({state:"attached"});
  // Kill only the isolated copy helper. Reopen the page to ensure no client
  // state is required to locate and complete the original request.
  const copyId = randomUUID();
  const child = spawnSync(process.execPath,["-e",`(async()=>{
    const {preserveDelivery,currentFiles}=await import('./server/delivery-center.mjs');
    await preserveDelivery({extension:'mp4',requestId:process.argv[1],label:'中断样片'},
      {captured:await currentFiles('mp4'),report:({stage,detail})=>{
        if(stage==='复制成片与遮罩' && detail==='result_mask.mp4') process.exit(74);
      }});
  })()`,copyId],{encoding:"utf8",timeout:20_000});
  assert.equal(child.status,74,child.stderr);
  await page.reload();
  await page.locator(".sidebar").getByRole("button",{name:"素材管理",exact:true}).click();
  await button("成片对比与检查").click();
  await page.getByText(/已核对 1\/2 件/).first().waitFor();
  await button("核对来源并继续保留").click();
  await page.locator("option").filter({hasText:"中断样片"}).first().waitFor({state:"attached"});
  await button("核对来源并继续保留").waitFor({state:"detached"});
  for (const name of ["result.mp4","result_mask.mp4"]) {
    assert.deepEqual(await readFile(path.join(PATHS.runtimeRoot,"deliveries",copyId,name)),
      await readFile(path.join(PATHS.workspaceRoot,name)));
  }
  console.log("Verified a saved pair and resumed an interrupted copy after reload under its original ID");
  await page.setViewportSize({width:1000,height:760});
  assert.equal(await page.locator(".project-desk").evaluate(el => el.scrollWidth <= el.clientWidth+2),true);
  const source = path.join(PATHS.workspaceRoot,"data_src","aligned");
  for (let i=3;i<60;i++) await copyFile(path.join(source,"000000_0.jpg"),path.join(source,String(i).padStart(6,"0")+"_0.jpg"));
  const decodePage = () => page.evaluate(async () => {
    const start = performance.now();
    const response = await fetch("/api/assets/src/aligned?offset=0&limit=60");
    const {data} = await response.json();
    const grid = document.createElement("div");
    grid.style.cssText = "position:fixed;inset:0;background:black;z-index:9999;display:grid;grid-template-columns:repeat(10,1fr)";
    document.body.append(grid);
    await Promise.all(data.items.map(row => {
      const image = new Image(); image.src = row.thumbnail; grid.append(image); return image.decode();
    }));
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    const count = grid.children.length;
    grid.remove();
    return { count, ms: Math.round(performance.now()-start) };
  });
  const cold = await decodePage(), warm = await decodePage();
  assert.equal(cold.count,60); assert.equal(warm.count,60);
  console.log("60 thumb fetch, decode and two animation frames (ms)",{cold:cold.ms,warm:warm.ms});
  assert.deepEqual(errors,[]);
  // Exercise real fixed PTY commands, isolated FFmpeg, persistence and chained dispatch.
  const api = async (route,body) => {
    const res = await page.request.fetch(origin + "/api/" + route, {
      method:body ? "POST":"GET",headers:{Origin:origin, "X-DFL-Project":PATHS.activeProject.id,
        "X-DFL-Instance":server.instanceId},data:body
    });
    const json = await res.json();
    assert.equal(json.ok,true,JSON.stringify(json.error)); return json.data;
  };
  const run = async payload => api("desk/workflow",{...payload,projectId:"default"});
  const before = await api("desk/workflow");
  const saved = await run({action:"save",revision:before.revision,recipe:{name:"合成测试素材拆帧",
    steps:[{id:"src.extract_frames"},{id:"dst.extract_frames"}]}});
  let state = await run({action:"start",revision:saved.revision,name:saved.templates[0].name,confirm:true});
  const until = Date.now()+60000;
  while (["launching","running","checking"].includes(state.run.status) && Date.now()<until) {
    await page.waitForTimeout(500);
    state = await api("desk/workflow");
  }
  if (state.run.status !== "complete") console.log(state.run.message, (await api("jobs")).map(j => [j.commandId,j.state,j.error]));
  assert.equal(state.run.status,"complete");
  assert.equal(state.run.index,2);
  const workspace = await api("workspace");
  for (const slot of ["srcFrames","dstFrames"]) {
    assert.equal(workspace.datasets[slot].count,25);
    assert.equal(workspace.lineage[slot].status,"current");
  }
  console.log("Validated chained SRC/DST extraction and origin receipts on two 25-frame videos");
  console.log("Desk browser checked workflow, recovery, delivery, version playback and compact layout");
} catch(error) {
  const page = browser?.contexts()[0]?.pages()[0];
  if (page) { console.log((await page.locator("body").innerText()).slice(-1400)); await page.screenshot({path:path.join(guide,"../../../.validation/desk-failure.png")}); }
  throw error;
} finally { await browser?.close(); await server.stop(); }
