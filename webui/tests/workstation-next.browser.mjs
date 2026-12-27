import { chromium } from "playwright";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import { PATHS } from "../server/paths.mjs";
import { RuntimeServer } from "../server/app-server.mjs";
import { rollbackDelivery, listDeliveries } from "../server/delivery-center.mjs";
import { seed, id } from "./history-fixture.mjs";

const workspace=PATHS.workspaceRoot;
const at=name=>path.join(workspace,name);
const evidence=process.env.DFL_NEXT_EVIDENCE;
const sha=data=>createHash("sha256").update(data).digest("hex");
const videos=["result.nut","result_mask.nut","result.mp4","result_mask.mp4"];
const original=new Map();
async function publish(){
  const sequenceSha256="c".repeat(64);
  for (const [index,name] of videos.entries()) {
    const mask=index%2===1;
    const result=spawnSync(PATHS.ffmpeg,["-v","error","-nostdin","-n","-f","lavfi","-i",
      mask?"color=gray:s=320x180:r=25":"testsrc2=s=320x180:r=25",
      ...(!mask?["-f","lavfi","-i","sine=frequency=440","-c:a","aac"]:[]),
      "-t","1","-pix_fmt","yuv420p","-c:v",index<2?"ffv1":"libx264",at(name)],{encoding:"utf8",windowsHide:true});
    assert.equal(result.status,0,result.stderr);
    const video=await fs.readFile(at(name)), digest=sha(video);
    original.set(name,video);
    const proof=Buffer.from(JSON.stringify({
      delivery:{schemaVersion:2,id:"a".repeat(32),mode:"quality",videos,sequenceSha256,referenceSha256:"d".repeat(64)},
      deliveryMember:{name,role:mask?"mask":"video",sha256:digest},
      sequenceVerification:{sequenceSha256},verification:{outputSha256:digest}}));
    original.set(name+".media.json",proof);
    await fs.writeFile(at(name+".media.json"),proof,{flag:"wx"});
  }
  // Kill the child directly after the first replacement in the real Python commit.
  const result=spawnSync(PATHS.python,["-B","-c",`
from core import video_delivery as v
import sys,os
root=v.Path(sys.argv[1])
stage=root / "synthetic-publication"
stage.mkdir()
names=v._members('quality')
for name in names: (stage/name).write_bytes(b"new-" + name.encode())
replace=os.replace
def cut(src,dst):
    replace(src,dst)
    if dst==root/names[0]: os._exit(76)
os.replace=cut
v._commit(root,stage,'quality','b'*32,v._inventory(root,names),v._inventory(stage,names))
`,workspace],{cwd:PATHS.dflRoot,encoding:"utf8",windowsHide:true});
  assert.equal(result.status,76,result.stderr);
  await fs.rename(at("data_dst.mp4"),path.join(process.env.DFLSN_ISOLATED_TEST_ROOT,"dst-held.mp4"));
  const plan=await rollbackDelivery({action:"preview"});
  assert.deepEqual(plan.restore,["result.nut"]);
  await assert.rejects(rollbackDelivery({action:"rollback",confirm:true,...plan,revision:"0".repeat(64)}));
  await fs.writeFile(at("result.nut"),"externally edited");
  await assert.rejects(rollbackDelivery({action:"rollback",confirm:true,...plan}));
  assert.equal(await fs.readFile(at("result.nut"),"utf8"),"externally edited");
  await fs.writeFile(at("result.nut"),"new-result.nut");
  return plan;
}
await seed();
const plan=await publish();
const server=new RuntimeServer(), {port}=await server.start({port:0});
const origin="http://127.0.0.1:"+port;
let browser,page;
const errors=[], warnings=[];
try {
  for(const channel of [undefined,"chrome","msedge"]){
    try {browser=await chromium.launch({channel,headless:true});break;}
    catch(e){if(channel==="msedge") throw e;}
  }
  page=await browser.newPage({viewport:{width:1440,height:1000}});
  page.setDefaultTimeout(16000);
  await page.route("**/*",r=>new URL(r.request().url()).origin===origin?r.continue():r.abort());
  page.on("pageerror",e=>errors.push(e.message));
  page.on("console",msg=>{if(["error","warning"].includes(msg.type()))warnings.push(msg.text().slice(0,170));});
  const button=name=>page.getByRole("button",{name,exact:true});
  const nav=name=>page.locator(".sidebar").getByRole("button",{name,exact:true}).click();
  const shot=async name=>{
    if(!evidence)return;
    await fs.mkdir(evidence,{recursive:true});
    await page.screenshot({path:path.join(evidence,name+".png"),animations:"disabled"});
  };
  const address=origin+"/?lang=zh";
  const jobs=page.waitForResponse(r=>r.url()===origin+"/api/jobs");
  await page.goto(address);
  assert.equal(page.url(),address);
  assert.match(await page.title(),/DFL-PT-WEBUI/);
  const first=(await (await jobs).json()).data;
  assert.equal(first.total,10000);
  assert.equal(first.jobs.length,120);
  await nav("视频导出");
  await button("仅恢复导出前文件").click();
  const dialog=page.getByRole("group",{name:"核对导出回滚范围"});
  await dialog.getByText(/result.nut/).waitFor();
  await shot("rollback");
  await dialog.getByRole("button",{name:"取消"}).click();
  assert.equal(await fs.readFile(at("result.nut"),"utf8"),"new-result.nut");
  await button("仅恢复导出前文件").click();
  await button("确认恢复导出前文件").click();
  await page.locator(".export-view section.workflow-guidance.output-warning").waitFor({state:"detached"});
  const replay=await rollbackDelivery({...plan,action:"rollback",confirm:true});
  assert.ok(replay.recovered);
  for(const [name,bytes] of original)assert.deepEqual(await fs.readFile(at(name)),bytes);
  console.log("PASS interrupted Python export, missing DST, reject stale and outside changes, cancel, recover, replay, 8 byte checks");
  await nav("素材管理");
  await button("成片对比与检查").click();
  await page.getByLabel("当前成片",{exact:true}).selectOption("quality");
  await page.getByLabel("成片版本名称").fill("联合交付");
  await page.getByRole("button",{name:/整套保留 8 件/}).click();
  await page.locator(".project-desk summary").filter({hasText:"已保留 1 个版本"}).click();
  await button("核对保留副本").click();
  await page.getByText("本地内容已核对",{exact:true}).waitFor();
  const [copy]=await listDeliveries();
  assert.equal(copy.urls.length,4);
  assert.ok(copy.batchVerified);
  await shot("delivery");
  await button("项目流程").click();
  await button("保存模板").click();
  await button("准备执行").click();
  await page.locator(".workflow-impact").filter({hasText:"data_src/aligned"}).waitFor();
  await shot("impact");
  await page.getByRole("group",{name:"确认流程操作"}).getByRole("button",{name:"取消"}).click();
  assert.equal(server.jobManager.list().length,10000);
  console.log("PASS joint copy, independent verification and template impact without submission");
  await button("任务队列").click();
  const queue=page.getByRole("dialog",{name:"任务队列与恢复"});
  await queue.getByRole("button",{name:/载入全部历史/}).click();
  await queue.getByRole("button",{name:/载入全部历史/}).waitFor({state:"detached"});
  const delta=page.waitForResponse(r=>r.url()===origin+"/api/jobs" && Boolean(r.request().headers()["x-dfl-history-version"]));
  await queue.getByRole("button",{name:"刷新",exact:true}).click();
  const refresh=(await (await delta).json()).data;
  assert.ok(refresh.retained && refresh.total===10000 && refresh.jobs.length===0);
  const pageNumber = queue.getByLabel("任务页码");
  const results = queue.locator(".queue-results");
  const initialViewport = page.viewportSize();
  for (const [width,height] of [[320,640],[390,844],[640,360]]) {
    await page.setViewportSize({width,height});
    await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
    const clipped = await queue.evaluate(root => {
      const elements = root.querySelectorAll(".task-queue,.queue-pager,.queue-results,.queue-filters");
      return [...elements].filter(node => node.scrollWidth > node.clientWidth + 1).map(node => node.className);
    });
    assert.deepEqual(clipped, [], "task queue at " + width + "x" + height);
    assert.ok((await results.boundingBox()).height > 95);
  }
  await page.setViewportSize(initialViewport);
  await pageNumber.fill("1001");
  assert.ok(await queue.getByRole("button", {name:"跳转到指定页"}).isDisabled());
  await pageNumber.press("Escape");
  assert.equal(await pageNumber.inputValue(), "1");
  await results.evaluate(list => { list.scrollTop = list.scrollHeight; });
  await pageNumber.fill("1000");
  await pageNumber.press("Enter");
  await queue.getByText("9991–10000 / 10000", {exact:true}).waitFor();
  assert.equal(await results.evaluate(list => list.scrollTop), 0);
  assert.ok(await queue.getByRole("button", {name:"下一页", exact:true}).isDisabled());
  await queue.locator("article").filter({hasText:id(0)}).waitFor();
  await queue.getByRole("button", {name:"上一页",exact:true}).click();
  assert.equal(await pageNumber.inputValue(), "999");
  const firstOnPage = results.locator("article").first();
  const parameters = firstOnPage.getByRole("button", { name:/任务参数/ });
  await parameters.click();
  await firstOnPage.locator("dd").first().waitFor();
  await queue.getByRole("button", {name:"上一页",exact:true}).click();
  assert.ok((await firstOnPage.innerText()).includes(id(29)));
  assert.equal(await parameters.getAttribute("aria-expanded"),"false");
  await queue.getByRole("button", {name:"下一页",exact:true}).click();
  assert.ok((await firstOnPage.innerText()).includes(id(19)));
  assert.equal(await parameters.getAttribute("aria-expanded"),"false");
  // A programmatic turn must not transfer a focused terminal action.
  const oldAction = await firstOnPage.getByRole("button", {name:"打开终端"}).elementHandle();
  await oldAction.focus();
  await queue.getByRole("button", {name:"下一页",exact:true}).evaluate(el=>el.click());
  await queue.getByText("9991–10000 / 10000", {exact:true}).waitFor();
  assert.equal(await oldAction.evaluate(el=>el.isConnected),false);
  await queue.getByRole("button", {name:/需处理/}).click();
  await queue.locator(".finder-empty").waitFor();
  await queue.getByRole("button", {name:"重置筛选"}).click();
  assert.equal(await pageNumber.inputValue(), "1");
  const search = queue.getByLabel("搜索任务记录");
  const searchTop = (await search.boundingBox()).y;
  const firstRow = await queue.locator("article").first().elementHandle();
  const firstDetail = results.locator("article").first().locator(".queue-settings");
  assert.equal(await results.locator("dd").count(), 0);
  const disclosure = firstDetail.getByRole("button", { name: /任务参数/ });
  assert.equal(await disclosure.getAttribute("aria-expanded"), "false");
  await disclosure.press("Enter");
  await firstDetail.locator("dd").first().waitFor();
  assert.equal(await disclosure.getAttribute("aria-expanded"), "true");
  await disclosure.press("Space");
  assert.equal(await firstDetail.locator("dd").count(), 0);
  assert.equal(await disclosure.getAttribute("aria-expanded"), "false");
  assert.ok(await disclosure.evaluate(button => button === document.activeElement));
  await disclosure.click();
  await firstDetail.locator("dd").first().waitFor();
  // Use the browser composition path. Pinyin is provisional and Escape
  // belongs to the input method until the user has confirmed the characters.
  await search.focus();
  const cdp = await page.context().newCDPSession(page);
  await cdp.send("Input.imeSetComposition", { text:"tiqu", selectionStart:4, selectionEnd:4 });
  await search.evaluate(input => input.dispatchEvent(new KeyboardEvent("keydown",
    { key:"Escape", bubbles:true, cancelable:true, isComposing:true })));
  await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
  assert.ok(await queue.isVisible(), "IME Escape must not dismiss the queue");
  assert.equal(await results.getAttribute("inert"), "");
  assert.ok(await firstRow.evaluate(row => row.isConnected));
  await cdp.send("Input.insertText", {text:"提取"});
  await cdp.detach();
  await queue.locator(".queue-results[aria-busy=false]").waitFor();
  assert.equal(await search.inputValue(), "提取");
  assert.ok(await firstRow.evaluate(row => row.isConnected));
  await search.fill("");
  await search.pressSequentially("src");
  await queue.locator(".queue-results[aria-busy=false]").waitFor();
  assert.ok(await firstRow.evaluate(row => row.isConnected));
  assert.ok(await firstDetail.locator("dd").first().isVisible());
  assert.equal(await disclosure.getAttribute("aria-expanded"), "true");
  await search.fill(id(0));
  assert.equal(await results.getAttribute("aria-busy"), "false");
  assert.equal(await results.locator("dd").count(), 0);
  assert.equal((await search.boundingBox()).y, searchTop);
  await queue.locator("article").filter({hasText:id(0)}).waitFor();
  await queue.getByRole("button",{name:"打开终端"}).click();
  console.log("PASS 10000 history rows, lazy load, oldest job search");
  const marker=path.join(PATHS.runtimeRoot,"edit-intent-src.json");
  await fs.writeFile(marker,"{}",{flag:"wx"});
  await page.reload();
  const pending=page.getByRole("button",{name:/待核对事项/}).first();
  await pending.waitFor();
  await shot("pending");
  await pending.click();
  await page.locator(".pending-review").waitFor();
  await fs.rename(marker,path.join(process.env.DFLSN_ISOLATED_TEST_ROOT,"broken-intent.json"));
  await page.setViewportSize({width:780,height:860});
  await page.reload();
  await page.locator(".sidebar").waitFor({state:"attached"});
  await page.locator(".project-header").waitFor();
  await page.waitForFunction(()=>document.body.innerText.includes("默认项目"));
  await shot("compact");
  assert.equal(await page.locator("vite-error-overlay").count(),0);
  assert.deepEqual(errors,[]);
  assert.deepEqual(warnings.filter(line=>!line.includes("WebGL") && !line.includes("software rendering")),[]);
  console.log("PASS pending review on fresh load, compact shell",address,warnings);
} catch (e) {
  if (page) console.error((await page.locator("body").innerText()).slice(0,1250),errors,warnings.slice(0,8));
  throw e;
} finally {await browser?.close(); await server.stop();}
