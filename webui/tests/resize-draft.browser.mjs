// Real production client, ConPTY and generated DFLJPGs only.
import assert from "node:assert/strict";
import { mkdir, readFile, readdir, realpath, writeFile } from "node:fs/promises";
import path from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { chromium } from "playwright";
import { PATHS } from "../server/paths.mjs";
import { RuntimeServer } from "../server/app-server.mjs";
import { JobManager } from "../server/job-manager.mjs";
import { createPtyRunner } from "../server/pty-runner.mjs";

const tmp = process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(tmp), /^dflsn-webui-tests-/);
assert.equal(await realpath(PATHS.workspaceRoot), await realpath(path.join(tmp,"repo","workspace")));
const root = path.join(PATHS.workspaceRoot,"data_src","aligned");
const names = (await readdir(root)).filter(n => n.endsWith(".jpg")).sort();
const contents = dir => Promise.all(names.map(name => readFile(path.join(dir,name))));
const original = await contents(root);
const copies = root + "_resized";
await mkdir(copies);
await writeFile(path.join(copies,"previous.jpg"),original[1]);
const manager = new JobManager({ runnerFactory:createPtyRunner });
const server = new RuntimeServer({ jobManager:manager });
const { port } = await server.start({ port:0 });
const origin = "http://127.0.0.1:" + port;
const errors = [];
let page, browser;
try {
  for (const channel of ["chrome","msedge",undefined]) {
    try { browser = await chromium.launch({channel,headless:true}); break; }
    catch (error) { if (!channel) throw error; }
  }
  page = await browser.newPage({ viewport:{width:1360,height:900} });
  page.setDefaultTimeout(20000);
  page.on("pageerror", error => errors.push(error.message));
  page.on("dialog", dialog => dialog.accept());
  let writes = 0;
  await page.route("**/*", route => {
    const req = route.request();
    if (req.method()==="PUT" && req.url().endsWith("/annotation")) writes++;
    return req.url().startsWith(origin+"/") ? route.continue() : route.abort();
  });
  const button = name => page.getByRole("button",{name,exact:true});
  const shot = async (locator,name) => {
    const evidence = process.env.DFL_TERMINAL_EVIDENCE;
    await mkdir(evidence,{recursive:true});
    await locator.screenshot({path:path.join(evidence,name+".png")});
  };
  const open = async () => {
    await page.goto(origin+"/?lang=zh");
    await page.getByText("本地服务在线",{exact:true}).first().waitFor();
  };
  const resize = async replace => {
    const {id} = await manager.start("src.faces_resize", {launchMode:"guided",parameters:{}});
    await open();
    const toggle = page.locator(".console-title-button");
    if ((await toggle.getAttribute("aria-expanded")) === "false") await toggle.click();
    const input = page.locator(".terminal-prompt-row input");
    for (const [prompt,answer] of [["新的图片尺寸","384"],["更改人脸类型","same"]]) {
      await page.locator(".terminal-waiting-input").filter({hasText:prompt}).waitFor();
      await input.fill(answer);
      await input.press("Enter");
    }
    const yes = button("确认归档原件并用本批缩放副本替换原图");
    await yes.waitFor();
    if (replace) await shot(page.locator(".console-dock"),"resize-confirm");
    assert.equal(await input.count(),0);
    assert.equal(manager.get(id).promptInfo.action,"resize_replace");
    await assert.rejects(manager.sendInput(id,"y\r"),/请核对/);
    await assert.rejects(manager.sendInput(id,undefined,{requestId:"old",promptId:-1,answer:true}),/请核对/);
    await (replace ? yes : button("保留原图")).click();
    for (let n=0;n<200 && manager.activeJobs().length;n++) await delay(100);
    assert.equal(manager.get(id).state,"succeeded",manager.get(id).error || manager.get(id).state);
    assert.deepEqual(await readFile(path.join(copies,"previous.jpg")),original[1]);
  };
  await resize(false);
  assert.deepEqual(await contents(root),original);
  await resize(true);
  const batches = (await readdir(copies)).filter(name => name.startsWith("resize-"));
  assert.equal(batches.length,2);
  for (const batch of batches) assert.deepEqual(await contents(path.join(copies,batch)),await contents(root));
  assert.notDeepEqual(await contents(root),original);
  await button("恢复预览").click();
  const preview = page.locator(".media-recovery-preview");
  await preview.waitFor();
  assert.match(await preview.innerText(), /SRC.*缩放替换/);
  await preview.getByText("确认恢复原件",{exact:true}).click();
  await page.getByText("已完成本批恢复。",{exact:true}).waitFor();
  assert.deepEqual(await contents(root),original);
  console.log("PASS ConPTY resize, raw and stale refusal, keep originals, replace and recover all",names.length);

  const canvas = page.locator(".annotation-canvas");
  const review = page.locator(".annotation-review");
  const edit = async () => {
    await page.locator(".sidebar button").filter({hasText:"SRC 数据"}).first().click();
    await page.locator(".asset-thumbnail").filter({hasText:names[0]}).click();
    await button("XSeg 编辑").click();
    await canvas.waitFor();
  };
  const point = async (x,y) => {
    const rect = await canvas.boundingBox();
    await canvas.click({position:{x:x*rect.width,y:y*rect.height}});
  };
  const drafts = () => page.evaluate(() => Object.keys(sessionStorage).filter(k=>k.startsWith("dfl.xseg.v1."))
    .map(k=>JSON.parse(sessionStorage.getItem(k))));
  const reload = async () => {
    await page.reload();
    await page.getByText("本地服务在线",{exact:true}).first().waitFor();
    if (!await page.locator(".dataset-view.is-mask-editor-view").count()) await edit();
    await review.waitFor();
  };
  await open();
  await edit();
  await point(.1,.1); await point(.6,.1); await point(.5,.7);
  await button("闭合").click();
  await page.keyboard.press("w");
  await point(.2,.3); await point(.4,.4);
  const drawing = async () => [await canvas.locator("polygon").getAttribute("points"),
    await canvas.locator("polyline").getAttribute("points"),await canvas.locator("polyline").getAttribute("stroke")];
  const before = await drawing();
  const [record] = await drafts();
  assert.equal(record.projectId,"default");
  assert.equal(record.side,"src");
  assert.equal(record.name,names[0]);
  assert.equal(record.polygonType,"exclude");
  assert.equal(record.draft.length,2);
  assert.match(record.revision,/^[a-f0-9]{64}$/);
  await reload();
  assert.equal(await canvas.locator("polyline").count(),0);
  await button("预览草稿").click();
  assert.deepEqual(await drawing(),before);
  await shot(page.locator(".annotation-editor"),"xseg-draft");
  await button("EN").click();
  await button("Restore draft").waitFor();
  assert.match(await review.innerText(),/Outlines 1 · Open points 2/);
  await shot(page.locator(".annotation-editor"),"xseg-draft-en");
  await button("中文").click();
  await button("恢复草稿").waitFor();
  await page.keyboard.press("Control+s");
  assert.ok(await page.locator(".annotation-save-button").isDisabled());
  await review.getByText("返回",{exact:true}).click();
  await button("预览草稿").click();
  await button("恢复草稿").click();
  assert.deepEqual(await drawing(),before);
  assert.equal(writes,0);
  assert.deepEqual(await contents(root),original);
  await point(.3,.5);
  await button("闭合").click();
  const reply = page.waitForResponse(r=>r.url().endsWith("/annotation") && r.request().method()==="PUT");
  await page.keyboard.press("Control+s");
  assert.equal((await reply).status(),200);
  await page.getByText("本页已暂存",{exact:true}).waitFor({state:"hidden"});
  assert.deepEqual(await drafts(),[]);
  assert.equal(writes,1);
  assert.notDeepEqual((await contents(root))[0],original[0]);
  console.log("PASS same-tab refresh, closed and open outlines, preview, restore and one explicit save");
  await point(.25,.6);
  await page.getByText("本页已暂存",{exact:true}).waitFor();
  await writeFile(path.join(root,names[0]),original[0]);
  await reload();
  assert.match(await review.innerText(),/原图已变/);
  await button("预览草稿").click();
  assert.equal(await button("恢复草稿").count(),0);
  assert.equal(await canvas.locator("image").count(),0);
  await page.keyboard.press("Control+s");
  await page.keyboard.press("Escape");
  await button("丢弃草稿").click();
  assert.deepEqual(await drafts(),[]);
  assert.equal(writes,1);
  assert.deepEqual(await contents(root),original);
  assert.deepEqual(errors,[]);
  console.log("PASS version conflict is preview-only, discard leaves all originals unchanged");
} catch (error) {
  console.error((await page?.locator("body").innerText())?.slice(-1550));
  console.error(errors,manager.activeJobs().map(job=>[job.state,job.latestPrompt]));
  throw error;
} finally {
  await browser?.close();
  for (const job of manager.activeJobs()) await manager.control(job.id,"force-kill").catch(()=>{});
  await server.stop();
}
