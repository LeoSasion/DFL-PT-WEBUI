// Only run via run-isolated. Both editors use the real API and the production client.
import assert from "node:assert/strict";
import path from "node:path";
import { mkdir, realpath, readFile, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { chromium } from "playwright";
import { PATHS } from "../server/paths.mjs";
import { RuntimeServer } from "../server/app-server.mjs";

const tmp = process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(tmp), /^dflsn-webui-tests-/);
assert.equal(await realpath(PATHS.workspaceRoot), await realpath(path.join(tmp, "repo", "workspace")));
const evidence = process.env.DFL_INTEGRITY_EVIDENCE;
await mkdir(evidence, { recursive: true });
const name = "000001_0.jpg";
const target = path.join(PATHS.workspaceRoot, "data_src", "aligned", name);
const hash = data => createHash("sha256").update(data).digest("hex");
const before = await readFile(target);
const server = new RuntimeServer();
const { port } = await server.start({port:0});
const origin = "http://127.0.0.1:" + port;
const errors = [];
let browser, page;
const open = async () => {
  const tab = await browser.newPage({ viewport:{width:1440,height:960}, locale:"zh-CN" });
  page = tab;
  tab.setDefaultTimeout(15000);
  tab.on("pageerror", error => errors.push(error.message));
  await tab.route("**/*", route => route.request().url().startsWith(origin) ? route.continue() : route.abort());
  await tab.goto(origin + "/?lang=zh");
  await tab.getByText("本地服务在线", {exact:true}).first().waitFor();
  await tab.locator(".sidebar button").filter({ hasText:"SRC 数据" }).first().click();
  await tab.locator(".asset-thumbnail").filter({ hasText:name }).click();
  await tab.getByRole("toolbar",{name:"素材操作"}).getByRole("button",{name:"XSeg 编辑",exact:true}).click();
  await tab.locator(".asset-thumbnail.is-active").filter({hasText:name}).waitFor();
  await tab.locator(".annotation-canvas").waitFor();
  return tab;
};
const draw = async (tab, points, index, close=true) => {
  const svg = tab.locator(".annotation-canvas");
  await svg.evaluate((node, [count, index]) => {
    const rect = node.getBoundingClientRect();
    const r = .45 - .04 * index;
    for (let i=0; i<count; i++) {
      const a = 2*Math.PI*i/count;
      node.dispatchEvent(new PointerEvent("pointerdown", {
        bubbles:true, button:0,
        clientX:rect.left + rect.width*(.5 + r*Math.cos(a)),
        clientY:rect.top + rect.height*(.5 + r*Math.sin(a)),
      }));
    }
  }, [points,index]);
  if (close) await tab.locator('[title="闭合当前多边形"]').click();
};
const save = async tab => {
  const reply = tab.waitForResponse(r => r.url().endsWith(name+"/annotation") && r.request().method()==="PUT");
  await tab.keyboard.press("Control+s");
  return reply;
};
const shot = (tab,label) => tab.screenshot({path:path.join(evidence,label+".png")});
try {
  for (const channel of ["chrome","msedge",undefined]) {
    try { browser = await chromium.launch({channel, headless:true}); break; }
    catch (err) { if (!channel) throw err; }
  }
  const stale = await open();
  await draw(stale,3,0);
  await draw(stale,3,1,false);
  const draft=stale.locator(".annotation-canvas polyline");
  const polygon=stale.locator(".annotation-canvas polygon");
  const points=await draft.getAttribute("points");
  const closed=await polygon.getAttribute("points");
  for (const lang of ["EN","中文"]) {
    const toggle=stale.locator(".language-switch button").filter({hasText:lang});
    await toggle.click();
    await stale.locator('.language-switch button[aria-pressed=true]').filter({hasText:lang}).waitFor();
    assert.equal(await draft.getAttribute("points"),points);
    assert.equal(await polygon.getAttribute("points"),closed);
  }
  const undo=stale.locator('[title="撤销最后一个点"]');
  await undo.click();
  assert.equal((await draft.getAttribute("points")).split(" ").length,2);
  let prompt="";
  stale.once("dialog",async dialog=>{prompt=dialog.message();await dialog.dismiss();});
  await stale.locator(".sidebar button").filter({hasText:"SRC 数据"}).first().click();
  assert.match(prompt,/尚未写入 JPG/);
  assert.match(prompt,/草稿仅限本标签页/);
  assert.equal(hash(await readFile(target)),hash(before));
  await undo.click(); await undo.click();
  assert.equal(await draft.count(),0);
  assert.equal(await polygon.getAttribute("points"),closed);
  console.log("PASS EN and Chinese preserve closed and open polygons, undo and leave guard");
  const editor = await open();
  for (let n=0;n<6;n++) await draw(editor,512,n);
  const result = await save(editor);
  const reason = await result.text();
  console.log("Oversize response", result.status(), reason.slice(0,260));
  assert.equal(result.status(),422);
  assert.match(reason,/超过 65533 字节上限 \d+ 字节/);
  await editor.locator(".annotation-save-error").waitFor();
  assert.match(await editor.locator(".annotation-save-error").innerText(),/超出上限 \d+ 字节/);
  assert.equal(await editor.locator(".annotation-canvas polygon").count(),6);
  assert.equal(hash(await readFile(target)),hash(before));
  await editor.locator(".progress-hud-card, .toast").first().waitFor({state:"hidden"});
  await shot(editor,"oversize-preserved");
  await editor.locator(".annotation-more-actions summary").click();
  await editor.getByText("移除最后一个多边形",{exact:true}).click();
  if (await editor.locator(".annotation-more-actions[open]").count()) await editor.locator(".annotation-more-actions summary").click();
  let writes=0;
  await editor.route("**/annotation",async route => {
    if (route.request().method()!=="PUT") return route.continue();
    writes++;
    const response = await route.fetch();
    console.log("Response dropped after commit",response.status());
    await route.abort("failed");
  });
  const updatedWorkspace=editor.waitForResponse(r=>r.url().endsWith("/api/workspace") && r.status()===200);
  const receipt = editor.waitForResponse(r=>r.url().includes(name+"/annotation?receipt="));
  await editor.keyboard.press("Control+s");
  const acknowledged = await receipt;
  assert.equal(acknowledged.status(),200);
  const { data: saved } = await acknowledged.json();
  const after = hash(await readFile(target));
  assert.notEqual(after,hash(before));
  assert.equal(saved.revision,after);
  assert.equal(saved.polygonCount,5);
  await updatedWorkspace;
  assert.ok(saved.saved && saved.recovered);
  assert.equal(writes,1);
  page = stale;
  const conflict = await save(stale);
  assert.equal(conflict.status(),409,await conflict.text());
  await stale.locator(".annotation-save-error").waitFor();
  assert.equal(await stale.locator(".annotation-canvas polygon").count(),1);
  await stale.locator(".progress-hud-card, .toast").first().waitFor({state:"hidden"});
  await shot(stale,"stale-draft");
  assert.equal(hash(await readFile(target)),after);
  // Finish the two-window case before the independent reopen/navigation
  // case. The abandoned editor still has an intentionally dirty draft.
  await Promise.all([editor.close(),stale.close()]);
  const reopened = await open();
  assert.equal(await reopened.locator(".annotation-canvas polygon").count(),5);
  await shot(reopened,"reopened");
  const waitForEditor = file => reopened.waitForFunction(file =>
    document.querySelector(".annotation-canvas[aria-disabled=false]")?.getAttribute("aria-label")?.includes(file)
      && !!document.querySelector(".annotation-save-button:enabled"),file);
  for (const count of [4,3]) {
    await reopened.locator(".annotation-more-actions summary").click();
    await reopened.getByText("移除最后一个多边形",{exact:true}).click();
    if (await reopened.locator(".annotation-more-actions[open]").count())
      await reopened.locator(".annotation-more-actions summary").click();
    const response = await save(reopened);
    assert.equal(response.status(),200,await response.text());
    const {data} = await response.json();
    assert.equal(data.revision,hash(await readFile(target)));
    assert.equal(data.polygonCount,count);
    await reopened.waitForFunction(count=>document.querySelector(".asset-thumbnail.is-active small")
      ?.textContent.includes(count+" 个标注"),count);
    await waitForEditor(name);
    await reopened.keyboard.press("ArrowRight");
    await waitForEditor("000002_0.jpg");
    await reopened.keyboard.press("ArrowLeft");
    await waitForEditor(name);
    assert.equal(await reopened.locator(".annotation-canvas polygon").count(),count);
  }
  console.log("PASS repeated saves, immediate keyboard navigation and refreshed revision");
  // Replace the chosen synthetic image with a second ordinary JPG under its
  // original name, between opening the quarantine prompt and confirming it.
  await reopened.locator(".sidebar button").filter({hasText:"SRC 数据"}).first().click();
  // The editor and the dataset share the thumbnail class. Wait for the
  // new dataset generation, its revision and the quarantine control.
  await reopened.locator(".dataset-context-action:enabled").waitFor();
  const thumbnail = reopened.locator(".asset-thumbnail").filter({hasText:name});
  assert.equal(await thumbnail.locator("small").innerText(),"3 个标注");
  await thumbnail.click();
  await reopened.locator(".asset-thumbnail.is-active").filter({hasText:name}).waitFor();
  await reopened.locator(".dataset-context-action").click();
  const dialog = reopened.locator(".face-move-dialog");
  await dialog.locator("img").first().waitFor();
  const replacement = await readFile(path.join(path.dirname(target),"000000_0.jpg"));
  await writeFile(target,replacement);
  const move = reopened.waitForResponse(r=>r.request().method()==="POST" && r.url().endsWith(name+"/quarantine"));
  await dialog.locator(".primary").click();
  const rejected = await move;
  assert.equal(rejected.status(),409,await rejected.text());
  assert.equal(hash(await readFile(target)),hash(replacement));
  console.log("PASS same-name replacement left intact after stale quarantine confirmation");
  assert.deepEqual(errors,[]);
  console.log("PASS oversize, corrected draft, lost response, stale editor, reopen", {originalBytes:before.length, before:hash(before), after, writes});
  const { checkDstEdit } = await import("./dst-edit.browser.mjs");
  await checkDstEdit({browser,origin});
} catch (error) {
  console.error(errors, (await page?.locator("body").innerText())?.slice(-750));
  if(page) await shot(page,"failure").catch(()=>{});
  throw error;
} finally {
  await browser?.close();
  await server.stop();
}
