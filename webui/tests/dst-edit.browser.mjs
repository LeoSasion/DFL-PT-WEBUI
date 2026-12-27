import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile, realpath } from "node:fs/promises";
import path from "node:path";
import { PATHS } from "../server/paths.mjs";
import { projectStamp, saveState } from "../server/lineage.mjs";
import { captureMergeSource, defaultFaces } from "../server/merge-source.mjs";

export async function checkDstEdit({browser,origin}) {
  const tmp = process.env.DFLSN_ISOLATED_TEST_ROOT;
  assert.match(path.basename(tmp), /^dflsn-webui-tests-/);
  assert.equal(await realpath(PATHS.workspaceRoot),await realpath(path.join(tmp,"repo","workspace")));
  // Bind the existing generated frames, geometric faces and mask images to
  // synthetic jobs. No model or merge process is needed for this UI check.
  const stamp = await projectStamp();
  const { source } = await captureMergeSource(defaultFaces);
  for (const [key,inputs] of Object.entries({
    srcFrames:["srcVideo"], dstFrames:["dstVideo"], srcFaces:["srcFrames"], dstFaces:["dstFrames"],
    merged:["dstFrames","dstFaces"],
  })) {
    assert.ok(stamp[key] && inputs.every(name => stamp[name]),key);
    await saveState("origin-"+key+".json",{ jobId:"fixture-"+key,version:stamp[key],
      inputs:Object.fromEntries(inputs.map(name=>[name,stamp[name]])), ...(key==="merged" && {faceset:source}) });
  }
  const page = await browser.newPage({viewport:{width:1440,height:960},locale:"zh-CN"});
  const errors = [];
  const name = "000000_0.jpg";
  const imageHash = async side => createHash("sha256").update(
    await readFile(path.join(PATHS.workspaceRoot,"data_"+side,"aligned",name))).digest("hex");
  const originalSrc = await imageHash("src"), originalDst = await imageHash("dst");
  const workspace = page.locator(".sidebar").getByRole("button",{name:"素材管理",exact:true});
  const status = (label,value) => page.locator('.project-desk span[data-state="'+value+'"]').filter({hasText:label});
  const inventory = r => r.url()===origin+"/api/workspace" && r.request().method()==="GET";
  try {
    page.on("pageerror",error=>errors.push(error.message));
    page.setDefaultTimeout(20000);
    await page.route("**/*",route=>route.request().url().startsWith(origin+"/") ? route.continue() : route.abort());
    const initial = page.waitForResponse(inventory);
    await page.goto(origin+"/?lang=zh");
    const before = (await (await initial).json()).data;
    assert.equal(before.root,PATHS.workspaceRoot);
    for (const key of ["srcFrames","dstFrames","srcFaces","dstFaces","merged"])
      assert.equal(before.lineage[key].status,"current",key);
    await workspace.click();
    await status("合成与遮罩 · 最新","current").waitFor();
    await page.locator(".sidebar button").filter({hasText:"DST 数据"}).first().click();
    await page.locator(".asset-thumbnail").filter({hasText:name}).click();
    await page.getByRole("toolbar",{name:"素材操作"}).getByRole("button",{name:"XSeg 编辑",exact:true}).click();
    const canvas = page.locator('.annotation-canvas[aria-disabled=false][aria-label*="'+name+'"]');
    await canvas.waitFor();
    await canvas.evaluate(svg=>{
      const rect=svg.getBoundingClientRect();
      for (const [x,y] of [[.25,.23],[.8,.25],[.78,.81],[.2,.8]]) {
        svg.dispatchEvent(new PointerEvent("pointerdown",{bubbles:true,button:0,
          clientX:rect.left+x*rect.width,clientY:rect.top+y*rect.height}));
      }
    });
    await page.locator('[title="闭合当前多边形"]').click();
    await canvas.locator("polygon").waitFor();
    const reply=page.waitForResponse(r=>r.request().method()==="PUT" &&
      r.url()===origin+"/api/assets/dst/aligned/"+name+"/annotation");
    await page.keyboard.press("Control+s");
    const saved=await reply;
    assert.equal(saved.status(),200);
    // Leave as soon as the verified edit is reflected in the thumbnail.
    // Do not wait for the editor's coalesced inventory timer or issue a GET manually.
    await page.waitForFunction(()=>document.querySelector(".asset-thumbnail.is-active small")
      ?.textContent.includes("1 个标注"));
    const refreshed=page.waitForRequest(r=>r.method()==="GET" && r.url()===origin+"/api/workspace");
    await workspace.click();
    const response=await (await refreshed).response();
    assert.ok(response,"workspace request must complete after leaving the DST editor");
    assert.equal(response.status(),200);
    const after=(await response.json()).data;
    const { data:edit }=await saved.json();
    assert.equal(edit.cleaning.verified,true);
    assert.equal(edit.revision,await imageHash("dst"));
    assert.notEqual(edit.revision,originalDst);
    assert.equal(await imageHash("src"),originalSrc);
    for (const key of ["srcFrames","srcFaces","dstFrames"]) assert.deepEqual(after.lineage[key],before.lineage[key]);
    assert.equal(after.lineage.dstFaces.status,"stale");
    assert.deepEqual(after.lineage.merged,{status:"stale",changed:"dstFaces",jobId:"fixture-merged"});
    await status("合成与遮罩 · 需复查","stale").waitFor();
    await status("DST 人脸 · 需复查","stale").waitFor();
    await status("SRC 人脸 · 最新","current").waitFor();
    assert.deepEqual(errors,[]);
    console.log("PASS immediate navigation after DST XSeg save refreshed /api/workspace, prior merge stale, SRC current");
  } finally { await page.close(); }
}
