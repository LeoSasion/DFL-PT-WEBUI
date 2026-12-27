import assert from "node:assert/strict";
import { realpath } from "node:fs/promises";
import path from "node:path";
import { chromium } from "playwright";
import { RuntimeServer } from "../server/app-server.mjs";
import { PATHS } from "../server/paths.mjs";
import { issueRoleWindow } from "../server/review-progress.mjs";
import { roleDatasetSnapshot } from "../server/asset-manager.mjs";

const tmp = process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(tmp), /^dflsn-webui-tests-/);
assert.equal(await realpath(PATHS.workspaceRoot), await realpath(path.join(tmp, "repo", "workspace")));
const server = new RuntimeServer();
let browser, page;
try {
  for (const channel of ["chrome", "msedge", undefined]) {
    try { browser = await chromium.launch({ channel, headless:true }); break; }
    catch (error) { if (!channel) throw error; }
  }
  const {port} = await server.start({port:0});
  const origin = "http://127.0.0.1:" + port;
  page = await browser.newPage({viewport:{width:1360,height:940}});
  page.setDefaultTimeout(10000);
  const errors = [], unexpected = [], assignments = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("console",message=>{
    if(!["warning","error"].includes(message.type()))return;
    const url=message.location().url;
    // This test deliberately delivers one stale selection and drops one POST.
    if(url.endsWith("/roles/assign") && /409|ERR_FAILED/.test(message.text()))return;
    errors.push(message.text()+" "+url);
  });
  const answer = (route, data) => route.fulfill({json:{ok:true,data}});
  const model = { type:"ME", name:"example", format:"me-pytorch", files:["me.pt"], fileCount:1, ready:true };
  const preview = { modelClass:"ME", modelName:model.name, requestedParameters:{mode:"overlay"},
    alignedPath:"data_dst/aligned", frameStart:1, frameCount:1, totalSourceFrames:3 };
  const sample = { id:"test-sample", commandId:"merge.preview_me", category:"merge", state:"succeeded",
    label:"ME", createdAt:new Date().toISOString(), sequence:0, paths:{},
    parameters:{frameStart:1,frameCount:1,forceModelName:model.name} };
  // The sample job has no real process or event stream. Match only its socket.
  await page.routeWebSocket(/\/ws\?jobId=test-sample(?:&|$)/,()=>{});
  let stale = true, showModel = false, changed = false, lost = false;
  await page.route("**/*", async route => {
    const request = route.request(), url = new URL(request.url()), pathname = url.pathname;
    if (url.origin !== origin) return route.abort();
    if (request.method() === "POST" && pathname === "/api/operations" && request.postDataJSON().kind === "roles") {
      // Use a synthetic grouping. The assignment API rechecks real fixture files.
      const {side} = request.postDataJSON();
      const {names,fingerprint} = await roleDatasetSnapshot(side);
      const invalid = stale ? [{name:names[0], reason:"人脸特征不可用"}] : [];
      const members = names.slice(invalid.length).map(name => ({name,score:0.8,imageUrl:"/api/assets/"+side+"/aligned/"+name}));
      const {ticket}=issueRoleWindow({kind:"roles",side,version:fingerprint,total:names.length,threshold:0.5},0,names,{groups:[{members}],invalid});
      return answer(route,{ id:"roles-" + side, status:"succeeded", result:{ticket,fingerprint:stale ? "0".repeat(64) : fingerprint,
        groups:[{id:1,members,memberCount:members.length}], analyzedCount:members.length, total:names.length, invalid, invalidCount:invalid.length} });
    }
    if (request.method() === "POST" && pathname.endsWith("/roles/assign")) {
      assignments.push(request.postDataJSON().targetSide);
      if (lost) return route.abort();
      return route.continue();
    }
    if (request.method() !== "GET") {
      unexpected.push(request.method() + " " + pathname);
      return route.abort();
    }
    if (pathname === "/api/workspace") {
      const {data} = await (await route.fetch()).json();
      // Simulate a project before full merge, with optional metadata only.
      for (const name of ["merged","mergedMask"]) data.datasets[name].count = 0;
      data.readiness.merged = false;
      data.lineage.merged = {status:"empty"};
      if (showModel) { data.models = [model]; data.readiness.me = true; }
      if (changed) { data.lineage.dstFaces = {status:"stale"}; data.readiness.faces = false; }
      return answer(route, data);
    }
    if (pathname === "/api/system/release") {
      const {data} = await (await route.fetch()).json();
      return answer(route, {...data,readiness:{toolsReady:true,trainingReady:true}});
    }
    if (showModel && pathname === "/api/jobs/"+sample.id+"/events") return answer(route,[]);
    if (showModel && pathname === "/api/jobs") return answer(route,[sample]);
    if (pathname === "/api/tools/merge-preview/"+sample.id) return answer(route,
      {jobId:sample.id,status:"complete",preview,items:[{name:"000000.png"}],completeCount:1});
    return route.continue();
  });
  const button = (name,scope = page) => scope.getByRole("button",{name,exact:true});
  const checkWidth = async panel => {
    const initial = page.viewportSize();
    for (const [width,height] of [[1366,768],[390,844]]) {
      await page.setViewportSize({width,height});
      await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
      assert.ok(await panel.evaluate(element => element.scrollWidth <= element.clientWidth + 1),
        "panel overflow at " + width + ": " + panel);
    }
    await page.setViewportSize(initial);
  };
  const navigate = name => button(name,page.locator(".sidebar")).click();
  const role = page.locator(".role-workbench");
  const choose = async name => {
    await button("分析角色",role).click();
    await button("选择整组",role).click();
    await role.getByLabel("角色名称").fill(name);
  };
  const assign = async () => {
    await button("复核并分配",role).click();
    await button("确认分配",page.getByRole("dialog")).click();
  };
  await page.goto(origin+"/?lang=zh");
  await navigate("素材管理");
  await button("选择 SRC 人物",page.locator(".first-use-guide")).click();
  await choose("甲");
  await role.getByText("查看无法分析的图片与原因").click();
  await role.getByText(/人脸特征不可用/).waitFor();
  await checkWidth(role);
  await role.getByLabel("分组严格度").press("ArrowRight");
  await role.getByText(/严格度已调整/).waitFor();
  assert.ok(await button("复核并分配",role).isDisabled());
  await role.getByLabel("分组严格度").press("ArrowLeft");
  await navigate("SRC 数据");
  await button("选择人物").click();
  assert.equal(await role.getByLabel("角色名称").inputValue(),"甲");
  assert.equal(await button("选择整组",role).getAttribute("aria-pressed"),"true");
  await role.getByText(/复核草稿仅在本标签页/).waitFor();
  await assign();
  await role.getByText(/旧选择不能分配/).waitFor();
  assert.ok(await button("复核并分配",role).isDisabled());
  stale = false;
  await button("分析角色",role).click();
  await role.locator('button[aria-pressed="false"]').filter({hasText:"选择整组"}).waitFor();
  await button("选择整组",role).click();
  await assign();
  await button("下一步：选择 DST 人物",role).click();
  assert.equal(await role.getByLabel("角色名称").count(),0);
  await choose("乙");
  await assign();
  await button("下一步：选择训练架构",role).click();
  const chooser = page.getByRole("dialog",{name:"请选择要使用的模型"});
  await chooser.getByText(/tae\.pt/).waitFor();
  for(const type of ["ME:","TAE:"]) {
    await chooser.getByRole("combobox").selectOption(type);
    await button("下一步",chooser).click();
    const configuration=page.locator(".task-wizard");
    await configuration.waitFor();
    assert.ok((await configuration.innerText()).includes(type==="ME:"?"ME":"TAEQI2.1"));
    await button("关闭",configuration).click();
    await button("下一步：选择训练架构",role).click();
  }
  await chooser.getByRole("combobox").selectOption("TAE:");
  assert.ok((await page.title()).trim() && page.url().startsWith(origin+"/"));
  assert.equal(await page.locator("vite-error-overlay").count(),0);
  await checkWidth(chooser);
  if(process.env.DFL_CHOICE_PROOF)await page.screenshot({path:process.env.DFL_CHOICE_PROOF});
  await button("取消",chooser).click();
  await chooser.waitFor({state:"hidden"});
  assert.deepEqual(assignments,["src","src","dst"]);
  // Loss of contact must not make a second assignment available.
  await choose("乙");
  lost = true;
  await assign();
  await button("待核对事项",page.locator(".first-use-guide")).waitFor();
  await button("待核对事项",role).click();
  await page.locator(".pending-review").waitFor();
  assert.equal(assignments.length,4);
  showModel = true;
  await page.reload();
  const app = page.locator(".merge-preview-panel");
  const task = page.locator(".task-wizard");
  for (const from of ["训练总览","质量诊断","素材管理"]) {
    await navigate(from);
    await button("配置或复核合成小样").click();
    await app.waitFor();
  }
  await checkWidth(app);
  await button("配置合成小样",app).click();
  await task.getByText(/最多 20 张/).waitFor();
  await button("关闭",task).click();
  await button("按相同参数配置全片合成",app).click();
  await task.getByText("已采用小样参数").waitFor();
  await button("关闭",task).click();
  await button("直接配置全片",app).click();
  await task.locator(".wizard-merge-guidance").waitFor();
  assert.equal(await task.locator(".wizard-merge-preview-binding").count(),0);
  await button("关闭",task).click();
  changed = true;
  await page.reload();
  for (const from of ["训练总览","质量诊断","模型应用"]) {
    await navigate(from);
    await button("核对 DST 人脸来源").click();
    await page.locator('.project-desk [aria-expanded="true"]').filter({hasText:"项目流程"}).waitFor();
  }
  await page.getByText(/没有可核对的清洗批次/).waitFor();
  await navigate("模型应用");
  const reuse = button("按相同参数配置全片合成",app);
  await reuse.waitFor();
  assert.ok(await reuse.isDisabled());
  preview.alignedPath = "custom/verified";
  await button("刷新",app).click();
  await app.locator(".merge-preview-footer button:enabled").waitFor();
  await button("EN",page.locator(".language-switch")).click();
  await button("Review DST face sources",app).waitFor();
  await checkWidth(app);
  await page.goto(origin+"/?lang=zh");
  await navigate("DST 数据");
  await button("选择人物").click();
  await role.waitFor();
  assert.equal(await role.getByLabel("角色名称").count(),0);
  assert.deepEqual(unexpected,[]);
  assert.deepEqual(errors,[]);
  console.log("PASS role draft, stale selection, per-side assignment, pending review, preview/reuse/full setup, stale DST routes; no task submission");
} catch (error) {
  console.error("Navigation diagnostics",(await page?.locator("body").innerText())?.slice(-1550));
  throw error;
} finally {
  await page?.unrouteAll({behavior:"wait"});
  await browser?.close();
  await server.stop();
}
