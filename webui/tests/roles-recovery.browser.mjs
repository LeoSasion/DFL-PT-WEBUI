import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import path from "node:path";
import fs from "node:fs/promises";
import { chromium } from "playwright";
import { PATHS } from "../server/paths.mjs";
import { RuntimeServer } from "../server/app-server.mjs";
import { roleDatasetSnapshot } from "../server/asset-manager.mjs";

const root=process.env.DFLSN_ISOLATED_TEST_ROOT;
const ws=PATHS.workspaceRoot;
assert.match(path.basename(root),/^dflsn-webui-tests-/);
assert.equal(await fs.realpath(ws),await fs.realpath(path.join(root,"repo","workspace")));
const dst=await roleDatasetSnapshot("dst"), src=await roleDatasetSnapshot("src");
const server=new RuntimeServer();
const errors=[], writes=[];
let browser,page,first,started=false;
try {
  for (const channel of ["chrome","msedge",undefined]) {
    try { browser=await chromium.launch({channel,headless:true}); break; }
    catch(error) { if(!channel) throw error; }
  }
  first=spawn(process.execPath,["--input-type=module","-e",`
    import { RuntimeServer } from "./server/app-server.mjs";
    const server=new RuntimeServer();
    await server.projectManager.create({id:"synthetic-two",name:"其他合成项目"});
    const {port}=await server.start({port:0});
    process.send({port});
    process.once("message",async()=>{await server.stop();process.exit(0);});
  `],{stdio:["ignore","inherit","inherit","ipc"],windowsHide:true});
  const [{port}]=await Promise.race([once(first,"message"),once(first,"exit").then(()=>{throw Error("test server exited");})]);
  const origin="http://127.0.0.1:"+port;
  const makePage=async()=>{
    const p=await browser.newPage({viewport:{width:1366,height:768}});
    p.setDefaultTimeout(20000);
    p.on("pageerror",e=>errors.push(e.message));
    p.on("request",request=>{
      if(request.method()==="POST" && /\/(assign|restore|quarantine-batch|activate)$/.test(request.url())) writes.push(request.url());
    });
    await p.route("**/*",route=>route.request().url().startsWith(origin+"/") ? route.continue() : route.abort());
    return p;
  };
  const btn=(name,el=page)=>el.getByRole("button",{name,exact:true});
  const openRoles=async p=>{
    await p.goto(origin+"/?lang=zh");
    await btn("SRC 数据",p.locator(".sidebar")).click();
    await btn("选择人物",p).click();
    await p.locator(".role-workbench").waitFor();
  };
  page=await makePage();
  await openRoles(page);
  const role=page.locator(".role-workbench"), dialog=page.getByRole("dialog");
  await btn("分析角色",role).click();
  await role.getByLabel("角色名称").fill("合成角色");
  await role.getByLabel("分配用途").selectOption("dst");
  await btn("选择整组",role).first().click();
  await role.getByText(/人物复核草稿已暂存/).waitFor();
  await btn("打开项目菜单").click();
  await btn("切换",dialog).click();
  await dialog.getByText(/当前项目还有未保存/).waitFor();
  assert.ok(await btn("确认切换",dialog).isDisabled());
  await dialog.getByRole("checkbox").check();
  assert.ok(await btn("确认切换",dialog).isEnabled());
  await btn("返回项目管理",dialog).click();
  await page.goto("about:blank");
  const exited=once(first,"exit");
  first.send("stop");
  assert.equal((await exited)[0],0);
  await server.start({port});started=true;
  // Interrupt installation and its automatic rollback before the completed-undo scenario.
  const {checkPendingRole}=await import("./pending-review.browser.mjs");
  const pending=await browser.newPage({viewport:{width:1360,height:900}});
  await pending.route("**/*",r=>r.request().url().startsWith(origin+"/")?r.continue():r.abort());
  await pending.goto(origin+"/?lang=zh");
  await btn("素材管理",pending.locator(".sidebar")).click();
  await btn("空间与恢复",pending).click();
  await checkPendingRole({page:pending,press:(name,el)=>btn(name,el).click()});
  await pending.close();
  console.log("interrupted role assignment and failed rollback recovered from two windows");
  await openRoles(page);
  assert.equal(await btn("复核并分配",role).count(),0);
  await btn("恢复复核草稿",role).click();
  assert.equal(await role.getByLabel("角色名称").inputValue(),"合成角色");
  assert.equal(await role.getByLabel("分配用途").inputValue(),"dst");
  assert.equal(await btn("选择整组",role).first().getAttribute("aria-pressed"),"true");
  assert.deepEqual(writes,[]);
  console.log("project switch acknowledgement and opt-in tab draft after a full service process restart passed");

  await btn("复核并分配",role).click();
  // A confirmed busy-file rollback is safe to preview again, never to
  // resubmit automatically. Keep the operator's selection and name.
  await page.route("**/api/tools/assets/src/roles/assign", route=>route.fulfill({
    status:409,json:{ok:false,error:{code:"ROLE_MEDIA_BUSY",message:"素材文件仍被占用，请关闭正在读取它的程序，重新核对后再试。"}},
  }),{times:1});
  await btn("确认分配",dialog).click();
  await dialog.waitFor({state:"hidden"});
  await role.getByText(/素材文件仍被占用/).first().waitFor();
  assert.deepEqual(await roleDatasetSnapshot("dst"),dst);
  assert.equal(await role.getByLabel("角色名称").inputValue(),"合成角色");
  const fresh=page.waitForResponse(res=>res.url().endsWith("/roles/preview"));
  await btn("重新核对分配范围",role).click();
  assert.equal((await fresh).status(),200);
  await dialog.waitFor();
  assert.equal(writes.length,1);
  await btn("确认分配",dialog).click();
  await btn("恢复此次分配",role).click();
  await dialog.getByText(/将恢复/).waitFor();
  const output=path.join(ws,"result_mask.nut");
  await fs.writeFile(output,"late output",{flag:"wx"});
  const conflict=page.waitForResponse(res=>res.url().endsWith("/restore")&&res.request().method()==="POST");
  await btn("确认恢复",dialog).click();
  assert.equal((await conflict).status(),409);
  await dialog.waitFor({state:"hidden"});
  assert.equal(await fs.readFile(output,"utf8"),"late output");
  await btn("恢复此次分配",role).click();
  await dialog.getByText(/result_mask\.nut/).waitFor();
  const second=await makePage();
  await openRoles(second);
  await second.getByText(/角色分配恢复历史/).click();
  await btn("恢复",second.locator(".role-assignment-history")).first().click();
  await second.getByRole("dialog").getByText(/result_mask\.nut/).waitFor();
  let appliedResponse;
  await page.route("**/api/roles/assignments/*/restore",async route=>{
    appliedResponse=await route.fetch();
    await route.abort();
  },{times:1});
  // Concurrent refreshes used to leave FFprobe holding the restored video
  // open on Windows. Also lose the response to the one actual write.
  let refreshDone=false;
  const polling = (async () => {
    const results = [];
    for (let n=0; n<16 && !refreshDone; n++) {
      const response = await second.request.get(origin+"/api/workspace").catch(()=>null);
      if (!response) return [...results,"no response"];
      const {data,error} = await response.json();
      results.push(error?.code ?? [response.status(),data.datasets.dstFaces.count,data.materials.dst?.name]);
    }
    return results;
  })();
  try {
    await btn("确认恢复",dialog).click();
    await role.getByText(/操作结果需要重新读取/).first().waitFor();
  } finally {
    refreshDone=true;
  }
  const views=await polling;
  assert.ok(views.length && views.every(([status,count,video])=>
    status===200 && count>0 && video==="data_dst.mp4"), JSON.stringify(views));
  const {data:applied,error:issue}=await appliedResponse.json();
  assert.equal(appliedResponse.status(),200,JSON.stringify(issue));
  assert.ok(await btn("恢复此次分配",role).isDisabled());
  const replay=second.waitForResponse(res=>res.url().endsWith("/restore")&&res.request().method()==="POST");
  await btn("确认恢复",second.getByRole("dialog")).click();
  const prior=(await (await replay).json()).data;
  assert.ok(prior.alreadyRestored);
  assert.equal(prior.undoToken,applied.undoToken);
  assert.deepEqual(writes.map(url=>url.split("/").at(-1)),["assign","assign","restore","restore","restore"]);
  assert.deepEqual(await roleDatasetSnapshot("dst"),dst);
  assert.deepEqual(await roleDatasetSnapshot("src"),src);
  assert.equal(await fs.readFile(path.join(ws,".webui","role-assignments",prior.undoToken,"previous","result_mask.nut"),"utf8"),"late output");
  console.log("stale undo 409, lost successful response and two-window receipt replay passed");
  await second.close();

  await openRoles(page);
  await btn("分析角色",role).click();
  await btn("选择整组",role).first().click();
  await role.getByText(/人物复核草稿已暂存/).waitFor();
  const dir=path.join(ws,"data_src","aligned");
  await fs.copyFile(path.join(dir,src.names[0]),path.join(dir,"000003_0.jpg"));
  await openRoles(page);
  await btn("恢复复核草稿",role).click();
  await role.getByText(/不能恢复/).waitFor();
  assert.equal(await btn("复核并分配",role).count(),0);
  assert.equal(writes.length,5);
  console.log("stale draft did not submit or reuse a selection");

  for(let start=4;start<=501;start+=16) await Promise.all(Array.from({length:Math.min(16,502-start)},(_,j)=>
    fs.writeFile(path.join(dir,String(start+j).padStart(6,"0")+"_0.jpg"),"invalid",{flag:"wx"})));
  await page.goto(origin+"/?lang=zh#/similarity/src");
  const panel=page.locator(".similarity-workbench");
  await panel.getByText(/1–500 \/ 502/).waitFor();
  await btn("标记本批已复核",panel).click();
  await panel.getByText("本批已检查",{exact:true}).waitFor();
  await btn("下一未复核批",panel).click();
  await panel.getByText(/501–502 \/ 502/).waitFor();
  assert.ok(await btn("下一未复核批",panel).isDisabled());
  await btn("上一批",panel).click();
  await panel.getByText(/1–500 \/ 502/).waitFor();
  await panel.getByLabel("分析模式").selectOption("paired");
  await panel.getByText(/1–250 .*251–500/).waitFor();
  await btn("下一未复核批",panel).click();
  await panel.getByText(/1–250 .*501–502/).waitFor();
  await panel.getByLabel("分析模式").selectOption("batch");
  await btn("选中非代表图",panel).first().click();
  await btn("清空待处理选择",panel).waitFor();
  for (const control of [panel.getByLabel("相似阈值"),panel.getByLabel("分析模式"),btn("下一批",panel),btn("重新分析",panel),btn("刷新分析")])
    assert.ok(await control.isDisabled(),await control.evaluate(el=>el.outerHTML.slice(0,250)));
  await btn("清空待处理选择",panel).click();
  assert.ok(await panel.getByLabel("相似阈值").isEnabled());
  await btn("选中非代表图",panel).first().click();
  await btn("移入可恢复隔离区",panel).click();
  await btn("确认隔离",dialog).click();
  await panel.getByText(/上次已隔离/).waitFor();
  await panel.getByText("本批未检查",{exact:true}).waitFor();
  assert.equal(writes.length,6);
  assert.deepEqual(errors,[]);
  console.log("502-file real similarity windows, pending safeguards, quarantine receipt and progress reset passed");
} catch(error) {
  console.error(errors,writes,(await page?.locator("body").innerText())?.slice(-1700));
  throw error;
} finally {
  await browser?.close();
  if(first && first.exitCode===null)first.kill();
  if(started)await server.stop();
}
