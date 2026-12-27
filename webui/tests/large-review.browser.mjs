import assert from "node:assert/strict";
import path from "node:path";
import { readFile, realpath, writeFile } from "node:fs/promises";
import { chromium } from "playwright";
import { RuntimeServer } from "../server/app-server.mjs";
import { PATHS } from "../server/paths.mjs";
import { roleDatasetSnapshot } from "../server/asset-manager.mjs";

const root = process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(root),/^dflsn-webui-tests-/);
assert.equal(await realpath(PATHS.workspaceRoot),await realpath(path.join(root,"repo","workspace")));
const directory = path.join(PATHS.workspaceRoot,"data_src","aligned");
const sample = await readFile(path.join(directory,"000000_0.jpg"));
const stem = n => String(n).padStart(6,"0");
const file = n => stem(n)+"_0.jpg";
for (let start=3;start<2002;start+=16) {
  await Promise.all(Array.from({length:Math.min(16,2002-start)},async (_,i)=>{
    const n=start+i;
    const copy=Buffer.from(sample);
    copy.write(stem(n),copy.indexOf("000000.png"));
    await writeFile(path.join(directory,file(n)), n===2001 ? "invalid" : copy,{flag:"wx"});
  }));
}
const server=new RuntimeServer();
const errors=[];
let browser,page;
try {
  for (const channel of ["chrome","msedge",undefined]) {
    try {browser=await chromium.launch({channel,headless:true});break;}
    catch(e){if(!channel) throw e;}
  }
  const {port}=await server.start({port:0});
  const origin="http://127.0.0.1:"+port;
  const open=async hash=>{
    page=await browser.newPage({viewport:{width:1366,height:768}});
    page.on("pageerror",err=>errors.push(err.message));
    page.setDefaultTimeout(15000);
    await page.route("**/*",route=>route.request().url().startsWith(origin+"/")?route.continue():route.abort());
    await page.goto(origin+"/?lang=zh"+hash);
  };
  const button=(name,scope=page)=>scope.getByRole("button",{name,exact:true});
  const frames=async()=>{
    await button("工具",page.locator(".sidebar")).click();
    await button("合成复核",page.locator(".tool-lab-tabs")).click();
  };
  await open("#/similarity/dst");
  await button("标记本批已复核").click();
  await button("撤销本批复核标记").waitFor();
  await frames();
  await button("标记问题帧").click();
  await button("取消标记").waitFor();
  await page.close();
  await open("#/similarity/dst");
  await button("撤销本批复核标记").waitFor();
  await page.getByLabel("相似阈值").press("ArrowRight");
  await button("标记本批已复核").waitFor();
  await frames();
  await button("取消标记").waitFor();
  await page.route("**/api/review-progress",route=>route.request().postDataJSON().change ? route.abort() : route.continue());
  await button("取消标记").click();
  await page.getByText(/复核进度未确认/).waitFor();
  await button("重新读取",page.locator(".merge-review-panel")).click();
  await button("取消标记").waitFor();
  await page.close();
  console.log("cross-session similarity + frames, failed write and reload passed");
  await open("");
  await button("SRC 数据",page.locator(".sidebar")).click();
  await button("选择人物").click();
  const role=page.locator(".role-workbench");
  const prior = await roleDatasetSnapshot("src");
  await button("分析角色",role).click();
  const cancel = page.getByRole("button",{name:/取消后台任务.*SRC.*角色分组/});
  await cancel.waitFor();
  const started=performance.now();
  await cancel.click();
  await role.getByText("分析已取消，可重新开始。",{exact:true}).waitFor();
  const endToEndMs=Math.round(performance.now()-started);
  assert.equal(server.operationManager.list().find(op=>op.kind==="roles")?.status,"cancelled");
  assert.ok(!server.jobManager.locks.has("gpu"));
  assert.equal(await role.getByRole("alert").count(),0);
  assert.equal(await role.getByLabel("人物分析范围").count(),0);
  assert.deepEqual(await roleDatasetSnapshot("src"),prior);
  console.log("PASS cancelled role analysis, original inventory intact, click to visible confirmation (ms)",endToEndMs);
  if (process.env.DFL_SCREENSHOTS) await page.screenshot({path:path.join(process.env.DFL_SCREENSHOTS,"role-cancel.png")});
  await button("分析角色",role).click();
  await role.getByLabel("人物分析范围").waitFor({timeout:140000});
  await role.getByLabel("角色名称").fill("合成测试");
  await button("选择整组",role).first().click();
  assert.ok(await button("下一批",role).isDisabled());
  await role.getByText(/本批修改未保存到项目/).waitFor();
  await page.reload();
  await button("SRC 数据",page.locator(".sidebar")).click();
  await button("选择人物").click();
  await button("恢复复核草稿",role).click();
  await button("确认本批保留 2000 张",role).waitFor();
  assert.equal(await role.getByLabel("角色名称").inputValue(),"合成测试");
  assert.ok(await button("下一批",role).isDisabled());
  await button("确认本批保留 2000 张",role).click();
  await button("本批已复核",role).waitFor();
  assert.ok(await button("复核并分配",role).isDisabled());
  await button("下一批",role).click();
  await role.getByRole("button",{name:file(2000),exact:true}).waitFor();
  assert.ok(await button("下一批",role).isDisabled());
  await button("确认本批保留 0 张",role).click();
  await role.getByText(/已复核 2\/2 批/).waitFor();
  for (const [width,height] of [[390,844],[1366,768]]) {
    await page.setViewportSize({width,height});
    const sizes = await role.evaluate(el=>[el.clientWidth,el.scrollWidth,el.querySelector(".similarity-groups").clientHeight]);
    assert.ok(sizes[1]<=sizes[0]+1 && sizes[2]>60,JSON.stringify(sizes));
  }
  await button("复核并分配",role).click();
  await page.getByRole("dialog").getByText(/其他 1 张/).waitFor();
  await button("确认分配",page.getByRole("dialog")).click();
  await role.locator(".role-result").waitFor();
  const final=await roleDatasetSnapshot("src");
  assert.equal(final.names.length,2001);
  assert.ok(final.names.includes(file(2001))&&!final.names.includes(file(2000)));
  assert.deepEqual(errors,[]);
  console.log("2002 role candidate analysis, review, assignment and invalid-file preservation passed");
} catch(e) {
  console.error(errors,(await page?.locator("body").innerText())?.slice(-1600));
  throw e;
} finally {
  await browser?.close();
  await server.stop();
}
