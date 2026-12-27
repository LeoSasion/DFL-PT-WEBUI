import assert from "node:assert/strict";
import { mkdir, readFile, realpath, writeFile } from "node:fs/promises";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { chromium } from "playwright";
import { PATHS } from "../server/paths.mjs";
import { RuntimeServer } from "../server/app-server.mjs";

const temp = process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(temp),/^dflsn-webui-tests-/);
assert.equal(await realpath(PATHS.workspaceRoot),await realpath(path.join(temp,"repo","workspace")));
const file = path.join(PATHS.runtimeRoot,"workflow.json");
const id = randomUUID();
const attemptId = "flow-"+randomUUID();
const record = (status,name,projectId="default",flow=id) => JSON.stringify({
  revision:4, projectId, templates:[],
  run:{name,id:flow,status,index:1,results:[{id:"src.extract_frames",jobId:"prev-123",versions:{}}],
    steps:[{id:"src.extract_frames"},{id:"src.extract_faces"}],
    ...(status==="running" && {jobId:"missing-job",attemptId})},
});
let browser,page,server = new RuntimeServer();
const errors = [], writes = [];
try {
  await server.start({port:0});
  const interrupted = record("running","重启核对");
  await writeFile(file,interrupted);
  for (let n=1;n<20;n++) {
    const key = "clip-"+n;
    const row = await server.projectManager.create({name:"片段 "+n,id:key});
    await writeFile(path.join(row.workspaceRoot,".webui","workflow.json"),n===3 ? "{"
      : record("review","复核 "+n,key,randomUUID()));
  }
  await server.stop();
  server = new RuntimeServer();
  const {port} = await server.start({port:0});
  const origin="http://127.0.0.1:"+port;
  const registry = await readFile(PATHS.projectRegistryFile);
  const times=[];
  for(let n=0;n<10;n++) {
    const start=performance.now();
    const list=await server.projectManager.list();
    times.push(performance.now()-start);
    assert.equal(list.projects.length,20);
    assert.equal(list.activeId,"default");
  }
  console.log("PASS 20 projects, list ms", times.map(x=>x.toFixed(1)).join(", "));
  for(const channel of ["chrome","msedge",undefined]) {
    try { browser=await chromium.launch({channel,headless:true}); break; }
    catch(error) { if(!channel) throw error; }
  }
  page=await browser.newPage({viewport:{width:1360,height:900}});
  page.setDefaultTimeout(16000);
  page.on("pageerror",error=>errors.push(error.message));
  await page.route("**/*",route=>{
    const req=route.request();
    if(req.method()!=="GET" && /\/api\/(?:projects|jobs|desk\/workflow)/.test(req.url())) writes.push(req.url());
    return req.url().startsWith(origin+"/") ? route.continue() : route.abort();
  });
  const button=(name,scope=page)=>scope.getByRole("button",{name,exact:true});
  const home=()=>button("训练总览",page.locator(".sidebar")).click();
  const strip=page.locator(".release-strip");
  const alert=strip.locator(".flow-alert button");
  const desk=page.locator(".project-desk");
  const header=page.locator(".workspace-manager-header");
  const scanned=()=>button("刷新",header).waitFor();
  const resume=desk.getByRole("button",{name:"复核后从当前步继续",exact:true,disabled:false});
  const evidence=process.env.DFL_TERMINAL_EVIDENCE;
  await mkdir(evidence,{recursive:true});
  await page.goto(origin+"/?lang=zh");
  await alert.waitFor();
  assert.match(await alert.innerText(),/重启核对.*上次执行中断.*1\/2.*SRC 人脸/);
  assert.ok((await alert.getAttribute("title")).includes(attemptId));
  await strip.screenshot({path:path.join(evidence,"resume-home.png")});
  await alert.click();
  await desk.getByText(id,{exact:true}).waitFor();
  await desk.getByText(attemptId,{exact:true}).waitFor();
  await scanned();
  assert.ok(await button("复核后从当前步继续",desk).isDisabled());
  assert.equal(await readFile(file,"utf8"),interrupted);
  await writeFile(file,record("review","人工复核"));
  await home();
  await alert.filter({hasText:"人工复核"}).waitFor();
  // The workflow and material inventory arrive independently. Even a valid
  // run must stay read-only until the scan on entering the desk completes.
  const scan=Promise.withResolvers();
  await page.route("**/api/workspace",async route=>{
    await scan.promise;
    await route.continue();
  },{times:1});
  try {
    await alert.click();
    await desk.getByText(id,{exact:true}).waitFor();
    await button("扫描中",header).waitFor();
    await desk.getByText("正在扫描工作区，暂不可写入。",{exact:true}).waitFor();
    assert.ok(await button("复核后从当前步继续",desk).isDisabled());
    assert.deepEqual(writes,[]);
  } finally { scan.resolve(); }
  await scanned();
  await resume.waitFor();
  assert.equal(await desk.getByText("正在扫描工作区，暂不可写入。",{exact:true}).count(),0);
  console.log("PASS in-flight inventory blocks resume until refreshed, no writes");
  await writeFile(file,record("failed","失败步骤"));
  await home();
  await alert.filter({hasText:"失败步骤"}).waitFor();
  await writeFile(file,record("review","外部变化","default",randomUUID()));
  await alert.click();
  await desk.getByText(/原流程已变化/).waitFor();
  await scanned();
  assert.ok(await button("复核后从当前步继续",desk).isDisabled());
  const valid=record("review","重读成功");
  const badTemplate=JSON.parse(valid),badDelivery=JSON.parse(valid);
  badTemplate.templates=[null];
  badDelivery.run.results[0].delivery={issues:"broken"};
  for(const damaged of [badTemplate,badDelivery]) {
    await writeFile(file,JSON.stringify(damaged));
    await home();
    await alert.filter({hasText:"流程状态未知"}).waitFor();
    const list=await server.projectManager.list();
    assert.equal(list.projects[0].activity.status,"unknown");
    await alert.click();
    await desk.getByText(/流程记录无法核实/).first().waitFor();
    assert.equal(await button("复核后从当前步继续",desk).count(),0);
    assert.equal(await readFile(file,"utf8"),JSON.stringify(damaged));
    await writeFile(file,valid);
    await button("重新读取",desk).click();
    await desk.getByText(/重读成功/).waitFor();
    // Even a malformed HTTP 200 from an older server must not reach rendering.
    await page.route("**/api/desk/workflow",route=>route.fulfill({json:{ok:true,data:damaged}}),{times:1});
    await button("重新读取",desk).click();
    await desk.getByText(/流程记录无法核实/).first().waitFor();
    assert.ok(await button("复核后从当前步继续",desk).isDisabled());
    await button("重新读取",desk).click();
    await desk.getByText(/流程记录无法核实/).first().waitFor({state:"hidden"});
    await resume.waitFor();
  }
  console.log("PASS null template and malformed delivery rejected on disk and HTTP 200, manual re-read recovered");
  await writeFile(file,"{");
  await home();
  await alert.filter({hasText:"流程状态未知"}).waitFor();
  await button("打开项目菜单").click();
  const panel=page.locator(".project-picker-dialog");
  await panel.getByText(/复核 2 · 等待人工复核 · 已完成 1\/2/).first().waitFor();
  assert.equal(await panel.locator(".project-list article").count(),20);
  assert.equal(await panel.getByText("最近活动未知，请刷新项目",{exact:true}).count(),2);
  await panel.screenshot({path:path.join(evidence,"project-activity.png")});
  await button("关闭项目菜单").click();
  await button("EN").click();
  await alert.filter({hasText:"Workflow status unknown"}).waitFor();
  await button("Open project menu").click();
  await panel.getByText(/Last activity/).first().waitFor();
  assert.deepEqual(await readFile(PATHS.projectRegistryFile),registry);
  assert.equal(await readFile(file,"utf8"),"{");
  assert.equal(server.jobManager.list().length,0);
  assert.deepEqual(writes,[]);
  assert.deepEqual(errors,[]);
  console.log("PASS restart, blocked missing job, return to original ID, stale change, failed read, bilingual list, no writes");
} catch(error) {
  console.error(errors,writes,(await page?.locator("body").innerText())?.slice(0,1250));
  throw error;
} finally {
  await browser?.close();
  await server.stop();
}
