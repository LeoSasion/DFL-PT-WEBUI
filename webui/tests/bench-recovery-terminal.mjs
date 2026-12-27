// Compare a real 10,000-job history via the old tab picker and the bounded
// picker. Use only synthetic completed jobs. Never create a runnable task.
import assert from "node:assert/strict";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { chromium } from "playwright";
import { PATHS } from "../server/paths.mjs";
import { RuntimeServer } from "../server/app-server.mjs";
import { seed, id, count } from "./history-fixture.mjs";

const before = process.env.DFL_RECOVERY_BEFORE === "1";
await seed();
for (const i of [count-1, ...Array.from({length:12}, (_,n) => n)]) {
  const at = file => path.join(PATHS.jobsRoot, id(i), file);
  const metadata = JSON.parse(await readFile(at("metadata.json"), "utf8"));
  const events = [
    { type:"terminal.output", payload:{data:"history-item-" + i + "\r\n"} },
    { type:"job.finished", payload:{state:"succeeded",exitCode:0} },
  ];
  if (i===0) events.splice(1, 0, { type:"job.finished" });
  await writeFile(at("metadata.json"), JSON.stringify({...metadata,sequence:events.length}));
  await writeFile(at("events.ndjson"), events.map((e,n) =>
    JSON.stringify({...e,jobId:id(i),sequence:n+1})).join("\n")+"\n");
}
// A second stress case uses four rotated files of ordinary 64 KiB PTY chunks.
const wideId=id(27);
const wideFile=name=>path.join(PATHS.jobsRoot,wideId,name);
const wideJob=JSON.parse(await readFile(wideFile("metadata.json"),"utf8"));
await writeFile(wideFile("metadata.json"),JSON.stringify({...wideJob,sequence:240}));
for (let group=0;group<4;group++) {
  const contents=Array.from({length:60},(_,n)=>JSON.stringify({jobId:wideId,sequence:group*60+n+1,
    type:"terminal.output",payload:{data:"x".repeat(65536)}})).join("\n")+"\n";
  await writeFile(wideFile(group===3 ? "events.ndjson" : "events.00000"+(group+1)+".ndjson"),contents);
}
const runtime = new RuntimeServer();
const rows = [], errors = [], warnings = [];
let browser, page;
try {
  const {port} = await runtime.start({port:0});
  const origin = "http://127.0.0.1:" + port;
  for (const channel of ["chrome","msedge",undefined]) {
    try {
      browser = await chromium.launch({channel,headless:true,args:["--enable-precise-memory-info"]});
      break;
    } catch (error) { if (!channel) throw error; }
  }
  page = await browser.newPage({viewport:{width:1366,height:768}});
  page.setDefaultTimeout(30000);
  page.on("pageerror",error => errors.push(error.message));
  page.on("console",message => {
    if (["error","warning"].includes(message.type())) warnings.push(message.text().slice(0,180));
  });
  await page.route("**/*",route => new URL(route.request().url()).origin === origin ? route.continue() : route.abort());
  const cursors = [];
  page.on("request", request => {
    const url = new URL(request.url());
    if (url.pathname === "/api/jobs/"+id(1)+"/events") cursors.push(url.searchParams.get("after"));
    if (url.pathname === "/api/jobs" && request.method() === "POST") errors.push("unexpected job submission");
  });
  const target = origin+"/?lang=zh";
  await page.goto(target);
  assert.equal(await page.title(),"DFL-PT-WEBUI 管理台");
  const button = (scope,name) => scope.getByRole("button",{name,exact:true});
  const queue = page.getByRole("dialog",{name:"任务队列与恢复"});
  const toolbar = page.locator(".terminal-tabs-actions");
  const tablist = page.locator(".terminal-tab-list");
  await button(page,"任务队列").click();
  await queue.getByRole("button",{name:/载入全部历史/}).click();
  await queue.locator(".queue-filters button span").first().getByText("10000",{exact:true}).waitFor();
  await button(queue,"关闭").click();
  const toggle = page.locator(".console-title-button");
  if (await toggle.getAttribute("aria-expanded") === "false") await toggle.click();
  await page.locator(".xterm-rows").getByText(/history-item-9999/).first().waitFor();
  const cdp = await page.context().newCDPSession(page);
  const settle = () => page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r()))));
  const heap = async () => {
    await cdp.send("HeapProfiler.collectGarbage");
    return +((await page.evaluate(() => performance.memory.usedJSHeapSize))/2**20).toFixed(2);
  };
  for (let n=0; n<3; n++) {
    await settle();
    const initialMiB = await heap();
    const ms = await toolbar.locator(".terminal-tabs-action").first().evaluate(async node => {
      const start = performance.now();
      node.click();
      await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
      return +(performance.now()-start).toFixed(1);
    });
    const tabs = await tablist.getByRole("tab").count();
    const nodes = await page.locator("*").count();
    const expandedMiB = await heap();
    rows.push({ms,tabs,nodes,initialMiB,expandedMiB});
    console.log("History", rows.at(-1));
    if (before && tabs===count) {
      await button(toolbar,"收起历史").evaluate(node => node.click());
    } else {
      assert.ok(tabs<=8);
      await queue.getByText("10000",{exact:true}).first().waitFor();
      if (n===0 && process.env.DFL_SCREENSHOTS) await page.screenshot({path:path.join(process.env.DFL_SCREENSHOTS,"terminal-queue.png")});
      await button(queue,"关闭").click();
    }
  }
  const wide=[];
  for (let trial=0;trial<3;trial++) {
    global.gc();
    const start=performance.now();
    const events=await runtime.jobManager.eventsAfter(wideId);
    const ms=performance.now()-start;
    const bytes=Buffer.byteLength(JSON.stringify(events));
    assert.equal(events.at(-1).sequence,240);
    assert.ok(events.every((e,i)=>e.sequence===241-events.length+i));
    if (!before) assert.ok(bytes<=4*1024*1024);
    wide.push({ms:+ms.toFixed(2),bytes,records:events.length});
  }
  const show = async i => {
    await button(page,"任务队列").click();
    await queue.getByLabel("搜索任务记录").fill(id(i));
    await button(queue.locator("article").filter({hasText:id(i)}),"打开终端").click();
    await queue.waitFor({state:"detached"});
    await settle();
  };
  if (!before) {
    for(const n of [1,2,3,4,5,6,7,8,9,10,11,1]){
      await show(n);
      assert.ok(await tablist.getByRole("tab",{selected:true}).evaluate(node=>{
        const tab=node.getBoundingClientRect(),list=node.closest('[role="tablist"]').getBoundingClientRect();
        return tab.left>=list.left-1 && tab.right<=list.right+1;
      }), "selected historical tab should be visible within the horizontal strip");
      await page.locator(".xterm-rows").getByText("history-item-"+n,{exact:true}).first().waitFor();
    }
    assert.deepEqual(cursors,["0","0"]);
  }
  // Give xterm enough rows for the original output, the damaged record and the final status.
  await page.setViewportSize({width:1440,height:1080});
  const renderFailure=new Promise(resolve => page.on("console",m=>{
    if(m.text().includes("WebUI render failed")) resolve("crashed");
  }));
  await show(0);
  const replay=await Promise.race([renderFailure,
    page.waitForFunction(() => {
      const text=document.querySelector(".xterm-rows")?.textContent ?? "";
      return text.includes("history-item-0") && text.includes("succeeded");
    }).then(()=>"rendered")]);
  if (!before) {
    assert.equal(replay,"rendered");
    const text = await page.locator(".xterm-rows").textContent();
    assert.match(text, /history-item-0.*已跳过不完整的日志记录.*succeeded/s);
    assert.equal(await tablist.getByRole("tab",{selected:true}).count(), 1);
    if(process.env.DFL_SCREENSHOTS) await page.screenshot({path:path.join(process.env.DFL_SCREENSHOTS,"terminal-replay.png")});
    await button(toolbar, "清理已结束").click();
    await page.locator(".terminal-tabs-empty").waitFor();
    await page.reload();
    await page.locator(".queue-trigger").getByText("10000",{exact:true}).waitFor();
    if (await toggle.getAttribute("aria-expanded") === "false") await toggle.click();
    await page.getByText("已隐藏全部已结束会话，任务日志仍保留",{exact:true}).waitFor();
    await page.locator(".terminal-workspace").waitFor({state:"detached"});
    await toolbar.getByRole("button",{name:/恢复/}).click();
    await page.waitForFunction(() => document.querySelector(".xterm-rows")?.textContent.includes("history-item-9999"));
    // Restore an interrupted, read-only job through the normal descriptor
    // loader. No task is submitted and no live identity is involved.
    const broken=id(count);
    const directory=path.join(PATHS.jobsRoot,broken);
    await mkdir(directory);
    await writeFile(path.join(directory,"metadata.json"),"{",{flag:"wx"});
    const log=[
      {jobId:broken,sequence:1,type:"terminal.output",payload:{data:"recovered-marker\r\n"}},
      {jobId:id(0),sequence:2,type:"terminal.output",payload:{data:"foreign-marker"}},
      {jobId:broken,sequence:2,type:"job.finished",payload:{state:"succeeded"}}
    ].map(e=>JSON.stringify(e)).join("\n")+"\n{";
    const file=path.join(directory,"events.ndjson");
    await writeFile(file,log,{flag:"wx"});
    const {loadJobRecord}=await import("../server/job-occupancy.mjs");
    await runtime.jobManager.restoreJob(await loadJobRecord({id:broken,claimed:false}));
    await page.reload();
    await page.locator(".queue-trigger").getByText(String(count+1),{exact:true}).waitFor();
    if (await toggle.getAttribute("aria-expanded") === "false") await toggle.click();
    await show(count);
    const screen=page.locator(".xterm-rows");
    await screen.getByText(/recovered-marker/).first().waitFor();
    await screen.getByText(/已跳过不完整/).first().waitFor();
    assert.doesNotMatch(await screen.textContent(),/foreign-marker|succeeded/);
    assert.equal(await page.getByLabel("CLI 输入",{exact:true}).isDisabled(),true);
    assert.equal(runtime.jobManager.get(broken).state,"orphaned");
    assert.equal(runtime.jobManager.get(broken).exitUnconfirmed,true);
    assert.equal(await readFile(file,"utf8"),log);
    if(process.env.DFL_SCREENSHOTS) await page.screenshot({path:path.join(process.env.DFL_SCREENSHOTS,"terminal-recovery.png")});
    assert.equal(await page.locator("vite-error-overlay").count(),0);
    assert.deepEqual(errors,[]);
    assert.deepEqual(warnings,[]);
  }
  const result={before,rows,wide,replay,errors,warnings,cursors,browser:browser.version()};
  console.log(JSON.stringify(result));
  if(process.env.DFL_RECOVERY_OUTPUT)
    await writeFile(process.env.DFL_RECOVERY_OUTPUT,JSON.stringify(result,null,2),{flag:"wx"});
} catch (error) {
  console.error(errors,warnings,(await page?.locator("body").innerText({timeout:1500}).catch(()=>""))?.slice(-1150));
  throw error;
} finally {
  await browser?.close();
  await runtime.stop();
}
