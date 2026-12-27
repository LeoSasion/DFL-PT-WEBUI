// Run against an isolated production build. Only completed synthetic jobs are allowed.
import assert from "node:assert/strict";
import { writeFile } from "node:fs/promises";
import { chromium } from "playwright";
import { RuntimeServer } from "../server/app-server.mjs";
import { seed, count, id } from "./history-fixture.mjs";

const runtime = new RuntimeServer();
const errors = [];
runtime.jobManager.start = () => { errors.push("Unexpected job"); throw Error(errors.at(-1)); };
const metrics = {};
const round = n => +n.toFixed(2);
let browser;
try {
  await seed();
  const { port } = await runtime.start({port:0});
  for (const channel of ["chrome","msedge",undefined]) {
    try { browser = await chromium.launch({channel,headless:true}); break; }
    catch (err) { if (!channel) throw err; }
  }
  const page = await browser.newPage({viewport:{width:1366,height:768}});
  const origin = "http://127.0.0.1:"+port;
  page.on("pageerror",e=>errors.push(e.message));
  page.on("request",r=>{
    if (r.method()==="POST" && r.url().startsWith(origin+"/api/jobs")) errors.push("Submitted job");
  });
  const cdp = await page.context().newCDPSession(page);
  await cdp.send("Performance.enable");
  const snapshot = async () => Object.fromEntries((await cdp.send("Performance.getMetrics")).metrics.map(m=>[m.name,m.value]));
  const heap = async key => {
    await cdp.send("HeapProfiler.collectGarbage");
    const stats = await snapshot();
    metrics[key+"MiB"]=round(stats.JSHeapUsedSize/2**20);
    metrics[key+"Nodes"]=stats.Nodes;
  };
  const settle = () => page.evaluate(()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done()))));
  const button = (el,name)=>el.getByRole("button",{name,exact:true});
  await page.goto(origin+"/?lang=zh");
  await page.locator(".queue-trigger b").filter({hasText:String(count)}).waitFor();
  await button(page,"任务队列").click();
  const queue=page.getByRole("dialog",{name:"任务队列与恢复"});
  await queue.getByRole("button",{name:/载入全部历史/}).click();
  const status = (index,total=count) => page.waitForFunction(([i,n,key])=>{
    const root=document.querySelector(".queue-dialog");
    return root.querySelector(".queue-results[aria-busy=false]") &&
      root.querySelector("footer [role=status]").textContent===(i*10+1)+"–"+Math.min(n,i*10+10)+" / "+n &&
      root.querySelector("article small")?.textContent.endsWith(key);
  }, [index,total,id(total-1-index*10)]);
  await status(0);
  const search=queue.getByLabel("搜索任务记录");
  await search.fill(id(0));
  await status(0,1);
  await search.fill("");
  await status(0);
  await settle();
  await heap("cleared");
  const next=button(queue,"下一页");
  const samples=[];
  for (let batch=0;batch<=10;batch++) {
    const start=await snapshot();
    const t=performance.now();
    for (let i=1;i<=12;i++) {
      await next.evaluate(el=>el.click());
      await status(batch*12+i);
    }
    await settle();
    const ms=round(performance.now()-t);
    const end=await snapshot();
    if (!batch) { metrics.first12Ms=ms; continue; }
    samples.push({ms,cpuMs:round(1000*(end.TaskDuration-start.TaskDuration)),
      heapMiB:round(end.JSHeapUsedSize/2**20),nodes:end.Nodes});
  }
  for(const key of ["ms","cpuMs"]) metrics[key]=round(samples.reduce((total,r)=>total+r[key],0));
  metrics.peakMiB=Math.max(...samples.map(s=>s.heapMiB));
  metrics.peakNodes=Math.max(...samples.map(s=>s.nodes));
  await heap("paged");
  // Second pass stays in the page. Time synchronous DOM updates and forced first-row layout only.
  const clicks=await page.evaluate(async()=>{
    const root=document.querySelector(".queue-dialog");
    const next=root.querySelector("button[aria-label='下一页']");
    const samples=[];
    for(let i=133;i<=252;i++) {
      await new Promise(requestAnimationFrame);
      const t=performance.now();
      next.click();
      await Promise.resolve();
      const row=root.querySelector("article");
      const h=row.getBoundingClientRect().height;
      samples.push(performance.now()-t);
      if (!h || !row.querySelector("small").textContent.endsWith(String(9999-i*10).padStart(12,"0")))
        throw new Error("Wrong task at "+i);
    }
    return samples.sort((a,b)=>a-b);
  });
  metrics.layoutMedianMs=round((clicks[59]+clicks[60])/2);
  metrics.layoutP95Ms=round(clicks[113]);
  await status(252);
  await heap("sustained");
  await button(queue,"关闭").click();
  await settle();
  await heap("closed");
  assert.deepEqual(errors,[]);
  const report={before:process.env.DFL_RECOVERY_BEFORE==="1",browser:browser.version(),count,metrics,samples};
  await writeFile(process.env.DFL_RECOVERY_OUTPUT,JSON.stringify(report,null,2));
  console.log("PASS",metrics);
} finally {
  await browser?.close();
  await runtime.stop();
}
