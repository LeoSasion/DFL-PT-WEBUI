// One long browser session, five actual service lifetimes across two projects.
// Only the launcher is substituted: after a committed activation we stop the
// old process and boot the next one against the on-disk registry.
import { fork } from "node:child_process";
import { once } from "node:events";
import { writeFile,realpath } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";
import { PATHS } from "../server/paths.mjs";
const root=process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(root),/^dflsn-webui-tests-/);
const id=PATHS.activeProject.id;
assert.ok(["default","alternate"].includes(id));
assert.equal(await realpath(PATHS.workspaceRoot),await realpath(path.join(root,"repo",id==="default"?"workspace":"workspaces/alternate")));
const round=n=>+n.toFixed(2), mib=n=>round(n/2**20);

if (process.send) {
  const {RuntimeServer}=await import("../server/app-server.mjs");
  let peak=0;
  const sample=()=>peak=Math.max(peak,process.memoryUsage.rss());
  const timer=setInterval(sample,25);
  const runtime=new RuntimeServer({onProjectActivation(){}});
  const start=performance.now();
  const {port}=await runtime.start({port:0});
  process.send({id,port,instance:runtime.instanceId,initializeMs:round(performance.now()-start)});
  process.once("message",async()=>{
    sample();await runtime.stop({plannedRestart:true});sample();
    clearInterval(timer);
    process.send({nodePeakMiB:mib(peak)},()=>process.exit(0));
  });
} else {
  const {seed,id:jobId}=await import("./history-fixture.mjs");
  const {projectManager}=await import("../server/project-manager.mjs");
  const {chromium}=await import("playwright");
  await seed();
  await projectManager.create({name:"第二项目",id:"alternate"});
  const rows=[], errors=[], messages=[];
  let browser,child,page;
  try {
    for(const channel of ["chrome","msedge",undefined]){
      try{browser=await chromium.launch({channel,headless:true,args:["--enable-precise-memory-info"]});break;}
      catch(error){if(!channel)throw error;}
    }
    page=await browser.newPage({viewport:{width:1366,height:768}});
    page.setDefaultTimeout(45000);
    page.on("pageerror",err=>errors.push(err.message));
    page.on("console",msg=>{
      if(["warning","error"].includes(msg.type()))messages.push([msg.type(),msg.text()]);
    });
    await page.route("**/*",r=>new URL(r.request().url()).hostname==="127.0.0.1"?r.continue():r.abort());
    if(process.env.DFL_BENCH_PHASE)await writeFile(process.env.DFL_BENCH_PHASE,"1",{flag:"wx"});
    const painted=()=>page.evaluate(async()=>{
      await new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)));
      return performance.memory.usedJSHeapSize;
    });
    // Time the dispatched click through the first painted, usable rows inside
    // the page. Locator polling and the automation connection can take longer
    // than the actual render, particularly when a lazy import is involved.
    const showRows=async (control,total)=>{
      await page.evaluate(count=>{
        // The initial toolbar can be remounted as the first health check
        // finishes. Capture at the window, independent of the button node.
        window.queuePaintMs=null;
        window.addEventListener("click",()=>{
            const start=performance.now();
            const ready=()=>{
              const queue=document.querySelector(".task-queue");
              if(queue?.querySelector(".queue-filters button span")?.textContent===String(count)
                && queue.querySelector(count?".queue-results article":".finder-empty")
                && !queue.querySelector("header button:disabled")){
                requestAnimationFrame(()=>{window.queuePaintMs=performance.now()-start;});
              }else if(performance.now()-start<40000)requestAnimationFrame(ready);
            };
            requestAnimationFrame(ready);
        },{capture:true,once:true});
      },total);
      await control.click();
      await page.waitForFunction(()=>Number.isFinite(window.queuePaintMs),null,{timeout:41000});
      return round(await page.evaluate(()=>window.queuePaintMs));
    };
    let last=performance.now();
    for(let i=0;i<5;i++){
      const boot=performance.now();
      child=fork(fileURLToPath(import.meta.url),[],{windowsHide:true});
      const [info]=await once(child,"message");
      const ready=performance.now();
      assert.equal(info.id,i%2?"alternate":"default");
      await page.goto("http://127.0.0.1:"+info.port+"/?lang=zh");
      const queue=page.getByRole("button",{name:"任务队列",exact:true});
      await queue.waitFor();
      const large=i%2===0;
      const firstQueueMs=await showRows(queue,large?120:0);
      const dialog=page.getByRole("dialog",{name:"任务队列与恢复"});
      const button=name=>dialog.getByRole("button",{name,exact:true});
      const settle=async()=>{
        await dialog.locator(".queue-filters button").first().getByText(i%2?"0":"10000",{exact:true}).waitFor();
        await button("刷新").waitFor();
        return painted();
      };
      const load=dialog.getByRole("button",{name:/载入全部历史.*120\s*\/\s*10000/});
      if(large) {
        await load.waitFor();
        await dialog.locator(".queue-results article").first().waitFor();
      } else await dialog.getByText("还没有任务会话").waitFor();
      const heap=[await painted()];
      let response,loadHistoryMs=0;
      if(large){
        response=page.waitForResponse(res=>res.url().endsWith("/api/jobs") &&
          res.request().headers()["x-dfl-job-window"]==="all");
        loadHistoryMs=await showRows(load,10000);
      }
      heap.push(await settle());
      const opened=performance.now();
      const fullHistoryBytes=large?(await (await response).body()).length:0;
      if(large)assert.ok(fullHistoryBytes>10000);
      assert.equal(await dialog.locator(".queue-results article").count(),large?10:0);
      const row={project:info.id,firstQueueMs,loadHistoryMs,
        fullHistoryBytes,openMs:round(opened-last),activateAndStopMs:round(boot-last),
        bootMs:round(ready-boot),initializeMs:info.initializeMs,queueMs:round(opened-ready),refreshMs:[]};
      for(let k=0;k<8;k++){
        const start=performance.now();
        await button("刷新").click();heap.push(await settle());row.refreshMs.push(round(performance.now()-start));
      }
      row.jsHeapPeakMiB=mib(Math.max(...heap));
      row.jsHeapEndMiB=mib(heap.at(-1));
      if(i===4) {
        const evidence=process.env.DFL_QUEUE_EVIDENCE;
        assert.equal(page.url(),"http://127.0.0.1:"+info.port+"/?lang=zh");
        assert.equal(await page.title(),"DFL-PT-WEBUI 管理台");
        const capture=async label=>{
          assert.equal(await page.locator("vite-error-overlay").count(),0);
          assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+1),false);
          if(evidence)await page.screenshot({path:path.join(evidence,"queue-"+label+".png")});
        };
        await capture("desktop");
        await dialog.getByRole("searchbox",{name:"搜索任务记录"}).fill(jobId(0));
        const oldest=dialog.locator(".queue-results article").filter({hasText:jobId(0)});
        await oldest.waitFor();
        assert.equal(await oldest.locator("strong").innerText(),"提取 SRC 人脸");
        assert.equal(await dialog.locator(".queue-results article").count(),1);
        if(evidence){
          await page.setViewportSize({width:390,height:844});
          await painted();
          await capture("mobile");
          await writeFile(path.join(evidence,"queue-test.json"),JSON.stringify({url:page.url(),title:await page.title(),browser:browser.version(),errors,messages}));
        }
      }
      last=performance.now();
      if(i<4) {
        const result=await page.evaluate(async({id,instance})=>{
          const target=id==="default"?"alternate":"default";
          const res=await fetch("/api/projects/"+target+"/activate",{method:"POST",headers:{
            "X-DFL-Project":id,"X-DFL-Instance":instance,"Content-Type":"application/json"},body:"{}"});
          return res.json();
        },info);
        row.activateMs=round(performance.now()-last);
        assert.equal(result.data?.restartRequired,true,JSON.stringify(result));
      }
      await page.goto("about:blank");
      const done=once(child,"exit");
      child.send("stop");
      Object.assign(row,(await once(child,"message"))[0]);
      assert.equal((await done)[0],0);
      child=null;rows.push(row);console.log(row);
    }
    assert.deepEqual(errors,[]);
    await writeFile(process.env.DFL_RECOVERY_OUTPUT,JSON.stringify({before:process.env.DFL_RECOVERY_BEFORE==="1",browser:browser.version(),rows},null,2));
  }catch(error){
    console.error(errors,(await page?.locator("body").innerText().catch(()=>""))?.slice(-900));throw error;
  }finally{
    if(child && child.exitCode==null)child.kill();
    await browser?.close();
  }
}
