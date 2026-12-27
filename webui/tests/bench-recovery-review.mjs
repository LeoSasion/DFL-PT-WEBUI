import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import path from "node:path";
import { readFile, writeFile, realpath } from "node:fs/promises";
import { chromium } from "playwright";
import { PATHS } from "../server/paths.mjs";
import { RuntimeServer } from "../server/app-server.mjs";
import { buildAlignedRoleGroups, buildAlignedSimilarityGroups, roleDatasetSnapshot } from "../server/asset-manager.mjs";
import { activeHelperProcesses } from "../server/helper-process.mjs";
import { setTimeout as delay } from "node:timers/promises";

const root=process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(root),/^dflsn-webui-tests-/);
assert.equal(await realpath(PATHS.workspaceRoot),await realpath(path.join(root,"repo","workspace")));
const before=process.env.DFL_RECOVERY_BEFORE==="1";
const drafts=process.argv[1].endsWith("-draft.mjs");
const firstAnalysis=process.argv[1].endsWith("-analysis.mjs");
const cancelAnalysis=process.argv[1].endsWith("-cancel.mjs");
const directory=path.join(PATHS.workspaceRoot,"data_src","aligned");
const sample=await readFile(path.join(directory,"000000_0.jpg"));
const stem=n=>String(n).padStart(6,"0");
let count=3;
async function grow(total) {
  if(firstAnalysis) {
    // Sample an entire window of distinct crops. The other 8,000 entries
    // participate in both whole-dataset scans but never enter this window.
    execFileSync(PATHS.python,["-B","-I","-c",`
import cv2, numpy as np, sys, hashlib
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from DFLIMG import DFLJPG
directory = Path(sys.argv[2])
template = directory / '000000_0.jpg'
source = cv2.imdecode(np.frombuffer(template.read_bytes(),dtype=np.uint8),cv2.IMREAD_COLOR)
data = DFLJPG.load(template).get_dict()
rng = np.random.default_rng(2701)
seen = set()
for i in range(3,2000):
    img = cv2.add(source, rng.integers(0,12,source.shape,dtype=np.uint8))
    if i % 3 == 0:
        img = 255 - img
    if i % 3 == 1:
        img = cv2.rotate(img,cv2.ROTATE_180)
    ok, encoded = cv2.imencode('.jpg',img)
    assert ok
    seen.add(hashlib.sha256(encoded).digest())
    path = directory / f'{i:06d}_0.jpg'
    dfl = DFLJPG.load(path,loader_func=lambda _: encoded.tobytes())
    dfl.set_dict(dict(data))
    dfl.set_source_filename(f'{i:06d}.png')
    with path.open('xb') as f:
        f.write(dfl.dump())
assert len(seen)==1997
`,PATHS.dflRoot,directory],{windowsHide:true,timeout:90000});
    count=2000;
  }
  while(count<total) {
    const files=[];
    for(let i=0;i<16 && count<total;i++,count++){
      const image=Buffer.from(sample);
      image.write(stem(count),image.indexOf("000000.png"));
      files.push(writeFile(path.join(directory,stem(count)+"_0.jpg"),image,{flag:"wx"}));
    }
    await Promise.all(files);
  }
}
const round=v=>+v.toFixed(2), mib=n=>round(n/2**20);
const server=new RuntimeServer(), rows=[], errors=[];
let browser,page,peak=0;
const sampleRss=()=>peak=Math.max(peak,process.memoryUsage.rss());
const timer=setInterval(sampleRss,25);
const button=(scope,name)=>scope.getByRole("button",{name,exact:true});
const settle=()=>page.evaluate(async()=>{
  await new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)));
  return performance.memory.usedJSHeapSize;
});
async function open(origin){
  await page.goto(origin+"/?lang=zh");
  await button(page.locator(".sidebar"),"SRC 数据").click();
  await button(page,"选择人物").click();
  await page.locator(".role-workbench").waitFor();
}
try {
  for(const channel of ["chrome","msedge",undefined]){
    try{browser=await chromium.launch({channel,headless:true,args:["--enable-precise-memory-info"]});break;}
    catch(error){if(!channel)throw error;}
  }
  const {port}=await server.start({port:0});
  const origin="http://127.0.0.1:"+port;
  for(const total of drafts?[1999,2000,2001,10000]:[10000]){
    await grow(total);
    page=await browser.newPage({viewport:{width:1366,height:768}});
    page.setDefaultTimeout(30000);
    page.on("pageerror",e=>errors.push(e.message));
    await page.route("**/*",r=>r.request().url().startsWith(origin+"/")?r.continue():r.abort());
    await open(origin);
    const panel=page.locator(".role-workbench");
    if (cancelAnalysis) {
      const prior=await roleDatasetSnapshot("src");
      const cancel=page.getByRole("button",{name:/取消后台任务.*SRC.*角色分组/});
      await button(panel,"分析角色").click();
      await cancel.waitFor();
      const manager=server.operationManager;
      const id=manager.list().find(op=>op.kind==="roles" && op.status==="running")?.id;
      assert.ok(id);
      // Wait until the real venv helper has started. The separate inventory
      // benchmark cancels before launch and measures a different operation.
      const findHelper=()=>activeHelperProcesses().find(item=>item.label==="DFL 分析" && item.pid);
      const deadline=performance.now()+10000;
      while (!findHelper() && performance.now()<deadline) await delay(10);
      const helper=findHelper();
      assert.ok(helper && server.jobManager.locks.has("gpu"));
      let requested,finished;
      manager.operations.get(id).controller.signal.addEventListener("abort",()=>{
        requested=performance.now();
      },{once:true});
      const complete=manager.wait(id).then(result=>{ finished=performance.now(); return result; });
      const start=performance.now();
      await cancel.click();
      // Check each rendered frame. Locator.waitFor's growing retry delay
      // would add up to half a second to the measured UI response.
      await page.waitForFunction(()=>{
        const status=document.querySelector(".role-workbench .role-recovery.is-cancelled");
        return status?.getClientRects().length && status.textContent.includes("分析已取消，可重新开始。");
      });
      const visible=performance.now();
      assert.equal((await complete).status,"cancelled");
      assert.ok(requested>=start && finished>=requested && visible>=finished);
      assert.ok(!activeHelperProcesses().some(item=>item.id===helper.id));
      assert.ok(!server.jobManager.locks.has("gpu"));
      assert.equal(await panel.getByRole("alert").count(),0);
      assert.deepEqual(await roleDatasetSnapshot("src"),prior);
      rows.push({total,requestMs:round(requested-start),stopMs:round(finished-requested),
        refreshMs:round(visible-finished),visibleMs:round(visible-start)});
      console.log(rows.at(-1));
      await page.close();
      continue;
    }
    const name=panel.getByLabel("角色名称");
    const analyze=async()=>{
      await button(panel,"分析角色").click();
      await name.waitFor({timeout:600000});
    };
    if(firstAnalysis && process.env.DFL_BENCH_PHASE)await writeFile(process.env.DFL_BENCH_PHASE,"1",{flag:"wx"});
    peak=0;sampleRss();
    const start=performance.now();
    await analyze();
    const analyzeMs=round(performance.now()-start);
    const analysis=server.operationManager.get(server.operationManager.list().find(op=>op.kind==="roles").id).result;
    assert.equal(analysis.analyzedCount,Math.min(total,2000));
    assert.equal(analysis.invalidCount,0);
    const members=analysis.groups.map(group=>group.members.map(member=>member.name).sort()).sort((a,b)=>a[0].localeCompare(b[0]));
    const row={total,analyzeMs,analyzeNodePeakMiB:mib(peak),device:analysis.device??"cpu",
      cudaPeakMiB:mib(analysis.peakCudaBytes??0),groupCount:members.length,
      windowDigest:analysis.windowDigest,
      candidates:createHash("sha256").update(JSON.stringify(analysis.groups.map(g=>[g.representative,
        g.members.map(m=>[m.name,m.score,m.representative])]))).digest("hex"),
      membership:createHash("sha256").update(JSON.stringify(members)).digest("hex")};
    peak=0;sampleRss();
    const heap=[await settle()];
    const label="隔离复核-"+total;
    const mark=async()=>{
      await name.fill(label);
      await button(panel,"选择整组").first().click();
      await panel.locator(".role-members [aria-pressed=true]").first().waitFor();
      heap.push(await settle());
    };
    if(firstAnalysis) {
      assert.ok(members.length>1);
      assert.equal(new Set(members.flat()).size,2000);
      assert.ok(!server.jobManager.locks.has("gpu"));
      await button(panel,"选择整组").first().click();
      await panel.locator(".role-members [aria-pressed=true]").first().waitFor();
      heap.push(await settle());
    } else if(drafts){
      const save=performance.now();
      await mark();
      row.markMs=round(performance.now()-save);
      row.visibleSelected=await panel.locator(".role-members [aria-pressed=true]").count();
      row.bytes=await page.evaluate(()=>JSON.stringify(sessionStorage).length);
      const restore=performance.now();
      await open(origin);
      if(before){
        assert.equal(await name.isVisible(),false);
        await analyze();
        await mark();
      } else {
        await panel.getByRole("button",{name:/恢复.*草稿/}).first().click();
        await name.waitFor({timeout:600000});
      }
      assert.equal(await name.inputValue(),label);
      assert.equal(await panel.locator(".role-members [aria-pressed=true]").count(),row.visibleSelected);
      heap.push(await settle());
      row.returnMs=round(performance.now()-restore);
      row.manualReplay=before;
    } else {
      // A real click, committed pressed state and two animation frames per selection.
      Object.assign(row,await panel.evaluate(async panel=>{
        const timings=[],commits=[],heap=[];
        const group=[...panel.querySelectorAll(".role-members button[aria-pressed]")];
        if(group.length!==100)throw Error("Expected 100 visible faces, got "+group.length);
        for(let i=0;i<500;i++){
          const node=group[i%100], old=node.ariaPressed, start=performance.now();
          const committed=new Promise((resolve,reject)=>{
            const observer=new MutationObserver(()=>{
              if(node.ariaPressed!==old) {
                commits.push(performance.now()-start);
                observer.disconnect();clearTimeout(timeout);resolve();
              }
            });
            const timeout=setTimeout(()=>{observer.disconnect();reject(Error("No state change"));},5000);
            observer.observe(node,{attributes:true,attributeFilter:["aria-pressed"]});
          });
          node.click();
          await Promise.all([committed,new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)))]);
          if(node.ariaPressed===old || !node.isConnected)throw Error("Selection not committed");
          timings.push(performance.now()-start);
          heap.push(performance.memory.usedJSHeapSize);
        }
        const sorted=timings.toSorted((a,b)=>a-b),latency=commits.toSorted((a,b)=>a-b);
        return {operations:timings.length,commitMs:+commits.reduce((sum,t)=>sum+t,0).toFixed(2),
          commitP50:+latency[249].toFixed(2),commitP95:+latency[474].toFixed(2),ms:+timings.reduce((sum,t)=>sum+t,0).toFixed(2),
          p50:+sorted[249].toFixed(2),p95:+sorted[474].toFixed(2),peakBytes:Math.max(...heap)};
      }));
      heap.push(row.peakBytes,await settle());delete row.peakBytes;
      assert.equal(await panel.locator(".role-members [aria-pressed=true]").count(),100);
    }
    sampleRss();
    row.nodePeakMiB=mib(peak);row.jsHeapPeakMiB=mib(Math.max(...heap)); row.jsHeapEndMiB=mib(heap.at(-1));
    assert.equal(await page.locator("vite-error-overlay").count(),0);
    if (firstAnalysis) {
      // Cancel during the first inventory scan. Use a fresh threshold so a
      // cache hit cannot mask a late attempt to acquire the accelerator.
      row.cancelledGpuRequests=0;
      for (const [kind,run] of [["role",buildAlignedRoleGroups],["similarity",buildAlignedSimilarityGroups]]) {
        const times=[];
        for (let trial=0;trial<3;trial++) {
          const controller=new AbortController();
          let aborted;
          const timer=setTimeout(()=>{ aborted=performance.now(); controller.abort(); },10);
          try {
            await assert.rejects(run("src", {signal:controller.signal,refresh:true,
              threshold:kind==="role" ? .62 : .86, reserveGpu:()=>{ row.cancelledGpuRequests++; return null; }
            }), {name:"AbortError"});
            times.push(round(performance.now()-aborted));
          } finally { clearTimeout(timer); }
        }
        row[kind+"CancelMs"]=times.sort((a,b)=>a-b)[1];
      }
      if (!before) {
        assert.equal(row.cancelledGpuRequests,0);
        const replay=await buildAlignedRoleGroups("src", {
          threshold:analysis.batch.scope.threshold, signal:new AbortController().signal,
          reserveGpu:()=>assert.fail("verified replay attempted a second inference")
        });
        assert.equal(analysis.cached,false);
        assert.equal(replay.cached,true);
        assert.notEqual(replay.ticket,analysis.ticket);
        assert.deepEqual(replay.groups,analysis.groups);
      }
      assert.ok(!server.jobManager.locks.has("gpu"));
    }
    rows.push(row); console.log(row);
    await writeFile(process.env.DFL_RECOVERY_OUTPUT+".progress",JSON.stringify({before,browser:browser.version(),rows},null,2));
    await page.close();
  }
  assert.deepEqual(errors,[]);
  await writeFile(process.env.DFL_RECOVERY_OUTPUT,JSON.stringify({before,browser:browser.version(),rows},null,2));
} catch(error){
  console.error(errors,(await page?.locator("body").innerText().catch(()=>""))?.slice(-800));throw error;
} finally{
  clearInterval(timer);await browser?.close();await server.stop();
}
