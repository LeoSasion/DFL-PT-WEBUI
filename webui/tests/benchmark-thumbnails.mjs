// Run via tests/run-isolated.mjs --benchmark-thumbnails. No production workspace.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { copyFile, realpath } from "node:fs/promises";
import path from "node:path";
import os from "node:os";
import { chromium } from "playwright";
import { PATHS } from "../server/paths.mjs";
import { RuntimeServer } from "../server/app-server.mjs";
import { invalidateViews } from "../server/view-cache.mjs";

const tmp = process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.equal(path.dirname(tmp), path.resolve(os.tmpdir()));
assert.match(path.basename(tmp), /^dflsn-webui-tests-/);
assert.equal(await realpath(PATHS.workspaceRoot), await realpath(path.join(tmp,"repo","workspace")));
const rounds = Number(process.env.DFL_THUMB_RUNS ?? 20);
assert.ok(Number.isSafeInteger(rounds) && rounds >= 1 && rounds <= 100);
const src = path.join(PATHS.workspaceRoot,"data_src","aligned");
for (let i=3; i<60; i++) await copyFile(path.join(src,"000000_0.jpg"),path.join(src,String(i).padStart(6,"0")+"_0.jpg"));

// The second set has 200 distinct DFL JPGs, with and without applied masks.
const generated = spawnSync(PATHS.python, ["-c", `
import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from DFLIMG import DFLJPG
import cv2, numpy as np
root=Path(sys.argv[2])
for i in range(3,200):
    original=root/f"{i%3:06d}_0.jpg"
    target=root/f"{i:06d}_0.jpg"
    image=cv2.resize(cv2.imread(str(original)), (512,512))
    cv2.putText(image,str(i),(25,40),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
    assert cv2.imwrite(str(target),image)
    meta=DFLJPG.load(str(target))
    meta.set_dict(DFLJPG.load(str(original)).get_dict())
    meta.set_source_filename(f"{i:06d}.png")
    meta.save()
`, PATHS.dflRoot, path.join(PATHS.workspaceRoot,"data_dst","aligned")], { encoding:"utf8" });
assert.equal(generated.status,0,generated.stderr);

const restart = process.env.DFL_THUMB_RESTART === "1";
let server;
let browser;
for (const channel of [undefined, "chrome", "msedge"]) {
  try { browser = await chromium.launch({channel}); break; }
  catch (e) { if (channel === "msedge") throw e; }
}
const summaries = {};
const timings = [];
async function startServer() {
  server = new RuntimeServer();
  const address = await server.start({port:0});
  server.httpServer.prependListener("request",(req,res)=>{
    if (!req.url.startsWith("/api/assets/") || !req.url.includes("/aligned?")) return;
    const start=performance.now();
    res.on("finish",()=>timings.push(Math.round(performance.now()-start)));
  });
  return "http://127.0.0.1:"+address.port;
}
let origin;
try {
  for (const view of restart ? ["desktop200"] : ["grid60","desktop200"]) {
    const desktop = view === "desktop200";
    const runs = [];
    let digest;
    for (let i=0;i<rounds;i++) {
      if (!server || restart) {
        await server?.stop();
        origin = await startServer();
      }
      const page = await browser.newPage({viewport:{width:1440,height:1100},locale:"zh-CN"});
      try {
        await page.goto(origin+(desktop ? "/?lang=zh" : "/api/health"),{waitUntil:"domcontentloaded"});
        if (desktop) await page.locator(".project-header .environment-badge").getByText("本地服务在线",{exact:true}).waitFor();
        invalidateViews();
        timings.length = 0;
        const responses = [];
        page.on("response", res => {
          if (res.url().includes("/api/assets/"+(desktop?"dst":"src")+"/aligned?") && res.ok()) responses.push(res);
        });
        const result = await page.evaluate(async desktop => {
          let images;
          const start = performance.now();
          if (desktop) {
            const nav = [...document.querySelectorAll(".sidebar button")].find(el=>el.textContent.trim()==="DST 数据");
            nav.click();
            const limit = start+12000;
            while (document.querySelectorAll(".asset-thumbnail img").length<60) {
              if (performance.now()>limit) throw Error("Timed out waiting for DST grid");
              await new Promise(resolve=>requestAnimationFrame(resolve));
            }
            images=[...document.querySelectorAll(".asset-thumbnail img")].slice(0,60);
          } else {
            const {data} = await (await fetch("/api/assets/src/aligned?offset=0&limit=60")).json();
            const grid=document.createElement("div");
            grid.style.cssText="position:fixed;inset:0;display:grid;grid-template-columns:repeat(10,1fr)";
            document.body.replaceChildren(grid);
            images=data.items.map(item=>{
              const img=new Image(); img.src=item.thumbnail; grid.append(img); return img;
            });
          }
          const mounted = performance.now()-start;
          await Promise.all(images.map(img=>{ img.loading="eager"; return img.decode(); }));
          await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
          if (images.length!==60 || images.some(img=>!img.naturalWidth || !img.src.startsWith("data:image/jpeg;"))) throw Error("Thumbnail missing");
          const total = Math.round(performance.now()-start);
          if (desktop) {
            while (document.querySelectorAll(".asset-thumbnail img").length !== 200) {
              if (performance.now()-start > 12000) throw Error("Timed out waiting for full page");
              await new Promise(resolve=>requestAnimationFrame(resolve));
            }
          }
          const grid = Math.round(performance.now()-start);
          if (desktop) {
            await Promise.all([...document.querySelectorAll(".asset-thumbnail img")].map(img=>{
              img.loading="eager"; return img.decode();
            }));
            await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
          }
          return { mounted:Math.round(mounted), total, grid, full:Math.round(performance.now()-start) };
        },desktop);
        const items=[];
        for (const res of responses) {
          const { data } = await res.json();
          if (!Array.isArray(data?.items)) continue;
          for (const [index,item] of data.items.entries()) items[data.offset+index] = item;
        }
        assert.equal(items.length,desktop?200:60);
        assert.ok(items.every(row=>row.hasDflMetadata && row.thumbnail));
        const current=createHash("sha256").update(JSON.stringify(items)).digest("hex");
        digest ??= current;
        assert.equal(current,digest);
        assert.ok(timings.length);
        runs.push({api:timings[0],...result});
        console.log(view,i+1,runs.at(-1));
      } finally { await page.close(); }
    }
    const stats = key => {
      const values = runs.map(r=>r[key]).sort((a,b)=>a-b);
      const n=values.length;
      return {median:(values[(n-1)>>1]+values[n>>1])/2,p95:values[Math.ceil(.95*n)-1],max:values.at(-1)};
    };
    summaries[view]={view,restart,rounds,api:stats("api"),mounted:stats("mounted"),total:stats("total"),grid:stats("grid"),full:stats("full"),
      under800:runs.filter(r=>r.total<800).length,digest};
    console.log(JSON.stringify(summaries[view]));
  }
} finally { await browser.close(); await server?.stop(); }
