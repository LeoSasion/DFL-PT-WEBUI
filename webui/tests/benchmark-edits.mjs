// Run via run-isolated.mjs --benchmark-edits. Time real UI saves against synthetic JPGs.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import path from "node:path";
import { readFile, realpath } from "node:fs/promises";
import { chromium } from "playwright";
import { registerHooks } from "node:module";

// Probe the same public boundaries in both copies. Only the temporary
// benchmark process is instrumented. No timing code is shipped in the server.
const timings = [];
globalThis.timeEdit = async function (edit,side,target,kind,prepare,...args) {
  const t0 = performance.now(), row = {write:0};
  timings.push(row);
  const result = await edit(side,target,kind,async (...params)=>{
    const start = performance.now();
    const data = await prepare(...params);
    row.prepare = performance.now()-start;
    return data;
  },...args);
  row.record = performance.now()-t0-row.prepare;
  row.scanAndCheck = row.record-row.write;
  return result;
};
globalThis.timeWrite = async function (write,...args) {
  const start = performance.now();
  try { return await write(...args); }
  finally { if (timings.length && /[\\/](cleaning-src|edit-intent-src)\.json$/.test(args[0])) timings.at(-1).write += performance.now()-start; }
};
registerHooks({load(url,context,next) {
  const response = next(url,context);
  const entry = url.endsWith("/server/cleaning.mjs") ? ["trackAlignedEdit","timeEdit"]
    : url.endsWith("/server/atomic-json.mjs") ? ["writeJsonFileAtomic","timeWrite"] : null;
  if (!entry) return response;
  const [name,hook] = entry;
  const source = response.source.toString().replace("export async function "+name+"(", "async function original"+name+"(")
    + "\nexport const "+name+"=(...args)=>globalThis."+hook+"(original"+name+",...args);\n";
  return {...response,source};
}});
const { PATHS } = await import("../server/paths.mjs");
const { RuntimeServer } = await import("../server/app-server.mjs");
const { cleaningLog } = await import("../server/cleaning.mjs");

const tmp = process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(tmp), /^dflsn-webui-tests-/);
assert.equal(await realpath(PATHS.workspaceRoot),await realpath(path.join(tmp,"repo","workspace")));
const folder = path.join(PATHS.workspaceRoot,"data_src","aligned");
const file = i => String(i).padStart(6,"0")+"_0.jpg";
const hash = bytes => createHash("sha256").update(bytes).digest("hex");
const rounds = 30;
const fixture = phase => {
  const child = spawnSync(PATHS.python,["-B","-c",`
from pathlib import Path
import sys,hashlib,runpy
sys.path.insert(0,sys.argv[1])
from DFLIMG import DFLJPG
root=Path(sys.argv[2])
create=sys.argv[3]=='create'
make=runpy.run_path('tests/create-dfl-fixture.py')['_write_aligned']
images=[(root/f"{i:06d}_0.jpg").read_bytes() for i in range(3)] if create else []
# One unique file per entry, alternating source images. No links or copied client data.
if create:
    for i in range(3,10000):
        target=root/f"{i:06d}_0.jpg"
        if i<31: make(target,f"{i:06d}.png",i+1,DFLJPG)
        else: target.write_bytes(images[i%3])
files=sorted(root.glob("*.jpg"))
assert len(files)==10000
digest=hashlib.sha256()
for i,f in enumerate(files):
    assert f.name==f"{i:06d}_0.jpg"
    if i>=30: digest.update(f.read_bytes())
    else: assert DFLJPG.load(str(f)).get_seg_ie_polys().get_pts_count()==(0 if create else 4)
print(digest.hexdigest())
`, PATHS.dflRoot, folder, phase],{encoding:"utf8",timeout:180_000});
  assert.equal(child.status,0,child.stderr);
  return child.stdout.trim();
};
const preserved = fixture("create");
const originals = await Promise.all(Array.from({length:rounds},(_,i)=>readFile(path.join(folder,file(i))).then(hash)));
const server = new RuntimeServer();
const {port} = await server.start({port:0});
const origin = "http://127.0.0.1:"+port;
const runs=[], errors=[], api=[];
const arrows=process.env.DFL_BENCH_ARROWS==="1";
let browser, page;
function stats(key){
  const values=runs.map(row=>row[key]).sort((a,b)=>a-b);
  return {median:(values[14]+values[15])/2,p95:values[28],max:values[29]};
}
server.httpServer.prependListener("request",(req,res)=>{
  if (req.method!=="PUT" || !req.url.endsWith("/annotation")) return;
  const start=performance.now();
  res.on("finish",()=>api.push(Math.round(performance.now()-start)));
});
try {
  for(const channel of ["chrome","msedge",undefined]){
    try{ browser=await chromium.launch({channel,headless:true});break; }
    catch(error){ if(!channel) throw error; }
  }
  page=await browser.newPage({viewport:{width:1440,height:960},locale:"zh-CN"});
  page.setDefaultTimeout(30000);
  page.on("pageerror",e=>errors.push(e.message));
  page.on("dialog",dialog=>{errors.push(dialog.message()); void dialog.dismiss();});
  await page.route("**/*",route=>route.request().url().startsWith(origin) ? route.continue() : route.abort());
  await page.goto(origin+"/?lang=zh");
  await page.getByText("本地服务在线",{exact:true}).first().waitFor();
  await page.locator(".sidebar button").filter({hasText:"SRC 数据"}).first().click();
  await page.locator(".asset-thumbnail").filter({hasText:file(0)}).click();
  await page.getByRole("toolbar",{name:"素材操作"}).getByRole("button",{name:"XSeg 编辑",exact:true}).click();
  const canvas=page.locator(".annotation-canvas");
  const ready=async name => page.waitForFunction(name=>{
    const svg=document.querySelector(".annotation-canvas");
    return svg?.getAttribute("aria-label")?.includes(name) && svg.getAttribute("aria-disabled")==="false"
      && !!document.querySelector(".annotation-save-button:enabled");
  },name);
  await ready(file(0));
  const revisions=[];
  for(let i=0;i<rounds;i++){
    await canvas.evaluate(svg=>{
      const rect=svg.getBoundingClientRect();
      for(const [x,y] of [[.24,.23],[.84,.25],[.8,.81],[.2,.8]])
        svg.dispatchEvent(new PointerEvent("pointerdown",{bubbles:true,button:0,clientX:rect.left+x*rect.width,clientY:rect.top+y*rect.height}));
    });
    await page.locator('[title="闭合当前多边形"]').click();
    await page.locator(".annotation-canvas polygon").waitFor();
    const reply=page.waitForResponse(r=>r.request().method()==="PUT" && r.url().endsWith(file(i)+"/annotation"));
    const start=performance.now();
    await page.keyboard.press("Control+s");
    const response=await reply;
    const payload=await response.json();
    if(!response.ok()) throw Error(JSON.stringify(payload.error));
    revisions.push(payload.data.revision);
    await page.waitForFunction(()=>document.querySelector(".asset-thumbnail.is-active small")?.textContent.includes("1 个标注")
      && document.querySelector(".annotation-canvas[aria-disabled=false]") && document.querySelector(".annotation-save-button:enabled"));
    const saved=Math.round(performance.now()-start);
    if (arrows) await page.keyboard.press("ArrowRight");
    else await page.locator(".asset-thumbnail").nth(i+1).click();
    const clicked = Math.round(performance.now()-start);
    await ready(file(i+1));
    await page.evaluate(()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done))));
    const next=Math.round(performance.now()-start);
    assert.equal(api.length,i+1);
    assert.equal(timings.length,i+1);
    assert.ok(timings[i].write>0);
    const parts=Object.fromEntries(Object.entries(timings[i]).map(([key,v])=>[key,Math.round(v*10)/10]));
    runs.push({api:api[i],saved,clicked,next,...parts});
    console.log("save",i+1,JSON.stringify(runs.at(-1)));
  }
  const records=await cleaningLog("src");
  assert.equal(records.length,rounds);
  for(const [i,row] of records.entries()){
    assert.ok(row.verified && row.name===file(i) && row.original===originals[i] && row.updated===revisions[i]);
    assert.equal(hash(await readFile(path.join(folder,file(i)))),revisions[i]);
    if(i) assert.equal(row.before.version,records[i-1].after.version);
  }
  assert.equal(new Set(records.map(row=>row.token)).size,rounds);
  assert.equal(fixture("verify"),preserved);
  assert.deepEqual(errors,[]);
  console.log(JSON.stringify({runtime:browser.version(),count:10000,rounds,arrows,clicked:stats("clicked"),record:stats("record"),prepare:stats("prepare"),scanAndCheck:stats("scanAndCheck"),write:stats("write"),api:stats("api"),saved:stats("saved"),next:stats("next"),
    originals:hash(JSON.stringify(originals)),updated:hash(JSON.stringify(revisions)),unchanged9970:preserved}));
} catch(error) {
  console.log("Errors",errors,(await page?.locator("body").innerText())?.slice(-700));
  throw error;
} finally { await browser?.close(); await server.stop(); }
