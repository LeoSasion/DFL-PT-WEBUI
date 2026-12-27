// Driven by tools/benchmark-long-delivery.py --browser. Never use a live project.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFile, realpath, rename, writeFile } from "node:fs/promises";
import path from "node:path";
import os from "node:os";
import { setTimeout as sleep } from "node:timers/promises";
import { chromium } from "playwright";
import { workspace } from "./delivery-fixture.mjs";
import { RuntimeServer } from "../server/app-server.mjs";
import { PATHS } from "../server/paths.mjs";

const root=process.env.DFLSN_ISOLATED_TEST_ROOT;
const fixture=await realpath(process.env.DFL_LONG_FIXTURE);
assert.equal(path.dirname(path.dirname(fixture)),await realpath(os.tmpdir()));
assert.match(path.basename(path.dirname(fixture)),/^dfl-delivery-samples-[\w-]+$/);
assert.ok(["1080p","4k"].includes(path.basename(fixture)));
const proof=JSON.parse(await readFile(path.join(fixture,"fixture.json"),"utf8"));
const helper=path.join(PATHS.repositoryRoot,"tools","benchmark-long-delivery.py");
const run=script=>execFileSync(PATHS.python,["-I","-B","-c",`
import json, os, runpy, shutil, sys
from pathlib import Path
src, dest, helper = map(Path, sys.argv[1:])
`+script,fixture,workspace,helper],{encoding:"utf8",windowsHide:true,timeout:600000});
for(const item of ["data_dst","data_dst.mp4"])
  await rename(path.join(workspace,item),path.join(root,"generated-"+item));
run(`
shutil.copyfile(src/'data_dst.mp4',dest/'data_dst.mp4')
shutil.copytree(src/'data_dst',dest/'data_dst',copy_function=os.link)
(dest/'data_dst'/'aligned').mkdir()
`);
const server=new RuntimeServer();
let page,browser;
const errors=[],messages=[];
try {
  const {port}=await server.start({port:0});
  const origin="http://127.0.0.1:"+port;
  for(const channel of ["chrome","msedge",undefined]){
    try{browser=await chromium.launch({channel,headless:true});break;}
    catch(error){if(!channel)throw error;}
  }
  page=await browser.newPage({viewport:{width:1440,height:1000}});
  page.setDefaultTimeout(60000);
  page.on("pageerror",e=>errors.push(e.message));
  page.on("console",msg=>{if(["error","warning"].includes(msg.type()))messages.push(msg.text());});
  await page.route("**/*",r=>new URL(r.request().url()).origin===origin?r.continue():r.abort());
  await page.goto(origin+"/?lang=zh");
  assert.equal(await page.title(),"DFL-PT-WEBUI 管理台");
  const button=(scope,name)=>scope.getByRole("button",{name,exact:true});
  await button(page.locator(".project-header"),"新建任务").click();
  const wizard=page.getByRole("dialog",{name:"新建任务",exact:true});
  await wizard.getByRole("combobox",{name:"任务类型"}).selectOption("encode.mp4");
  await button(wizard,"下一步").click();
  await button(wizard,"下一步").click();
  await wizard.getByText("前置检查通过",{exact:true}).waitFor({timeout:180000});
  const accepted=page.waitForResponse(r=>r.request().method()==="POST" && r.url().endsWith("/api/jobs"),{timeout:180000});
  const start=performance.now();
  await button(wizard,"启动任务").click();
  const response=await accepted;
  assert.equal(response.status(),201,(await response.text()).slice(0,400));
  await wizard.waitFor({state:"hidden"});
  let state;
  do {
    const jobs=(await (await page.request.get(origin+"/api/jobs")).json()).data;
    assert.equal(jobs.length,1);
    assert.equal(jobs[0].commandId,"encode.mp4");
    state=jobs[0].state;
    if(["failed","interrupted","cancelled","stopped"].includes(state))
      assert.fail(JSON.stringify(jobs[0]).slice(0,1200));
    if(state==="succeeded")break;
    assert.ok(performance.now()-start<3600000,"Export deadline exceeded");
    await sleep(1000);
  } while(true);
  const seconds=+((performance.now()-start)/1000).toFixed(3);
  console.log("Export succeeded",proof.size,seconds);
  await page.reload();
  await button(page.locator(".sidebar"),"视频导出").click();
  const player=page.locator(".export-view video");
  await page.waitForFunction(()=>document.querySelector(".export-view video")?.readyState>0);
  const middle=proof.seconds/2;
  const dimensions=await player.evaluate(v=>[v.videoWidth,v.videoHeight].join("x"));
  assert.equal(dimensions,proof.size);
  await player.evaluate((v,t)=>{v.currentTime=t;},middle);
  const settled=async file=>page.waitForFunction(({file,t})=>{
    const v=document.querySelector(".export-view video");
    return v?.currentSrc.includes(file) && v.readyState>=2 && !v.seeking && Math.abs(v.currentTime-t)<0.05;
  },{file,t:middle});
  await settled("result.mp4");
  await page.locator(".output-variants button").nth(1).click();
  await settled("result_mask.mp4");
  assert.equal(await player.evaluate(v=>v.paused),true);
  // Check the real delivery panel against the same files used by the
  // independent frame and sample checks, including the silent mask.
  await button(page.locator(".sidebar"),"素材管理").click();
  const desk=page.locator(".project-desk");
  await button(desk,"成片对比与检查").click();
  await desk.getByLabel("当前成片",{exact:true}).selectOption("mp4");
  await button(desk,"检查帧数、时长和音轨").click();
  await desk.getByText(/MP4 · 交付完整性通过/).waitFor({timeout:1800000});
  await desk.getByText(/result\.mp4 .*有音轨/).first().waitFor();
  await desk.getByText(/result_mask\.mp4 .*无音轨/).first().waitFor();
  if (process.env.DFL_SCREENSHOTS) await desk.screenshot({path:path.join(process.env.DFL_SCREENSHOTS,"delivery-"+path.basename(fixture)+".png")});
  assert.equal(await page.locator("vite-error-overlay").count(),0);
  assert.deepEqual(errors,[]);
  const verification=JSON.parse(run(`
proof=json.loads((src/'fixture.json').read_bytes())
print(json.dumps(runpy.run_path(str(helper))['verify'](dest,proof)))
`));
  assert.ok(verification["result.mp4"].rgbSamplesPassed && verification["result_mask.mp4"].rgbSamplesPassed);
  await writeFile(process.env.DFL_LONG_RESULT,JSON.stringify({
    fixture:proof,seconds,browser:browser.version(),state,dimensions,seekSeconds:middle,deliveryCheck:"verified",verification,errors,messages
  },null,2),{flag:"wx"});
  console.log("PASS wizard, native job, decoded audio, picture checks, mask at",middle);
} catch(error) {
  console.log(errors,messages,(await page?.locator("body").innerText({timeout:1500}).catch(()=>""))?.slice(-1400));
  throw error;
} finally {
  await browser?.close();
  await server.stop();
}
