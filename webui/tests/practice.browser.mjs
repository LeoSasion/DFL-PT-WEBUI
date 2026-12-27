import assert from "node:assert/strict";
import { fork } from "node:child_process";
import { once } from "node:events";
import { readFile, readdir, realpath, writeFile } from "node:fs/promises";
import path from "node:path";
import { chromium } from "playwright";

const tmp = process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(tmp),/^dflsn-webui-tests-/);
const root=path.join(tmp,"repo");
assert.equal(await realpath(process.cwd()),await realpath(path.join(root,"webui")));
if (process.send) {
  const { RuntimeServer } = await import("../server/app-server.mjs");
  const server = new RuntimeServer({ onProjectActivation(){} });
  const {port}=await server.start({port:0});
  process.send({port});
  process.once("message",async()=>{ await server.stop();process.exit(0); });
} else {
  let server,browser,page;
  const start = async () => {
    server = fork(new URL(import.meta.url),[],{windowsHide:true});
    const [msg] = await Promise.race([once(server,"message"),once(server,"exit")]);
    assert.ok(msg.port);
    return "http://127.0.0.1:"+msg.port;
  };
  const stop = async () => {
    if (!server?.connected) return;
    const stopped=once(server,"exit");
    server.send("stop");
    assert.equal((await stopped)[0],0);
  };
  try {
    for (const channel of ["chrome","msedge",undefined]) {
      try { browser=await chromium.launch({channel,headless:true});break; }
      catch(e) { if(!channel) throw e; }
    }
    page=await browser.newPage({viewport:{width:1366,height:768}});
    page.setDefaultTimeout(15000);
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    let origin=await start();
    await page.route("**/*",r=>r.request().url().startsWith(origin+"/")?r.continue():r.abort());
    await page.goto(origin+"/?lang=zh");
    const press=(name,scope=page)=>scope.getByRole("button",{name,exact:true}).click();
    await press("打开项目菜单");
    await press("使用教程样片练习");
    const created=page.waitForResponse(r=>r.url().endsWith("/api/projects") && r.request().method()==="POST");
    await press("创建练习项目");
    const response=await created;
    assert.equal(response.status(),201,await response.text());
    await page.getByRole("button",{name:"切换到新项目"}).waitFor();
    const read=async url=>(await (await page.request.get(origin+url)).json()).data;
    const health=await read("/api/health");
    assert.equal(health.project.id,"default");
    const headers={Origin:origin,"X-DFL-Project":"default","X-DFL-Instance":health.instanceId};
    const post=(url,data={})=>page.request.post(origin+url,{headers,data});
    const duplicate=await post("/api/projects",{id:"practice-1",name:"duplicate",template:"practice"});
    assert.equal(duplicate.status(),409);
    const workspace=path.join(root,"workspaces","practice-1");
    for (const side of ["src","dst"]) {
      const name="data_"+side;
      const files=await readdir(path.join(workspace,name));
      assert.equal(files.filter(f=>f.endsWith(".png")).length,12);
      assert.ok(files.includes("frames.timeline.json"));
      assert.equal(await readFile(path.join(root,"workspace",name+".mp4"),"utf8"),("DFLSN_TEST_VIDEO_"+side.toUpperCase()).padEnd(64,"\0"));
    }
    assert.equal((await post("/api/projects/practice-1/activate")).status(),200);
    await page.goto("about:blank");
    await stop();
    origin=await start();
    await page.goto(origin+"/?lang=zh");
    await press("素材管理",page.locator(".sidebar"));
    await page.getByText("查看教程成片和遮罩").click();
    const workspaceState=await read("/api/workspace");
    assert.equal(workspaceState.lineage.srcFrames.status,"current");
    assert.equal(workspaceState.lineage.dstFrames.status,"current");
    assert.equal(workspaceState.readiness.encoded,false);
    const movies=page.locator(".practice-examples video");
    assert.equal(await movies.count(),2);
    for (const video of await movies.all()) {
      await video.evaluate(el=>el.play());
      await page.waitForFunction(()=>Array.from(document.querySelectorAll(".practice-examples video")).some(v=>v.currentTime>0));
      assert.equal(await video.evaluate(el=>el.videoWidth),512);
    }
    assert.deepEqual(await read("/api/jobs"),[]);
    assert.deepEqual(errors,[]);
    console.log("PASS practice: exclusive project + real 2x12 extraction + restart + 2 previews + no output or jobs");
    const broken=path.join(root,"docs/tutorials/me-e2e-20261212/media/src-demo.mp4");
    await writeFile(broken,"invalid");
    const live=await read("/api/health");
    const failed=await page.request.post(origin+"/api/projects",{headers:{Origin:origin,
      "X-DFL-Project":"practice-1","X-DFL-Instance":live.instanceId},data:{id:"bad",name:"bad",template:"practice"}});
    assert.equal((await failed.json()).error.code,"PRACTICE_MEDIA_INVALID");
    assert.deepEqual(await readdir(path.join(root,"workspaces")),["practice-1"]);
    console.log("PASS corrupt sample refused before creating a directory");
  } catch(e) {
    console.error((await page?.locator("body").innerText())?.slice(-900));
    throw e;
  } finally {
    await browser?.close();await stop();
  }
}
