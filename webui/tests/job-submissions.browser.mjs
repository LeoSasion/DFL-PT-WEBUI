// Two tabs share one session cookie. Only the process runner is substituted.
import assert from "node:assert/strict";
import { fork } from "node:child_process";
import { once } from "node:events";
import { mkdir, realpath, utimes, writeFile } from "node:fs/promises";
import path from "node:path";
import { chromium } from "playwright";

const tmp = process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(tmp), /^dflsn-webui-tests-/);
assert.equal(await realpath(process.cwd()), await realpath(path.join(tmp, "repo", "webui")));
if (process.send) {
  const { RuntimeServer } = await import("../server/app-server.mjs");
  const { JobManager } = await import("../server/job-manager.mjs");
  const { PATHS } = await import("../server/paths.mjs");
  const projectId = process.argv[2];
  const expected = projectId === "default" ? "workspace" : "workspaces/second";
  assert.equal(await realpath(PATHS.workspaceRoot),await realpath(path.join(tmp,"repo",expected)));
  const jobManager = new JobManager({ runnerFactory() {
    process.send({ started:projectId });
    return { onData(){}, onExit(done){ setTimeout(() => done({exitCode:0}),100); }, dispose(){} };
  } });
  const server = new RuntimeServer({ jobManager, onProjectActivation:() => {} });
  const {port} = await server.start({port:Number(process.argv[3])});
  process.send({port});
  process.once("message", async (action) => {
    const started = performance.now();
    const deadline = setTimeout(() => {
      console.error("Isolated server shutdown timed out", {
        projectId, action, listening: server.httpServer.listening,
        sockets: server.httpSockets.size, webSockets: server.webSocketServer.clients.size,
      });
      process.exit(1);
    }, 14_000);
    await server.stop({ plannedRestart: action === "restart" });
    clearTimeout(deadline);
    console.log("stopped", projectId, Math.round(performance.now() - started), "ms");
    process.exit(0);
  });
} else {
  let server, browser, port = 0;
  const starts = [];
  async function start(id) {
    server = fork(new URL(import.meta.url),[id,String(port)],{ windowsHide:true });
    server.on("message", msg => { if (msg.started) starts.push(msg.started); });
    const ready = await Promise.race([once(server,"message"),once(server,"exit")]);
    assert.ok(ready[0]?.port, "isolated server failed to start");
    port = ready[0].port;
  }
  async function stop(action = "stop") {
    if (!server?.connected) return;
    const done = once(server,"exit");
    server.send(action);
    assert.equal((await done)[0],0);
  }
  try {
    await start("default");
    for (const channel of [undefined,"chrome","msedge"]) {
      try { browser = await chromium.launch({ channel,headless:true }); break; }
      catch (error) { if (channel === "msedge") throw error; }
    }
    const ctx = await browser.newContext({viewport:{width:1440,height:1000}});
    ctx.setDefaultTimeout(12000);
    const origin = "http://127.0.0.1:" + port;
    const old = await ctx.newPage(), current = await ctx.newPage();
    const wizard = old.getByRole("dialog",{name:"新建任务",exact:true});
    const button = name => wizard.getByRole("button",{name,exact:true});
    async function prepare(command = "src.sort_faces") {
      await old.locator(".project-header").getByRole("button",{name:"新建任务",exact:true}).click();
      await wizard.getByRole("combobox",{name:"任务类型"}).selectOption(command);
      await button("下一步").click();
      await button("下一步").click();
      await wizard.getByText("前置检查通过",{exact:true}).waitFor();
    }
    const open = async tab => {
      await tab.goto(origin + "/?lang=zh");
      await tab.getByText("本地服务在线",{exact:true}).first().waitFor();
    };
    await open(old);
    let posted = 0;
    await old.route("**/api/jobs",async route => {
      if (route.request().method() !== "POST") return route.continue();
      posted++;
      assert.equal((await route.fetch()).status(),201);
      return route.abort();
    });
    await old.route("**/api/job-submissions/*",route => route.abort(),{times:1});
    await prepare();
    await button("启动任务").click();
    await button("查询原任务").waitFor();
    assert.ok(await button("启动任务").isDisabled());
    await old.reload();
    await old.locator(".project-header").getByRole("button",{name:"新建任务",exact:true}).click();
    await button("查询原任务").click();
    await wizard.waitFor({state:"hidden"});
    assert.equal(posted,1);
    const [job] = (await (await old.request.get(origin+"/api/jobs")).json()).data;
    const receipt = path.join(tmp,"repo","workspace",".webui","job-submissions",job.submissionId+".json");
    await writeFile(receipt,"{");
    await old.evaluate(id => sessionStorage.setItem("dfl.submission.default",id),job.submissionId);
    await old.reload();
    await old.locator(".project-header").getByRole("button",{name:"新建任务",exact:true}).click();
    await button("查询原任务").click();
    await wizard.getByText(/提交记录损坏/).waitFor();
    await button("查看任务与终端").waitFor();
    await button("已人工核对，结束查询").click();
    await wizard.waitFor({state:"hidden"});
    assert.equal(await old.evaluate(()=>sessionStorage.getItem("dfl.submission.default")),null);
    assert.equal(posted,1);
    console.log("Damaged submission recovered by ID, explicit dismissal, no repeated write");
    await old.unroute("**/api/jobs");
    // Use the real guided preflight and admission for a custom merge origin.
    const { projectStamp,recordOrigin,saveState } = await import("../server/lineage.mjs");
    const { captureMergeSource } = await import("../server/merge-source.mjs");
    const chosen = path.join(tmp,"repo","workspace","custom");
    await mkdir(chosen);
    const change = async bytes => {
      const file = path.join(chosen,"aligned.jpg");
      await writeFile(file,bytes);
      await utimes(file,1700000000,1700000000);
    };
    await change("original");
    const {source} = await captureMergeSource("custom");
    await saveState("merge-source.json",{jobId:"fixture",sha256:source.sha256});
    await recordOrigin({commandId:"merge.me",id:"fixture",state:"succeeded",mergeSource:source,
      inputStamp:{...await projectStamp(),merged:null},parameters:{dstFaceset:"custom"}});
    await prepare("encode.mp4");
    await change("modified");
    const blocked = old.waitForResponse(r => r.request().method() === "POST" && r.url().endsWith("/api/jobs"));
    await button("启动任务").click();
    assert.equal((await (await blocked).json()).error.code,"MERGE_SOURCE_STALE");
    await wizard.getByText(/合成使用的 DST 人脸已变化/).first().waitFor();
    await button("取消").click();
    assert.deepEqual(starts,["default"]);
    console.log("Custom DST same-size and same-mtime replacement after preflight prevented encoder launch");
    await open(current);
    const getHealth = async () => (await (await current.request.get(origin+"/api/health")).json()).data;
    const original = await getHealth();
    const headers = { "X-DFL-Project":original.project.id, "X-DFL-Instance":original.instanceId };
    // Both windows see A. B finishes after preview. The second confirmation
    // must fail even though the eligible count has returned to one.
    const list = async () => (await (await current.request.get(origin+"/api/jobs")).json()).data;
    const complete = async () => {
      const reply = await current.request.post(origin+"/api/jobs",{headers,data:{
        commandId:"src.sort_faces", launchMode:"guided", parameters:{dryRun:true}, requestId:crypto.randomUUID(),
      }});
      assert.equal(reply.status(),201);
      const {id} = (await reply.json()).data;
      for (let i=0;i<100;i++) {
        if ((await list()).some(row=>row.id===id && row.state==="succeeded")) return id;
        await new Promise(resolve=>setTimeout(resolve,50));
      }
      assert.fail("fixture job did not exit");
    };
    const archive = "/api/jobs/archive-completed";
    const first = await complete();
    const dialog = tab => tab.locator(".workspace-action-dialog");
    for (const tab of [old,current]) {
      await tab.locator(".sidebar").getByRole("button",{name:"素材管理",exact:true}).click();
      await tab.locator(".workspace-archive-row button").click();
      await dialog(tab).locator("summary").click();
      await dialog(tab).getByText(first,{exact:true}).waitFor();
      assert.equal(await dialog(tab).getByText(job.id,{exact:true}).count(),0);
    }
    const second = await complete();
    for (const tab of [old,current]) {
      const reply = tab.waitForResponse(r=>r.request().method()==="POST" && r.url().endsWith(archive));
      await dialog(tab).getByText("确认操作").click();
      const response = await reply;
      if (tab===old) {
        assert.equal((await response.json()).data.archived,1);
        await dialog(tab).waitFor({state:"hidden"});
      } else {
        assert.equal((await response.json()).error.code,"ARCHIVE_STALE");
        await dialog(tab).getByText("取消").click();
      }
    }
    assert.deepEqual((await list()).map(row=>row.id).sort(),[job.id,second].sort());
    assert.equal((await (await current.request.get(origin+"/api/job-submissions/"+job.submissionId)).json()).data.jobId,job.id);
    console.log("PASS two archive previews, one completed later, same-count stale confirmation refused, damaged receipt retained");
    const create = await current.request.post(origin+"/api/projects",{ headers, data:{id:"second",name:"第二个项目"} });
    assert.equal(create.status(),201);
    const folder = path.join(tmp,"repo","workspaces","second","data_src","aligned");
    await mkdir(folder,{recursive:true});
    await writeFile(path.join(folder,"test.jpg"),"dummy");
    // Keep the preflight visible through a restart, as in a suspended tab.
    await prepare();
    for (const name of ["health","commands","jobs"]) {
      const json = await (await current.request.get(origin + "/api/" + name)).json();
      await old.route("**/api/" + name,route => route.request().method() === "GET"
        ? route.fulfill({json}) : route.continue());
    }
    const switched = await current.request.post(origin+"/api/projects/second/activate",{headers});
    assert.equal(switched.status(),200);
    // Cancel a burst of resource loads while both tabs keep polling. Chromium
    // can leave both unused TCP connections and requests in flight at restart.
    await current.evaluate(async () => {
      for (let batch = 0; batch < 5; batch++) {
        const images = Array.from({ length: 12 }, (_, index) => {
          const image = new Image();
          image.src = `/favicon.ico?restart-test-${batch}-${index}`;
          return image;
        });
        await new Promise(resolve => setTimeout(resolve, 1));
        for (const image of images) image.src = "";
      }
    });
    await stop("restart");
    await start("second");
    await open(current);
    const latest = await getHealth();
    assert.equal(latest.project.id,"second");
    assert.notEqual(latest.instanceId,original.instanceId);
    const result = old.waitForResponse(r => r.request().method() === "POST" && r.url().endsWith("/api/jobs"));
    await button("启动任务").click();
    const response = await result;
    assert.equal(response.status(),409);
    assert.equal((await response.json()).error.code,"PROJECT_CHANGED");
    for (const name of ["health","commands","jobs"]) await old.unroute("**/api/" + name);
    await old.getByText("项目或服务已变化，请保留草稿并刷新页面核对",{exact:true}).first().waitFor();
    assert.deepEqual((await (await current.request.get(origin+"/api/jobs")).json()).data,[]);
    assert.deepEqual(starts,["default","default","default"]);
    console.log("1 lost response, 1 original and 2 archive fixtures started, stale tab 409, second project 0 starts");
  } finally { await browser?.close(); await stop(); }
}
