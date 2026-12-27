import { test } from "node:test";
import assert from "node:assert/strict";
import { cp, mkdir, mkdtemp, readFile, realpath, rename, rm, symlink, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import net from "node:net";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";
import { openRecovery, projectStartup } from "../../webui/scripts/project-recovery.mjs";
import { projectDirectories } from "../../webui/shared/project-identity.mjs";

const repo = fileURLToPath(new URL("../../", import.meta.url));
async function fixture(t) {
  const temp = await mkdtemp(path.join(os.tmpdir(),"pt-cold-"));
  t.after(async () => {
    assert.equal(path.dirname(temp),path.resolve(os.tmpdir()));
    await rm(temp,{recursive:true,force:true,maxRetries:6,retryDelay:250});
  });
  const root = path.join(temp,"起点 A");
  const registry = path.join(root,"webui/.runtime/projects.json");
  await mkdir(path.dirname(registry),{recursive:true});
  const raw = JSON.stringify({activeId:"missing",projects:[{id:"missing"},{id:"other",name:"<b>试用</b>"}]});
  await writeFile(registry,raw);
  return {root,registry,raw,temp};
}
async function ready(root) {
  for (const name of projectDirectories) await mkdir(path.join(root,"workspaces/other",name),{recursive:true});
}
test("recovery offers only present registered projects and rejects cross-origin, stale selections and redirected targets", async t => {
  const {root,registry,raw} = await fixture(t);
  await ready(root);
  await mkdir(path.join(root,"workspace"));
  let resumed = 0;
  const recovery = await openRecovery(root, () => { resumed++; }, [0,0]);
  t.after(recovery.close);
  const {origin} = recovery;
  const html = await (await fetch(origin)).text();
  assert.match(html,/&lt;b&gt;试用/);
  assert.doesNotMatch(html,/\(default\)/);
  assert.equal((await fetch(origin + "/api/jobs")).status,404);
  assert.equal((await fetch("http://127.0.0.1:" + recovery.healthPort + "/api/jobs")).status,404);
  const token = html.match(/name="token" value="([^"]+)"/)[1];
  const target = html.match(/name="target" value="([^"]+\.other\.[^"]+)"/)[1];
  const send = (where, key, choice) => fetch(origin+"/resume",{method:"POST",headers:{origin:where,"content-type":"application/x-www-form-urlencoded"},body:new URLSearchParams({token:key,target:choice}),redirect:"manual"});
  assert.equal((await send("https://invalid.example",token,target)).status,403);
  assert.equal((await send("null",token,target)).status,403);
  assert.equal((await send(origin,"bad",target)).status,403);
  assert.equal((await send(origin,token,"../other")).status,409);
  await writeFile(registry,raw + " ");
  assert.equal((await send(origin,token,target)).status,409);
  await writeFile(registry,raw);
  const other = path.join(root,"workspaces/other");
  await rename(other,other + "-safe");
  await symlink(other + "-safe",other,process.platform === "win32" ? "junction":"dir");
  assert.equal((await send(origin,token,target)).status,409);
  await rm(other);
  await rename(other + "-safe",other);
  assert.equal(await readFile(registry,"utf8"),raw);
  assert.equal((await send(origin,token,target)).status,200);
  await new Promise(resolve=>setTimeout(resolve,100));
  assert.equal(resumed,1);
  assert.equal(JSON.parse(await readFile(registry,"utf8")).activeId,"other");
  assert.equal(existsSync(path.join(root,"workspaces/missing")),false);
});
test("corrupt registry cannot be replaced or turned into first launch by deleting the file during recovery",async t=>{
  const {root,registry} = await fixture(t);
  await ready(root);
  await writeFile(registry,"{damaged");
  const recovery=await openRecovery(root,()=>assert.fail("unexpected default"),[0,0]);
  t.after(recovery.close);
  const html=await (await fetch(recovery.origin)).text();
  assert.match(html,/无法读取项目清单/);
  assert.doesNotMatch(html,/切换到/);
  assert.equal(await readFile(registry,"utf8"),"{damaged");
  await rename(registry,registry+".saved");
  assert.equal(projectStartup(root,true).ready,undefined);
  assert.equal(existsSync(path.join(root,"workspace")),false);
});

test("a native browser form can switch to a verified project without relaxing Origin checks", async t => {
  const {root,registry} = await fixture(t);
  await ready(root);
  const { chromium } = createRequire(path.join(repo, "webui/package.json"))("playwright");
  const chrome = process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH || path.join(process.env.ProgramFiles || "C:/Program Files","Google/Chrome/Application/chrome.exe");
  const browser = await chromium.launch({ headless:true, ...(existsSync(chrome) ? { executablePath: chrome } : {}) });
  t.after(() => browser.close());
  const page = await browser.newPage();
  page.setDefaultTimeout(7000);
  let resumed = 0;
  const {origin,close} = await openRecovery(root,()=>resumed++,[0,0]);
  t.after(close);
  await page.goto(origin);
  const [response] = await Promise.all([
    page.waitForResponse(r => r.url() === origin+"/resume"),
    page.getByRole("button",{name:/切换到.*other/}).click(),
  ]);
  assert.equal((await response.request().allHeaders()).origin,origin);
  assert.equal(response.status(),200);
  assert.equal(JSON.parse(await readFile(registry,"utf8")).activeId,"other");
  assert.equal(resumed,1);
});

async function freePort() {
  const server=net.createServer();
  await new Promise(resolve=>server.listen(0,"127.0.0.1",resolve));
  const {port}=server.address();
  await new Promise(resolve=>server.close(resolve));
  return port;
}
test("Windows BAT starts, reports and stops a moved installation with a missing active project, offline", {skip:process.platform!=="win32",timeout:90000},async t=>{
  const {root,temp,raw}=await fixture(t);
  const moved=path.join(temp,"迁移 B");
  const ports = [await freePort(),await freePort()];
  assert.notEqual(ports[0],ports[1]);
  // Real base + venv redirector and relocation code, no production packages,
  // media or weights. The synthetic validator checks the relocated base only.
  for (const name of ["启动 WebUI.bat","_internal/setenv.bat","launcher/setup-runtime.ps1","tools/runtime-install.py",
    "webui/scripts/project-recovery.mjs","webui/shared/project-identity.mjs","webui/server/atomic-json.mjs",
    "webui/server/runtime-stop.mjs","webui/shared/task-states.mjs",
    "_internal/node/bin/node.exe",".venv/Scripts/python.exe",
    ...["gpu_runtime","torch_runtime_switch","download_sources"].map(n=>"_internal/DeepFaceLab/core/"+n+".py")]) {
    await cp(path.join(repo,name),path.join(root,name));
  }
  const base=path.join(root,"_internal/python_base");
  await cp(path.join(repo,"_internal/python_base"),base,{recursive:true,filter:p=>!["site-packages","__pycache__","Scripts","Doc","tcl"].includes(path.basename(p))});
  await writeFile(path.join(root,".venv/pyvenv.cfg"),"home = "+base+"\ninclude-system-site-packages = false\nversion = 3.12.14\n");
  await writeFile(path.join(root,"_internal/DeepFaceLab/me.py"),"# synthetic project\n");
  await writeFile(path.join(root,"tools/torch-runtime.py"),"import pathlib,sys\nassert pathlib.Path(sys.base_prefix)==pathlib.Path.cwd()/'_internal/python_base'\n");
  await mkdir(path.join(root,"webui/dist/client"),{recursive:true});
  await writeFile(path.join(root,"webui/dist/client/index.html"),"synthetic");
  const manager=await readFile(path.join(repo,"webui/scripts/local-manager.mjs"),"utf8");
  await writeFile(path.join(root,"webui/scripts/local-manager.mjs"),manager.replaceAll("4173",String(ports[0])).replaceAll("4174",String(ports[1])));
  await rename(root,moved);
  const run = action => {
    const result=spawnSync(process.env.ComSpec,["/d","/s","/c",'""'+path.join(moved,"启动 WebUI.bat")+'" zh '+action+'"'],{
      cwd:temp,encoding:"utf8",windowsHide:true,windowsVerbatimArguments:true,timeout:35000});
    assert.equal(result.status,0,result.stdout+"\n"+result.stderr);
    return result.stdout;
  };
  try {
    assert.match(run("start"),/项目恢复页/);
    assert.match(await (await fetch("http://127.0.0.1:"+ports[0])).text(),/登记的项目目录缺失/);
    const config = await readFile(path.join(moved,".venv/pyvenv.cfg"),"utf8");
    const home = /^home = (.+)$/m.exec(config)[1];
    assert.equal(await realpath(home), await realpath(path.join(moved,"_internal/python_base")),config);
    assert.equal(await readFile(path.join(moved,"webui/.runtime/projects.json"),"utf8"),raw);
    assert.equal(existsSync(path.join(moved,"workspace")),false);
    assert.equal(existsSync(path.join(moved,"workspaces")),false);
    await writeFile(path.join(moved,"webui/.runtime/projects.json"),"{invalid");
    assert.match(run("status"),/项目恢复页/);
  } finally {
    if (existsSync(path.join(moved,"webui/.runtime/local-manager.pid"))) run("stop");
  }
});
