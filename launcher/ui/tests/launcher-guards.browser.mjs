import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { copyFile, cp, mkdir, mkdtemp, readFile, realpath, symlink, unlink, writeFile } from "node:fs/promises";
import { request } from "node:http";
import { createServer as probe } from "node:net";
import { tmpdir } from "node:os";
import path from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { promisify } from "node:util";
import { chromium } from "../../../webui/node_modules/playwright/index.mjs";
import { createServer } from "vite";
import config from "../vite.config.mjs";

const repo = path.resolve(import.meta.dirname, "../../..");
const temp = await realpath(await mkdtemp(path.join(tmpdir(), "dfl-guard-")));
const file = name => path.join(temp, name);
const put = async (name, text) => {
  await mkdir(path.dirname(file(name)), { recursive: true });
  await writeFile(file(name), text);
};
const freePort = () => new Promise(resolve => {
  const server = probe().listen(0, "127.0.0.1", () => {
    const port = server.address().port;
    server.close(() => resolve(port));
  });
});
const web = await freePort(), runtime = await freePort();
assert.ok(new Set([4173, 4174, web, runtime]).size === 4);
const webOrigin = "http://127.0.0.1:" + web;
const api = "http://127.0.0.1:" + runtime + "/api/";
const manager = "webui/scripts/local-manager.mjs";
const built = process.argv.includes("--built-host");
const node = built ? file("_internal/node/bin/node.exe") : process.execPath;
if (built) {
  assert.equal(process.platform, "win32");
  await mkdir(path.dirname(node), { recursive: true });
  await copyFile(process.execPath, node);
  await copyFile(path.join(repo, "launcher/bin/workstation-upgrade/DFL-PT-WEBUI.Launcher.exe"), file("host.exe"));
  await put("profile/settings.json", JSON.stringify({ ProjectRoot: temp }));
  await put("webui/package.json", "{}");
  // Keep post-stop environment inspection in the relocation branch. The real
  // host must never probe production ports, provision dependencies or start Python.
  for (const name of ["_internal/DeepFaceLab/me.py", "_internal/DeepFaceLab/me_backend/engine.py",
    "_internal/DeepFaceLab/me_backend/network.py", ".venv/Scripts/python.exe", "_internal/python_base/python.exe"])
    await put(name, "synthetic");
  await put(".venv/pyvenv.cfg", "home = ../_internal/python_base\n");
  await put("stop.ps1", `
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object Text.UTF8Encoding($false)
$assembly = [Reflection.Assembly]::LoadFrom((Join-Path $PWD 'host.exe'))
function Get-HostClass([string]$Name) { $assembly.GetType("DflPtWebUi.Launcher.$Name", $true) }
$payload = (Get-HostClass 'PayloadRuntime')::Prepare()
$settings = [Activator]::CreateInstance((Get-HostClass 'SettingsStore'))
if ($settings.Current.ProjectRoot -ne $PWD.Path -or !(Get-HostClass 'LocalReadiness')::NeedsRelocation($PWD.Path)) { throw 'Isolation failure' }
$logs = [Activator]::CreateInstance((Get-HostClass 'LogBuffer'))
$controller = [Activator]::CreateInstance((Get-HostClass 'HostController'),[object[]]@($settings,$logs))
try {
  $bridgeType = Get-HostClass 'RpcBridge'
  $bridge = [Runtime.Serialization.FormatterServices]::GetUninitializedObject($bridgeType)
  $bridgeType.GetField('controller',[Reflection.BindingFlags]'NonPublic,Instance').SetValue($bridge,$controller)
  $dispatch = $bridgeType.GetMethod('DispatchAsync',[Reflection.BindingFlags]'NonPublic,Instance')
  $params = [System.Collections.Generic.Dictionary[string,object]]::new()
  $params.Add('expectedProjectDir',$PWD.Path)
  $params.Add('expectedPid',$env:DFL_TEST_PID)
  $dispatch.Invoke($bridge,@('stopWebUi',$params)).GetAwaiter().GetResult() | Out-Null
} catch {
  [Console]::Error.WriteLine($_.Exception.GetBaseException().Message)
  exit 1
} finally { $controller.Dispose() }
`);
}
const run = (command, ...args) => promisify(execFile)(node, [file(manager), command, ...args],
  { cwd: temp, timeout: 30000, windowsHide: true, env: { ...process.env, DFL_WEBUI_PORT: String(runtime), DFL_UI_LANG: "zh" } });
const status = async () => JSON.parse(await readFile(file("webui/.runtime/local-manager.status.json")));
const pids = state => [state.supervisorPid, state.services.runtime.pid, state.services.web.pid];
for (const dir of ["webui/server", "webui/shared", "webui/scripts", "release"]) {
  await cp(path.join(repo, dir), file(dir), { recursive: true, filter: name =>
    name === path.join(repo, dir) || name.endsWith(".mjs") });
}
await copyFile(path.join(repo, "release/version.json"), file("release/version.json"));
await copyFile(path.join(repo, "release/feedback-template.json"), file("release/feedback-template.json"));
await symlink(path.join(repo, "webui/node_modules"), file("webui/node_modules"), "junction");
await put(manager, (await readFile(file(manager), "utf8")).replaceAll("4173", String(web)).replaceAll("4174", String(runtime)));
await put("launcher/setup-runtime.ps1", "param([string]$ProjectRoot, [switch]$NoNetwork)\nexit 0");
await put("tools/dist-provenance.mjs", "process.exit(0)");
await put("webui/dist/index.html", "<title>Synthetic project</title>");
// Only the isolated child gets this activity switch. The production IPC, HTTP,
// mutation barrier, runtime and supervisor are the actual application code.
const index = "webui/server/index.mjs";
await put(index, (await readFile(file(index), "utf8")) + `
import { readFileSync } from "node:fs";
const jobs = server.activeJobs.bind(server);
server.activeJobs = () => {
  const state = readFileSync("synthetic.txt", "utf8");
  if (state === "unknown") throw new Error("无法确认任务状态");
  return state === "busy" ? [{ state: "running", runtimeIndependent: true }] : jobs();
};
`);
const activity = value => put("webui/synthetic.txt", value);
await activity("busy");
// Keep the disposable Vite cache under node_modules so React's transform
// skips prebundled dependencies even on a cold run.
const cacheDir = file("node_modules/.vite");
const vite = await createServer({ ...config, configFile: false, root: path.join(repo, "launcher/ui"),
  cacheDir, server: { host: "127.0.0.1", port: 0, strictPort: false,
    fs: { allow: [path.join(repo, "launcher/ui"), path.join(repo, "release/source-pin.json"),
      path.join(repo, "release/version.json"), cacheDir] } } });
await vite.listen();
const browser = await chromium.launch({ headless: true });
let pending, started;
console.log("Synthetic project", temp, web, runtime);
try {
  await run("start");
  started = true;
  const original = pids(await status());
  const context = await browser.newContext({ viewport: { width: 1024, height: 680 } });
  const page = await context.newPage();
  page.on("pageerror", error => console.error(error.message));
  page.on("console", message => { if (message.type() === "error") console.error(message.text()); });
  page.setDefaultTimeout(8000);
  const calls = [];
  const state = { mode: "ready", environmentStatus: "ready", projectReady: true, projectDir: temp,
    installPath: temp, webuiRunning: true, webuiPid: original[0] };
  await page.exposeFunction("dispatch", async ({ method, params }) => {
    calls.push(method);
    if (method === "openWebUi") {
      assert.equal(params.expectedProjectDir, temp);
      await run("status");
      const tab = await page.context().newPage();
      await tab.goto(webOrigin);
      assert.equal(await tab.title(), "Synthetic project");
    } else if (method === "stopWebUi") {
      assert.equal(params.expectedProjectDir, temp);
      if (built) await promisify(execFile)("powershell.exe", ["-NoProfile", "-NonInteractive", "-ExecutionPolicy",
        "Bypass", "-File", file("stop.ps1")], { cwd: temp, windowsHide: true, timeout: 25000, env: {
          ...process.env, DFL_TEST_PID: params.expectedPid, DFL_PT_LAUNCHER_DATA_DIR: file("profile") } });
      else await run("stop-guarded", params.expectedPid);
      state.webuiRunning = false;
    } else assert.ok(["getState", "checkCudaRuntime"].includes(method));
    return { state };
  });
  await page.addInitScript(() => {
    let callback;
    window.chrome ??= {};
    window.chrome.webview = { addEventListener: (_, cb) => { callback = cb; },
      postMessage: message => window.dispatch(message).then(
        result => callback({ data: { id: message.id, result } }),
        error => callback({ data: { id: message.id, error: { message: error.message } } })) };
  });
  await page.goto("http://127.0.0.1:" + vite.httpServer.address().port);
  const open = page.getByRole("button", { name: /^打开 WebUI/ });
  const stop = page.getByRole("button", { name: /^停止 WebUI/ });
  await open.hover();
  await page.screenshot({ path: file("open.png") });
  await open.click();
  await page.waitForFunction(() => !document.querySelector(".action-row.is-primary")?.disabled);
  assert.equal(calls.includes("stopWebUi"), false);
  assert.equal(calls.includes("startWebUi"), false);
  assert.equal(calls.filter(method => method === "openWebUi").length, 1);
  assert.equal(page.context().pages().length, 2, JSON.stringify({ calls, text: await page.locator("body").innerText() }));
  await stop.click();
  await page.getByRole("alert").first().waitFor();
  assert.match(await page.locator("body").innerText(), /任务正在运行/);
  await run("status");
  await assert.rejects(run("restart"), /任务正在运行/);
  await assert.rejects(run("stop-guarded", "0"), /管理器已变化/);
  await activity("unknown");
  await assert.rejects(run("stop"), /无法确认任务状态/);
  await activity("idle");
  const response = await fetch(api + "health");
  const { data } = await response.json();
  pending = request(api + "media-recovery/preview", { method: "POST", headers: {
    cookie: response.headers.get("set-cookie").split(";")[0], "x-dfl-project": data.project.id,
    "x-dfl-instance": data.instanceId, "content-type": "application/json" } });
  pending.on("error", () => {});
  pending.write("{");
  await delay(100);
  await assert.rejects(run("stop"), /写入/);
  pending.destroy();
  await delay(200);
  assert.deepEqual(pids(await status()), original);
  console.log("PASS reopen, busy, unknown, stale PID, unfinished HTTP write", original);
  await run("restart");
  const restarted = pids(await status());
  assert.ok(restarted.every((pid, i) => pid && pid !== original[i]));
  state.webuiPid = restarted[0];
  await page.reload();
  await stop.click();
  await page.getByRole("button", { name: /^启动 WebUI/ }).waitFor();
  assert.equal((await status()).state, "stopping");
  started = false;
  console.log("PASS guarded idle restart and explicit stop", restarted);
  await put("webui/.runtime/projects.json", "{damaged");
  await run("start");
  started = true;
  assert.equal((await status()).services.runtime.state, "recovery");
  await run("stop");
  started = false;
  assert.equal(await readFile(file("webui/.runtime/projects.json"), "utf8"), "{damaged");
  console.log("PASS recovery page shutdown preserves damaged project registry");
} finally {
  pending?.destroy();
  await activity("idle");
  if (started) await run("stop").catch(error => console.error(error.message));
  await browser.close();
  await vite.close();
  await unlink(file("webui/node_modules"));
}
