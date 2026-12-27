import { spawn, spawnSync } from "node:child_process";
import {
  closeSync,
  existsSync,
  mkdirSync,
  lstatSync,
  openSync,
  readFileSync,
  renameSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import net from "node:net";
import { randomUUID } from "node:crypto";
import { tmpdir } from "node:os";
import { MANAGED_STOP_EXIT } from "../server/runtime-stop.mjs";
import { openRecovery, projectStartup } from "./project-recovery.mjs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const scriptPath = fileURLToPath(import.meta.url);
const webuiRoot = path.resolve(path.dirname(scriptPath), "..");
const projectRoot = path.resolve(webuiRoot, "..");
const runtimeRoot = path.join(webuiRoot, ".runtime");
const logsRoot = path.join(runtimeRoot, "logs");
const pidPath = path.join(runtimeRoot, "local-manager.pid");
const statusPath = path.join(runtimeRoot, "local-manager.status.json");
const stopPipe = id => process.platform === "win32"
  ? "\\\\.\\pipe\\dfl-stop-" + id : path.join(tmpdir(), "dfl-stop-" + id);
const viteEntry = path.join(webuiRoot, "node_modules", "vite", "bin", "vite.js");
const serverEntry = path.join(webuiRoot, "server", "index.mjs");
const buildVerifier = path.join(projectRoot, "tools", "dist-provenance.mjs");
const appOrigin = "http://127.0.0.1:4173";
const runtimeOrigin = "http://127.0.0.1:4174";
const managedPorts = [4173, 4174];
const command = process.argv[2] ?? "start";
const outputLanguage = process.env.DFL_UI_LANG === "en" ? "en" : "zh";
const message = (zh, en) => outputLanguage === "en" ? en : zh;
export const PLANNED_RESTART_EXIT_CODE = 75;

export function classifyServiceExit({ code, signal, failures = [], now = Date.now() }) {
  if (code === PLANNED_RESTART_EXIT_CODE && !signal) {
    return {
      plannedRestart: true,
      failures: [...failures],
      delay: 0,
      shouldStopSupervisor: false,
    };
  }
  const recentFailures = failures.filter((time) => now - time < 60_000);
  recentFailures.push(now);
  return {
    plannedRestart: false,
    failures: recentFailures,
    delay: Math.min(500 * (2 ** (recentFailures.length - 1)), 8000),
    shouldStopSupervisor: recentFailures.length > 5,
  };
}

function prepareRuntime() {
  for (const directory of [runtimeRoot, logsRoot]) {
    const info = lstatSync(directory, { throwIfNoEntry: false });
    if (info && !info.isDirectory()) throw new Error("WebUI 管理目录不是普通目录，已停止操作。");
    if (!info) mkdirSync(directory);
  }
}

function timestamp() {
  return new Date().toISOString().replaceAll(":", "-").replace(/\.\d{3}Z$/, "");
}

function writeJsonAtomic(target, value) {
  const temporary = `${target}.${process.pid}.tmp`;
  writeFileSync(temporary, `${JSON.stringify(value, null, 2)}\n`, "utf8");
  renameSync(temporary, target);
}

function readManagerPid() {
  try {
    const value = Number.parseInt(readFileSync(pidPath, "utf8").trim(), 10);
    return Number.isInteger(value) && value > 0 ? value : null;
  } catch {
    return null;
  }
}

function isProcessAlive(pid) {
  if (!pid) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    // A manager launched by an elevated terminal is still alive when a normal
    // desktop BAT receives EPERM while probing it. Only the supervisor's
    // own control channel may accept a stop request.
    if (error?.code === "EPERM") return true;
    return false;
  }
}

async function fetchOk(url, timeoutMs = 1200) {
  try {
    const response = await fetch(url, { signal: AbortSignal.timeout(timeoutMs) });
    return response.ok;
  } catch {
    return false;
  }
}

export function matchesRuntimeIdentity(payload, expectedDflRoot = path.join(projectRoot, "_internal", "DeepFaceLab")) {
  const health = payload?.data ?? payload;
  const dflRoot = health?.runtime?.current?.dflRoot;
  if (health?.service !== "DFL-PT-WEBUI Local Runtime" || typeof dflRoot !== "string") return false;
  const normalize = (value) => {
    const resolved = path.resolve(value);
    return process.platform === "win32" ? resolved.toLowerCase() : resolved;
  };
  return normalize(dflRoot) === normalize(expectedDflRoot);
}

export function ownsManagerRecord(pid, details, expectedLogsRoot = logsRoot, now = Date.now()) {
  if (!pid || details?.supervisorPid !== pid || typeof details.logFile !== "string") return false;
  const age = now - Date.parse(details.updatedAt);
  const relativeLog = path.relative(expectedLogsRoot, path.resolve(details.logFile));
  return Number.isFinite(age) && age >= -5000 && age < 10000
    && relativeLog !== "" && !relativeLog.startsWith("..") && !path.isAbsolute(relativeLog);
}

async function getRuntimeIdentity() {
  try {
    const response = await fetch(`${runtimeOrigin}/api/health`, { redirect: "error", signal: AbortSignal.timeout(1200) });
    if (!response.ok) return { reachable: true, matches: false };
    const payload = await response.json();
    return { reachable: true, matches: matchesRuntimeIdentity(payload), recovery: payload.recovery === true,
      instanceId: payload.data?.instanceId };
  } catch {
    return { reachable: false, matches: false };
  }
}

async function getLocalStatus() {
  const pid = readManagerPid();
  const [webOnline, runtimeIdentity] = await Promise.all([
    fetchOk(appOrigin),
    getRuntimeIdentity(),
  ]);
  let details = null;
  try {
    details = JSON.parse(readFileSync(statusPath, "utf8"));
  } catch {
    // Status is optional while a supervisor is starting.
  }
  const managerAlive = isProcessAlive(pid) && ownsManagerRecord(pid, details);
  return {
    pid,
    managerAlive,
    webOnline,
    runtimeOnline: runtimeIdentity.matches,
    instanceId: runtimeIdentity.instanceId,
    recovery: runtimeIdentity.matches && runtimeIdentity.recovery,
    runtimeUntrusted: runtimeIdentity.reachable && !runtimeIdentity.matches,
    managed: managerAlive,
    details,
  };
}

function printStatus(status) {
  const state = status.webOnline && status.runtimeOnline
    ? message("在线", "online")
    : status.webOnline || status.runtimeOnline
      ? message("部分在线", "partially online")
      : message("离线", "offline");
  console.log(`[WebUI] ${state}`);
  if (status.recovery) console.log(message("  仅项目恢复页在线，工作任务未启动。", "  Project recovery only. Jobs disabled."));
  console.log(`  Web:     ${status.webOnline ? message("在线", "online") : message("离线", "offline")}  ${appOrigin}`);
  console.log(`  Runtime: ${status.runtimeOnline ? message("在线", "online") : message("离线", "offline")}  ${runtimeOrigin}`);
  console.log(`  ${message("管理器", "Manager")}: ${status.managerAlive ? message(`运行中（PID ${status.pid}）`, `running (PID ${status.pid})`) : message("未运行", "not running")}`);
  if (status.details?.logFile) console.log(`  ${message("日志", "Log")}: ${status.details.logFile}`);
  if (status.runtimeUntrusted) console.log(message(
    "  端口 4174 的服务属于其他项目或无法确认身份。请检查其来源。",
    "  The service on port 4174 belongs to another project or has an unverified identity.",
  ));
}

export function ensureClientBuild({ online = false } = {}) {
  const result = spawnSync(process.execPath, [buildVerifier, online ? "check" : "ensure"], {
    cwd: projectRoot, stdio: "inherit", windowsHide: true,
  });
  if (result.status !== 0) throw result.error ?? new Error(online
    ? message("界面核验失败，请先停止服务再重新启动。", "Interface verification failed. Stop the services before restarting.")
    : message("界面核验或重建失败，请检查日志并修复依赖。", "Interface verification or build failed. Check the log and repair dependencies."));
}

function canBind(port) {
  return new Promise((resolve) => {
    const server = net.createServer();
    server.unref();
    server.once("error", () => resolve(false));
    server.listen({ host: "127.0.0.1", port, exclusive: true }, () => {
      server.close(() => resolve(true));
    });
  });
}

async function assertPortsAvailable() {
  const results = await Promise.all(managedPorts.map(async (port) => ({
    port,
    available: await canBind(port),
  })));
  const occupied = results.filter((item) => !item.available).map((item) => item.port);
  if (occupied.length) {
    throw new Error(
      message(
        `端口 ${occupied.join("、")} 已被其他进程占用。为保护现有任务，管理器不会自动结束未知进程。`,
        `Ports ${occupied.join(", ")} are owned by another process. The manager will not stop unknown processes.`,
      ),
    );
  }
}

async function waitForReady(timeoutMs = 20000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const status = await getLocalStatus();
    if (status.webOnline && status.runtimeOnline) return status;
    await new Promise((resolve) => setTimeout(resolve, 300));
  }
  throw new Error(message(
    "WebUI 启动超时，请查看 .runtime/logs 下的最新日志",
    "WebUI startup timed out; check the latest log under .runtime/logs",
  ));
}

async function startManager() {
  const existing = await getLocalStatus();
  if (existing.webOnline && existing.runtimeOnline) {
    if (!existing.recovery) ensureClientBuild({ online: true });
    printStatus(existing);
    if (!existing.managerAlive) {
      console.log(message(
        "[WebUI] 检测到未受管理的兼容服务；未重复启动。",
        "[WebUI] Compatible unmanaged services detected; no duplicate services were started.",
      ));
    }
    return;
  }
  if (existing.managerAlive) {
    throw new Error(message(
      `管理器 PID ${existing.pid} 仍在运行，但服务未就绪；请先选择“重启”。`,
      `Manager PID ${existing.pid} is running, but its services are not ready; choose Restart first.`,
    ));
  }

  await assertPortsAvailable();
  const runtimeSetup = path.join(projectRoot, "launcher", "setup-runtime.ps1");
  const runtimeResult = spawnSync("powershell.exe", [
    "-NoLogo", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
    "-File", runtimeSetup, "-ProjectRoot", projectRoot, "-NoNetwork",
  ], { cwd: projectRoot, stdio: "inherit", windowsHide: true });
  if (runtimeResult.status !== 0) throw new Error(message(
    "本地 PyTorch 运行环境校验失败。请检查 launcher/setup-runtime.ps1 的输出。",
    "Local PyTorch runtime validation failed. Check the setup-runtime.ps1 output.",
  ));
  // The standalone recovery page needs neither Vite nor the production
  // interface. Verify before entering the full workstation instead.
  if (projectStartup(projectRoot).ready) ensureClientBuild();

  const logFile = path.join(logsRoot, `local-manager-${timestamp()}.log`);
  const logHandle = openSync(logFile, "a");
  const child = spawn(
    process.execPath,
    [scriptPath, "supervise"],
    {
      cwd: webuiRoot,
      detached: true,
      env: {
        ...process.env,
        DFL_WEBUI_MANAGER_LOG: logFile,
      },
      stdio: ["ignore", logHandle, logHandle],
      windowsHide: true,
    },
  );
  child.unref();
  closeSync(logHandle);

  const ready = await waitForReady();
  printStatus(ready);
}

async function requestStop(expectedPid) {
  const current = await getLocalStatus();
  if (expectedPid !== undefined && (!current.managerAlive || String(current.pid) !== expectedPid))
    throw new Error("管理器已变化，请重新检查状态。");
  if (current.runtimeUntrusted) throw new Error(message(
    "端口 4174 的服务属于其他项目或无法确认身份，不能由当前管理器结束。",
    "The runtime service belongs to another project or has an unverified identity; this manager cannot stop it.",
  ));
  if (!current.managerAlive) {
    if (current.webOnline || current.runtimeOnline || isProcessAlive(current.pid)) {
      throw new Error(message(
        "检测到未受当前管理器控制的服务，请先确认其来源后再结束。",
        "Services not owned by this manager were detected; verify their source before stopping them.",
      ));
    }
    await assertPortsAvailable();
    console.log(message("[WebUI] 已处于停止状态。", "[WebUI] Already stopped."));
    return;
  }

  const { stopChannel, state, projectRoot: owner } = current.details;
  if (!current.runtimeOnline || state !== "running" || owner !== projectRoot
      || !/^[0-9a-f-]{36}$/.test(stopChannel) || (!current.recovery && !/^[0-9a-f]{32}$/.test(current.instanceId)))
    throw new Error("服务身份或安全停止协议未确认。已保留后台，请检查服务版本及任务状态。");
  const deadline = Date.now() + 12000;
  await new Promise((resolve, reject) => {
    const socket = net.createConnection(stopPipe(stopChannel));
    socket.setTimeout(10000, () => socket.destroy(new Error("停止结果未知，请查看服务状态。")));
    socket.once("error", reject);
    socket.once("connect", () => socket.write(JSON.stringify({
      pid: current.pid, instanceId: current.recovery ? "recovery" : current.instanceId, deadline: deadline - 5000,
    }) + "\n"));
    let result = "";
    socket.on("data", data => { result += data; });
    socket.once("end", () => result === "stopped" ? resolve() : reject(new Error(result || "停止结果未知。")));
  });
  while (Date.now() < deadline && isProcessAlive(current.pid)) {
    await new Promise((resolve) => setTimeout(resolve, 250));
  }

  if (isProcessAlive(current.pid)) throw new Error("管理器尚未退出，请检查状态。");
  await assertPortsAvailable();
  console.log(message("[WebUI] 已停止。", "[WebUI] Stopped."));
}

async function runSupervisor() {
  writeFileSync(pidPath, `${process.pid}\n`, "utf8");
  const logFile = process.env.DFL_WEBUI_MANAGER_LOG ?? null;
  const startedAt = new Date().toISOString();
  let stopping = false;
  let statusTimer;
  const stopChannel = randomUUID();
  let recovery, stopReply;

  const services = [
    {
      id: "runtime",
      label: "Runtime",
      args: [serverEntry],
      child: null,
      restarts: 0,
      failures: [],
      resetTimer: null,
      restartTimer: null,
      state: "starting",
    },
    {
      id: "web",
      label: "Web",
      args: [
        viteEntry,
        "preview",
        "--host",
        "127.0.0.1",
        "--port",
        "4173",
        "--strictPort",
        "--configLoader",
        "runner",
      ],
      child: null,
      restarts: 0,
      failures: [],
      resetTimer: null,
      restartTimer: null,
      state: "starting",
    },
  ];

  const persistStatus = () => {
    writeJsonAtomic(statusPath, {
      supervisorPid: process.pid,
      stopChannel,
      projectRoot,
      startedAt,
      updatedAt: new Date().toISOString(),
      state: stopping ? "stopping" : "running",
      logFile,
      urls: {
        web: appOrigin,
        runtime: runtimeOrigin,
      },
      services: Object.fromEntries(services.map((service) => [
        service.id,
        {
          pid: service.child?.pid ?? null,
          state: service.state,
          restarts: service.restarts,
        },
      ])),
    });
  };

  const shutdown = (exitCode = 0) => {
    if (stopping) return;
    stopping = true;
    clearInterval(statusTimer);
    control.close();
    for (const service of services) {
      clearTimeout(service.resetTimer);
      clearTimeout(service.restartTimer);
      // The runtime exits itself after flushing. Only the preview child is disposable.
      if (service.id === "web" && service.child?.exitCode === null) service.child.kill();
      service.state = "stopped";
    }
    persistStatus();
    try {
      if (existsSync(pidPath)) unlinkSync(pidPath);
    } catch {
      // The next start validates stale files against the live PID.
    }
    stopReply?.("stopped");
    process.exitCode = exitCode;
    setTimeout(() => process.exit(exitCode), 250).unref();
  };

  const launch = (service) => {
    if (stopping) return;
    service.state = service.restarts ? "restarting" : "starting";
    service.child = spawn(process.execPath, service.args, {
      cwd: webuiRoot,
      env: process.env,
      stdio: service.id === "runtime" ? ["ignore", "inherit", "inherit", "ipc"] : "inherit",
      windowsHide: true,
    });
    console.log(
      `[local-manager] ${service.label} started (PID ${service.child.pid}, restart ${service.restarts})`,
    );
    service.state = "running";
    clearTimeout(service.resetTimer);
    service.resetTimer = setTimeout(() => {
      service.failures = [];
    }, 30000);
    service.child.once("error", (error) => {
      console.error(`[local-manager] ${service.label} error`, error);
    });
    service.child.on("message", reply => {
      if (reply?.type === "stop-refused") stopReply?.(reply.reason || "任务状态未确认。");
    });
    service.child.once("exit", (code, signal) => {
      if (stopping) return;
      if (service.id === "runtime") {
        if (code === MANAGED_STOP_EXIT && !signal && stopReply) return shutdown();
        stopReply?.("运行时意外退出，未确认安全停止。");
      }
      const exitPlan = classifyServiceExit({
        code,
        signal,
        failures: service.failures,
      });
      service.failures = exitPlan.failures;
      if (exitPlan.plannedRestart) {
        service.state = "restarting";
        console.log(
          `[local-manager] ${service.label} requested a planned restart (exit ${code})`,
        );
      } else {
        service.state = "crashed";
        console.error(
          `[local-manager] ${service.label} exited (${signal ?? code ?? "unknown"})`,
        );
      }
      if (exitPlan.shouldStopSupervisor) {
        console.error(
          `[local-manager] ${service.label} crashed too often; suspending child restarts`,
        );
        if (service.id === "runtime") shutdown(1);
        return;
      }
      service.restarts += 1;
      service.restartTimer = setTimeout(() => launch(service), exitPlan.delay);
    });
  };

  const requestIdleExit = ({ pid, instanceId, deadline }, reply) => {
    if (pid !== process.pid || stopping || stopReply || !(deadline >= Date.now() && deadline <= Date.now() + 8000))
      return reply("已有停止请求或确认已过期，请重新检查状态。");
    stopReply = result => { stopReply = null; reply(result); };
    if (recovery && !recovery.busy && instanceId === "recovery") {
      void recovery.close().then(() => shutdown(), () => stopReply("恢复页面未能关闭。"));
      return;
    }
    const runtime = services[0].child;
    if (!runtime?.connected) return stopReply("无法确认运行时状态，服务将保留。");
    runtime.send({ type: "stop-if-idle", instanceId, deadline }, error => {
      if (error) stopReply?.("无法确认运行时状态，服务将保留。");
    });
  };
  const control = net.createServer(socket => {
    socket.on("error", () => socket.destroy());
    socket.setTimeout(12000, () => socket.destroy());
    let buffer = "";
    socket.on("data", chunk => {
      buffer += chunk;
      if (buffer.length > 256) return socket.destroy();
      if (!buffer.endsWith("\n")) return;
      socket.pause();
      try { requestIdleExit(JSON.parse(buffer), result => socket.end(result)); }
      catch { socket.destroy(); }
    });
  });
  await new Promise((resolve, reject) => {
    control.once("error", reject);
    control.listen(stopPipe(stopChannel), resolve);
  });
  const launchServices = () => { recovery = null; if (!stopping) services.forEach(launch); };
  if (projectStartup(projectRoot).ready) launchServices();
  else {
    for (const service of services) service.state = "recovery";
    try {
      recovery = await openRecovery(projectRoot, () => {
        ensureClientBuild();
        launchServices();
      }, managedPorts);
    } catch (error) {
      control.close();
      throw error;
    }
  }
  persistStatus();
  statusTimer = setInterval(persistStatus, 2000);
  const signalStop = () => requestStop(String(process.pid)).catch(error => console.error(error.message));
  process.on("SIGINT", signalStop);
  process.on("SIGTERM", signalStop);
}

async function main() {
  prepareRuntime();
  delete process.env.WORKSPACE;
  delete process.env.DFL_WORKSPACE;
  delete process.env.DFL_ACTIVE_PROJECT_ID;
  if (command === "supervise") {
    await runSupervisor();
    return;
  }
  if (command === "start") {
    await startManager();
    return;
  }
  if (command === "stop" || command === "stop-guarded") {
    await requestStop(command === "stop-guarded" ? process.argv[3] ?? "" : undefined);
    return;
  }
  if (command === "restart") {
    await requestStop();
    await startManager();
    return;
  }
  if (command === "status") {
    const status = await getLocalStatus();
    printStatus(status);
    process.exitCode = status.webOnline && status.runtimeOnline ? 0 : 1;
    return;
  }
  throw new Error(message(`未知操作：${command}`, `Unknown action: ${command}`));
}

if (process.argv[1] && path.resolve(process.argv[1]) === scriptPath) {
  main().catch((error) => {
    console.error(`[WebUI] ${error.message}`);
    process.exitCode = 1;
  });
}
