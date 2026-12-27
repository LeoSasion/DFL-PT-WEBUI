import { execFile, spawn } from "node:child_process";
import path from "node:path";
import { promisify } from "node:util";
import { PATHS } from "./paths.mjs";

const execute = promisify(execFile);
async function helperProcesses(roots) {
  const probe = path.join(PATHS.webuiRoot, "python", "job_process_evidence.py");
  const { stdout } = await execute(PATHS.python, ["-I", "-B", "-S", probe, "--tree", ...roots.map(String)],
    { windowsHide:true, timeout:3000, maxBuffer:4 * 1024 * 1024 });
  const rows = JSON.parse(stdout);
  if (!Array.isArray(rows) || !rows.every(row => Number.isSafeInteger(row?.pid)
      && Number.isSafeInteger(row.parent) && /^\d+$/.test(row.created))) throw new Error("Invalid process evidence");
  return rows;
}

async function powershellProcesses() {
  const executable = path.join(process.env.SystemRoot || "C:\\Windows", "System32", "WindowsPowerShell", "v1.0", "powershell.exe");
  const script = "Get-CimInstance Win32_Process | ForEach-Object { [pscustomobject]@{ pid=$_.ProcessId; parent=$_.ParentProcessId; created=$_.CreationDate.ToUniversalTime().Ticks.ToString() } } | ConvertTo-Json -Compress";
  const { stdout } = await execute(executable, ["-NoProfile", "-NonInteractive", "-Command", script],
    { windowsHide: true, timeout: 15000, maxBuffer: 4 * 1024 * 1024 });
  const value = JSON.parse(stdout.replace(/^\uFEFF/, ""));
  return Array.isArray(value) ? value : [value];
}

function descendants(processes, rootPid) {
  const ids = new Set([rootPid]);
  let changed = true;
  while (changed) {
    changed = false;
    for (const item of processes) if (ids.has(item.parent) && !ids.has(item.pid)) {
      ids.add(item.pid); changed = true;
    }
  }
  return processes.filter(item => ids.has(item.pid));
}

// The Windows venv executable is a launcher; its interpreter is a child process.
// Callers retain their reservation until this promise AND the child's close event.
export async function terminateChildProcessTree(child) {
  if (!Number.isSafeInteger(child?.pid) || child.pid <= 0) return Promise.resolve();
  if (process.platform !== "win32") {
    child.kill("SIGTERM");
    return Promise.resolve();
  }
  // Use the same clock and precision for both snapshots. Fall back before
  // termination only, never mix native FILETIME with CIM creation timestamps.
  let snapshot = helperProcesses;
  let original;
  try { original = await snapshot([child.pid]); }
  catch {
    snapshot = powershellProcesses;
    original = descendants(await snapshot(), child.pid);
  }
  if (!original.length) return;
  const tree = new Map(original.map(item => [item.pid, item]));
  const root = tree.get(child.pid);
  // A child older than its recorded parent indicates a recycled parent PID.
  // That relationship does not give us control of the older process.
  if ((root && child.spawnfile && root.parent !== process.pid) ||
      original.some(row => tree.has(row.parent) && BigInt(row.created) < BigInt(tree.get(row.parent).created)))
    throw new Error("无法确认后台工具进程的归属");
  // Never send taskkill to a launcher that has already exited. Its PID can
  // be recycled while a snapshot is in flight. Still verify any descendants.
  const exited = !root || child.exitCode != null || child.signalCode != null;
  const result = exited ? { code:"exited", detail:"" } : await new Promise((resolve, reject) => {
    const executable = path.join(process.env.SystemRoot || "C:\\Windows", "System32", "taskkill.exe");
    const killer = spawn(executable, ["/PID", String(child.pid), "/T", "/F"],
      { windowsHide: true, stdio: ["ignore", "ignore", "pipe"] });
    let detail = "";
    killer.stderr.on("data", chunk => { detail = (detail + chunk).slice(-2000); });
    killer.once("error", reject);
    killer.once("close", code => resolve({code, detail}));
  });
  // taskkill may report a nonzero code after killing the interpreter makes its
  // launcher exit by itself. Verify every observed process identity, never
  // accept that code alone or confuse a reused PID with the original process.
  for (let attempt = 0; attempt < 3; attempt++) {
    const after = await snapshot(original.map(item => item.pid));
    const created = new Map(after.map(item => [item.pid, item.created]));
    const owned = new Set(original.filter(item => !created.has(item.pid) || created.get(item.pid) === item.created)
      .map(item => item.pid));
    if (!after.some(item => owned.has(item.pid) || owned.has(item.parent))) return;
    if (attempt < 2) await new Promise(resolve => setTimeout(resolve, 100));
  }
  throw new Error(`无法确认任务进程树已停止（taskkill ${result.code}）：${result.detail.trim()}`);
}
