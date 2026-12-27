import { createHash } from "node:crypto";
import { checkRoleWrites } from "./media-mutation.mjs";
import { lstat, open, readFile, readdir, realpath } from "node:fs/promises";
import path from "node:path";
import { PATHS } from "./paths.mjs";
import { buildDflEnvironment } from "./environment.mjs";
import { runHelperProcess } from "./helper-process.mjs";
import { listAlignedRepairBackups, previewRepairRestore, restoreAlignedRepair, invalidateAnalysis } from "./asset-manager.mjs";

const hash = data => createHash("sha256").update(data).digest("hex");
const batchId = /^faceset-[0-9a-f]{32}$/;
const unsafe = () => fail("恢复路径无效或已重定向", "MEDIA_RECOVERY_PATH");
function fail(message, code = "MEDIA_RECOVERY_CONFLICT") {
  throw Object.assign(new Error(message), { code, status: 409 });
}
function checkProject(projectId) {
  if (!projectId || projectId !== PATHS.activeProject.id)
    fail("当前项目已变化，请重新打开恢复记录", "MEDIA_RECOVERY_PROJECT");
}

// Walk only paths the server constructed. Never resolve through a redirected ancestor.
async function ordinary(target, file = false) {
  const relative = path.relative(PATHS.workspaceRoot, target);
  if (path.isAbsolute(relative) || relative.startsWith("..")) unsafe();
  const parts = relative ? relative.split(path.sep) : [];
  let current = PATHS.workspaceRoot, info;
  for (let i = -1; i < parts.length; ++i) {
    if (i >= 0) current = path.join(current, parts[i]);
    try { info = await lstat(current, { bigint: true }); }
    catch (error) { if (error.code === "ENOENT" && i >= 0) return null; throw error; }
    if (info.isSymbolicLink() || !(file && i === parts.length - 1 ? info.isFile() : info.isDirectory())
        || path.relative(current, await realpath(current))) unsafe();
  }
  return info;
}

async function children(directory) {
  return await ordinary(directory) ? readdir(directory, { withFileTypes: true }) : [];
}

async function readBatch(file, id, directory) {
  return readBatchReceipt(file,id,directory,await ordinary(file,true));
}

// The caller walks ordinary directories under the project. Bind the opened
// handle to the entry it inspected, including for read-only size inventories.
export async function readBatchReceipt(file, id, directory, info) {
  if (!info?.isFile() || info.size > 128n * 1024n * 1024n || info.nlink !== 1n) unsafe();
  const handle = await open(file, "r");
  try {
    const opened = await handle.stat({ bigint: true });
    if (opened.ino !== info.ino || opened.dev !== info.dev || opened.size !== info.size) unsafe();
    const raw = await handle.readFile();
    const receipt = JSON.parse(raw.toString("utf8"));
    if (receipt.schema !== 1 || receipt.id !== id || receipt.input_name !== path.basename(directory)
        || typeof receipt.operation !== "string" || typeof receipt.state !== "string"
        || !Array.isArray(receipt.entries) || !Array.isArray(receipt.additions ?? [])
        || receipt.entries.some(item => typeof item?.source !== "string")
        || receipt.additions?.some(item => typeof item?.target !== "string")) unsafe();
    return { receipt, digest: hash(raw), time: info.mtime.toISOString() };
  } finally { await handle.close(); }
}

async function inventory(projectId, pendingOnly = false) {
  checkProject(projectId);
  const rows = [], issues = [];
  const relative = target => path.relative(PATHS.workspaceRoot, target).split(path.sep).join("/");
  const locks = new Map();
  const append = (row, privateData) => {
    const key = hash(JSON.stringify([projectId, row.location, row.id, row.name, row.undo]));
    rows.push({ row: { ...row, key }, ...privateData });
  };
  async function history(side, directory, kind = "history") {
    const root = directory + "_" + kind;
    const location = relative(root);
    let childrenOfRoot;
    try { childrenOfRoot = await children(root); }
    catch { issues.push(location); return; }
    if (pendingOnly && !locks.has(directory)) {
      const file = path.join(directory, ".faceset-transaction.lock");
      locks.set(directory, null);
      try {
        const info = await ordinary(file, true);
        if (info) {
          if (info.nlink !== 1n || info.size !== 40n) unsafe();
          const id = await readFile(file, "ascii");
          if (!batchId.test(id)) unsafe();
          locks.set(directory, id);
        }
      } catch { issues.push(relative(file)); }
    }
    for (const entry of childrenOfRoot) {
      if (!batchId.test(entry.name)) continue;
      const id = entry.name, file = path.join(root, id, "receipt.json");
      try {
        if (!entry.isDirectory() || !await ordinary(directory)) unsafe();
        const { receipt, digest, time } = await readBatch(file, id, directory);
        const resumed = receipt.state === "committed" && receipt.recovery_pid !== undefined;
        const lockPending = locks.get(directory) === id;
        if (lockPending) locks.set(directory, null);
        if (pendingOnly && !lockPending && !resumed &&
            ["committed", "rolled_back", "failed_before_commit"].includes(receipt.state)) continue;
        const created = await ordinary(path.dirname(file));
        const additions = receipt.additions ?? [];
        const group = /^[a-f0-9]{32}$/.test(receipt.group_id) ? receipt.group_id : null;
        append({ side, kind:"batch", operation:receipt.operation, state:resumed ? "recovering" : receipt.state, id,
          ...(pendingOnly && { lockPending }),
          location, time:created?.birthtimeMs > 0n ? created.birthtime.toISOString() : time,
          group, originalCount:receipt.entries.length, addedCount:additions.length,
          originals:receipt.entries.slice(0, 4).map(item => item.source),
          added:additions.slice(0, 4).map(item => item.target) }, { file, directory, digest });
      } catch { issues.push(location + "/" + id); }
    }
  }
  for (const side of ["src", "dst"]) {
    const frames = path.join(PATHS.workspaceRoot, "data_" + side);
    const aligned = path.join(frames, "aligned");
    await history(side, frames);
    await history(side, aligned);
    await history(side, aligned, "trash");
    await history(side, aligned + "_debug");
    await history(side, aligned + "_xseg");
    try {
      for (const entry of await children(aligned)) {
        if (!/^.+_history$/.test(entry.name)) continue;
        const person = entry.name.slice(0, -8);
        if (!person || /[. ]$|[\\/:]/.test(person)) continue;
        await history(side, path.join(aligned, person));
      }
    } catch { issues.push(relative(aligned)); }
    if (pendingOnly) continue;
    try {
      for (const kind of ["alignment-backups","alignment-restores"]) {
        await ordinary(path.join(PATHS.runtimeRoot, kind, side));
      }
      for (const item of await listAlignedRepairBackups(side)) {
        const { name, undo, token:id } = item;
        const base = path.join(PATHS.runtimeRoot, undo ? "alignment-restores" : "alignment-backups", side);
        const file = path.join(base, id, name);
        const info = await ordinary(file, true);
        if (!info || info.nlink !== 1n) unsafe();
        const created = await ordinary(path.dirname(file));
        append({ side, id, name, undo, kind:"repair", operation:undo ? "undo" : "repair",
          location:relative(base), time:created?.birthtimeMs > 0n ? created.birthtime.toISOString() : info.mtime.toISOString(),
          originalCount:1, addedCount:0,
          state:"snapshot", originals:[name], added:[] }, { file, directory:aligned });
      }
    } catch { issues.push(side.toUpperCase() + " · alignment"); }
  }
  for (const [directory, id] of locks) {
    if (id) issues.push(relative(path.join(directory, ".faceset-transaction.lock")));
  }
  rows.sort((a,b) => b.row.time.localeCompare(a.row.time) || a.row.key.localeCompare(b.row.key));
  return { rows, issues };
}

export async function listMediaRecovery(projectId) {
  const { rows, issues } = await inventory(projectId);
  return { projectId, rows:rows.map(item => item.row), issues };
}

export async function listPendingMediaRecovery(projectId = PATHS.activeProject.id) {
  const { rows, issues } = await inventory(projectId, true);
  return { projectId, rows:rows.map(item => item.row), issues };
}

async function transaction(item, withdraw, preview) {
  const { row, file, directory, digest } = item;
  if (!await ordinary(file, true) || !await ordinary(directory)) unsafe();
  const args = ["-B", PATHS.dflMain, "util", "--input-dir", directory, "--recover-receipt", file,
    "--receipt-sha256", digest, "--recovery-summary", ...(preview ? ["--dry-run"] : []),
    ...(withdraw ? ["--withdraw-added"] : [])];
  const result = await runHelperProcess(PATHS.python, args, { cwd:PATHS.dflRoot,
    env:buildDflEnvironment("current"), label:"恢复素材", timeoutMs: 1800000 });
  if (result.code !== 0) fail("无法核验恢复批次，请检查文件变动、目录锁和任务状态");
  const summary = JSON.parse(result.stdout);
  if (summary.id !== row.id || summary.input_name !== path.basename(directory)
      || summary.dry_run !== preview || summary.original_count !== row.originalCount
      || summary.added_count !== row.addedCount || !Array.isArray(summary.conflicts)
      || (!preview && summary.state !== "rolled_back")) fail("恢复回执不匹配，请重新读取");
  return summary;
}

async function inspect(body) {
  if (!body || typeof body.key !== "string" || typeof body.withdrawAdded !== "boolean")
    fail("请选择恢复批次和恢复范围");
  const { rows } = await inventory(body.projectId);
  const item = rows.find(({ row }) => row.key === body.key);
  if (!item) fail("找不到本项目的恢复记录，请刷新");
  const { row } = item;
  if (body.withdrawAdded && !row.addedCount) fail("此批次没有新增文件");
  let reviewed;
  if (row.kind === "batch") reviewed = await transaction(item, body.withdrawAdded, true);
  else {
    await ordinary(item.directory);
    reviewed = await previewRepairRestore(row.side, row.id, encodeURIComponent(row.name), row.undo);
  }
  const scopeLocked = reviewed.scope_locked === true;
  const revision = hash(JSON.stringify([body.projectId, row.key, item.digest,
    scopeLocked ? reviewed.withdraw_added : body.withdrawAdded, reviewed]));
  const preview = { row, revision, conflicts:reviewed.conflicts ?? [],
    affectedCount:reviewed.affected_count ?? 1, dependencies:reviewed.dependencies ?? [],
    lockPending:reviewed.lock_pending === true, withdrawAdded:reviewed.withdraw_added === true, scopeLocked,
    completed:reviewed.reused === true && !reviewed.lock_pending,
    ...(row.kind === "repair" && { currentRevision:reviewed.currentRevision, backupRevision:reviewed.backupRevision }) };
  return { item, reviewed, preview };
}

export async function previewMediaRecovery(body) {
  return (await inspect(body)).preview;
}

export async function applyMediaRecovery(body) {
  if (body?.confirm !== true || !body.revision) fail("请先预览并确认恢复范围");
  const { item, reviewed, preview } = await inspect(body);
  const { row } = item;
  await checkRoleWrites(row.side);
  if (body.revision !== preview.revision || preview.conflicts.length || preview.completed ||
      (preview.scopeLocked && preview.withdrawAdded !== body.withdrawAdded))
    fail("预览已过期或存在冲突，请重新核对");
  if (!reviewed.reused && (!row.originalCount || preview.withdrawAdded) && !body.withdrawAdded)
    fail("只有新增文件，请明确选择撤回新增文件");
  if (row.kind === "repair") {
    await ordinary(path.join(PATHS.runtimeRoot, "alignment-restores", row.side));
    return restoreAlignedRepair(row.side, row.id, encodeURIComponent(row.name), reviewed);
  }
  try {
    const result = await transaction(item, body.withdrawAdded, false);
    return { restored:true, id:row.id, withdrawn:result.withdraw_added, reused:result.reused };
  } finally { invalidateAnalysis(row.side); }
}
