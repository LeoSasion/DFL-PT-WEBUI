import { AsyncLocalStorage } from "node:async_hooks";
import { lstat, mkdir, readdir, readFile } from "node:fs/promises";
import path from "node:path";
import { alignedDirectory, AssetError, lstatIfPresent } from "./asset-files.mjs";
import { PATHS } from "./paths.mjs";

// The guard stays outside data_src/data_dst, including when a role assignment
// moves an entire data directory. SQLite only holds an OS lock on an empty file.
// A killed process releases it. The separate recovery markers survive a crash.
const owners = new AsyncLocalStorage();
const busy = () => new AssetError("素材目录正在写入或有未完成的批次，请先到空间与恢复核对", "MEDIA_MUTATION_BUSY", 409);

async function checkBatch(directory) {
  const info = await lstatIfPresent(directory);
  if (!info) return false;
  if (!info.isDirectory() || await lstatIfPresent(path.join(directory, ".faceset-transaction.lock"))) throw busy();
  return true;
}

export const roleRoot = path.join(PATHS.runtimeRoot, "role-assignments");
export const roleToken = /^\d{14}-[a-f0-9]{10}$/;
export const rolePending = row => ["preparing","recovery-required"].includes(row.state);

// The original journal is also the write barrier. There is no second marker
// to lose before the first move or to clear after the final commit.
export async function roleRecords() {
  const records = [];
  const root = await lstatIfPresent(roleRoot);
  if (!root) return records;
  if (!root.isDirectory()) throw busy();
  for (const entry of await readdir(roleRoot, { withFileTypes:true })) {
    if (!roleToken.test(entry.name)) continue;
    if (!entry.isDirectory()) throw busy();
    const journal = path.join(roleRoot, entry.name, "manifest.json");
    const info = await lstatIfPresent(journal);
    if (!info) continue; // No file moves are allowed before the initial journal.
    if (!info.isFile()) throw busy();
    const row = JSON.parse(await readFile(journal, "utf8"));
    if (row?.token !== entry.name || !["src","dst"].includes(row.targetSide)
        || !(rolePending(row) || ["complete","restored","rolled-back"].includes(row.state))) throw busy();
    records.push(row);
  }
  return records;
}

export async function checkRoleWrites(side, resolving, resolve) {
  const pending = (await roleRecords()).find(row => row.targetSide === side && rolePending(row) && row.token !== resolving);
  if (pending) throw new AssetError("人物分配中断，请先到待核对事项恢复该侧素材", "ROLE_RECOVERY_REQUIRED", 409,
    { side, token:pending.token });
  for (const kind of ["edit","restore","quarantine","material","frame"]) {
    if (resolve === kind) continue;
    if (await lstatIfPresent(path.join(PATHS.runtimeRoot, kind + "-intent-" + side + ".json"))) {
      if (kind === "frame") throw new AssetError("提帧或帧恢复中断，请在空间与恢复按原编号核对。", "FRAME_PENDING", 409);
      if (kind === "material") throw new AssetError("视频操作中断，请先核对视频、归档及操作编号。", "MATERIAL_PENDING", 409);
      if (kind === "edit") throw new AssetError("图片保存结果待核对，请保留草稿，前往空间与恢复核对后继续", "EDIT_PENDING", 409);
      if (kind === "quarantine") throw new AssetError("隔离结果待核对，请前往空间与恢复核对后继续", "QUARANTINE_PENDING", 409);
      throw new AssetError("隔离恢复结果待核对，请前往空间与恢复核对后继续", "RESTORE_PENDING", 409);
    }
  }
}

async function checkPending(side, { resolve, roleToken, allowBatchRecovery }) {
  await checkRoleWrites(side,roleToken,resolve);
  if (allowBatchRecovery) return;
  const aligned = alignedDirectory(side);
  if (!await checkBatch(path.dirname(aligned))) return;
  const present = await checkBatch(aligned);
  await checkBatch(aligned + "_debug");
  await checkBatch(aligned + "_xseg");
  if (present) {
    for (const entry of await readdir(aligned, { withFileTypes:true })) {
      if (entry.isDirectory() && !entry.name.endsWith("_history")) await checkBatch(path.join(aligned, entry.name));
    }
  }
}

export async function withAlignedMutation(side, callback, options = {}) {
  alignedDirectory(side);
  const current = owners.getStore();
  if (current?.get(side)?.active) {
    await checkPending(side, options);
    return callback();
  }
  if (!(await lstat(PATHS.workspaceRoot)).isDirectory()) throw busy();
  await mkdir(PATHS.runtimeRoot).catch(error => { if (error.code !== "EEXIST") throw error; });
  if (!(await lstat(PATHS.runtimeRoot)).isDirectory()) throw busy();
  const file = path.join(PATHS.runtimeRoot, "media-" + side + ".sqlite");
  const info = await lstatIfPresent(file);
  if (info && (!info.isFile() || info.nlink !== 1 || info.size !== 0)) throw busy();
  const { DatabaseSync } = await import("node:sqlite");
  const lease = { active:true };
  let db;
  try {
    try {
      db = new DatabaseSync(file);
      db.exec("BEGIN EXCLUSIVE");
    } catch (error) {
      if (error.errcode === 5 || error.errcode === 6) throw busy();
      throw error;
    }
    await checkPending(side, options);
    return await owners.run(new Map(current).set(side, lease), callback);
  } finally {
    lease.active = false;
    db?.close();
  }
}
