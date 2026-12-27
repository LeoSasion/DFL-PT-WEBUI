import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { readFile } from "node:fs";
import { lstat, mkdir, readdir, rename } from "node:fs/promises";
import path from "node:path";
import { promisify } from "node:util";
import { activeJobStates, jobHoldsWorkspace, terminalJobStates } from "../shared/task-states.mjs";
import { writeJsonFileAtomic } from "./atomic-json.mjs";
import { inspectEventLogState, readUtf8Tail } from "./job-logs.mjs";
import { jobDirectory, PATHS, readJson } from "./paths.mjs";

const execute = promisify(execFile);
const readMetadata = promisify(readFile);
const probe = path.join(PATHS.webuiRoot, "python", "job_process_evidence.py");
const root = path.join(PATHS.runtimeRoot, "job-occupancy");
const closed = path.join(root, "closed");
const digest = record => createHash("sha256").update(JSON.stringify(record)).digest("hex");
export const validPid = pid => Number.isInteger(pid) && pid > 0 && pid <= 0x7fffffff;
const validAccess = paths => Array.isArray(paths) && paths.every(item =>
  typeof item?.path === "string" && ["read","write"].includes(item.mode)
  && (item.direct === undefined || typeof item.direct === "boolean"));
const validLocks = locks => Array.isArray(locks) && locks.every(lock => typeof lock === "string");
const validDate = value => typeof value === "string" && Number.isFinite(Date.parse(value));
const validIds = ids => Array.isArray(ids) && ids.length <= 128 && ids.every(validPid);

async function ensureLedger() {
  for (const directory of [PATHS.runtimeRoot, root, closed]) {
    let info;
    try { info=await lstat(directory); }
    catch (error) {
      if (error.code!=="ENOENT" || directory===PATHS.runtimeRoot) throw error;
      await mkdir(directory).catch(failure=>{ if(failure.code!=="EEXIST") throw failure; });
      info=await lstat(directory);
    }
    if (!info.isDirectory()) throw new Error("任务占用目录不是普通文件夹，请核对项目目录");
  }
}

export async function jobIndex() {
  await ensureLedger();
  if (!(await lstat(PATHS.jobsRoot)).isDirectory()) throw new Error("任务目录不是普通文件夹，请核对项目目录");
  const [directories, claims] = await Promise.all([
    readdir(PATHS.jobsRoot, { withFileTypes: true }), readdir(root, { withFileTypes: true }),
  ]);
  const index = new Map();
  for (const entry of directories) if (entry.isDirectory()) index.set(entry.name, false);
  // Only live claims are enumerated. Archived logs and closed receipts are
  // never scanned. A missing directory must not make its worker disappear.
  for (const entry of claims) if (entry.name.endsWith(".json")) index.set(entry.name.slice(0,-5), true);
  return [...index.keys()].sort().map(id => ({ id, claimed: index.get(id) }));
}

export async function safeJobDirectory(directory) {
  return (await lstat(directory).catch(() => null))?.isDirectory() === true;
}

async function readClaim(id, claimed) {
  const file = path.join(claimed ? root : closed, id + ".json");
  try {
    const info = await lstat(file);
    if (!info.isFile() || info.size > 128 * 1024) return {};
    return await readJson(file);
  } catch (error) {
    return !claimed && error.code === "ENOENT" ? null : {};
  }
}

// No command line, control token or user parameters belong in this record.
// Its checksum detects a partly edited but still parseable record.
function validRecord(value, id) {
  const record = value?.record;
  return record?.version === 1 && record.id === id && record.project === PATHS.activeProject.id
    && typeof record.commandId === "string" && validDate(record.createdAt)
    && validAccess(record.workspaceAccess) && validLocks(record.locks)
    && validIds(record.pids) && typeof record.held === "boolean"
    && value.checksum === digest(record);
}

export async function processEvidence(pids) {
  if (!validIds(pids)) return {};
  try {
    const { stdout } = await execute(PATHS.python, ["-I", "-B", "-S", probe, ...pids.map(String)],
      { windowsHide: true, timeout: 3000, maxBuffer: 16384 });
    return JSON.parse(stdout);
  } catch {
    // Missing Python or denied access is not an exit receipt.
    return {};
  }
}

function observedPids(job) {
  const state = job.runner?.state;
  return [...new Set([...(job.pendingProcessIds ?? []), job.pid,
    state?.supervisorPid, state?.launcherPid, state?.trainerPid].filter(validPid))];
}

export async function saveOccupancy(job, probeProcesses) {
  const pids = observedPids(job);
  const held = jobHoldsWorkspace(job);
  const key = JSON.stringify([held, pids, job.workerObserved]);
  if (key === job.occupancyKey) return;
  const unknown = pids.filter(pid => !job.identities[pid]);
  if (held && (unknown.length || !job.boot)) {
    const evidence = await probeProcesses(unknown);
    job.boot ||= evidence.boot;
    for (const pid of unknown) {
      const created = evidence.processes?.[pid];
      if (typeof created === "string" && /^\d+$/.test(created)) job.identities[pid] = created;
    }
  }
  const record = {
    version: 1, project: PATHS.activeProject.id, id: job.id, createdAt: job.createdAt,
    commandId: job.commandId, submissionId: job.submissionId, locks: job.locks ?? [],
    workspaceAccess: job.workspaceAccess ?? [], held, pids, identities: job.identities,
    boot: job.boot, workerObserved: job.workerObserved || validPid(job.pid),
    unknownScope: job.unknownScope, disputedMetadata: job.disputedMetadata, endedAt: job.endedAt, recoveryOnly: job.recoveryOnly,
  };
  await ensureLedger();
  const file = path.join(root, job.id + ".json");
  await writeJsonFileAtomic(file,
    { record, checksum: digest(record) }, { flush: true });
  // Even a crash before the move leaves a terminal record. A returning
  // stale job directory cannot resurrect a process already confirmed gone.
  if (!held) await rename(file, path.join(closed, job.id + ".json"));
  job.occupancyKey = key;
}

// A PID alone can veto a write but never authorizes control. A different
// creation identity proves that the *original* process no longer exists.
export async function inspectProcesses(job, isAlive, probeProcesses) {
  const live = observedPids(job).filter(isAlive);
  const verify = live.filter(pid => job.identities?.[pid]);
  if (!verify.length) return { occupied: live.length > 0, reused: false };
  const { processes } = await probeProcesses(verify);
  const reused = verify.filter(pid => /^\d+$/.test(processes?.[pid]) && job.identities[pid] !== processes[pid]);
  return { occupied: live.length > reused.length, reused: reused.length > 0 };
}

async function legacyEvents(eventsFile, id) {
  const tail = await readUtf8Tail(eventsFile, 64 * 1024).catch(() => "");
  const pids = [];
  let last, highest = 0;
  for (const line of tail.split("\n")) {
    if (!line.trim()) continue;
    // Only the final physical record can confirm exit. A torn append, a
    // different job or a stale duplicate must invalidate any older receipt.
    last = null;
    let event;
    try { event = JSON.parse(line); } catch { continue; }
    if (event?.jobId !== id) continue;
    if (["job.state","job.pid","job.reconnected"].includes(event.type) && validPid(event.payload?.pid))
      pids.push(event.payload.pid);
    if (!Number.isSafeInteger(event.sequence) || event.sequence <= highest) continue;
    highest = event.sequence;
    last = event;
  }
  return {
    finished: last?.type === "job.finished" && ["succeeded","failed","cancelled"].includes(last.payload?.state),
    pids,
  };
}

function validMetadata(data, id) {
  if (data?.id !== id || typeof data.commandId !== "string" || !validDate(data.createdAt)
    || !activeJobStates.has(data.state) && !terminalJobStates.has(data.state)
    || data.exitUnconfirmed && data.state !== "orphaned"
    || data.evaluation?.existingSnapshotIds != null && !Array.isArray(data.evaluation.existingSnapshotIds)) return false;
  if (!jobHoldsWorkspace(data)) return true;
  return validLocks(data.locks) && validAccess(data.workspaceAccess ?? [])
    && validIds(data.pendingProcessIds ?? []) && (data.pid == null || validPid(data.pid));
}

export async function loadJobRecord({ id, claimed }) {
  const directory = jobDirectory(id);
  const metadataFile = directory + path.sep + "metadata.json";
  const eventsFile = directory + path.sep + "events.ndjson";
  const directoryMissing = !await safeJobDirectory(directory);
  const data = directoryMissing ? null : await readMetadata(metadataFile, "utf8").then(JSON.parse).catch(() => null);
  const valid = validMetadata(data, id);
  const active = valid && jobHoldsWorkspace(data);
  // Terminal history never appends events. eventsAfter reads the segments on demand.
  // Still check every descriptor and every live claim, including contradictory ones.
  const log = directoryMissing || valid && !active && !claimed ? {} : await inspectEventLogState(directory, eventsFile);
  const value = claimed || active || !valid ? await readClaim(id, claimed) : null;
  const record = validRecord(value, id) ? value.record : null;
  if (directoryMissing && record && !record.held) return null;
  const base = { directory, directoryMissing, metadataFile, eventsFile, ...log, boot: record?.boot, identities: record?.identities ?? {},
    occupancyKey: record?.held ? "recover" : undefined, workerObserved: false };
  // If the original file is restored after a failure without a known PID,
  // allow that record to resolve the uncertainty. A recorded active worker
  // still vetoes a stale or incorrectly copied terminal record.
  // A corrupt active claim contradicts an apparently terminal descriptor.
  // The same stale descriptor must not count as "restored" on the next boot.
  const disputedMetadata = claimed && !record && valid ? digest(data) : record?.disputedMetadata;
  const restored = record?.unknownScope && !record.workerObserved && !record.pids.length
    && valid && disputedMetadata !== digest(data);
  const matching = active && record?.commandId === data.commandId && record.createdAt === data.createdAt;
  const training = ["train.me", "train.tae"].includes(data?.commandId);
  // A pre-spawn persistence failure can leave a pending ME descriptor.
  // Let the normal token-checked cancellation settle it on every restart.
  const interrupted = matching && training && data.state === "starting"
    && !data.pid && !record.workerObserved && !record.pids.length;
  if (valid && (!record && !claimed || record && (!active && !record.held || restored || matching && record.held || interrupted))
    && !(active && !validPid(data.pid) && !training)) {
    // A parsed descriptor belongs exclusively to this loader. Extending it
    // avoids retaining a second spread of every historical JSON object.
    const metadata = Object.assign(data, base, { recoveryOnly:false, unknownScope:false, historyOnly:false });
    if (matching && record.held) {
      metadata.pendingProcessIds = [...new Set([...(data.pendingProcessIds ?? []), ...record.pids])];
      metadata.locks = record.locks;
      metadata.workspaceAccess = record.workspaceAccess;
    }
    return metadata;
  }
  const history = directoryMissing || record && (record.workerObserved || !record.held) ? null : await legacyEvents(eventsFile, id);
  const finished = record ? !record.held : history?.finished && value === null;
  const pids = [...new Set([...(record?.pids ?? []), ...(history?.pids ?? []),
    ...(data?.id === id && jobHoldsWorkspace(data) && validPid(data.pid) ? [data.pid] : [])])];
  return {
    ...base, id, submissionId: record?.submissionId, commandId: record?.commandId ?? "unknown",
    label: "任务记录不完整", shortLabel: "待核对", controls: [], parameters: {}, inputAllowed: false,
    recoveryOnly: true, unknownScope: record?.unknownScope ?? !record, disputedMetadata,
    state: "orphaned", exitUnconfirmed: !finished, sequence: 0,
    createdAt: record?.createdAt ?? new Date(0).toISOString(), endedAt: record?.endedAt ?? null,
    workerObserved: record?.workerObserved || Boolean(history?.pids.length), pendingProcessIds: pids,
    workspaceAccess: record?.workspaceAccess ?? [{ path: "", mode: "write", direct: false }],
    locks: record?.locks ?? ["workspace:model", "gpu"],
    error: "任务记录不完整，无法核实执行结果。请检查原始日志。",
  };
}
