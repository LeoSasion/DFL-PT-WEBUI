import { createHash } from "node:crypto";
import { lstat, mkdir, readdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { PATHS, writeJsonAtomic } from "./paths.mjs";

// The reservation outlives job-log archiving. Never recreate an intent because
// its response, the job directory or a process disappeared.
const root = path.join(PATHS.runtimeRoot, "job-submissions");
const validId = /^[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}$/;
const inFlight = new Map();
const conflict = (message, code = "SUBMISSION_UNKNOWN") => Object.assign(new Error(message), { status:409, code });
function checkId(id) {
  if (typeof id !== "string" || !validId.test(id))
    throw conflict("请重新打开任务并确认提交编号", "SUBMISSION_ID_INVALID");
}

async function checkRoot(create = false) {
  if (create) await mkdir(PATHS.runtimeRoot, { recursive:true });
  if (!(await lstat(PATHS.runtimeRoot)).isDirectory()) throw conflict("项目状态目录不安全");
  if (create) await mkdir(root).catch(error => { if (error.code !== "EEXIST") throw error; });
  if (!(await lstat(root)).isDirectory()) throw conflict("任务提交目录不安全");
}

function canonical(_key, value) {
  return value && typeof value === "object" && !Array.isArray(value)
    ? Object.fromEntries(Object.keys(value).sort().map(k => [k,value[k]])) : value;
}

async function readRecord(requestId) {
  const file = path.join(root, requestId + ".json");
  const info = await lstat(file);
  if (!info.isFile() || info.size > 8192) throw conflict("任务提交记录不可读，请核对任务列表");
  const record = JSON.parse(await readFile(file,"utf8"));
  if (record?.requestId !== requestId || record.projectId !== PATHS.activeProject.id
    || !["pending","accepted","rejected"].includes(record.status) || !/^[a-f0-9]{64}$/.test(record.digest)
    || !Number.isFinite(Date.parse(record.createdAt))
    || (record.status === "accepted" && (typeof record.jobId !== "string" || !record.jobId))
    || (record.status === "rejected" && typeof record.error?.message !== "string"))
    throw conflict("任务提交记录不完整，请核对任务列表");
  return record;
}

function resolveRecord(record, manager) {
  const { requestId, commandId, retryOf, createdAt, projectId, jobId } = record;
  const summary = { requestId, commandId, retryOf, createdAt, projectId, jobId };
  if (record.status === "rejected") return { ...summary, status:"rejected", error:record.error };
  if (record.status === "pending" && inFlight.has(requestId)) return { ...summary, status:"pending" };
  // JobManager persists the request ID before invoking its runner. This
  // bridges a crash between process admission and settling this receipt.
  const matches = manager.list().filter(row => row.submissionId === requestId);
  if (matches.length > 1 || matches.length && (jobId && matches[0].id !== jobId ||
      commandId && matches[0].commandId !== commandId))
    return { requestId, projectId, status:"damaged" };
  const job = matches[0];
  if (job) return { ...summary, jobId:job.id, status:"accepted", job };
  return { ...summary, status:jobId ? "unavailable" : "unknown" };
}

// A pending, missing or damaged receipt may depend on the live job index
// for recovery. Workflow attempts use a separate, workflow-owned record.
export async function canArchiveSubmission(job) {
  const id = job.submissionId;
  if (!id || /^flow-[0-9a-f-]{36}$/.test(id)) return true;
  try {
    checkId(id);
    if (inFlight.has(id)) return false;
    await checkRoot();
    const record = await readRecord(id);
    return record.status === "accepted" && record.jobId === job.id && record.commandId === job.commandId;
  } catch { return false; }
}

export async function lookupSubmission(requestId, manager) {
  checkId(requestId);
  const identity = { requestId, projectId:PATHS.activeProject.id };
  if (inFlight.has(requestId)) return { ...identity, status:"pending" };
  let record;
  try {
    await checkRoot();
    record = await readRecord(requestId);
  } catch (error) {
    // Only this project's job metadata can identify an original job. Do not
    // replace damaged evidence or infer successful admission from a match.
    const matches = manager.list().filter(row => row.submissionId === requestId);
    return { ...identity, status:error.code === "ENOENT" && !matches.length ? "missing" : "damaged",
      ...(matches.length === 1 && { jobId:matches[0].id, job:matches[0] }) };
  }
  return resolveRecord(record,manager);
}

// Display cache only. A reservation, retry or lookup always reads the original.
// Check identities on every scan so an external replacement, truncation or
// restored timestamp cannot silently turn a damaged receipt into a settled one.
let settled = new Map();
export async function listUnconfirmedSubmissions(manager) {
  try { await checkRoot(); }
  catch (error) { if (error.code === "ENOENT") return []; throw error; }
  const rows = [], next = new Map();
  const files=(await readdir(root)).filter(name=>name.endsWith(".json") && validId.test(name.slice(0,-5)));
  let cursor=0;
  async function scan() {
    while (cursor<files.length) {
      const name=files[cursor++], id=name.slice(0,-5);
      try {
        const stat=await lstat(path.join(root,name),{bigint:true});
        if (!stat.isFile()) throw conflict("任务提交记录不可读，请核对任务列表");
        const key=[PATHS.activeProject.id,stat.dev,stat.ino,stat.size,stat.mtimeNs,stat.ctimeNs].join("/");
        if (settled.get(id) === key) {next.set(id,key);continue;}
        const record=await readRecord(id);
        if (record.status!=="pending") {next.set(id,key);continue;}
        const row=resolveRecord(record,manager);
        if (!row.job) rows.push(row);
      } catch {
        const matches=manager.list().filter(row=>row.submissionId===id);
        rows.push({requestId:id,status:"damaged",...(matches.length===1 && {jobId:matches[0].id})});
      }
    }
  }
  await Promise.all(Array.from({length:Math.min(16,files.length)},scan));
  settled=next;
  return rows.sort((a,b) => (b.createdAt ?? "").localeCompare(a.createdAt ?? "") || a.requestId.localeCompare(b.requestId));
}

function mismatch() {
  return conflict("此提交编号已用于其他任务或参数，请核对原任务", "SUBMISSION_CONFLICT");
}

async function reserve(server, intent, start) {
  await checkRoot(true);
  const { requestId } = intent;
  const file = path.join(root, requestId + ".json");
  try {
    // No runner may start until the exclusive, durable intent exists.
    await writeFile(file, JSON.stringify(intent), { flag:"wx", flush:true });
  } catch (error) {
    if (error.code !== "EEXIST") throw error;
    const original = await readRecord(requestId).catch(() => { throw conflict("任务提交记录不可读，请核对任务列表"); });
    if (original.digest !== intent.digest) throw mismatch();
    if (original.status === "rejected")
      throw conflict(original.error.message, original.error.code);
    if (original.status === "pending") {
      const matches = server.jobManager.list().filter(row => row.submissionId === requestId);
      if (matches.length === 1 && matches[0].commandId === original.commandId) return matches[0];
    } else {
      const row = resolveRecord(original, server.jobManager);
      if (row.job) return row.job;
    }
    throw conflict("原任务记录待核对或已归档，不会重复启动");
  }
  let job;
  if (server.jobManager?.list().some(row => row.submissionId === requestId))
    throw conflict("已有相同编号的任务，请按原编号查询");
  try {
    job = await server.submitJob(() => start(requestId));
  } catch (error) {
    const created = server.jobManager.list().find(row => row.submissionId === requestId);
    if (created) await writeJsonAtomic(file, { ...intent, status:"accepted", jobId:created.id });
    else if (error.status >= 400 && error.status < 500)
      await writeJsonAtomic(file, { ...intent, status:"rejected", error:{
        message:String(error.message).slice(0,512), code:error.code || "SUBMISSION_REJECTED",
      } });
    throw error;
  }
  await writeJsonAtomic(file, { ...intent, status:"accepted", jobId:job.id });
  return job;
}

export async function submitOnce(server, body, retryOf, start) {
  const { requestId, ...input } = body;
  checkId(requestId);
  const digest = createHash("sha256").update(JSON.stringify({ retryOf, input }, canonical)).digest("hex");
  const prior = inFlight.get(requestId);
  if (prior) {
    if (prior.digest !== digest) throw mismatch();
    return prior.promise;
  }
  const intent = { requestId, projectId:PATHS.activeProject.id, status:"pending",
    commandId:retryOf ? server.jobManager.list().find(row => row.id === retryOf)?.commandId ?? null
      : String(input.commandId ?? "").slice(0,100),
    retryOf, createdAt:new Date().toISOString(), digest };
  const promise = reserve(server, intent, start);
  inFlight.set(requestId,{ digest, promise });
  try { return await promise; }
  finally { inFlight.delete(requestId); }
}
