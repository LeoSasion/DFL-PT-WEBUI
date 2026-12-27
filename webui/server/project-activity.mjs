import { lstat, open } from "node:fs/promises";
import path from "node:path";
import { checkedWorkflow, validWorkflowRun } from "../shared/workflow-record.mjs";

const needsReview = new Set(["review","interrupted","failed"]);
const identifier = value => typeof value === "string" && /^[a-z0-9_-]{1,100}$/i.test(value);
function invalid() {
  throw Object.assign(new Error("流程记录无法核实，请核对项目和原任务后重新读取。"),
    {code:"WORKFLOW_INVALID",status:409});
}

// Project lists must never expose job parameters, audit rows or saved templates.
export function workflowSummary(run) {
  if (run === null) return null;
  if (!validWorkflowRun(run) || !identifier(run.id) || !run.name
      || run.jobId != null && !identifier(run.jobId)
      || run.attemptId != null && !identifier(run.attemptId)) invalid();
  return { id:run.id, name:run.name, status:run.status, done:run.index, total:run.steps.length,
    step:run.steps[run.index]?.id ?? null, jobId:run.jobId ?? null, attemptId:run.attemptId ?? null,
    blocked:Boolean(run.resumeBlocked) };
}

export async function pendingWorkflow(manager) {
  try {
    const summary = workflowSummary(await manager.readRun());
    return needsReview.has(summary?.status) ? summary : null;
  } catch { return {status:"unknown"}; }
}

const stat = file => lstat(file,{bigint:true}).catch(error=>{ if(error.code!=="ENOENT") throw error; });
const identity = info => info && [info.dev,info.ino,info.birthtimeNs].join("/");
const version = info => info && [identity(info),info.mtimeNs,info.ctimeNs,info.size,info.nlink].join("/");

async function inspectWorkflow(file, id) {
  const before = await stat(file);
  if (!before) return {run:null};
  if (!before.isFile() || before.nlink!==1n || before.size>1024n*1024n) invalid();
  const handle = await open(file,"r");
  try {
    if (version(await handle.stat({bigint:true}))!==version(before)) invalid();
    const data = Buffer.alloc(Number(before.size));
    const {bytesRead} = await handle.read(data);
    if (bytesRead!==data.length || version(await stat(file))!==version(before)) invalid();
    const record = checkedWorkflow(JSON.parse(data.toString("utf8")),id);
    return {run:workflowSummary(record.run), time:Number(before.mtimeMs)};
  } finally { await handle.close(); }
}

// Only fixed paths. The timestamps describe recorded activity, never live job state.
export async function projectActivity({id,createdAt}, {workspaceRoot,ready}) {
  if (!ready) return {status:"unknown"};
  try {
    const parent = path.dirname(workspaceRoot);
    const runtime = path.join(workspaceRoot,".webui");
    const directories = [parent,workspaceRoot,runtime];
    const scope = async () => {
      const info = await Promise.all(directories.map(stat));
      if (info.some((item,i)=>!(i===2 && !item) && !item?.isDirectory())) invalid();
      return info.map(identity).join("|");
    };
    const first = await scope();
    const [workflow, jobs, ui] = await Promise.all([
      inspectWorkflow(path.join(runtime,"workflow.json"),id),stat(path.join(runtime,"jobs")),stat(path.join(runtime,"ui-state")),
    ]);
    if ([jobs,ui].some(info=>info && !info.isDirectory()) || first!==await scope()) invalid();
    const times = [Date.parse(createdAt),workflow.time,Number(jobs?.mtimeMs),Number(ui?.mtimeMs)].filter(Number.isFinite);
    return {status:"known", lastAt:times.length ? new Date(Math.max(...times)).toISOString() : null,
      workflow:workflow.run};
  } catch { return {status:"unknown"}; }
}
