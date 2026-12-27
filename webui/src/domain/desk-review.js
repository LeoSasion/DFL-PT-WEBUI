import { activeJobStates, isFailedJob, jobPresentation } from "./job-presentation.js";
import { taskModels, taskOutputLocations } from "./task-configuration.js";
import { resumeModelParameters } from "./training-context.js";

export function videoSelectionIssue(files) {
  if (files.length !== 1) return "请一次选择一个视频文件。";
  if (!/\.(mp4|mov|avi|mkv|m4v|webm)$/i.test(files[0].name)) return "支持 MP4、MOV、AVI、MKV、M4V 和 WebM 视频。";
  return files[0].size > 0 ? null : "视频文件为空，请重新选择。";
}

export function matchingArchives(archives, query) {
  const terms = query.trim().toLowerCase().split(/\s+/);
  return (archives ?? []).filter(row => {
    const text = [row.originalName, row.token, row.archivedAt, row.extension].join(" ").toLowerCase();
    return terms.every(term => text.includes(term));
  });
}

export function queueGroup(job) {
  if (job.exitUnconfirmed || job.stopIssue || isFailedJob(job) || job.state === "waiting_input"
      || (job.state === "cancelled" && jobPresentation(job).tone === "amber")) return "attention";
  if (activeJobStates.has(job.state)) return "active";
  return ["succeeded", "cancelled"].includes(job.state) ? "finished" : "attention";
}

// Job snapshots are immutable. Share search text across queries and incoming
// events, but never across languages or replaced job objects.
export function createJobFilter(t) {
  let index;
  const select = (jobs, filter, search) => filterJobs(jobs, filter, search, t, index ??= new WeakMap());
  // A cleared search can otherwise retain a second copy of every row's
  // searchable text until the entire queue is closed.
  select.release = () => { index = undefined; };
  return select;
}

export function filterJobs(jobs, filter, search, t = label => label, index) {
  const terms = search.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const counts = { all: 0, active: 0, attention: 0, finished: 0 };
  const all = !terms.length && filter === "all";
  const matched = all ? jobs : [];
  for (const job of jobs) {
    if (terms.length) {
      let text = index?.get(job);
      if (text === undefined) {
        const status = job.exitUnconfirmed ? "退出未确认" : jobPresentation(job).label;
        text = [job.label, job.shortLabel, job.id, job.commandId, job.parameters?.forceModelName,
          status, t(status), job.state, job.error].join(" ").toLowerCase();
        index?.set(job, text);
      }
      if (!terms.every(term => text.includes(term))) continue;
    }
    const group = queueGroup(job);
    counts.all += 1;
    counts[group] += 1;
    if (!all && (filter === "all" || group === filter)) matched.push(job);
  }
  return { counts, matched };
}

// Only preview receipts are tied to a job. Dataset and delivery views show
// the current project, which may have changed since this task completed.
export function jobReviewTarget(job) {
  if (job.state !== "succeeded" || job.exitUnconfirmed || job.parameters?.dryRun) return null;
  const id = job.commandId;
  if (["merge.preview_me", "merge.preview_tae"].includes(id)) {
    return { nav: "merge", previewId: job.id, label: "查看本次小样" };
  }
  if (["merge.me", "merge.tae"].includes(id)) return { nav: "tools", label: "检查当前合成帧" };
  if (id?.startsWith("encode.")) return { nav: "export", label: "查看当前成片" };
  for (const side of ["src", "dst"]) {
    if ([side + ".extract_faces", side + ".sort_faces",
      "xseg.apply_" + side, "xseg." + side + "_apply_builtin"].includes(id)) {
      return { nav: side, label: "查看当前人脸" };
    }
  }
  return null;
}

// Restored extractions are separate datasets. The aligned browser only
// reads the original faces, so show the recorded destination instead.
export function restoredOutput(job, command) {
  if (job.state !== "succeeded" || job.exitUnconfirmed || job.parameters?.dryRun
    || !job.parameters?.restorationTaskId || !["src.extract_restored", "dst.extract_restored"].includes(command?.id)) return null;
  return taskOutputLocations(command, {}, job.parameters).paths[0];
}

export function jobSettings(job, command, t) {
  if (!command || !["extract", "sort", "merge", "encode", "video", "dataset"].includes(command.category)) return [];
  const rows = [];
  for (const field of command.parameters ?? []) {
    const value = job.parameters?.[field.id];
    if (field.hidden || !field.label || value === "" || !["string", "boolean", "number"].includes(typeof value)) continue;
    const option = field.options?.find(item => item.value === value);
    const display = typeof value === "boolean" ? t(value ? "是" : "否") : option ? t(option.label) : String(value);
    rows.push({ id: field.id, label: t(field.label), display });
  }
  return rows;
}

export function jobRecoveryHint(job) {
  if (job.exitUnconfirmed) return "进程退出状态未确认。请检查终端，确认进程退出前不要重复启动。";
  if (job.state === "waiting_input") return "打开终端，按当前提示继续。";
  if (job.state === "orphaned") return "已与进程失联。请先核对进程和输出文件，再决定是否重新配置。";
  if (job.state === "cancelled" && jobPresentation(job).tone === "amber") return "请先检查日志和最近的保存记录，确认可用的恢复点。";
  if (job.state === "failed") return "检查错误和终端日志，修正参数后重新预检。";
  return null;
}

export function canReconfigure(job) {
  return ["succeeded", "failed", "cancelled", "orphaned"].includes(job.state) && !job.exitUnconfirmed;
}

export function reusableParameters(job, commands, models) {
  if (!canReconfigure(job)) return null;
  const command = commands.find(item => item.id === job.commandId);
  if (!command) return null;
  if (command.id === "train.me" && !Array.isArray(models)) return null;
  if (command.id === "train.me" && job.parameters?.forceModelName && !job.parameters.silentStart) {
    // This creation job may have saved its own checkpoint. Reopen that
    // checkpoint using the same runtime-only overrides as Continue.
    const saved = taskModels(command, models).find(model => model.name === job.parameters.forceModelName);
    if (saved) return {
      ...resumeModelParameters(job, saved),
      debugSamples: job.parameters.debugSamples === true,
      stopAtTarget: job.parameters.stopAtTarget === true,
    };
  }
  // Reuse only fields that still belong to the registered command. Never
  // propagate an approval, evaluation digest or destructive reset option.
  const values = {};
  for (const { id, hidden } of command.parameters ?? []) {
    if (hidden || ["initializeSha256", "checkpointSha256", "allowConfigChange", "resetOptimizer", "resetDataState"].includes(id)) continue;
    if (id === "dryRun") values[id] = true;
    else if (Object.hasOwn(job.parameters ?? {}, id)) values[id] = job.parameters[id];
    else if (id === "forceModelName") values[id] = "";
  }
  return values;
}
