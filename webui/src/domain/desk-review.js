import { activeJobStates, isFailedJob, jobPresentation } from "./job-presentation.js";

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
  if (job.exitUnconfirmed || isFailedJob(job) || job.state === "waiting_input"
      || (job.state === "cancelled" && jobPresentation(job).tone === "amber")) return "attention";
  if (activeJobStates.has(job.state)) return "active";
  return ["succeeded", "cancelled"].includes(job.state) ? "finished" : "attention";
}

export function filterJobs(jobs, filter, search) {
  const terms = search.trim().toLowerCase().split(/\s+/);
  const counts = { all: 0, active: 0, attention: 0, finished: 0 };
  const matched = [];
  for (const job of jobs) {
    const text = [job.label, job.shortLabel, job.id, job.commandId, job.parameters?.forceModelName,
      jobPresentation(job).label, job.state, job.error].join(" ").toLowerCase();
    if (!terms.every(term => text.includes(term))) continue;
    const group = queueGroup(job);
    counts.all += 1;
    counts[group] += 1;
    if (filter === "all" || group === filter) matched.push(job);
  }
  return { counts, matched };
}

export function jobRecoveryHint(job) {
  if (job.exitUnconfirmed) return "进程退出状态未确认。请检查终端，确认进程退出前不要重复启动。";
  if (job.state === "waiting_input") return "打开终端，按当前提示继续。";
  if (job.state === "orphaned") return "已与进程失联。请先核对进程和输出文件，再决定是否重新配置。";
  if (job.state === "cancelled" && jobPresentation(job).tone === "amber") return "请先检查日志和最近的保存记录，确认可用的恢复点。";
  if (job.state === "failed") return "检查错误和终端日志，修正参数后重新预检。";
  return null;
}

export function reusableParameters(job, commands) {
  if (!["succeeded", "failed", "cancelled", "orphaned"].includes(job.state) || job.exitUnconfirmed) return null;
  const command = commands.find(item => item.id === job.commandId);
  if (!command) return null;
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
