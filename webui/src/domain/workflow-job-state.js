// Alternative commands (such as encoding formats) share one current outcome.
// Older successes and failures remain in history, but must not override it.
export function latestWorkflowJob(jobs = [], commandIds = []) {
  const allowed = new Set(commandIds);
  let latest = null, latestTime = -Infinity;
  for (const job of jobs) {
    if (!allowed.has(job.commandId)) continue;
    const parsed = Date.parse(job.createdAt ?? job.startedAt ?? "");
    const time = Number.isFinite(parsed) ? parsed : -Infinity;
    if (!latest || time > latestTime) { latest = job; latestTime = time; }
  }
  return latest;
}

export function datasetWriteIds(jobs, commands, side) {
  const aligned = `data_${side}/aligned`;
  // Older job records have no workspaceAccess. Only side-specific aligned
  // operations can invalidate this browser, not frame extraction or training.
  const candidates = new Set(commands.filter(command => command.side === side && (
    ["dataset", "sort", "mask"].includes(command.category) || command.id === `${side}.extract_faces`
  )).map(command => command.id));
  return jobs.filter(job => {
    if (job.state !== "succeeded" || job.parameters?.dryRun === true) return false;
    if (job.workspaceAccess?.length) {
      return job.workspaceAccess.some(entry => entry.mode === "write" && entry.path === aligned);
    }
    return candidates.has(job.commandId);
  }).map(job => job.id);
}

export function needsDatasetRefresh(writes, scanned, { loading, datasetAction, maskDirty }) {
  return !loading && !datasetAction && !maskDirty && writes.some(id => !scanned.has(id));
}
