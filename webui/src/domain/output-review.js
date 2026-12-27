import { jobHoldsWorkspace } from "../../shared/task-states.mjs";

export function blockingExport(jobs) {
  return jobs.find(job => job.commandId.startsWith("encode.") && jobHoldsWorkspace(job));
}

export const isMask = output => output.name.startsWith("result_mask.");

const statusOrder = ["current", "unknown", "unavailable", "stale", "incomplete"];
export const outputStatusLabels = {
  current: "最新", unknown: "来源未知", unavailable: "暂时无法读取来源记录",
  stale: "需复查", incomplete: "不完整",
};

// Format and playback preferences only break ties between comparable pairs.
export function outputFormats(outputs, lineage) {
  const formats = [];
  for (const extension of ["mp4", "avi", "mov", "nut"]) {
    const files = ["result.", "result_mask."].map(prefix => outputs.find(file => file.name === prefix + extension));
    if (!files.some(Boolean)) continue;
    const origin = lineage?.["encoded-" + extension]?.status;
    const status = !files.every(Boolean) || origin === "empty" ? "incomplete"
      : lineage === null ? "unavailable" : origin ?? "unknown";
    formats.push({ extension, status, files:files.filter(Boolean) });
  }
  return formats.sort((a,b) => statusOrder.indexOf(a.status) - statusOrder.indexOf(b.status));
}

export function selectOutput(outputs, name, lineage) {
  const selected = outputs.find(file => file.name === name);
  if (selected) return selected;
  const ranked = outputFormats(outputs, lineage).flatMap(format => format.files);
  return ranked.find(file => !isMask(file)) ?? ranked[0];
}

// Pair only files from the same delivery format. A seek is a convenience
// for visual inspection, not evidence of matching frame IDs or provenance.
export function matchingOutput(outputs, selected) {
  const name = (isMask(selected) ? "result" : "result_mask") + selected.extension;
  return outputs.find(file => file.name === name);
}

export function canSharePosition(first, second) {
  if (!first || !second || first.extension === ".nut" || first.extension !== second.extension) return false;
  if (!first.width || !first.height || first.width !== second.width || first.height !== second.height) return false;
  return first.durationSeconds > 0 && second.durationSeconds > 0
    && Math.abs(first.durationSeconds - second.durationSeconds) < 0.05;
}
