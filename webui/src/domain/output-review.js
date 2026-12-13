import { activeJobStates } from "./job-presentation.js";

export function blockingExport(jobs) {
  return jobs.find(job => job.commandId.startsWith("encode.") && (activeJobStates.has(job.state) || job.exitUnconfirmed));
}

export const isMask = output => output.name.startsWith("result_mask.");

export function selectOutput(outputs, name) {
  return outputs.find(file => file.name === name)
    ?? outputs.find(file => file.name === "result.mp4")
    ?? outputs.find(file => !isMask(file) && file.extension !== ".nut")
    ?? outputs.find(file => !isMask(file))
    ?? outputs[0];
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
