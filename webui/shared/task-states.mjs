// Process jobs and background operations have different lifecycles. In
// particular an orphan can be terminal for display but still hold files.
export const activeJobStates = new Set(["queued", "starting", "running", "waiting_input", "stopping"]);
export const terminalJobStates = new Set(["succeeded", "failed", "cancelled", "orphaned"]);
export const activeOperationStates = new Set(["queued", "running", "cancelling"]);
export const terminalOperationStates = new Set(["succeeded", "failed", "cancelled", "interrupted"]);

export function jobHoldsWorkspace(job) {
  return activeJobStates.has(job?.state) || Boolean(job?.exitUnconfirmed);
}

export function isOperationRecord(item) {
  return typeof item?.id === "string" && item.id.length > 0
    && (activeOperationStates.has(item.status) || terminalOperationStates.has(item.status));
}
