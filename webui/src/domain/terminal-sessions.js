import { activeJobStates as ACTIVE_SESSION_STATES, jobHoldsWorkspace, terminalJobStates as TERMINAL_SESSION_STATES } from "../../shared/task-states.mjs";

export { TERMINAL_SESSION_STATES, ACTIVE_SESSION_STATES };

export const DEFAULT_TERMINAL_TAB_LIMIT = 7;

export function isTerminalSession(job) {
  return TERMINAL_SESSION_STATES.has(job?.state) && !job.exitUnconfirmed;
}

export function selectTerminalTabs(
  jobs,
  hiddenJobIds,
  {
    limit = DEFAULT_TERMINAL_TAB_LIMIT,
    selectedJobId = null,
    showAll = false,
  } = {},
) {
  const hidden = hiddenJobIds instanceof Set ? hiddenJobIds : new Set(hiddenJobIds);
  const visible = [];
  for (const job of jobs) {
    const active = jobHoldsWorkspace(job);
    if (!active && hidden.has(job.id)) continue;
    if (showAll || visible.length < limit || active || job.id === selectedJobId) visible.push(job);
  }
  return visible;
}

// A PTY can split one path into multiple output events. Never combine
// fragments across a missing or damaged record to infer a recovery ID.
export function recoveryBatchIds(events) {
  const chunks = [];
  let previous;
  for (const event of events) {
    if (event.type === "terminal.incomplete" ||
        (previous !== undefined && event.sequence !== previous + 1)) chunks.push("\0");
    previous = event.sequence;
    if (event.type === "terminal.output") chunks.push(event.payload.data);
  }
  const text = chunks.join("").replace(/\x1b\[[0-?]*[ -/]*[@-~]|\r?\n/g, "");
  return [...new Set(text.match(/faceset-[a-f0-9]{32}/g))];
}

export function findAdjacentTerminalJobId(jobs, hiddenJobIds, closingJobId) {
  const hidden = hiddenJobIds instanceof Set ? hiddenJobIds : new Set(hiddenJobIds);
  const closingIndex = jobs.findIndex((job) => job.id === closingJobId);
  if (closingIndex < 0) return null;

  const isAvailable = (job) => job && job.id !== closingJobId && !hidden.has(job.id);
  const next = jobs.slice(closingIndex + 1).find(isAvailable);
  if (next) return next.id;
  return jobs.slice(0, closingIndex).reverse().find(isAvailable)?.id ?? null;
}
