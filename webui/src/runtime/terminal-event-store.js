import { terminalJobStates } from "../../shared/task-states.mjs";

const MAX_EVENTS = 1400;
// PTY records vary from a keystroke to 64 KiB. Bound big bursts as well
// as the number of records, counting UTF-16 code units without re-encoding.
const MAX_OUTPUT_CHARS = 4 * 1024 * 1024;
const outputLength = event => event.type === "terminal.output" ? event.payload.data.length : 0;
// Seven normal tabs plus an older selection. Logs remain on disk.
export const MAX_TERMINAL_SESSIONS = 8;

// Historical NDJSON may be readable JSON but lack a usable payload. Keep
// its sequence as a gap, never as a command, output or completion receipt.
function forDisplay(event) {
  const data = event.payload;
  if ((event.type === "terminal.output" && (typeof data?.data !== "string" || data.data.length > MAX_OUTPUT_CHARS)) ||
      (event.type === "job.control" && typeof data?.operation !== "string") ||
      (event.type === "job.warning" && typeof data?.message !== "string") ||
      (event.type === "job.finished" && !terminalJobStates.has(data?.state))) {
    return { jobId:event.jobId, sequence:event.sequence, type:"terminal.incomplete" };
  }
  return event;
}
export const EMPTY_TERMINAL_SNAPSHOT = Object.freeze({ events: Object.freeze([]), sequence: 0 });

function scheduleFrame(callback) {
  let frame;
  const run = () => { clearTimeout(timer); globalThis.cancelAnimationFrame?.(frame); callback(); };
  const timer = setTimeout(run, 100); // Background tabs must also drain their bounded buffer.
  if (globalThis.requestAnimationFrame) frame = requestAnimationFrame(run);
  else { clearTimeout(timer); const fallback = setTimeout(callback, 0); return () => clearTimeout(fallback); }
  return () => { clearTimeout(timer); cancelAnimationFrame(frame); };
}

export function createTerminalEventStore({ schedule = scheduleFrame } = {}) {
  const snapshots = new Map();
  const pending = new Map();
  const dirty = new Set();
  const listeners = new Map();
  let cancel;
  function materialize(id) {
    const incoming = pending.get(id);
    const current = snapshots.get(id) ?? EMPTY_TERMINAL_SNAPSHOT;
    if (!incoming) return current;
    pending.delete(id);
    const added = [...incoming.events.values()];
    let events, chars = current.chars ?? 0, lastInsertion = 0;
    if (added[0].sequence > current.sequence &&
        added.every((event,i) => i === 0 || event.sequence > added[i-1].sequence)) {
      // A live burst is already ordered. Avoid rebuilding and sorting the
      // entire scrollback on every animation frame.
      events = current.events.concat(added);
      chars += incoming.chars;
    } else {
      const bySequence = new Map(current.events.map(event => [event.sequence, event]));
      for (const event of added) if (!bySequence.has(event.sequence)) {
        chars += outputLength(event);
        if (event.sequence <= current.sequence) lastInsertion = Math.max(lastInsertion, event.sequence);
        bySequence.set(event.sequence, event);
      }
      events = [...bySequence.values()].sort((a,b) => a.sequence-b.sequence);
    }
    let start = 0;
    while (events.length - start > MAX_EVENTS || chars > MAX_OUTPUT_CHARS) chars -= outputLength(events[start++]);
    if (start) events = events.slice(start);
    const sequence = events.at(-1).sequence;
    if (sequence === current.sequence && events.length === current.events.length &&
        events.every((event,i) => event === current.events[i])) return current;
    const redraw = lastInsertion >= events[0].sequence;
    const snapshot = Object.freeze({ events: Object.freeze(events), sequence, chars,
      revision: (current.revision ?? 0) + Number(redraw) });
    snapshots.set(id, snapshot);
    return snapshot;
  }
  function flush() {
    cancel = null;
    const ids = [...dirty]; dirty.clear();
    for (const id of ids) { materialize(id); for (const listener of listeners.get(id) ?? []) listener(); }
  }
  function remove(id) {
    snapshots.delete(id); pending.delete(id); dirty.delete(id);
    for (const listener of listeners.get(id) ?? []) listener();
  }
  // Touch only on an actual selection or incoming data. Reading a React
  // snapshot must not change which other session is evicted.
  function touch(id) {
    const current = snapshots.get(id) ?? EMPTY_TERMINAL_SNAPSHOT;
    snapshots.delete(id);
    snapshots.set(id, current);
    if (snapshots.size > MAX_TERMINAL_SESSIONS) remove(snapshots.keys().next().value);
  }
  return {
    cursor(id) {
      if (snapshots.has(id)) touch(id);
      return materialize(id).sequence;
    },
    append(id, events) {
      if (!id || !events.length) return;
      const buffered = pending.get(id) ?? { events:new Map(), chars:0 };
      for (const event of events) {
        if (event?.jobId !== id || !Number.isSafeInteger(event.sequence) || event.sequence <= 0 || buffered.events.has(event.sequence)) continue;
        const row = forDisplay(event);
        buffered.events.set(row.sequence, row);
        buffered.chars += outputLength(row);
      }
      if (!buffered.events.size) return;
      if (!pending.has(id)) touch(id);
      pending.set(id, buffered); dirty.add(id);
      if (buffered.events.size >= MAX_EVENTS || buffered.chars >= MAX_OUTPUT_CHARS) materialize(id);
      cancel ??= schedule(flush);
    },
    getSnapshot: id => materialize(id),
    subscribe(id, callback) {
      if (!listeners.has(id)) listeners.set(id, new Set());
      listeners.get(id).add(callback);
      return () => { const group = listeners.get(id); group?.delete(callback); if (!group?.size) listeners.delete(id); };
    },
    prune(ids) {
      for (const id of snapshots.keys()) if (!ids.has(id)) remove(id);
    },
    reset() {
      cancel?.(); cancel = null;
      for (const id of snapshots.keys()) remove(id);
    },
  };
}
