import { open, readdir, stat } from "node:fs/promises";
import path from "node:path";
export const EVENT_SEGMENT_PATTERN = /^events\.(\d{6})\.ndjson$/;

export function eventSegmentPath(job, index) {
  return path.join(job.directory, `events.${String(index).padStart(6, "0")}.ndjson`);
}

export async function inspectEventLogState(directory, eventsFile) {
  let currentEventBytes = 0;
  try {
    currentEventBytes = (await stat(eventsFile)).size;
  } catch {
    // A new or archived job may not have a current segment yet.
  }
  let eventSegmentIndex = 0;
  try {
    for (const entry of await readdir(directory, { withFileTypes: true })) {
      if (!entry.isFile()) continue;
      const match = entry.name.match(EVENT_SEGMENT_PATTERN);
      if (match) eventSegmentIndex = Math.max(eventSegmentIndex, Number(match[1]));
    }
  } catch {
    // The caller already handles an unreadable job directory.
  }
  return { currentEventBytes, eventSegmentIndex };
}

export async function readUtf8Tail(target, maxBytes) {
  return (await readLogTail(target, maxBytes)).text;
}

export async function readLogTail(target, maxBytes) {
  const handle = await open(target, "r");
  try {
    const fileStat = await handle.stat();
    const length = Math.min(fileStat.size, maxBytes);
    if (length <= 0) return { text:"", bytes:0 };
    const start = fileStat.size - length;
    // Read one preceding byte to distinguish a complete first record from a
    // partial UTF-8 line when the tail lands exactly at a record boundary.
    const prefix = start > 0 ? 1 : 0;
    const buffer = Buffer.allocUnsafe(length + prefix);
    const { bytesRead } = await handle.read(buffer, 0, buffer.length, start - prefix);
    if (bytesRead <= prefix) return { text:"", bytes:0 };
    let text = buffer.subarray(prefix, bytesRead).toString("utf8");
    if (prefix && buffer[0] !== 10) {
      const firstNewline = text.indexOf("\n");
      text = firstNewline >= 0 ? text.slice(firstNewline + 1) : "";
    }
    return { text, bytes:bytesRead - prefix };
  } finally {
    await handle.close();
  }
}
