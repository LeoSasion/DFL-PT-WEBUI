import { randomUUID } from "node:crypto";
import { watch } from "node:fs";
import { lstat, realpath } from "node:fs/promises";

// A short-lived display cache only. Never authorize jobs or mutations from it.
const groups = new Map();
const versionKey = Symbol("watched folder version");
// A missing watcher forces a single read. Never stitch pages without one.
export function watchedVersion(name, directory) {
  return cachedView(name, [directory], versionKey, () => null);
}
let reservations = 0;
export const viewsSuspended = () => reservations > 0;
export function suspendViews() {
  reservations++;
  invalidateViews();
  return () => { reservations--; };
}
export function invalidateViews() {
  for (const group of [...groups.values()]) group.close();
}
export async function cachedView(name, directories, key, read, limit = 8, sizeOf) {
  // libuv requires the expanded path on Windows (TEMP may contain an 8.3 alias).
  const paths = await Promise.all(directories.map(dir => realpath(dir).catch(() => null)));
  if (paths.includes(null)) return read();
  const signatures = await Promise.all(directories.map(async directory => {
    try {
      const stat = await lstat(directory, { bigint: true });
      return stat.isDirectory() ? [stat.ino, stat.mtimeNs].join("/") : null;
    } catch (e) { if (e.code === "ENOENT") return null; throw e; }
  }));
  const signature = JSON.stringify([directories, signatures]);
  let group = groups.get(name);
  if (group && group.signature !== signature) { group.close(); group = null; }
  if (reservations || signatures.includes(null)) return read();
  if (!group) {
    const handles = [], pages = new Map();
    const close = () => {
      clearTimeout(timer);
      handles.forEach(handle => handle.close());
      if (groups.get(name) === group) groups.delete(name);
    };
    const timer = setTimeout(close, name === "review-check" ? 120000 : 30000);
    timer.unref();
    group = { pages, close, signature, version: randomUUID(), costs:new Map(), bytes:0 };
    try {
      for (const directory of paths) {
        handles.push(watch(directory, { persistent: false }, close).on("error", close));
      }
    } catch { close(); return read(); }
    groups.set(name, group);
  }
  if (key === versionKey) return group.version;
  const { pages } = group;
  if (!pages.has(key)) {
    const drop = id => {
      pages.delete(id);
      group.bytes -= group.costs.get(id) ?? 0;
      group.costs.delete(id);
    };
    if (pages.size >= limit) drop(pages.keys().next().value);
    // Bind a display read to the group that actually stores its result.
    // Unwatched/suspended reads above deliberately receive no generation.
    const loading = Promise.resolve().then(() => read(group.version)).then(value => {
      if (sizeOf && pages.get(key) === loading) {
        const bytes = sizeOf(value);
        // Only a display cache. Bound data per side even for unusually large pages.
        const budget = 48 * 1024 * 1024;
        if (bytes > budget) drop(key);
        else {
          group.bytes += bytes;
          group.costs.set(key,bytes);
          while (group.bytes > budget) drop(pages.keys().next().value);
        }
      }
      return value;
    }).catch(error => { group.close(); throw error; });
    pages.set(key, loading);
  }
  return pages.get(key);
}
