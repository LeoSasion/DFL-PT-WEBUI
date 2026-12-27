import { createHash } from "node:crypto";
import { readdir, stat } from "node:fs/promises";
import path from "node:path";

// Keep the original callers' locales; construct each collator only once.
export const compareNaturalNames = new Intl.Collator(undefined, { numeric: true }).compare;
export const compareEnglishNaturalNames = new Intl.Collator("en", { numeric: true }).compare;

export async function directFileNames(target, accept = () => true, readDirectory = readdir) {
  let entries;
  try {
    entries = await readDirectory(target, { withFileTypes: true });
  } catch (error) {
    if (error?.code === "ENOENT") return [];
    // An unreadable directory is unknown, not an empty inventory.
    throw error;
  }
  const names = [];
  for (const entry of entries) {
    if (entry.isFile() && !entry.name.startsWith(".") && accept(entry.name)) names.push(entry.name);
  }
  return names;
}

export async function directFileStats(target, accept, {
  readDirectory = readdir,
  statFile = stat,
  concurrency = 16,
  selectedNames,
  versions = false,
} = {}) {
  if (!Number.isSafeInteger(concurrency) || concurrency < 1) {
    throw new RangeError("File-stat concurrency must be a positive integer");
  }
  const names = selectedNames ?? await directFileNames(target, accept, readDirectory);
  const rows = versions ? [] : null;
  let cursor = 0;
  let count = 0;
  let bytes = 0;
  let newest = -Infinity;
  let failed = false;
  let failure;
  async function consume() {
    try {
      while (!failed && cursor < names.length) {
        const i = cursor++;
        const info = versions ? await statFile(path.join(target, names[i]), { bigint: true })
          : await statFile(path.join(target, names[i]));
        if (rows) rows[i] = JSON.stringify([names[i], Number(info.size), String(info.mtimeNs)]);
        count += 1;
        bytes += Number(info.size);
        newest = Math.max(newest, versions ? Number(info.mtimeNs) / 1e6 : info.mtimeMs);
      }
    } catch (error) {
      if (!failed) failure = error;
      failed = true;
    }
  }

  // Allocate only the worker promises, not one promise/stat result per file.
  // On error, stop scheduling and drain in-flight reads before rejecting.
  await Promise.all(Array.from({ length: Math.min(concurrency, names.length) }, consume));
  if (failed) throw failure;
  const version = rows && createHash("sha256").update(rows.join("")).digest("hex");
  return { ...(version && { version }), count, bytes, modifiedAt: count ? new Date(newest).toISOString() : null };
}
