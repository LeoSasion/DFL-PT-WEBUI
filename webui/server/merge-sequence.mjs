import { lstatSync, readFileSync } from "node:fs";
import path from "node:path";
import { runHelperProcess } from "./helper-process.mjs";
import { PATHS } from "./paths.mjs";

export function videoRevision(info) {
  return [info.size, info.ino, info.mtimeMs, info.ctimeMs].join("/");
}

// Keep the full inventory and hashing on the Python side. Only an explicit
// review or job check reads pixels, never the periodic workspace snapshot.
export async function inspectMergeSequence({ reference, requireAudit = false, review } = {}) {
  const args = ["-I", "-B", path.join(PATHS.dflRoot, "core", "merge_sequence.py"),
    "--source-dir", path.join(PATHS.workspaceRoot, "data_dst")];
  if (reference) args.push("--reference", reference);
  if (requireAudit) args.push("--require-audit");
  if (review?.browse) args.push("--browse");
  if (review) args.push("--review", String(review.offset), String(review.limit));
  const { code, stdout } = await runHelperProcess(PATHS.python, args, {
    cwd: PATHS.dflRoot, maxBytes: review?.browse ? 64 * 1024 * 1024 : undefined, label: "合成序列核对", timeoutMs: 30 * 60_000,
  });
  let result;
  try { result = JSON.parse(stdout); } catch { /* A missing or malformed response cannot authorize an export. */ }
  if (code !== 0 || (review ? !Array.isArray(result?.items)
    : !["verified", "unverified"].includes(result?.provenance) || !result?.sequenceSha256)) {
    throw Object.assign(new Error(result?.error || "无法读取合成序列核对结果"), { code: "MERGE_SEQUENCE_INVALID", status: 409 });
  }
  return result;
}

// Same stem order as core.merge_sequence.frame_key. Alignment inventories and
// older previews retain their original lexical order.
export function frameParts(name) {
  return path.parse(name).name.toLowerCase().split(/([0-9]+)/).map((part, index) =>
    index % 2 ? part.replace(/^0+(?=\d)/, "") : part);
}

const modes = new Map([
  ["standard", "encode.mp4"], ["lossless", "encode.mp4_lossless"], ["avi", "encode.avi"],
  ["mov-lossless", "encode.mov_lossless"], ["master", "encode.master"], ["quality", "encode.quality"],
]);

// Never use paths from the journal. Only a known mode may be offered for retry.
export function pendingVideoDelivery() {
  const file = path.join(PATHS.workspaceRoot, ".video-delivery-pending.json");
  let info;
  try { info = lstatSync(file); }
  catch (error) { if (error.code === "ENOENT") return null; }
  if (info?.isFile() && !info.isSymbolicLink() && info.size < 1024 * 1024) {
    try {
      const mode = JSON.parse(readFileSync(file, "utf8")).mode;
      if (modes.has(mode)) return { commandId: modes.get(mode) };
    } catch { /* Unknown journal contents still block consumers. */ }
  }
  return { commandId: null };
}
