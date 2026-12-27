import { createHash } from "node:crypto";
import { lstat, readFile } from "node:fs/promises";
import path from "node:path";
import { sha256File } from "./hash-file.mjs";

export const LEGACY_METADATA_LIMIT = 8 * 1024 * 1024;
const checkedCopies = new Map();

export async function savePending(directory) {
  try { await lstat(path.join(directory, ".checkpoint-save")); return true; }
  catch (error) {
    if (error.code === "ENOENT") return false;
    throw error;
  }
}

// The UI can offer a retry only for a recognized journal. Recovery itself
// checks the same digest under the writer lock and validates every file.
export async function pendingSaveInfo(directory) {
  const folder = path.join(directory, ".checkpoint-save");
  const name = path.basename(directory);
  try {
    if (!(await lstat(folder)).isDirectory()) return { name };
    const journal = path.join(folder, "state.json");
    const info = await lstat(journal);
    if (!info.isFile() || info.size > 4096) return { name };
    const raw = await readFile(journal);
    const { version, family } = JSON.parse(raw);
    if (version === 1 && ["TAE", "ME"].includes(family)) {
      return { name, family, journal: createHash("sha256").update(raw).digest("hex") };
    }
  } catch { /* Malformed or missing evidence cannot authorize a retry. */ }
  return { name };
}

function identity(info) {
  return [info.dev, info.ino, info.size, info.mtimeNs, info.ctimeNs].join("/");
}

async function verifyReceipt(raw, metadata, file, info) {
  if (!Object.hasOwn(metadata, "checkpointReceipt") && !Object.hasOwn(metadata, "metadataSha256")) return;
  const receipt = metadata.checkpointReceipt;
  const body = raw.subarray(raw.indexOf(44) + 1);
  const digest = createHash("sha256").update(body).digest("hex");
  if (raw.subarray(0, raw.length - body.length).toString() !== '{"metadataSha256":"' + digest + '",'
      || receipt?.bytes !== Number(info.size) || !/^[a-f0-9]{64}$/.test(receipt.sha256))
    throw new SyntaxError("Invalid checkpoint receipt");
  // A verified backup restore or a portable copy gets a new inode. Hash once
  // per file identity in that case, never on each ordinary inventory refresh.
  if (receipt.inode === String(info.ino) && receipt.mtimeNs === String(info.mtimeNs)) return;
  const key = identity(info);
  if (checkedCopies.get(key) !== receipt.sha256) {
    if (await sha256File(file) !== receipt.sha256) throw new SyntaxError("Checkpoint changed");
    if (checkedCopies.size >= 128) checkedCopies.delete(checkedCopies.keys().next().value);
    checkedCopies.set(key, receipt.sha256);
  }
}

export async function readCheckpointMetadata(directory) {
  const file = path.join(directory, "metadata.json");
  const info = await lstat(file, { bigint: true });
  if (!info.isFile() || info.size > LEGACY_METADATA_LIMIT) throw new SyntaxError("Invalid metadata file");
  const raw = await readFile(file);
  const metadata = JSON.parse(raw.toString("utf8").replace(/^\uFEFF/, ""));
  if (!metadata || typeof metadata !== "object") throw new SyntaxError("Invalid metadata");
  if (raw.length > 65536) {
    if (metadata.model_class !== "TAE" || !Array.isArray(metadata.stage_history))
      throw new SyntaxError("Oversized metadata");
    delete metadata.stage_history;
    if (Buffer.byteLength(JSON.stringify(metadata)) > 65536) throw new SyntaxError("Oversized summary");
  }
  const weights = path.join(directory, metadata.model_class === "TAE" ? "tae.pt" : "me.pt");
  const checkpoint = await lstat(weights, { bigint: true });
  if (!checkpoint.isFile() || checkpoint.size <= 0n) throw new SyntaxError("Invalid checkpoint");
  await verifyReceipt(raw, metadata, weights, checkpoint);
  // Detect a complete publication crossing the read as well as a pending one.
  const [end, after, pending] = await Promise.all([
    lstat(file, { bigint: true }), lstat(weights, { bigint: true }), savePending(directory),
  ]);
  if (pending || identity(info) !== identity(end) || identity(checkpoint) !== identity(after))
    throw new SyntaxError("Checkpoint save pending or generation changed");
  return { metadata, bytes: Number(info.size + checkpoint.size), modifiedAt: checkpoint.mtime.toISOString() };
}
