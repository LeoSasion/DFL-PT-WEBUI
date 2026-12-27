import { createHash } from "node:crypto";
import { link, lstat, mkdir, readFile, unlink } from "node:fs/promises";
import path from "node:path";
import { PATHS } from "./paths.mjs";
import { writeJsonFileAtomic } from "./atomic-json.mjs";
import { sha256File } from "./hash-file.mjs";

export const digest = data => createHash("sha256").update(data).digest("hex");
export const checksum = value => digest(JSON.stringify(value));
export const optionalStat = file => lstat(file,{bigint:true}).catch(error => {
  if (error.code !== "ENOENT") throw error;
});
export function conflict() {
  throw Object.assign(new Error("文件或操作记录有冲突，已保留现场。请按原编号核对。"),{status:409,code:"VIDEO_RECOVERY_CONFLICT"});
}

// Reject redirected ancestors before enumerating a staging area or archive.
export async function checkedDirectory(directory, create = false) {
  if (directory !== PATHS.workspaceRoot && !directory.startsWith(PATHS.workspaceRoot + path.sep)) conflict();
  if (directory !== PATHS.workspaceRoot && !await checkedDirectory(path.dirname(directory),create)) return false;
  if (create && directory !== PATHS.workspaceRoot)
    await mkdir(directory).catch(error => { if (error.code !== "EEXIST") throw error; });
  const info = await optionalStat(directory);
  if (info && !info.isDirectory()) conflict();
  return Boolean(info);
}
export const identity = info => [info.dev,info.ino,info.size,info.mtimeNs].join("/");
export async function evidence(file, links = 1) {
  const info = await optionalStat(file);
  if (!info?.isFile() || info.nlink > BigInt(links)) conflict();
  const hash = info.size < 1_048_576n ? digest(await readFile(file)) : await sha256File(file);
  const after = await optionalStat(file);
  if (!after?.isFile() || identity(after) !== identity(info) || after.ctimeNs !== info.ctimeNs || after.nlink !== info.nlink) conflict();
  return { key:identity(info), hash, links:Number(info.nlink) };
}

// Installing a hard link never overwrites an occupied path. If killed between
// link and unlink, recovery must prove both names still own the same file.
export async function dropLink(file, expected, links) {
  const info = await optionalStat(file);
  if (!info?.isFile() || identity(info) !== expected || info.nlink !== BigInt(links)) conflict();
  await unlink(file);
}
export async function moveOwned(from,to,expected) {
  const info = await optionalStat(from);
  if (!info?.isFile() || info.nlink !== 1n || identity(info) !== expected) conflict();
  await link(from,to);
  await dropLink(from,expected,2);
}
export async function readRecord(file) {
  const info = await optionalStat(file);
  if (!info) return null;
  if (!info.isFile() || info.nlink !== 1n) conflict();
  try { return JSON.parse(await readFile(file,"utf8")); }
  catch { conflict(); }
}
// Under the cross-process side lease, publish the complete flushed intent
// before moving data. A receipt must be durable before the barrier disappears.
export async function prepare(file,row,{compact=false}={}) {
  if (await optionalStat(file)) conflict();
  await writeJsonFileAtomic(file,row,{flush:true,compact});
}
export async function finish(file,row,receiptFile,receipt,{compact=false}={}) {
  // A 10k-frame intent can be several MB. Stream its verification twice
  // without re-materializing both file lists for every comparison.
  const expected = compact ? digest(JSON.stringify(row)+"\n") : checksum(row);
  const check = async () => {
    const actual = compact ? (await evidence(file)).hash : checksum(await readRecord(file));
    if (expected !== actual) conflict();
  };
  await check();
  if (await optionalStat(receiptFile)) {
    if (checksum(await readRecord(receiptFile)) !== checksum(receipt)) conflict();
  } else await prepare(receiptFile,receipt);
  await check();
  await unlink(file);
  return receipt;
}
