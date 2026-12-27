import { createHash } from "node:crypto";
import { lstat, readdir } from "node:fs/promises";
import path from "node:path";
import { PATHS, assertWithin } from "./paths.mjs";
import { sha256File } from "./hash-file.mjs";
import { CommandValidationError } from "./command-validation.mjs";

export const defaultFaces = "data_dst/aligned";
const image = /\.(jpe?g|png|tiff?)$/i;
const packed = /^faceset\.(pak|zip)$/i;
const stale = () => new CommandValidationError(
  "合成使用的 DST 人脸已变化或不可读，请核对实际人脸目录并重新合成。", "MERGE_SOURCE_STALE");

// Mirror Merger.py and pathex.get_image_paths: only direct children, including
// dot-prefixed images. An archive takes precedence over loose images.
async function inventory(target) {
  const root = PATHS.workspaceRoot;
  let current = root;
  for (const part of ["", ...path.relative(root,target).split(path.sep)]) {
    current = path.join(current,part);
    const info = await lstat(current);
    if (current === target && info.isFile() && /\.(pak|zip)$/i.test(target))
      return { dir:path.dirname(target), names:[path.basename(target)], kind:"archive" };
    if (!info.isDirectory() || info.isSymbolicLink()) throw stale();
  }
  const names = (await readdir(target)).sort();
  const archive = names.find(n => /^faceset\.pak$/i.test(n)) ?? names.find(n => packed.test(n));
  if (archive) return { dir:target, names:[archive], kind:"archive" };
  const images = names.filter(n => image.test(n));
  if (!images.length) throw stale();
  return { dir:target, names:images, kind:"images" };
}

async function identity(file) {
  const info = await lstat(file,{bigint:true});
  if (!info.isFile() || info.isSymbolicLink()) throw stale();
  return [info.dev,info.ino,info.size,info.ctimeNs,info.mtimeNs].join("/");
}

// Keep large manifests with the job. Periodic workspace reads only load the
// compact commitment (relative path, type, member count and ordered digest).
export async function captureMergeSource(value) {
  try {
    const target = assertWithin(PATHS.workspaceRoot,path.resolve(PATHS.workspaceRoot,value));
    const relative = path.relative(PATHS.workspaceRoot,target).split(path.sep).join("/");
    if (!relative || relative.startsWith("../")) throw stale();
    const {dir,names,kind} = await inventory(target);
    const members = [], versions = [];
    let next = 0;
    const scan = async verify => {
      next = 0;
      const workers = Array.from({length:Math.min(8,names.length)},async () => {
        while (next < names.length) {
          const i = next++, name = names[i], file = path.join(dir,name);
          const info = await identity(file);
          if (verify) {
            if (versions[i] !== info) throw stale();
          } else {
            versions[i] = info;
            members[i] = [name,await sha256File(file)];
          }
        }
      });
      const done = await Promise.allSettled(workers);
      if (done.some(row => row.status === "rejected")) throw stale();
    };
    await scan(false);
    const after = await inventory(target);
    if (after.kind !== kind || JSON.stringify(names) !== JSON.stringify(after.names)) throw stale();
    await scan(true);
    const sha256 = createHash("sha256").update(JSON.stringify([relative,kind,members])).digest("hex");
    return { source:{ path:relative, kind, count:names.length, sha256 }, members };
  } catch { throw stale(); }
}

export async function verifyMergeSource(source) {
  if (!source || typeof source.path !== "string" || path.isAbsolute(source.path) ||
    source.path.split("/").some(part => !part || part === "." || part === ".." || /[\\:]/.test(part))) throw stale();
  const {source:actual} = await captureMergeSource(source.path);
  if (["path","kind","count","sha256"].some(key => source[key] !== actual[key])) throw stale();
}
