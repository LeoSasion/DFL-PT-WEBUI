import { createHash } from "node:crypto";
import { constants } from "node:fs";
import { copyFile, lstat, open, readdir } from "node:fs/promises";
import path from "node:path";
import { AssetError } from "./asset-files.mjs";
import { sha256File } from "./hash-file.mjs";

const conflict = () => new AssetError("角色恢复文件缺失或已变化，请保留现场并核对文件","ROLE_RESTORE_CONFLICT",409);

// Wait for every in-flight copy on error before the owner can release the
// side locks or remove its staging directory. Large files still stream.
export async function boundedFiles(items, inspect) {
  let cursor=0, failure;
  const results=new Array(items.length);
  async function run(){
    while (!failure && cursor < items.length) {
      const i=cursor++;
      try { results[i]=await inspect(items[i]); }
      catch(error) { failure ??= error; }
    }
  }
  await Promise.all(Array.from({length: Math.min(8,items.length)},run));
  if(failure)throw failure;
  return results;
}

// Two reads per copy worker. Reuse scratch space across the many small JPEGs
// without ever reusing a digest, or retaining the contents of a whole batch.
const scratch=[];
async function fileHash(file,info) {
  if (info.size > 262144n) return sha256File(file);
  const handle=await open(file,"r");
  const buffer=scratch.pop() ?? Buffer.allocUnsafe(65536);
  try {
    const hash=createHash("sha256");
    let size=0;
    while (true) {
      const {bytesRead}=await handle.read(buffer,0,buffer.length,null);
      if (!bytesRead) break;
      size+=bytesRead;
      if (size>Number(info.size)) throw conflict();
      hash.update(buffer.subarray(0,bytesRead));
    }
    if (size!==Number(info.size)) throw conflict();
    return hash.digest("hex");
  } finally {
    if (scratch.length<16) scratch.push(buffer);
    await handle.close();
  }
}

export async function copyVerified({source,target}) {
  const before=await lstat(source,{bigint:true});
  if(!before.isFile())throw conflict();
  await copyFile(source,target,constants.COPYFILE_EXCL);
  const [left,right]=await Promise.allSettled([fileHash(source,before),fileHash(target,before)]);
  if(left.status==="rejected") throw left.reason;
  if(right.status==="rejected") throw right.reason;
  const after=await lstat(source,{bigint:true});
  if(left.value!==right.value || before.ino!==after.ino || before.dev!==after.dev ||
    before.ctimeNs!==after.ctimeNs || before.size!==after.size || before.mtimeNs!==after.mtimeNs) throw conflict();
}

// Preserve the exact depth-first order and hash format of existing recovery
// journals. Parallelize siblings, never the transaction's rename sequence.
export async function treeIdentity(target, totals) {
  const digest=createHash("sha256");
  async function inspect(file) {
    const info=await lstat(file,{bigint:true});
    if (!info.isDirectory() && !info.isFile()) throw conflict();
    if (totals && info.isFile()) {
      totals.files++;
      totals.bytes+=Number(info.size);
    }
    return { file, isDir:info.isDirectory(), row:JSON.stringify([path.relative(target,file),String(info.dev),
      String(info.ino),info.isFile()?await fileHash(file,info):null]) };
  }
  async function visit(entry) {
    digest.update(entry.row);
    if (!entry.isDir) return;
    const names=(await readdir(entry.file)).sort();
    for (let i=0;i<names.length;i+=128) {
      const part=await boundedFiles(names.slice(i,i+128),name=>inspect(path.join(entry.file,name)));
      for(const item of part) await visit(item);
    }
  }
  await visit(await inspect(target));
  return digest.digest("hex");
}

export function assignmentTargetRevision(projectId, side, plan, label, origins) {
  const tree=plan.filter(item=>item.old).map(item=>[item.name,item.old])
    .sort(([a],[b])=>a<b?-1:a>b?1:0);
  return createHash("sha256").update(JSON.stringify([projectId,side,tree,label,origins])).digest("hex");
}
