import { createHash, randomUUID } from "node:crypto";
import { constants } from "node:fs";
import { copyFile, link, lstat, mkdir, readdir, rename, unlink, utimes } from "node:fs/promises";
import path from "node:path";
import { AssetError, IMAGE_NAME, QUARANTINE_TOKEN, alignedDirectory, ensureSafeAlignedDirectory,
  lstatIfPresent, openVerifiedImage, quarantineDirectory, resolveQuarantinedImage, verifyAlignedDirectory,
  verifyQuarantineRoot } from "./asset-files.mjs";
import { cleaningLog, findCleaningByToken, restoreBaseline, reviewRestore } from "./cleaning.mjs";
import { inspectStorage } from "./system-diagnostics.mjs";
import { withAlignedMutation } from "./media-mutation.mjs";
import { readState, stateFile } from "./project-state.mjs";
import { writeJsonFileAtomic } from "./atomic-json.mjs";
import { PATHS } from "./paths.mjs";
import { invalidateViews } from "./view-cache.mjs";

const intentName = side => "restore-intent-" + side + ".json";
const manifestName = (side,token) => "cleaning-" + side + "-" + token + ".json";
export const revision = data => createHash("sha256").update(JSON.stringify(data)).digest("hex");
const pending = () => new AssetError("隔离恢复结果待核对，请前往空间与恢复核对后继续", "RESTORE_PENDING",409);
const changed = () => new AssetError("隔离文件或恢复目标已变化，请重新预检", "RESTORE_CONFLICT",409);
const identity = stat => [stat.dev,stat.ino].join("/");
export async function fingerprint(file,withTimes=false) {
  const {fileHandle,fileInfo} = await openVerifiedImage(file,"恢复文件","RESTORE_INSTALL_UNSAFE");
  try {
    const hash = createHash("sha256");
    if (fileInfo.size<=1048576n) hash.update(await fileHandle.readFile());
    else for await (const chunk of fileHandle.createReadStream({autoClose:false})) hash.update(chunk);
    const end = await lstat(file,{bigint:true});
    if (!end.isFile() || identity(fileInfo) !== identity(end) || fileInfo.ctimeNs !== end.ctimeNs) throw changed();
    return {key:identity(end),sha:hash.digest("hex"),bytes:Number(end.size),
      ...(withTimes && {ctime:String(end.ctimeNs),mtime:String(end.mtimeNs)})};
  } finally { await fileHandle.close(); }
}
async function matches(file,item) {
  if (!await lstatIfPresent(file)) return null;
  const actual = await fingerprint(file);
  return actual.key === item.key && actual.sha === item.sha;
}
export async function batchDir(side,token) {
  if (typeof token !== "string" || !QUARANTINE_TOKEN.test(token)) throw changed();
  const root = await verifyQuarantineRoot(side);
  if (!root || !(await lstatIfPresent(path.join(root,token)))?.isDirectory())
    throw new AssetError("隔离文件不存在","QUARANTINE_MISSING",404);
  return path.join(root,token);
}
function paths({side,token,id},item,index) {
  const dir=path.join(quarantineDirectory(side),token);
  const archive=path.join(dir,".retained-"+id);
  return {source:path.join(dir,item.name), target:path.join(alignedDirectory(side),item.name),
    archive, retired:path.join(archive,item.name), stage:path.join(archive,"."+index+".tmp")};
}

// Bound open handles and drain siblings before leaving the side lock on failure.
export async function mapImages(items,fn) {
  const result=[];
  for (let i=0;i<items.length;i+=8) {
    const batch=await Promise.allSettled(items.slice(i,i+8).map((item,j)=>fn(item,i+j)));
    for (const entry of batch) {
      if (entry.status==="rejected") throw entry.reason;
      result.push(entry.value);
    }
  }
  return result;
}

async function stageImages(intent) {
  intent.targetKeys=[];
  await mkdir(paths(intent,intent.items[0],0).archive);
  // No publication until the complete target key list is durable. If the
  // process dies mid-chunk, unjournaled copies are retained as unknown.
  const chunkSize=intent.items.length<=8 ? 1 : 32;
  for (let start=0;start<intent.items.length;start+=chunkSize) {
    const keys=[];
    try {
      await mapImages(intent.items.slice(start,start+chunkSize),async(item,j)=>{
        const {source,archive,stage}=paths(intent,item,start+j);
        if (!(await lstat(archive)).isDirectory() || !await matches(source,item)) throw changed();
        const stat=await lstat(source);
        await copyFile(source,stage,constants.COPYFILE_EXCL);
        await utimes(stage,stat.atime,stat.mtime);
        const copy=await fingerprint(stage);
        if (copy.sha!==item.sha || copy.key===item.key) throw changed();
        keys[j]=copy.key;
      });
    } finally {
      for (const key of keys) {
        if (!key) break;
        intent.targetKeys.push(key);
      }
      if (intent.schema === 2) await writeJsonFileAtomic(await stateFile(intentName(intent.side)),intent,{flush:true});
    }
  }
}

// Publish an independent copy, never a second name for the original.
// The target is exclusive and is never removed by path, even during rollback.
async function publish(intent,index) {
  const item=intent.items[index];
  const {source,target,stage}=paths(intent,item,index);
  const copy={key:intent.targetKeys[index],sha:item.sha};
  if (!await matches(source,item) || !await matches(stage,copy)) throw changed();
  try { await link(stage,target); }
  catch (error) {
    if (error.code === "EEXIST") throw new AssetError("aligned 中已有同名图片，不能覆盖恢复","RESTORE_CONFLICT",409);
    if (["EXDEV","ENOTSUP","ENOSYS","EPERM","EOPNOTSUPP"].includes(error.code))
      throw new AssetError("当前磁盘不支持独占硬链接恢复，隔离原件已保留","RESTORE_UNSUPPORTED",409);
    throw error;
  }
  invalidateViews();
  if (!await matches(target,copy) || !await matches(source,item)) throw changed();
}

// Keep the original under the operation ID. Even a late in-place write to
// the published file or a last-moment replacement cannot consume that copy.
async function retire(intent,index,installed) {
  const item=intent.items[index];
  const {source,target,retired,archive,stage}=paths(intent,item,index);
  const copy={key:intent.targetKeys[index],sha:item.sha};
  if (!(await lstat(archive)).isDirectory()) throw changed();
  if (installed) {
    if (!await matches(target,copy)) throw changed();
    if (await lstatIfPresent(source)) {
      if (await lstatIfPresent(retired) || !await matches(source,item)) throw changed();
      await rename(source,retired);
    }
    if (!await matches(retired,item)) throw changed();
  }
  if (await matches(stage,copy)) await unlink(stage);
  if (installed && !await matches(target,copy)) throw changed();
}

export async function rollbackQuarantine(side,token,name) {
  const file=await resolveQuarantinedImage(side,token,encodeURIComponent(name));
  const intent={side,token,id:randomUUID(),items:[{name,...await fingerprint(file)}]};
  await ensureSafeAlignedDirectory(side);
  await stageImages(intent);
  await publish(intent,0);
  await retire(intent,0,true);
}

function previewKey({schema,projectId,side,token,items,trusted,mode,source,before,others,previousId,origin,jobId,directoryId,inventory,offset}) {
  const fields=[projectId,side,token,items,trusted];
  if (schema===2) fields.push(mode,source,before,others,previousId,origin,jobId,directoryId);
  if (inventory!==undefined) fields.push(inventory,offset);
  return revision(fields);
}

export async function restoreQuarantine({side,token,names,offset=0,apply=false,previewRevision,confirmImport},single) {
  const dir = await batchDir(side,token);
  // A repeated confirmed batch request can only read back its exact receipt.
  if (apply && !single && typeof previewRevision==="string" && /^[a-f0-9]{64}$/.test(previewRevision)) {
    const prior=(await cleaningLog(side)).findLast(row=>row.kind==="restore" && row.token===token &&
      row.previewRevision===previewRevision && row.offset===offset);
    if (prior) {
      if (prior.resolvedIntentId || prior.count!==prior.requested || JSON.stringify(prior.names)!==JSON.stringify(names))
        throw changed();
      return {restored:prior.count,cleaning:prior,alreadyRestored:true};
    }
  }
  const remaining = single ? [single.name] : (await readdir(dir)).filter(name=>IMAGE_NAME.test(name)).sort();
  const manifest = await readState(manifestName(side,token));
  const all=manifest && !single ? Object.keys(manifest).sort() : remaining;
  const present=new Set(remaining);
  if (remaining.some(name=>manifest && !Object.hasOwn(manifest,name))) throw changed();
  const ranges=[];
  for (let start=0;start<all.length;start+=500) {
    const end=Math.min(all.length,start+500);
    const count=all.slice(start,end).filter(name=>present.has(name)).length;
    if (count) ranges.push({start,end,count});
  }
  if (offset===0 && !apply) offset=ranges[0]?.start ?? 0;
  if (!Number.isSafeInteger(offset) || offset<0 || offset%500 || (offset && !ranges.some(r=>r.start===offset))) throw changed();
  const files=all.slice(offset,offset+500).filter(name=>present.has(name));
  const row = await findCleaningByToken(side,token);
  if (row?.kind==="quarantine" && row.manifestDigest && row.manifestDigest!==revision(manifest)) throw changed();
  const directory = await verifyAlignedDirectory(side);
  const conflicts=[];
  const items=await mapImages(files,async name=>{
    const file = await resolveQuarantinedImage(side,token,encodeURIComponent(name));
    const item = {name,...await fingerprint(file)};
    if (manifest && manifest[name] !== item.sha) throw changed();
    if (single && single.revision !== undefined && ![item.sha,item.sha.slice(0,20)].includes(single.revision)) throw changed();
    if (await lstatIfPresent(path.join(alignedDirectory(side),name))) conflicts.push(name);
    return item;
  });
  conflicts.sort();
  const baseline = await restoreBaseline(side,directory);
  const source = row?.kind==="quarantine" ? {id:row.id,jobId:row.jobId ?? null,origin:row.origin,
    verified:row.verified,version:row.before?.version,manifestDigest:row.manifestDigest} : null;
  const different = source && (source.jobId !== baseline.jobId ||
    source.origin && source.origin.digest !== baseline.origin.digest);
  const trusted = Boolean(manifest && source?.manifestDigest && source.verified && source.origin && !different && baseline.matchesLast);
  const originStatus = different ? "different" : trusted ? "same" : "unknown";
  const intent = {schema:2,id:randomUUID(),side,token,items,projectId:PATHS.activeProject.id,
    mode:single ? "single" : "batch",offset,inventory:single ? null : revision(remaining),time:new Date().toISOString(),trusted,source,...baseline};
  const reviewed = intent.previewRevision = previewKey(intent);
  const requiredBytes = items.reduce((sum,item)=>sum+item.bytes,0);
  const storage = await inspectStorage(dir,{requiredBytes});
  if (!apply) return {side,token,files,remaining:remaining.length,offset,ranges,total:all.length,conflicts,previewRevision:reviewed,trusted,originStatus,source,
    target:{...baseline.origin,version:baseline.before.version,previousId:baseline.previousId},storage,
    ...(single && {revision:items[0].sha})};
  if (conflicts.length) throw new AssetError("aligned 中已有同名图片，不能覆盖恢复","RESTORE_CONFLICT",409);
  if (previewRevision !== reviewed || (!single && JSON.stringify(names) !== JSON.stringify(files))) throw changed();
  if (!trusted && confirmImport !== true)
    throw new AssetError("请单独确认导入来源不同或无法核实的人脸","RESTORE_IMPORT_REQUIRED",409);
  if (!storage.ready) throw new AssetError("恢复可用空间不足，请释放空间后重新预检","RESTORE_SPACE",409);
  if (!files.length) return {restored:0};
  await ensureSafeAlignedDirectory(side);
  await writeJsonFileAtomic(await stateFile(intentName(side)),intent,{flush:true});
  let installed=0;
  try {
    await stageImages(intent);
    // A separate writer may have switched extraction while staging the copies.
    const latest = await restoreBaseline(side,await verifyAlignedDirectory(side));
    if (!directory) latest.directoryId = null;
    if (!single && revision((await readdir(dir)).filter(name=>IMAGE_NAME.test(name)).sort())!==intent.inventory) throw changed();
    if (latest.matchesLast!==baseline.matchesLast || previewKey({...intent,...latest}) !== reviewed) throw changed();
    while (installed<items.length) {
      await publish(intent,installed);
      installed++;
    }
    const check = await inspect(intent);
    if (check.status !== "applied") throw pending();
    return {restored:installed,cleaning:await settle(intent,check)};
  } catch (error) {
    invalidateViews();
    if (!installed && error.code === "RESTORE_UNSUPPORTED" && (await inspect(intent)).status === "original") {
      for (const index of items.keys()) await retire(intent,index,false);
      await finish(intent);
      throw error;
    }
    throw pending();
  }
}

async function loadIntent(side) {
  alignedDirectory(side);
  const absent=Symbol();
  const intent=await readState(intentName(side),absent);
  if (intent===absent) return null;
  const {schema,id,token,projectId,items,previewRevision,trusted}=intent;
  if (![1,2].includes(schema) || side !== intent.side || projectId !== PATHS.activeProject.id ||
      !/^[a-f0-9-]{36}$/.test(id) || !QUARANTINE_TOKEN.test(token) || typeof trusted !== "boolean"
      || !Number.isSafeInteger(intent.before?.count) || !/^[a-f0-9]{64}$/.test(intent.others)
      || !Array.isArray(items) || !items.length || items.length>500 || new Set(items.map(v=>v.name)).size !== items.length
      || items.some(v=>typeof v.name !== "string" || !IMAGE_NAME.test(v.name) || !/^[a-f0-9]{64}$/.test(v.sha)
        || !/^[0-9]+\/[0-9]+$/.test(v.key))
      || (intent.targetKeys !== undefined && (!Array.isArray(intent.targetKeys) || intent.targetKeys.length>items.length
        || intent.targetKeys.some(key=>!/^[0-9]+\/[0-9]+$/.test(key))))
      || previewRevision !== previewKey(intent)) throw pending();
  return intent;
}

// Reconstruct progress from both directory entries and the sealed member list.
// This also covers a crash immediately after link(), before any progress write.
async function inspect(intent) {
  const {side,token,items}=intent;
  await batchDir(side,token);
  if (!await verifyAlignedDirectory(side)) throw changed();
  const manifest = await readState(manifestName(side,token));
  const names=[];
  let conflict=Boolean(intent.source?.manifestDigest && intent.source.manifestDigest!==revision(manifest));
  const progress=await mapImages(items,async(item,index)=>{
    const {source,target,retired,archive,stage}=paths(intent,item,index);
    const folder=await lstatIfPresent(archive);
    if (folder && !folder.isDirectory()) throw changed();
    const copy={key:intent.targetKeys?.[index],sha:item.sha};
    const [src,dst,tmp,staged]=await Promise.all([matches(source,item),matches(target,copy),matches(retired,item),matches(stage,copy)]);

    if (src===false || dst===false || tmp===false || (src && tmp) || (!src && !tmp) || (!dst && !src)
        || (intent.trusted && manifest?.[item.name] !== item.sha)) conflict=true;
    return [src,dst,tmp,staged];
  });
  for (const [i,row] of progress.entries()) if (row[1]) names.push(items[i].name);
  const review=await reviewRestore(intent,names);
  if (!review.recorded && progress.some(([src])=>!src)) conflict=true;
  const status = review.last?.resolvedIntentId===intent.id ? "archived"
    : conflict || !review.intact ? "conflict"
    : review.recorded ? "recorded" : names.length ? "applied" : "original";
  return {review,names,status,progress,reviewId:revision([intent.id,status,progress])};
}

async function finish(intent) {
  if ((await loadIntent(intent.side))?.id !== intent.id) throw pending();
  await unlink(await stateFile(intentName(intent.side)));
  invalidateViews();
}

async function settle(intent,check) {
  let cleaning;
  if (check.status === "conflict") {
    await writeJsonFileAtomic(await stateFile("restore-unverified-"+intent.id+".json"),intent,{flush:true});
    cleaning=await check.review.record(true);
  } else if (check.status==="applied" || check.status==="recorded") {
    cleaning=await check.review.record(false);
    for (const index of intent.items.keys()) await retire(intent,index,check.progress[index][1]);
    if ((await inspect(intent)).status !== "recorded") throw pending();
  } else if (check.status==="original" && intent.targetKeys) {
    for (const index of intent.targetKeys.keys()) await retire(intent,index,false);
  }
  await finish(intent);
  return cleaning;
}

export async function listPendingRestores() {
  const rows=[];
  for (const side of ["src","dst"]) {
    try {
      const intent=await loadIntent(side);
      if (!intent) continue;
      const {status,names,reviewId,progress}=await inspect(intent);
      const {id,items,time,token}=intent;
      rows.push({side,id,kind:"restore",token,time,reviewId,status,name:names[0] ?? items[0].name,
        staged:progress.filter(entry=>entry[3]===true).length,unknownStages:progress.filter(entry=>entry[3]===false).length,
        completed:names.length,total:items.length});
    } catch { rows.push({side,kind:"restore",status:"damaged"}); }
  }
  return rows;
}

export async function resolvePendingRestore({side,id,confirm,status,reviewId}) {
  return withAlignedMutation(side,async()=>{
    const intent=await loadIntent(side);
    if (!intent || confirm!==true || intent.id!==id) throw pending();
    const check=await inspect(intent);
    if (check.status!==status || check.reviewId!==reviewId) throw pending();
    await settle(intent,check);
    return {side,id,status,resolved:true};
  },{resolve:"restore"});
}
