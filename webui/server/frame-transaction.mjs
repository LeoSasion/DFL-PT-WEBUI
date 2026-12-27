import { mkdir, readdir, rmdir } from "node:fs/promises";
import path from "node:path";
import { PATHS } from "./paths.mjs";
import { directFileStats } from "./directory-files.mjs";
import { frameOrigin, readState, stateFile } from "./lineage.mjs";
import { withAlignedMutation } from "./media-mutation.mjs";
import { suspendViews } from "./view-cache.mjs";
import { writeJsonFileAtomic } from "./atomic-json.mjs";
import { checkedDirectory, checksum, conflict, dropLink, evidence, finish, moveOwned, optionalStat, prepare, readRecord } from "./video-transaction.mjs";

export const IMAGE_NAME = /^(?!\.)[^\\/:]+\.(?:jpe?g|png|tiff?)$/i;
export const ARCHIVE_TOKEN = /^\d{14}-[a-f0-9]{10}$/;
export const FRAME_TIMELINE = "frames.timeline.json";
export const archiveOrigin = "frame-origin.json";
const records = path.join(PATHS.runtimeRoot,"frame-records");
const intentFile = side => path.join(PATHS.runtimeRoot,"frame-intent-"+side+".json");
const receiptFile = (side,id) => path.join(records,side+"-"+id+".json");
const originName = side => "origin-"+side+"Frames.json";
const count = rows => rows.filter(row=>IMAGE_NAME.test(row.name)).length;
const currentPath = side => path.join(PATHS.workspaceRoot,"data_"+side);
const archivePath = (side,id) => path.join(PATHS.archiveRoot,"frames",side,id);
const sourcePath = row => row.sourceToken ? archivePath(row.side,row.sourceToken)
  : path.join(PATHS.runtimeRoot,"video","staging",row.side+"-"+row.id);
const safeId = value => typeof value === "string" && ARCHIVE_TOKEN.test(value);
const validName = name => typeof name === "string" && (name === FRAME_TIMELINE || IMAGE_NAME.test(name));
const content = rows => checksum(rows.map(({name,hash})=>[name,hash]));
function validateId(side,id) {
  if (!["src","dst"].includes(side) || !safeId(id)) conflict();
}

export async function frameFiles(folder) {
  if (!await checkedDirectory(folder)) conflict();
  const entries = (await readdir(folder,{withFileTypes:true})).filter(row=>validName(row.name));
  const names = entries.map(row=>row.name).sort();
  if (entries.some(row=>!row.isFile()) || new Set(names.map(x=>x.toLowerCase())).size !== names.length) conflict();
  return names;
}

// Wait for all in-flight operations even on failure, so no worker can outlive
// the SQLite lease or race a subsequent recovery.
async function each(items,fn) {
  let index = 0, failure;
  await Promise.all(Array.from({length:Math.min(items.length,8)},async()=>{
    while (!failure && index < items.length) {
      const i = index++;
      try { await fn(items[i],i); } catch (error) { failure ??= error; }
    }
  }));
  if (failure) throw failure;
}
async function inventory(folder,links=1) {
  const rows = await frameFiles(folder);
  await each(rows,async(name,i)=>{ rows[i] = {name,...await evidence(path.join(folder,name),links)}; });
  return rows;
}
async function verifyFolder(folder,rows) {
  const names = await frameFiles(folder);
  if (names.length!==rows.length) conflict();
  await each(rows,async ({name,key,hash},i)=>{
    if (names[i]!==name) conflict();
    const actual = await evidence(path.join(folder,name));
    if (actual.key!==key || actual.hash!==hash) conflict();
  });
}
async function receipt(side,id) {
  validateId(side,id);
  if (!await checkedDirectory(records)) return null;
  const row = await readRecord(receiptFile(side,id));
  if (row && (row.side !== side || row.id !== id || row.projectId !== PATHS.activeProject.id ||
      !["rolled-back","committed"].includes(row.status))) conflict();
  return row;
}
export async function frameReceipt(side,id) {
  const result = await receipt(side,id);
  if (result) return result;
  const row = await readRecord(intentFile(side));
  return {id,side,status:row?.id===id ? "pending" : "unknown"};
}
export async function archiveReady(side,id,origin,names) {
  const row = await receipt(side,id);
  if (!row && !origin?.version) {
    // Before durable intents, a frame-origin record was written even if only
    // the first file made it into the archive. Reject a provably partial set.
    if (origin?.origin?.version) {
      const selectedNames = names.filter(name=>IMAGE_NAME.test(name));
      const {version} = await directFileStats(archivePath(side,id),undefined,{selectedNames,versions:true});
      if (version !== origin.origin.version) return false;
    }
    return !origin?.timelineSha256 || names.includes(FRAME_TIMELINE);
  }
  return row?.status === "committed" && row.archiveHash === checksum(origin) &&
    origin?.version === 2 && origin.names === checksum(names);
}

export async function listFrameArchives(side) {
  if (!["src","dst"].includes(side)) conflict();
  const root = path.dirname(archivePath(side,"-"));
  // Both the source and destination can be partial until the intent clears.
  if (await optionalStat(intentFile(side)) || !await checkedDirectory(root)) return [];
  const archives = [];
  for (const entry of await readdir(root,{withFileTypes:true})) {
    if (!entry.isDirectory() || !safeId(entry.name)) continue;
    const folder = path.join(root,entry.name);
    const names = await frameFiles(folder);
    const frameCount = names.filter(name=>IMAGE_NAME.test(name)).length;
    if (!frameCount) continue;
    const prior = await readRecord(path.join(folder,archiveOrigin));
    if (await archiveReady(side,entry.name,prior,names)) archives.push({side,token:entry.name,frameCount});
  }
  if (await optionalStat(intentFile(side))) return [];
  return archives.sort((a,b)=>b.token.localeCompare(a.token));
}
function resultFor(row,status) {
  const {side,id,projectId,sourceToken,archiveHash,requestHash} = row;
  return {side,id,projectId,sourceToken,status,archiveHash,requestHash,completedAt:new Date().toISOString(),
    frameCount:count(row.incoming),archivedFrameCount:count(row.previous),originVerified:Boolean(row.digest)};
}

export async function publishFrames({side,id,sourceToken,origin,timelineSha256,digest,prior,requestHash,verify}) {
  validateId(side,id);
  const archive = archivePath(side,id), current = currentPath(side);
  const source = sourcePath({side,id,sourceToken});
  const previous = await inventory(current);
  const incoming = await inventory(source);
  if (prior?.version && prior.content !== content(incoming)) conflict();
  const record = {version:2,origin,timelineSha256,content:content(previous),names:checksum(previous.map(x=>x.name))};
  const row = {side,id,projectId:PATHS.activeProject.id,sourceToken,previous,incoming,
    digest,archiveHash:checksum(record),priorHash:checksum(prior),requestHash};
  const intent = {...row,checksum:checksum(row)};
  await checkedDirectory(records,true);
  if (await receipt(side,id)) conflict();
  await checkedDirectory(path.dirname(archive),true);
  await mkdir(archive);
  await prepare(path.join(archive,archiveOrigin),record);
  await verify?.();
  await prepare(intentFile(side),intent,{compact:true});
  const release = suspendViews();
  try {
    for (const [rows,from,to] of [[previous,current,archive],[incoming,source,current]]) {
      await each(rows,({name,key})=>moveOwned(path.join(from,name),path.join(to,name),key));
    }
    await verify?.();
    await verifyFolder(current,incoming);
    await verifyFolder(archive,previous);
    if ((await frameFiles(source)).length || checksum(await readState(originName(side))) !== checksum(origin) ||
        checksum(await readRecord(path.join(archive,archiveOrigin)))!==row.archiveHash ||
        checksum(await readRecord(path.join(source,archiveOrigin)))!==row.priorHash) conflict();
    const next = await frameOrigin(side,id,digest,prior?.origin?.jobId);
    await writeJsonFileAtomic(await stateFile(originName(side)),next,{flush:true});
    const result = await finish(intentFile(side),intent,receiptFile(side,id),resultFor(row,"committed"),{compact:true});
    if (!sourceToken) await rmdir(source).catch(()=>{});
    return {...result,recoverableArchive:archive};
  } catch (cause) {
    throw Object.assign(new Error("帧操作未完成，请在空间与恢复按原编号核对。",{cause}),
      {code:"FRAME_RECOVERY_REQUIRED",status:409,details:{side,token:id}});
  } finally { release(); }
}

// Match locations, not a persisted counter. This also covers interruption of
// the rollback itself, including the two-name hard-link publication window.
async function review(side,id) {
  validateId(side,id);
  const intent = await readRecord(intentFile(side));
  const saved = await receipt(side,id);
  if (saved && intent?.id !== id) return {result:saved};
  if (!intent) conflict();
  const {checksum:stamp,...row} = intent;
  if (checksum(row)!==stamp || row.side!==side || row.id!==id || row.projectId!==PATHS.activeProject.id ||
      (row.sourceToken !== null && (!safeId(row.sourceToken) || row.sourceToken===id))) conflict();
  const current = currentPath(side), source = sourcePath(row), archive = archivePath(side,id);
  if (!await checkedDirectory(archive) || !await checkedDirectory(source)) conflict();
  const backup = await readRecord(path.join(archive,archiveOrigin));
  const prior = await readRecord(path.join(source,archiveOrigin));
  if (!backup || checksum(backup)!==row.archiveHash || checksum(prior)!==row.priorHash) conflict();
  const slots = new Map(), rollback = [[],[]];
  for (const [rows,home,away,phase] of [[row.incoming,source,current,0],[row.previous,current,archive,1]]) {
    for (const item of rows) {
      if (!validName(item.name) || slots.has(item.key)) conflict();
      slots.set(item.key,{...item,home,away,phase,found:new Set()});
    }
  }
  for (const folder of [current,archive,source]) {
    for (const actual of await inventory(folder,2)) {
      const slot = slots.get(actual.key);
      if (!slot || slot.hash!==actual.hash || slot.name!==actual.name || ![slot.home,slot.away].includes(folder)) conflict();
      slot.found.add(folder);
      slot.links = actual.links;
    }
  }
  for (const item of slots.values()) {
    if (!item.found.size || item.links!==item.found.size) conflict();
    if (item.found.has(item.away)) rollback[item.phase].push(item);
  }
  const origin = await readState(originName(side));
  const committed = origin?.jobId === id;
  if (committed) {
    if ([...slots.values()].some(item=>item.links!==1 || !item.found.has(item.away)) ||
        checksum(origin)!==checksum(await frameOrigin(side,id,row.digest,prior?.origin?.jobId))) conflict();
  } else if (checksum(origin)!==checksum(backup.origin)) conflict();
  const status = committed ? "committed" : "rolled-back";
  if (saved && (saved.status!==status || saved.archiveHash!==row.archiveHash || saved.requestHash!==row.requestHash)) conflict();
  return {intent,rollback,result:saved ?? resultFor(row,status)};
}

export async function pendingFrames() {
  const rows = [];
  for (const side of ["src","dst"]) {
    if (!await optionalStat(intentFile(side))) continue;
    const intent = await readRecord(intentFile(side)).catch(()=>null);
    rows.push(intent?.side===side && intent.projectId===PATHS.activeProject.id && safeId(intent.id)
      ? {side,id:intent.id} : {side,status:"damaged"});
  }
  return rows;
}
export async function checkFrames(side,id) {
  const {result,intent} = await review(side,id);
  if (!intent) return {...result,action:null};
  return {side,id,status:"pending",action:result.status,
    frameCount:result.frameCount,archivedFrameCount:result.archivedFrameCount};
}
export async function recoverFrames(side,id,action) {
  validateId(side,id);
  return withAlignedMutation(side,async()=>{
    const {result,intent,rollback} = await review(side,id);
    if (!intent) return result;
    if (action !== result.status) conflict();
    const release = suspendViews();
    try {
      if (action==="rolled-back") {
        for (const phase of rollback) await each(phase,async({name,home,away,key,links})=>{
          const from = path.join(away,name);
          if (links===2) await dropLink(from,key,2);
          else await moveOwned(from,path.join(home,name),key);
        });
        const checked = await review(side,id);
        if (checked.rollback.some(items=>items.length) || checked.result.status!==action) conflict();
      }
      return await finish(intentFile(side),intent,receiptFile(side,id),result,{compact:true});
    } finally { release(); }
  },{resolve:"frame"});
}
