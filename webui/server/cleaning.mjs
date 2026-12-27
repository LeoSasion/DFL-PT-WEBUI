import { withAlignedMutation } from "./media-mutation.mjs";
import { runHelperProcess } from "./helper-process.mjs";
import { watch } from "node:fs";
import { createHash, randomUUID } from "node:crypto";
import { link, lstat, readFile, realpath, rename, unlink } from "node:fs/promises";
import path from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { directFileNames, directFileStats } from "./directory-files.mjs";
import { verifyEditedFiles } from "./verify-edited-files.mjs";
import { reviewSlice } from "./review-slice.mjs";
import { sha256File } from "./hash-file.mjs";
import { readState, saveState, stateFile } from "./project-state.mjs";
import { invalidateViews } from "./view-cache.mjs";
import { PATHS } from "./paths.mjs";
import { writeJsonFileAtomic } from "./atomic-json.mjs";
import { AssetError, alignedDirectory, resolveAlignedImage, resolveExistingAlignedImage, verifyAlignedDirectory } from "./asset-files.mjs";

const logName = side => "cleaning-" + side + ".json";
// Keep old arrays readable. Seal older blocks so saving a long session never
// serializes or rewrites every preceding edit.
export async function cleaningHeader(side) {
  const data = await readState(logName(side), []);
  if (Array.isArray(data)) return { pages: [], rows: data };
  if (data?.schema !== 2 || !Array.isArray(data.rows) || !Array.isArray(data.pages)
      || (data.pages.length && !data.rows.length) || new Set(data.pages).size!==data.pages.length
      || !data.pages.every(id => /^[a-f0-9-]{36}$/.test(id))) throw new Error("编辑记录异常");
  return data;
}
const blockFile = (side,id) => "cleaning-" + side + "-page-" + id + ".json";
async function block(side,id,withDigest=false) {
  try {
    const bytes=await readFile(await stateFile(blockFile(side,id)));
    const rows=JSON.parse(bytes.toString("utf8"));
    if (!Array.isArray(rows) || rows.at(-1)?.id !== id) throw new Error("编辑记录异常");
    return withDigest ? {rows,hash:createHash("sha256").update(bytes).digest("hex")} : rows;
  } catch (error) { throw Object.assign(error,{pageId:id}); }
}
export async function cleaningLog(side) {
  const {pages,rows} = await cleaningHeader(side);
  if (!pages.length) return rows;
  return (await Promise.all(pages.map(id => block(side,id)))).flat().concat(rows);
}
// Sealed pages are append-only. Index one request ID per edit, not a FIFO
// of page contents. Rebuild on a replaced/truncated history and re-read hits.
const archivedTokens = new Map();
async function tokenIndex(side) {
  const index={root:PATHS.runtimeRoot,pages:[],tokens:new Map()};
  const clear=()=>{
    index.watcher?.close();
    if (archivedTokens.get(side)===index) archivedTokens.delete(side);
  };
  try {
    const prefix="cleaning-"+side+"-page-";
    index.watcher=watch(await realpath(index.root),{persistent:false},(_,file)=>{
      // Ignore new pages until they appear in the journal. Invalidate an
      // existing page even if an external restore reused its ID and mtime.
      const id=file?.slice(prefix.length,-5);
      if (!file || file.startsWith(prefix) && (index.pages.includes(id) || index.reviewPages?.includes(id))) clear();
    }).on("error",clear);
    archivedTokens.get(side)?.watcher.close();
    archivedTokens.set(side,index);
    return index;
  } catch {clear();return null;}
}
// Restore entries share the original quarantine token. Always prefer the
// original receipt, even if a later partial restore is in the live tail.
export async function findCleaningByToken(side,token) {
  const {pages,rows} = await cleaningHeader(side);
  const find=list=>list.find(row=>row.token===token && row.kind==="quarantine")
    ?? list.find(row=>row.token===token);
  const recent=find(rows);
  if (!pages.length || recent && recent.kind!=="restore") return recent;
  const scanAll=async()=>find(await cleaningLog(side));
  let index = archivedTokens.get(side);
  if (index?.root !== PATHS.runtimeRoot || !index.pages.every((id,i)=>pages[i]===id)) {
    index=await tokenIndex(side);
    if (!index) return scanAll();
  }
  for (let i=index.pages.length; i<pages.length; i+=12) {
    const batch=pages.slice(i,i+12);
    const chunks=await Promise.all(batch.map(id=>block(side,id)));
    if (index.pages.length!==i) return findCleaningByToken(side,token);
    for (const [j,chunk] of chunks.entries()) {
      for (const row of chunk) {
        if (row.kind!=="restore" || !index.tokens.has(row.token)) index.tokens.set(row.token,batch[j]);
      }
      index.pages.push(batch[j]);
    }
  }
  if (archivedTokens.get(side)!==index) return scanAll();
  const candidate=index.tokens.get(token);
  if (!candidate) return recent;
  const entry=find(await block(side,candidate));
  if (entry) return entry;
  index.watcher.close();
  archivedTokens.delete(side);
  return scanAll();
}
export async function hasEditToken(side,token) {
  return Boolean(await findCleaningByToken(side,token));
}

// Display only. Never reuse a cached decision when committing an approval.
export async function cleaningWindow(side,{pages,rows},context,offset) {
  let index=archivedTokens.get(side);
  if (pages.length && index?.root!==PATHS.runtimeRoot) index=await tokenIndex(side);
  if (index) index.reviewPages=pages;
  const read=id=>block(side,id,true);
  // Overlap the first full journal read with inventory and lineage I/O. No
  // persisted cache or optimistic approval. A warm view reads just its ranges.
  const [{versions:stamp,receipts},blocks]=await Promise.all([
    context, pages.length && !index?.review ? Promise.all(pages.map(read)) : null,
  ]);
  const origin=receipts[side+"Faces"];
  return reviewSlice({
    pages,rows,index,offset,origin,stamp,side,read,blocks,
    chain:all=>reviewChain(all,origin,stamp,side),
  });
}

export async function latestCleaning(side) { return (await cleaningHeader(side)).rows.at(-1); }
async function append(side, data, row) {
  let { pages, rows } = data;
  if (rows.length >= 128 && /^[a-f0-9-]{36}$/.test(rows.at(-1).id)) {
    const id = rows.at(-1).id;
    await writeJsonFileAtomic(await stateFile(blockFile(side,id)),rows,{flush:true});
    pages = [...pages,id];
    rows = [];
  }
  rows = [...rows,row];
  await writeJsonFileAtomic(await stateFile(logName(side)), pages.length ? {schema:2,pages,rows} : rows,{flush:true});
}
const editKinds = new Set(["annotation", "alignment", "alignment-restore"]);

// Restoration can put back exactly the old names, sizes and mtimes. A separate
// generation keeps a previous merge (or a previous approval) from reviving.
export function faceVersion(version, last) {
  return version && last ? version + "/" + last.id : version;
}

async function snapshot(directory, generation, includeChangeTime=false) {
  const names = (await directFileNames(directory, name => /\.(jpe?g|png|tiff?)$/i.test(name))).sort();
  const identities = new Map();
  const { count, version } = await directFileStats(directory, null, {
    selectedNames: names, versions: true,
    statFile: async file => {
      const stat = await lstat(file, { bigint: true });
      if (!stat.isFile()) throw new Error("清洗期间图片已变动，请刷新核对恢复区。");
      const fields=[stat.dev,stat.ino,stat.size,stat.mtimeNs];
      if (includeChangeTime) fields.push(stat.ctimeNs);
      identities.set(path.basename(file),fields.join("/"));
      return stat;
    },
  });
  return { identities, summary: { count, version: count ? faceVersion(version, generation) : null } };
}

const intentName = side => "edit-intent-" + side + ".json";
const sha = value => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
function changed() { throw new AssetError("图片已变化，请保留草稿并刷新核对", "ALIGNED_IMAGE_CHANGED",409); }
function pending() {
  throw new AssetError("图片保存结果待核对，请保留草稿，前往空间与恢复核对后继续", "EDIT_PENDING",409);
}
async function requireClear(side) {
  if (await readState(intentName(side))) pending();
}

async function scan(side, name, generation, reader, method) {
  const directory = await verifyAlignedDirectory(side);
  const stat = await lstat(directory,{bigint:true});
  const folder = [stat.dev,stat.ino].join("/");
  if (process.platform === "win32" && method !== "stat" && reader) {
    // Never compare an in-flight Windows identity digest to a different
    // algorithm when the shared reader happens to be serving a thumbnail.
    let result = await reader.read({side,editSnapshot:name});
    for (let i=0; !result && method === "win" && i<40; i++) {
      await delay(25);
      result = await reader.read({side,editSnapshot:name});
    }
    if (!result && method === "win") pending();
    const data = result?.snapshot;
    if (data && sha(data.version) && sha(data.others) && Number.isSafeInteger(data.count)
        && typeof data.found === "boolean") {
      return {method:"win", folder, found:data.found, others:data.others,
        summary:{ count:data.count, version:data.count ? faceVersion(data.version,generation) : null }};
    }
  }
  if (method === "win" && !reader) pending();
  const {identities,summary} = await snapshot(directory,generation);
  const found = identities.delete(name);
  const others = createHash("sha256").update(JSON.stringify([...identities].sort())).digest("hex");
  return {method:"stat", folder, found, others, summary};
}

async function currentHash(side,name) {
  try {
    const file = await resolveExistingAlignedImage(side,encodeURIComponent(name));
    return await sha256File(file);
  } catch (error) { if (error.code === "IMAGE_MISSING") return null; throw error; }
}

async function sourceMatches(side,source) {
  if (!source) return true;
  if (path.basename(source.name) !== source.name || /[\\/:]/.test(source.name) || !sha(source.revision)) return false;
  const file = path.join(PATHS.workspaceRoot,"data_"+side,source.name);
  try { return (await lstat(file)).isFile() && await sha256File(file) === source.revision; }
  catch { return false; }
}

// ReplaceFileW captures the file that was actually displaced by the atomic
// swap, even when an external editor changed it after our last hash check.
const displacedFile = id => path.join(PATHS.runtimeRoot,"edit-displaced-"+id+".jpg");
const swapArgs=["-I","-S","-B","-c", [
  "import ctypes,sys,json",
  "replace=ctypes.WinDLL('kernel32',use_last_error=True).ReplaceFileW",
  "for line in sys.stdin.buffer:",
  "    target,stage,backup=json.loads(line)",
  "    if not replace(target,stage,backup,0,None,None): raise ctypes.WinError(ctypes.get_last_error())",
  "    sys.stdout.buffer.write(b'1')",
  "    sys.stdout.buffer.flush()",
].join("\n")];
export async function replaceAligned(stage,target,backup) {
  if (process.platform!=="win32") return rename(stage,target);
  const result=await runHelperProcess(PATHS.python,swapArgs,{input:[target,stage,backup],timeoutMs:15000});
  if (result.code!==0 || result.stdout!=="1") pending();
}

// A dedicated writer accepts one server-validated swap at a time. The image
// reader stays read-only. Never replay a request if the child drops its reply.
export class AlignedPublisher {
  warm() {
    if (process.platform!=="win32" || this.worker || this.closed) return;
    const worker={};
    this.worker=worker;
    const retire=()=>{
      if (this.worker===worker) this.worker=null;
      clearTimeout(worker.timer);
      worker.session?.end();
    };
    const idle=()=>{worker.timer=setTimeout(retire,30000);worker.timer.unref();};
    const finish=()=>{
      clearTimeout(worker.timer);
      if (this.worker===worker) this.worker=null;
      worker.pending?.reject(new AssetError("图片保存结果待核对，请保留草稿，前往空间与恢复核对后继续","EDIT_PENDING",409));
    };
    worker.done=runHelperProcess(PATHS.python,swapArgs,{
      label:"单图写入",timeoutMs:60000,
      onSession:session=>{worker.session=session;idle();},
      onStdout:chunk=>{
        if (!worker.pending || chunk.toString()!=="1") pending();
        worker.pending.resolve();
        worker.pending=null;
        idle();
      },
    }).then(finish,finish);
  }
  async replace(stage,target,backup) {
    if (this.closed) pending();
    if (process.platform!=="win32") return replaceAligned(stage,target,backup);
    this.warm();
    const worker=this.worker;
    if (!worker?.session || worker.pending) pending();
    clearTimeout(worker.timer);
    return new Promise((resolve,reject)=>{
      worker.pending={resolve,reject};
      worker.session.send([target,stage,backup]);
    });
  }
  async close() {
    this.closed=true;
    const worker=this.worker;
    if (!worker || worker.pending) return;
    clearTimeout(worker.timer);
    worker.session?.end();
    await worker.done;
  }
}
async function displacedHash(intent) {
  if (!intent.verifyDisplaced) return null;
  const backup=displacedFile(intent.id);
  const stat=await lstat(backup).catch(error=>{if(error.code!=="ENOENT")throw error;});
  if (!stat) return null;
  if (!stat.isFile()) pending();
  return sha256File(backup);
}

async function checkIntent(intent,reader) {
  const {side,name,original,updated,id,method,source} = intent;
  const data = await cleaningHeader(side);
  const last = data.rows.at(-1);
  const actual = await currentHash(side,name);
  if (last?.resolvedIntentId === id && !last.verified && last.token === intent.token && last.name === name)
    return {status:"recorded",data};
  const displaced=await displacedHash(intent);
  if (intent.verifyDisplaced && displaced && displaced!==original) return {status:"conflict",data};
  if (last?.id === id && last.updated === updated && last.name === name && last.token === intent.token)
    return {status:actual === updated ? "recorded" : "conflict", data, recorded:true};
  if (intent.verifyDisplaced && !displaced) return {status:actual===original ? "original" : "conflict",data};
  if (actual !== updated) return {status:actual === original && !displaced ? "original" : "conflict", data};
  const after = await scan(side,name,{id},reader,method);
  const origin = await readState("origin-" + side + "Faces.json");
  const verified = original && after.found && intent.folder === after.folder && intent.method === after.method
    && intent.others === after.others && intent.before.count === after.summary.count
    && intent.previousId === (last?.id ?? null) && intent.jobId === origin?.jobId
    && await sourceMatches(side,source) && await currentHash(side,name) === updated;
  return {status:verified ? "applied" : "conflict", data, after:after.summary};
}

function receipt(intent,after,verified) {
  const {id,kind,token,side,name,time,jobId,original,updated} = intent;
  return {id,kind,token,side,name,time,jobId,count:1,original,updated,before:intent.before,after,verified};
}

async function finish(intent) {
  const file = await stateFile(intentName(intent.side));
  if ((await readState(intentName(intent.side)))?.id !== intent.id) pending();
  if (intent.verifyDisplaced && await displacedHash(intent)===intent.original &&
      await currentHash(intent.side,intent.name)===intent.updated) await unlink(displacedFile(intent.id));
  await unlink(file);
  invalidateViews();
}

// Only the server publishes an image. The producer stages a complete JPEG
// and supplies its own digest, never the digest of a later read of the target.
export async function trackAlignedEdit(side,target,kind,prepare,token=randomUUID(),options={}) {
  return withAlignedMutation(side, () => applyAlignedEdit(side,target,kind,prepare,token,options));
}

async function applyAlignedEdit(side,target,kind,prepare,token,options) {
  const name = path.basename(target), id = randomUUID();
  if (!editKinds.has(kind) || resolveAlignedImage(side,encodeURIComponent(name)) !== target) changed();
  await requireClear(side);
  if (kind==="annotation" && await hasEditToken(side,token)) changed();
  const data = await cleaningHeader(side);
  const previous = data.rows.at(-1);
  const origin = await readState("origin-" + side + "Faces.json");
  const before = await scan(side,name,previous,options.reader);
  const original = await currentHash(side,name);
  if (before.found !== Boolean(original) || (!original && kind !== "alignment-restore")
      || (Object.hasOwn(options,"revision") && original !== options.revision)) changed();
  const stage = path.join(path.dirname(target), ".dfl-edit-" + id + ".tmp");
  let owned = false, persisted = false;
  try {
    const {preparedSha256:updated,sourceName,...result} = await prepare(stage);
    owned = true;
    if (!sha(updated) || !(await lstat(stage)).isFile() || await sha256File(stage) !== updated) changed();
    const source = sourceName && {name:sourceName,revision:options.sourceRevision};
    const intent = {schema:1,projectId:PATHS.activeProject.id,side,id,name,kind,token,original,updated,source,
      verifyDisplaced:Boolean(original && process.platform==="win32"),
      time:new Date().toISOString(),jobId:origin?.jobId,previousId:previous?.id ?? null,bytes:Number((await lstat(stage)).size),
      before:before.summary,method:before.method,folder:before.folder,others:before.others};
    if (!await sourceMatches(side,source) || await currentHash(side,name) !== original) changed();
    await writeJsonFileAtomic(await stateFile(intentName(side)),intent,{flush:true});
    persisted = true;
    if (!await sourceMatches(side,source) || !(await lstat(stage)).isFile() || await sha256File(stage) !== updated
        || await currentHash(side,name) !== original) changed();
    if (original) {
      await (options.replace ?? replaceAligned)(stage,target,displacedFile(id));
      owned = false;
    }
    else await link(stage,target);
    invalidateViews();
    const check = await checkIntent(intent,options.reader);
    if (!check.after || await currentHash(side,name) !== updated) pending();
    const cleaning = receipt(intent,check.after,check.status === "applied");
    await append(side,data,cleaning);
    if (await currentHash(side,name) !== updated) pending();
    await finish(intent);
    return {...result,cleaning};
  } catch (error) {
    if (persisted) { invalidateViews(); pending(); }
    throw error;
  } finally {
    if (owned) await unlink(stage).catch(error=>{ if(error.code !== "ENOENT") throw error; });
  }
}

async function loadIntent(side) {
  alignedDirectory(side);
  const absent=Symbol();
  const row = await readState(intentName(side),absent);
  if (row === absent) return null;
  if (row.schema !== 1 || row.side !== side || row.projectId !== PATHS.activeProject.id || !editKinds.has(row.kind)
      || !/^[a-f0-9-]{36}$/.test(row.id) || !sha(row.updated) || !(row.original === null || sha(row.original))
      || !sha(row.others) || !Number.isSafeInteger(row.before?.count) || typeof row.name !== "string") pending();
  resolveAlignedImage(side,encodeURIComponent(row.name));
  return row;
}

export async function listPendingEdits(reader) {
  const rows = [];
  for (const side of ["src","dst"]) {
    try {
      const row = await loadIntent(side);
      if (!row) continue;
      const {id,name,kind,bytes,time} = row;
      const {status} = await checkIntent(row,reader);
      const retained=await displacedHash(row);
      rows.push({side,id,name,kind,status,bytes,time,...(retained && status==="conflict" &&
        {retained:".webui/"+path.basename(displacedFile(id))})});
    } catch { rows.push({side,status:"damaged"}); }
  }
  return rows;
}

export async function resolvePendingEdit(body,reader) {
  return withAlignedMutation(body.side, () => settlePendingEdit(body,reader), {resolve:"edit"});
}

async function settlePendingEdit({side,id,status,confirm},reader) {
  const intent = await loadIntent(side);
  if (!intent || confirm !== true || id !== intent.id) pending();
  const check = await checkIntent(intent,reader);
  if (check.status !== status) pending();
  if (status === "applied") {
    const row = receipt(intent,check.after,true);
    if (await currentHash(side,intent.name) !== row.updated) pending();
    await append(side,check.data,row);
    if (await currentHash(side,intent.name) !== row.updated) pending();
  } else if (status === "conflict") {
    // Preserve the evidence, invalidate earlier approvals and never certify
    // an externally supplied replacement. No recovery action writes media.
    await saveState("edit-unverified-" + id + ".json",intent);
    const unverifiedId = randomUUID();
    const after = (await scan(side,intent.name,{id:unverifiedId},reader,intent.method)).summary;
    const unverified = receipt({...intent,id:unverifiedId},after,false);
    await append(side,check.data,{...unverified,resolvedIntentId:id});
  }
  await finish(intent);
  return {side,id,status,resolved:true};
}

// A matching inventory alone cannot detect an in-place edit with a restored
// timestamp. At confirmation, re-read edited and restored images. Retain
// the expected hash across moves, even if the original batch was split.
export async function editsMatch(side, chain, options={}) {
  options.signal?.throwIfAborted();
  if (await readState("quarantine-intent-"+side+".json") || await readState("restore-intent-"+side+".json")) return false;
  const latest = new Map();
  const quarantined = new Map();
  for (const row of chain) {
    options.signal?.throwIfAborted();
    if (editKinds.has(row.kind)) {
      if (latest.has(row.name) && latest.get(row.name) !== row.original) return false;
      latest.set(row.name, row.updated);
      quarantined.delete(row.name);
    } else if (row.kind === "quarantine" && latest.size) {
      const moved = await readState("cleaning-" + side + "-" + row.token + ".json", {});
      if (Object.keys(moved).length !== row.count) return false;
      for (const [name, hash] of Object.entries(moved)) {
        if (!latest.has(name)) continue;
        if (latest.get(name) !== hash) return false;
        quarantined.set(name, row.token);
      }
    } else if (row.kind === "restore" && row.names !== undefined) {
      if (!Array.isArray(row.names) || row.names.length !== row.count || new Set(row.names).size !== row.count) return false;
      const hashes = await readState("cleaning-" + side + "-" + row.token + ".json", {});
      for (const name of row.names) {
        if (!Object.hasOwn(hashes, name) || (quarantined.has(name) && quarantined.get(name) !== row.token)
            || (latest.has(name) && latest.get(name) !== hashes[name])) return false;
        latest.set(name, hashes[name]);
        quarantined.delete(name);
      }
    }
  }
  return verifyEditedFiles(side, latest, quarantined, options);
}

function outside(snapshot, names) {
  for (const name of names) snapshot.identities.delete(name);
  return createHash("sha256").update(JSON.stringify([...snapshot.identities].sort())).digest("hex");
}

async function restoreOrigin(side) {
  const faces = await readState("origin-" + side + "Faces.json");
  const frames = await readState("origin-" + side + "Frames.json");
  return {jobId:faces?.jobId ?? null, framesId:frames?.jobId ?? null,
    digest:createHash("sha256").update(JSON.stringify([faces,frames])).digest("hex")};
}

export async function restoreBaseline(side,directory) {
  await requireClear(side);
  const previous = await latestCleaning(side);
  const before = directory ? await snapshot(directory,previous,true) : {summary:{count:0,version:null},identities:new Map()};
  const origin = await restoreOrigin(side);
  const info = directory && await lstat(directory,{bigint:true});
  return {before:before.summary, others:outside(before,[]), previousId:previous?.id ?? null, jobId:origin.jobId,
    origin, directoryId:info ? [info.dev,info.ino].join("/") : null,
    matchesLast:previous?.after?.version===before.summary.version};
}

export async function reviewRestore(intent,names) {
  const {side,id,token,time,jobId,before} = intent;
  const data = await cleaningHeader(side);
  const last = data.rows.at(-1);
  const recorded = last?.id === id && last.token === token && last.kind === "restore";
  const after = await snapshot(await verifyAlignedDirectory(side),{id},intent.schema===2);
  const origin = await restoreOrigin(side);
  const intact = (recorded ? JSON.stringify(names) === JSON.stringify(last.names) : (last?.id ?? null) === intent.previousId)
    && before.count + names.length === after.summary.count && (jobId ?? null) === origin.jobId
    && (!intent.origin || intent.origin.digest === origin.digest)
    && names.every(name => after.identities.has(name)) && intent.others === outside(after,names);
  return {recorded, intact, last, async record(conflict) {
    if (recorded && !conflict) return last;
    const row = {id, kind:"restore",token,side,time,jobId,before,after:after.summary,
      names,count:names.length,source:intent.source,origin:intent.origin,
      ...(intent.mode==="batch" && {offset:intent.offset,previewRevision:intent.previewRevision,requested:intent.items.length}),
      verified:!conflict && intact && intent.schema === 2 && intent.trusted};
    if (conflict) {
      row.resolvedIntentId=id;
      row.id=randomUUID();
      row.after = (await snapshot(await verifyAlignedDirectory(side),row)).summary;
    }
    await append(side,data,row);
    invalidateViews();
    return row;
  }};
}

// A move plan binds the unaffected inventory as well as the original extraction.
export async function beginCleaning(side,directory,kind,names) {
  await requireClear(side);
  if (kind !== "quarantine") throw new Error("无效的隔离操作");
  const previous=await latestCleaning(side);
  const before=await snapshot(directory,previous,true);
  const origin=await restoreOrigin(side);
  if (!names.every(name=>before.identities.has(name))) changed();
  return {before:before.summary,others:outside(before,names),origin,previousId:previous?.id ?? null};
}

export async function reviewQuarantine(plan,names) {
  const {side,id,token,time,origin,before,items}=plan;
  const data=await cleaningHeader(side);
  const last=data.rows.at(-1);
  const recorded=last?.id===id && last.token===token && last.kind==="quarantine";
  const directory=await verifyAlignedDirectory(side);
  const after=await snapshot(directory,{id},true);
  const current=await restoreOrigin(side);
  const intact=(recorded ? last.count===names.length && last.after.version===after.summary.version
    : (last?.id ?? null)===plan.previousId)
    && current.digest===origin.digest && before.count===after.summary.count+names.length
    && names.every(name=>!after.identities.has(name))
    && outside(after,items.map(item=>item.name))===plan.others;
  return {recorded,last,intact,after:after.summary,async record(conflict,manifestDigest) {
    if (recorded && !conflict) return last;
    const row={id,kind:"quarantine",token,side,time,jobId:origin.jobId,origin,before,after:after.summary,
      count:names.length,verified:intact && !conflict,manifestDigest,planned:items.length,
      ...(plan.label && {role:plan.label.name,assigned:!conflict && names.length===items.length})};
    if (conflict) {
      row.resolvedIntentId=id;
      row.id=randomUUID();
      row.after=(await snapshot(directory,row)).summary;
    }
    await append(side,data,row);
    invalidateViews();
    return row;
  }};
}

// An approval is part of the same atomic write as the workflow cursor. Never
// rewrite the extraction receipt or carry an approval into a new extraction.
export function acceptedOrigin(origin, approval) {
  return origin?.jobId && origin.jobId === approval?.jobId && origin.version === approval.original
    ? { ...origin, version: approval.version, cleaningId: approval.id } : origin;
}

export function reviewChain(rows, origin, stamp, side) {
  const key = side + "Faces";
  if (!origin?.jobId || origin.unknown || !origin.version || !stamp[key]
      || origin.version === stamp[key] || !origin.inputs?.[side + "Frames"]
      || Object.entries(origin.inputs).some(([k, v]) => stamp[k] !== v)) return [];
  const chain = [];
  // Old restore receipts did not bind a source. Only a quarantine from
  // this same, uninterrupted extraction can vouch for such an entry.
  const unbound=new Set();
  let version = stamp[key], count;
  for (let i = rows.length - 1; i >= 0; i--) {
    const row = rows[i];
    const delta = row.kind === "restore" ? row.count : row.kind === "quarantine" ? -row.count :
      editKinds.has(row.kind) && row.count === 1 && row.name && row.original && row.updated ? 0 : NaN;
    if (!row.verified || row.side !== side || row.jobId !== origin.jobId
        || row.after.version !== version || count !== undefined && row.after.count !== count
        || row.after.count - row.before.count !== delta) return [];
    if (row.kind==="restore") {
      if (row.source || row.origin) {
        if (!row.source?.verified || row.source.jobId!==origin.jobId ||
            !row.source.origin?.digest || row.source.origin.digest!==row.origin?.digest) return [];
      } else unbound.add(row.token);
    } else if (row.kind==="quarantine") unbound.delete(row.token);
    chain.push(row);
    version = row.before.version;
    count = row.before.count;
    if (version === origin.version) return unbound.size ? [] : chain.reverse();
  }
  return [];
}
