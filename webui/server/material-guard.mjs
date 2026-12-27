import { lstat, mkdir, open, readFile, readdir, rmdir, unlink, writeFile } from "node:fs/promises";
import { createHash, randomBytes, randomUUID } from "node:crypto";
import path from "node:path";
import { pipeline } from "node:stream/promises";
import { Transform } from "node:stream";
import { PATHS } from "./paths.mjs";
import { inspectStorage } from "./system-diagnostics.mjs";
import { withAlignedMutation, checkRoleWrites } from "./media-mutation.mjs";
import { projectStamp, rememberLegacy } from "./lineage.mjs";
import { sha256File } from "./hash-file.mjs";
import { prepare, finish, checksum, evidence, identity, dropLink, moveOwned } from "./video-transaction.mjs";
import { uploadExtension, videoName } from "./material-files.mjs";

const MAX_VIDEO_BYTES = 100 * 1024 * 1024 * 1024;
const MATERIAL_ARCHIVE_TOKEN = /^\d{14}(?:-[a-f0-9]{10})?$/;
const digest = value => createHash("sha256").update(value).digest("hex");
const sha = /^[a-f0-9]{64}$/;
const uuid = /^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/;
const archiveRoot = path.join(PATHS.archiveRoot, "materials");
const recordsRoot = path.join(PATHS.runtimeRoot, "material-records");

export class WorkspaceError extends Error {
  constructor(message, code = "WORKSPACE_ERROR", status = 400, details) {
    super(message);
    this.name = "WorkspaceError";
    this.code = code;
    this.status = status;
    this.details = details;
  }
}

function materialArchiveToken() {
  return `${new Date().toISOString().replace(/\D/g, "").slice(0, 14)}-${randomBytes(5).toString("hex")}`;
}

function validateMaterialSide(side) {
  if (!["src", "dst"].includes(side)) {
    throw new WorkspaceError("素材类型不受支持", "SIDE_INVALID");
  }
}

function invalid() {
  throw new WorkspaceError("素材归档清单或文件不匹配，已保留现场，请按编号核对。", "MATERIAL_ARCHIVE_INVALID", 409);
}
function changed() {
  throw new WorkspaceError("视频或归档已变化，请刷新后重新选择。", "MATERIAL_CHANGED", 409);
}

async function optionalStat(file) {
  return lstat(file, {bigint:true}).catch(error => { if (error.code !== "ENOENT") throw error; });
}

// Walk from the workspace down. Do not even enumerate a redirected parent.
async function directoryExists(directory, create = false) {
  if (directory !== PATHS.workspaceRoot && !directory.startsWith(PATHS.workspaceRoot + path.sep)) invalid();
  if (directory !== PATHS.workspaceRoot && !await directoryExists(path.dirname(directory), create)) return false;
  if (create && directory !== PATHS.workspaceRoot)
    await mkdir(directory).catch(error => { if (error.code !== "EEXIST") throw error; });
  const info = await optionalStat(directory);
  if (info && !info.isDirectory()) invalid();
  return Boolean(info);
}

async function videoInfo(file) {
  const info = await optionalStat(file);
  if (!info?.isFile() || info.nlink !== 1n) invalid();
  const name = path.basename(file);
  return { name, path:file, extension:path.extname(name).toLowerCase(), bytes:Number(info.size),
    modifiedAt:info.mtime.toISOString(),
    revision:digest([name,info.size,info.dev,info.ino,info.mtimeNs,info.ctimeNs].join("/")) };
}

export async function currentMaterial(side) {
  validateMaterialSide(side);
  const names = (await readdir(PATHS.workspaceRoot)).filter(name => videoName(name, side));
  if (names.length > 1) throw new WorkspaceError("同一侧存在多个原视频，请核对文件后刷新。","MATERIAL_AMBIGUOUS",409);
  return names.length ? videoInfo(path.join(PATHS.workspaceRoot,names[0])) : null;
}
async function assertCurrent(side, expected) {
  const current = await currentMaterial(side);
  if ((current?.revision ?? "empty") !== expected) changed();
  return current;
}

async function readJson(file) {
  const info = await optionalStat(file);
  if (!info) return null;
  if (!info.isFile() || info.nlink !== 1n || info.size > 65536n) invalid();
  const text = await readFile(file, "utf8");
  try { return { text, value:JSON.parse(text) }; } catch { invalid(); }
}

async function readArchive(side, token) {
  if (!MATERIAL_ARCHIVE_TOKEN.test(token)) invalid();
  const modern = path.join(archiveRoot,side,token), old = path.join(archiveRoot,token);
  const hasModern = await directoryExists(modern), hasOld = await directoryExists(old);
  if (hasModern && hasOld) invalid();
  if (!hasModern && !hasOld) throw new WorkspaceError("素材归档不存在", "MATERIAL_ARCHIVE_MISSING", 404);
  const directory = hasModern ? modern : old;
  const entries = await readdir(directory);
  const manifest = await readJson(path.join(directory,"manifest.json"));
  if (!manifest && (hasModern || !/^\d{14}$/.test(token))) invalid();
  const files = entries.filter(name => name !== "manifest.json");
  if (files.length !== 1) invalid();
  const [originalName] = files;
  if (!videoName(originalName,side)) {
    if (hasOld && videoName(originalName,side === "src" ? "dst" : "src"))
      throw new WorkspaceError("素材归档不存在","MATERIAL_ARCHIVE_MISSING",404);
    invalid();
  }
  const archivedPath = path.join(directory,originalName);
  const { bytes, modifiedAt, revision } = await videoInfo(archivedPath);
  const row = manifest?.value;
  if (!bytes || manifest && (![1,2].includes(row?.schemaVersion)
    || row.side !== side || row.token !== token || row.originalName !== originalName || row.bytes !== bytes
    || typeof row.archivedAt !== "string" || !Number.isFinite(Date.parse(row.archivedAt))
    || row.schemaVersion === 2 && (row.projectId !== PATHS.activeProject.id || typeof row.sha256 !== "string" || !sha.test(row.sha256))
    || row.schemaVersion === 1 && (row.sha256 !== undefined || row.projectId !== undefined))) invalid();
  return { token, side, originalName, bytes, archivedAt:row?.archivedAt ?? modifiedAt,
    sha256:row?.sha256, revision:digest(revision + (manifest?.text ?? "")), directory, archivedPath,
    manifestText:manifest?.text };
}

export async function listWorkspaceMaterialArchives(side) {
  validateMaterialSide(side);
  const candidates = new Set();
  for (const dir of [archiveRoot,path.join(archiveRoot,side)]) {
    if (await directoryExists(dir))
      for (const name of await readdir(dir)) if (MATERIAL_ARCHIVE_TOKEN.test(name)) candidates.add(name);
  }
  const rows = await Promise.all([...candidates].sort().reverse().slice(0,200).map(async token => {
    try {
      const { directory, archivedPath, manifestText, ...row } = await readArchive(side, token);
      return row;
    } catch (error) {
      if (error.code === "MATERIAL_ARCHIVE_MISSING") return null;
      if (error.code === "MATERIAL_ARCHIVE_INVALID") return {token, side, invalid:true};
      throw error;
    }
  }));
  return rows.filter(Boolean);
}

// Never remove the directory recursively, even after a successful restore.
// A file added during a move must survive, as must a changed manifest.
async function cleanupArchive({directory, manifestText}) {
  if (!await directoryExists(directory)) return;
  const file = path.join(directory,"manifest.json");
  if (manifestText && (await readJson(file))?.text === manifestText) await unlink(file);
  await rmdir(directory);
}

// Same-volume publication without replacing an unexpected occupant.
async function removeOwned(file, owner) {
  const info = await optionalStat(file);
  if (!info) return;
  if (!info.isFile() || info.ino !== owner.ino || info.dev !== owner.dev) changed();
  await unlink(file);
}
async function moveExclusive(source, target) {
  const owner = await lstat(source,{bigint:true});
  await moveOwned(source,target,identity(owner));
}

export async function rollbackArchivedMaterial(archive, { renameFile = moveExclusive } = {}) {
  try {
    await renameFile(archive.archivedPath, archive.originalPath);
  } catch {
    throw new WorkspaceError("素材回滚失败；恢复副本已保留，请停止覆盖并检查恢复历史",
      "MATERIAL_ROLLBACK_FAILED", 500, { token:archive.token, side:archive.side });
  }
  await cleanupArchive(archive).catch(() => {});
}

async function archiveCurrent(side, current, token, {sha256,key}) {
  const directory = path.join(archiveRoot,side,token);
  const archivedPath = path.join(directory,current.name);
  await directoryExists(path.dirname(directory),true);
  await mkdir(directory);
  const manifestText = JSON.stringify({schemaVersion:2,projectId:PATHS.activeProject.id,token,side,
    originalName:current.name,archivedAt:new Date().toISOString(),bytes:current.bytes,sha256},null,2)+"\n";
  await writeFile(path.join(directory,"manifest.json"),manifestText,{flag:"wx",flush:true});
  await assertCurrent(side,current.revision);
  await moveOwned(current.path,archivedPath,key);
}

function recordFile(id) {
  if (typeof id !== "string" || !uuid.test(id)) throw new WorkspaceError("视频操作编号无效", "MATERIAL_REQUEST_INVALID");
  return path.join(recordsRoot,id+".json");
}
const intentFile = side => path.join(PATHS.runtimeRoot,"material-intent-"+side+".json");

export async function pendingMaterials() {
  if (!await directoryExists(PATHS.runtimeRoot)) return [];
  const rows = [];
  for (const side of ["src","dst"]) {
    const file = intentFile(side);
    if (!await optionalStat(file)) continue;
    const intent = (await readJson(file).catch(() => null))?.value;
    rows.push(intent?.side === side && intent.projectId === PATHS.activeProject.id &&
      typeof intent.requestId === "string" && uuid.test(intent.requestId)
      ? {side,requestId:intent.requestId} : {side,status:"damaged"});
  }
  return rows;
}

export async function materialReceipt(id) {
  const file = recordFile(id);
  const row = await directoryExists(recordsRoot) && await readJson(file);
  if (row) {
    const value = row.value;
    if (value?.requestId !== id || value.projectId !== PATHS.activeProject.id
        || !["src","dst"].includes(value.side) || !["import","restore"].includes(value.kind)
        || !["committed","rolled-back"].includes(value.status) || !sha.test(value.sha256) ||
        !(value.status === "rolled-back" && value.revision === "empty" || sha.test(value.revision))) invalid();
    return value;
  }
  const pending = (await pendingMaterials()).find(item => item.requestId === id);
  if (pending) return { ...pending, status:"pending" };
  return { requestId:id, status:"unknown" };
}

// Older intents omitted the upload path and previous digest. Only infer the
// previous file from an exact active revision or a fully bound v2 undo record.
async function inspectInterrupted(side,requestId) {
  validateMaterialSide(side);
  const saved = await materialReceipt(requestId);
  if (saved.side !== side) invalid();
  const file = intentFile(side);
  const row = (await readJson(file))?.value;
  const settled = ["committed","rolled-back"].includes(saved.status);
  if (settled && row?.requestId!==requestId) return {saved};
  if (!row || row.side!==side || row.projectId!==PATHS.activeProject.id || row.requestId!==requestId ||
      !["import","restore"].includes(row.kind) || !Number.isSafeInteger(row.bytes) || row.bytes<=0 ||
      typeof row.name!=="string" || !videoName(row.name,side) || !sha.test(row.sha256) ||
      (row.expected==="empty" ? row.undoToken!==null : !sha.test(row.expected) || !MATERIAL_ARCHIVE_TOKEN.test(row.undoToken)) ||
      (row.kind==="restore" ? !MATERIAL_ARCHIVE_TOKEN.test(row.token) || row.token===row.undoToken : row.token!==undefined)) invalid();
  const {checksum:stamp,...plan} = row;
  const modern = stamp !== undefined;
  if (modern && (stamp!==checksum(plan) || typeof row.sourceKey!=="string" ||
      Boolean(row.previous)!==Boolean(row.undoToken))) invalid();
  if (settled && Object.keys(row).some(key=>checksum(saved[key]??null)!==checksum(row[key]??null))) invalid();

  const names = (await readdir(PATHS.workspaceRoot)).filter(name=>videoName(name,side));
  if (names.length>1) invalid();
  const active = names.length ? path.join(PATHS.workspaceRoot,names[0]) : null;
  const live = active ? await evidence(active,2) : null;
  const matches = (item,expected) => item && expected && item.hash===expected.sha256 && (!expected.key || item.key===expected.key);
  let previous = row.previous, undo, undoFile, undoManifest;
  if (row.undoToken) {
    const folder = path.join(archiveRoot,side,row.undoToken);
    if (await directoryExists(folder)) {
      undoManifest = await readJson(path.join(folder,"manifest.json"));
      const record = undoManifest?.value;
      if (record) {
        if (record.schemaVersion!==2 || record.projectId!==row.projectId || record.side!==side || record.token!==row.undoToken ||
            typeof record.originalName!=="string" || !videoName(record.originalName,side) ||
            !Number.isSafeInteger(record.bytes) || record.bytes<=0 || !sha.test(record.sha256) ||
            !Number.isFinite(Date.parse(record.archivedAt))) invalid();
        if (!modern) previous = {name:record.originalName,sha256:record.sha256};
        if (previous?.name!==record.originalName || previous.sha256!==record.sha256) invalid();
        undoFile = path.join(folder,record.originalName);
        if (await optionalStat(undoFile)) {
          undo = await evidence(undoFile,2);
          if (!matches(undo,previous) || Number((await optionalStat(undoFile)).size)!==record.bytes) invalid();
        }
      }
      if ((await readdir(folder)).length !== Number(Boolean(undo))+Number(Boolean(record))) invalid();
    }
  }
  const expectedInput = {key:row.sourceKey,sha256:row.sha256};
  let source, incoming, archive;
  if (row.kind==="restore") {
    const old = path.join(archiveRoot,row.token), recent = path.join(archiveRoot,side,row.token);
    const legacy = await directoryExists(old);
    if (legacy === await directoryExists(recent) || modern && (legacy?"legacy":"side")!==row.archiveLayout) invalid();
    const directory = legacy ? old : recent;
    const manifest = await readJson(path.join(directory,"manifest.json"));
    if (modern && checksum(manifest?.text??null)!==row.manifestHash) invalid();
    if (!manifest && !legacy) invalid();
    const item = manifest?.value;
    if (manifest && (item?.side!==side || item.token!==row.token || item.originalName!==row.name || item.bytes!==row.bytes ||
        ![1,2].includes(item.schemaVersion) || item.schemaVersion===2 && (item.projectId!==row.projectId || item.sha256!==row.sha256))) invalid();
    source = path.join(directory,row.name);
    archive = {directory,manifestText:manifest?.text};
    if ((await readdir(directory)).some(name=>name!==row.name && name!=="manifest.json")) invalid();
  } else if (modern) {
    if (typeof row.upload!=="string" || !row.upload.endsWith(".upload") || !uuid.test(row.upload.slice(0,-7))) invalid();
    const folder = path.join(PATHS.runtimeRoot,"imports");
    if (!await directoryExists(folder)) invalid();
    source = path.join(folder,row.upload);
  }
  if (source && await optionalStat(source)) {
    incoming = await evidence(source,2);
    if (!matches(incoming,expectedInput) || Number((await optionalStat(source)).size)!==row.bytes) invalid();
  }
  const exactOld = live?.links===1 && (await videoInfo(active)).revision===row.expected;
  const installed = !exactOld && names[0]===row.name && matches(live,expectedInput) && (!row.undoToken || undo);
  let apply;
  if (installed) {
    if (Number((await optionalStat(active)).size)!==row.bytes || undo && undo.links!==1 ||
        (incoming ? incoming.key!==live.key || live.links!==2 : live.links!==1)) invalid();
    if (incoming) apply = ()=>dropLink(source,live.key,2);
  } else {
    if (incoming?.links===2 || source && !incoming && !settled) invalid();
    if (live) {
      if (previous ? names[0]!==previous.name || !matches(live,previous) : !exactOld) invalid();
      if (undo ? live.links!==2 || undo.key!==live.key : live.links!==1) invalid();
      if (undo) apply = ()=>dropLink(undoFile,undo.key,2);
    } else if (row.undoToken) {
      if (!undo || undo.links!==1) invalid();
      apply = ()=>moveOwned(undoFile,path.join(PATHS.workspaceRoot,previous.name),undo.key);
    }
  }
  const action = installed ? "committed" : "rolled-back";
  if (settled && (action!==saved.status || apply || saved.revision!==((await currentMaterial(side))?.revision??"empty"))) invalid();
  return {row,action,apply,saved:settled ? saved : null,archive,undoManifest};
}

export async function checkMaterial(side,id) {
  const {action,row,saved} = await inspectInterrupted(side,id);
  return {side,id,action:action??null,status:saved?.status??"pending",name:(row??saved).name};
}

export async function recoverMaterial(side,id,action) {
  validateMaterialSide(side);
  return withAlignedMutation(side,async()=>{
    const review = await inspectInterrupted(side,id);
    if (!review.row) return review.saved;
    if (action!==review.action) changed();
    const {row,apply,archive,saved} = review;
    if (apply) {
      await apply();
      const after = await inspectInterrupted(side,id);
      if (after.action!==action || after.apply) invalid();
    }
    const revision = (await currentMaterial(side))?.revision??"empty";
    const result = saved ?? {...row,status:action,revision,completedAt:new Date().toISOString()};
    await directoryExists(recordsRoot,true);
    await finish(intentFile(side),row,recordFile(id),result);
    if (action==="committed" && archive) await cleanupArchive(archive).catch(()=>{});
    if (action==="rolled-back" && row.undoToken) await cleanupArchive({
      directory:path.join(archiveRoot,side,row.undoToken),manifestText:review.undoManifest?.text
    }).catch(()=>{});
    return result;
  },{resolve:"material"});
}

async function commitVideo(side, { expected, requestId, assertIdle }, source) {
  const current = await assertCurrent(side,expected);
  const receiptPath = recordFile(requestId);
  await directoryExists(recordsRoot,true);
  if (await optionalStat(receiptPath)) changed();
  const undoToken = current ? materialArchiveToken() : null;
  let previousHash;
  if (current) {
    if (!current.bytes) invalid();
    previousHash = await sha256File(current.path);
    await assertCurrent(side,expected);
    await rememberLegacy(await projectStamp());
  }
  const target = path.join(PATHS.workspaceRoot,source.name);
  const plan = { requestId, side, projectId:PATHS.activeProject.id, expected, undoToken,
    previous:current ? {name:current.name,sha256:previousHash,key:identity(await optionalStat(current.path))} : null,
    sourceKey:identity(await optionalStat(source.file)),
    upload:source.archive ? null : path.basename(source.file),
    archiveLayout:source.archive ? path.dirname(source.archive.directory) === archiveRoot ? "legacy" : "side" : null,
    manifestHash:checksum(source.archive?.manifestText ?? null),
    kind:source.archive ? "restore" : "import", token:source.archive?.token, name:source.name,
    bytes:source.bytes, sha256:source.sha256 };
  await checkRoleWrites(side);
  assertIdle?.();
  const journal = intentFile(side);
  const intent = {...plan,checksum:checksum(plan)};
  await prepare(journal,intent);
  // From here on an I/O error must leave the same evidence as a hard stop.
  // An in-memory undo cannot prove which names survived a failed link/unlink.
  if (current) await archiveCurrent(side,current,undoToken,plan.previous);
  if (source.archive) {
    if ((await readArchive(side,source.archive.token)).revision !== source.archive.revision) changed();
  } else if ((await videoInfo(source.file)).revision !== source.revision) changed();
  await assertCurrent(side,"empty");
  assertIdle?.();
  await moveOwned(source.file,target,plan.sourceKey);
  const restored = await videoInfo(target);
  const receipt = {...intent,status:"committed",completedAt:new Date().toISOString(),revision:restored.revision};
  await finish(journal,intent,receiptPath,receipt);
  if (source.archive) await cleanupArchive(source.archive).catch(() => {});
  return source.archive ? { ...receipt, restored } : { ...restored, ...receipt, archiveToken:undoToken };
}

export async function restoreWorkspaceMaterial(side, token, options = {}) {
  validateMaterialSide(side);
  return withAlignedMutation(side, async () => {
    options.assertIdle?.();
    const archive = await readArchive(side,token);
    if (archive.revision !== options.archiveRevision) changed();
    await assertCurrent(side,options.expected);
    const sha256 = await sha256File(archive.archivedPath);
    if (archive.sha256 && archive.sha256 !== sha256) invalid();
    return commitVideo(side,options,{ archive, file:archive.archivedPath,
      name:archive.originalName, bytes:archive.bytes, sha256 });
  });
}

function createLimitTransform(hash) {
  let bytes = 0;
  return new Transform({
    transform(chunk, _encoding, callback) {
      bytes += chunk.length;
      if (bytes > MAX_VIDEO_BYTES) {
        callback(new WorkspaceError("视频文件超过 100 GB 限制", "VIDEO_TOO_LARGE", 413));
        return;
      }
      hash.update(chunk);
      callback(null, chunk);
    },
  });
}

export async function importWorkspaceVideo(side, request, {
  encodedFileName,
  replace = false,
  inspectStorageFn = inspectStorage,
  ...options
} = {}) {
  validateMaterialSide(side);
  let fileName;
  try {
    fileName = path.basename(decodeURIComponent(encodedFileName ?? ""));
  } catch {
    throw new WorkspaceError("视频文件名无效", "FILE_NAME_INVALID");
  }
  const extension = path.extname(fileName).toLowerCase();
  if (!uploadExtension(extension)) {
    throw new WorkspaceError(
      "只支持 MP4、MOV、AVI、MKV、M4V 或 WEBM 视频",
      "VIDEO_TYPE_NOT_ALLOWED",
    );
  }
  const declaredSize = Number(request.headers["content-length"] ?? 0);
  if (declaredSize > MAX_VIDEO_BYTES) {
    throw new WorkspaceError("视频文件超过 100 GB 限制", "VIDEO_TOO_LARGE", 413);
  }
  if (Number.isFinite(declaredSize) && declaredSize > 0) {
    const storage = await inspectStorageFn(PATHS.workspaceRoot, { requiredBytes: declaredSize });
    if (!storage.ready) {
      throw new WorkspaceError(
        "工作区可用空间不足；已保留 5 GB 安全余量，请清理磁盘后重试",
        "STORAGE_INSUFFICIENT",
        507,
        {
          requiredBytes: storage.requiredBytes,
          usableBytes: storage.usableBytes,
          shortfallBytes: storage.shortfallBytes,
          reserveBytes: storage.reserveBytes,
        },
      );
    }
  }
  return withAlignedMutation(side, async () => {
    options.assertIdle?.();
    recordFile(options.requestId);
    const current = await assertCurrent(side,options.expected);
    if (current && !replace)
      throw new WorkspaceError("视频已存在，请确认更换后重试", "MATERIAL_EXISTS", 409);
    const directory = path.join(PATHS.runtimeRoot,"imports");
    await directoryExists(directory,true);
    const file = path.join(directory, randomUUID()+".upload");
    const hash = createHash("sha256");
    const output = await open(file,"wx");
    const owner = await output.stat({bigint:true});
    try {
      await pipeline(request,createLimitTransform(hash),output.createWriteStream({flush:true}));
      const { revision, bytes } = await videoInfo(file);
      if (!bytes || declaredSize && bytes !== declaredSize) throw new WorkspaceError("视频上传不完整","VIDEO_INCOMPLETE");
      const staged = await lstat(file,{bigint:true});
      if (staged.ino !== owner.ino || staged.dev !== owner.dev) changed();
      return await commitVideo(side,options,{file,revision,bytes,name:"data_"+side+extension,sha256:hash.digest("hex")});
    } finally {
      await output.close();
      if (!await optionalStat(intentFile(side))) await removeOwned(file,owner);
    }
  });
}
