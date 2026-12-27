import { videoName } from "./material-files.mjs";
import { cachedView, suspendViews } from "./view-cache.mjs";
import { lstat, mkdir, readdir, readFile, rename, rm, statfs } from "node:fs/promises";
import { createHash, randomBytes } from "node:crypto";
import { boundedFiles, copyVerified, treeIdentity as identity, assignmentTargetRevision } from "./role-files.mjs";
import path from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { PATHS, assertWithin, writeJsonAtomic } from "./paths.mjs";
import { writeJsonFileAtomic } from "./atomic-json.mjs";
import { reviewedRoleNames, protectedRoleSelection } from "./review-progress.mjs";
import { AssetError, retainAlignedRoles, roleDatasetSnapshot } from "./asset-manager.mjs";
import { pendingVideoDelivery } from "./merge-sequence.mjs";
import { frameOrigin, projectStamp, readState, saveState, verifyFrameSet } from "./lineage.mjs";
import { withAlignedMutation, rolePending, roleRecords, roleRoot as root, roleToken as tokenPattern } from "./media-mutation.mjs";
const destinationOutputs = new Set(["mp4", "avi", "mov", "nut"].flatMap(extension =>
  [`result.${extension}`, `result_mask.${extension}`].flatMap(name => [name, `${name}.media.json`])));
function checkVideoDelivery(side) {
  if (side === "dst" && pendingVideoDelivery()) {
    throw new AssetError("上次视频发布尚未恢复，暂时不能替换目标素材和成片", "VIDEO_DELIVERY_PENDING", 409);
  }
}
const labelsFile = path.join(PATHS.runtimeRoot, "roles.json");
const originName = (side,key) => "origin-" + side + key + ".json";
const originKeys = ["Frames","Faces"];
const writeJournal = (file,row) => writeJsonFileAtomic(assertWithin(root,file),row,{flush:true});
const imageName = /^[^<>:"/\\|?*\u0000-\u001f]{1,220}\.(?:jpe?g|png)$/i;
const allowed = (side,name) => typeof name === "string" && (name === `data_${side}`
  || videoName(name,side)
  || (side === "dst" && destinationOutputs.has(name)));
const conflict = () => new AssetError("角色恢复文件缺失或已变化，请保留现场并核对文件", "ROLE_RESTORE_CONFLICT",409);
// The copy/validation phase may be long. Only block passive snapshots during
// the live swap, through commit or rollback. A read that straddled a swap
// must discard even a successful result (it can mix old labels with new files).
let publication = Promise.resolve();
let publishing;
function beginPublication() {
  if (publishing) return;
  publishing = Promise.withResolvers();
  publication = publishing.promise;
}
export async function readStableRoleView(read) {
  for (;;) {
    const observed = publication;
    await observed;
    if (observed !== publication) continue;
    try {
      const view = await read();
      if (observed === publication) return view;
    } catch (error) {
      if (observed === publication) throw error;
    }
  }
}
let mutationActive = false;
async function withMutation(operation) {
  if (mutationActive) throw new AssetError("另一个人物分配或恢复操作正在进行，请稍后重试", "ROLE_ASSIGNMENT_BUSY", 409);
  mutationActive = true;
  const release = suspendViews();
  try { return await operation(); }
  finally {
    release();
    mutationActive = false;
    publishing?.resolve();
    publishing = undefined;
  }
}
const sideOf = side => {
  if (!["src", "dst"].includes(side)) throw new AssetError("数据集类型不受支持", "SIDE_INVALID");
  return side;
};
async function plain(target, directory = false) {
  const info = await lstat(target).catch(error => { if (error.code === "ENOENT") return null; throw error; });
  if (info && (info.isSymbolicLink() || (directory ? !info.isDirectory() : !info.isFile()))) {
    throw new AssetError("素材路径包含不支持的链接或文件类型", "ROLE_PATH_UNSAFE");
  }
  return info;
}
async function prepareRoot() {
  await plain(PATHS.workspaceRoot, true);
  await plain(PATHS.runtimeRoot, true);
  await plain(root, true);
  await mkdir(root, { recursive: true });
}
export async function readRoleLabels() {
  await plain(PATHS.workspaceRoot,true);
  await plain(PATHS.runtimeRoot,true);
  await plain(labelsFile);
  try { return JSON.parse(await readFile(labelsFile, "utf8")); }
  catch (error) { if (error.code === "ENOENT") return {}; throw error; }
}
export async function inspectRoleLabels() {
  const labels = await readRoleLabels();
  const entries = await Promise.all(["src","dst"].map(async side => {
    const label = labels[side];
    if (!label) return [side,null];
    const snapshot = await cachedView("passive-" + side, [path.join(PATHS.workspaceRoot, "data_" + side, "aligned")],
      label.fingerprint, () => roleDatasetSnapshot(side));
    return [side,{...label,current:label.fingerprint === snapshot.fingerprint}];
  }));
  return Object.fromEntries(entries);
}
async function saveLabel(side, value) {
  await writeJsonAtomic(labelsFile, { ...await readRoleLabels(), [side]: value });
}
async function videoNames(side) {
  return (await readdir(PATHS.workspaceRoot)).filter(name => videoName(name,side));
}
async function ensureCopySpace(bytes) {
  let available;
  try {
    const capacity = await statfs(root, { bigint: true });
    available = capacity.bavail * capacity.bsize;
  } catch (error) {
    if (["ENOSYS", "ENOTSUP", "EOPNOTSUPP"].includes(error.code)) return;
    throw error;
  }
  // Leave room for directory entries and recovery journals before starting a large copy.
  const required = BigInt(bytes) + 4n * 1024n * 1024n;
  if (available < required) throw new AssetError("素材所在磁盘空间不足，无法保留原素材并完成角色分配；请释放空间后重试", "ROLE_SPACE_INSUFFICIENT", 409,
    { requiredBytes: String(required), availableBytes: String(available) });
}
async function move(from,to) {
  // On Windows a reader (including FFprobe in another window) can briefly
  // deny a rename. Retry only an explicitly busy file within this transaction.
  // An uncertain outcome or a changed endpoint must never be replayed.
  const info = await lstat(from, {bigint:true});
  for (let attempt = 0; ; attempt++) {
    if (await lstat(to).catch(error => { if (error.code !== "ENOENT") throw error; })) throw conflict();
    try { return await rename(from,to); }
    catch (error) {
      if (error.code !== "EBUSY" || !info.isFile()) throw error;
      if (attempt >= 5) throw new AssetError("素材文件仍被占用，请关闭正在读取它的程序，重新核对后再试。",
        "ROLE_MEDIA_BUSY",409,{name:path.basename(from)});
      await delay(20 * 2 ** attempt);
      if (!await plain(path.dirname(from),true) || !await plain(path.dirname(to),true)) throw conflict();
      const now = await lstat(from, {bigint:true});
      if (!now.isFile() || now.dev !== info.dev || now.ino !== info.ino || now.size !== info.size
          || now.ctimeNs !== info.ctimeNs || now.mtimeNs !== info.mtimeNs) throw conflict();
    }
  }
}

function validatePlan(row) {
  if ((row.projectId !== undefined && row.projectId !== PATHS.activeProject.id) ||
      !Array.isArray(row.plan) || !row.plan.length || !Object.hasOwn(row,"previousLabel")) throw conflict();
  const names = new Set();
  for (const item of row.plan) {
    if (!item || !allowed(row.targetSide,item.name) || names.has(item.name.toLowerCase()) ||
        !(item.old || item.next) || [item.old,item.next].some(id => id !== null &&
          (typeof id !== "string" || !/^[a-f0-9]{64}$/.test(id)))) throw conflict();
    names.add(item.name.toLowerCase());
  }
  if (row.state === "complete") {
    for (const [key,field] of [["old","previous"],["next","installed"]]) {
      if (JSON.stringify(row.plan.filter(item=>item[key]).map(item=>item.name)) !== JSON.stringify(row[field])) throw conflict();
    }
  }
}

// Passive inventories can report provenance without walking every archived
// tree. The preview and commit still verify the actual file identities.
export function hasCompleteRolePlan(row) {
  if (row?.state!=="complete" || !tokenPattern.test(row.token) || !["src","dst"].includes(row.targetSide)) return false;
  try { validatePlan(row); return true; }
  catch { return false; }
}

async function locations(row) {
  validatePlan(row);
  const directory = path.join(root,row.token);
  const backup = path.join(directory,"previous");
  await plain(directory,true);
  await plain(backup,true);
  let source;
  if (row.restores && tokenPattern.test(row.restores) && row.restores !== row.token) {
    source = path.join(root,row.restores,"previous");
    await plain(path.dirname(source),true);
  } else if (!row.restores && /^stage-[a-f0-9]{16}$/.test(row.stage)) source = path.join(root,row.stage);
  else throw conflict();
  await plain(source,true);
  return row.plan.map(({name,old,next}) => {
    return { name, old, next, current:path.join(PATHS.workspaceRoot,name),
      backup:path.join(backup,name), source:path.join(source,name) };
  });
}

async function inspectPlan(row) {
  const previous = [], installed = [], conflicts = [], actions = [];
  for (const item of await locations(row)) {
    const {name,current,backup,source,old,next} = item;
    const read = async file => await plain(file,name === "data_" + row.targetSide) ? identity(file) : null;
    try {
      const saved = await read(backup), live = await read(current), staged = next && await read(source);
      if (saved) previous.push(name);
      if (live && live === next) installed.push(name);
      // At each interruption the old and new identities must each exist in
      // exactly one of their two possible locations, even during rollback.
      if ((saved && saved !== old) || (staged && staged !== next) ||
          (live && live !== old && live !== next) ||
          (old && Boolean(saved) === (live === old)) || (next && Boolean(staged) === (live === next))) throw conflict();
      if (live && live === next) actions.push({from:current,to:source});
      if (saved) actions.push({from:backup,to:current});
    } catch { conflicts.push(name); }
  }
  const label = (await readRoleLabels())[row.targetSide] ?? null;
  if (![row.label,row.previousLabel].some(value => JSON.stringify(label) === JSON.stringify(value))) conflicts.push("roles.json");
  const origins={};
  if (row.previousOrigins) for (const key of originKeys) {
    const file = originName(row.targetSide,key);
    const observed = await readState(file);
    origins[key]=observed;
    if (![row.previousOrigins[key],row.nextOrigins?.[key],row.rollbackOrigins?.[key]].some(value=>JSON.stringify(value) === JSON.stringify(observed))) conflicts.push(file);
  }
  return { previous,installed,conflicts,actions,
    restoreRevision:restoreRevision(row,[previous,installed,label,origins]) };
}

// A rename can change the video's ctime. Rebind only a receipt which matched
// before the move, and only after the archived tree has passed inspection.
async function originalOrigins(side,row) {
  const origins = structuredClone(row.previousOrigins);
  const key = side+"Video";
  if (row.previousVideo && origins?.Frames?.inputs?.[key] === row.previousVideo)
    origins.Frames.inputs[key] = (await projectStamp())[key];
  return origins;
}

async function rollback(row, originalCode, approval) {
  const journal = path.join(root,row.token,"manifest.json");
  const { actions,conflicts,restoreRevision:revision } = await inspectPlan(row);
  if (approval && conflicts.length) throw conflict();
  if (approval && approval.restoreRevision !== revision) throw staleRestore();
  const rollbackErrors = conflicts.map(name=>({name,code:"ROLE_RESTORE_CONFLICT"}));
  beginPublication();
  for (const {from,to} of actions) {
    try { await move(from,to); }
    catch (error) { rollbackErrors.push({from,to,code:error.code}); }
  }
  try {
    const current = (await readRoleLabels())[row.targetSide] ?? null;
    if (!conflicts.includes("roles.json") && JSON.stringify(current) !== JSON.stringify(row.previousLabel))
      await saveLabel(row.targetSide,row.previousLabel);
  } catch (error) { rollbackErrors.push({code:error.code}); }
  if (!rollbackErrors.length && row.previousOrigins) {
    try {
      row.rollbackOrigins = await originalOrigins(row.targetSide,row);
      row.state = "recovery-required";
      await writeJournal(journal,row);
      for (const key of originKeys) {
        const file = originName(row.targetSide,key);
        if (JSON.stringify(await readState(file)) !== JSON.stringify(row.rollbackOrigins[key]))
          await saveState(file,row.rollbackOrigins[key]);
      }
    } catch (error) { rollbackErrors.push({code:error.code}); }
  }
  row.state = rollbackErrors.length ? "recovery-required" : "rolled-back";
  row.failure = {code:originalCode,rollbackErrors};
  try { await writeJournal(journal,row); }
  catch (error) { rollbackErrors.push({code:error.code}); }
  if (rollbackErrors.length) throw new AssetError("人物分配未完成，请到待核对事项按原编号恢复", "ROLE_RECOVERY_REQUIRED",500,
    {token:row.token,originalCode,rollbackErrors});
  return {token:row.token,targetSide:row.targetSide,rolledBack:true};
}

async function uniqueVideos(side) {
  const videos=await videoNames(side);
  if (videos.length>1)
    throw new AssetError("同一侧存在多个原视频，请核对文件后刷新。","MATERIAL_AMBIGUOUS",409);
  return videos;
}
const staleTarget = () => new AssetError("目标侧素材或成片已变化，请重新核对分配范围", "ROLE_TARGET_CHANGED",409);

export async function previewRoleAssignment(sourceSide, {targetSide}) {
  sideOf(sourceSide); sideOf(targetSide);
  if (sourceSide===targetSide) throw new AssetError("请选择另一侧素材","SIDE_INVALID");
  checkVideoDelivery(targetSide);
  await uniqueVideos(sourceSide);
  return inspectTarget(targetSide);
}

async function inspectTarget(targetSide) {
  const names = [`data_${targetSide}`, ...await uniqueVideos(targetSide),
    ...(targetSide==="dst"?destinationOutputs:[])];
  const totals={files:0,bytes:0};
  const plan=[];
  for (const name of names) {
    const current=path.join(PATHS.workspaceRoot,name);
    if (await plain(current, name==="data_"+targetSide))
      plan.push({name,old:await identity(current,totals)});
  }
  const label=(await readRoleLabels())[targetSide] ?? null, origins={};
  for(const key of originKeys) origins[key]=await readState(originName(targetSide,key));
  return {...totals, targetSide, paths:plan.map(row=>row.name),
    targetRevision:assignmentTargetRevision(PATHS.activeProject.id,targetSide,plan,label,origins)};
}

async function transact(targetSide, replacements, label, extra = {}, restored, expectedTarget) {
  checkVideoDelivery(targetSide);
  await prepareRoot();
  const token = `${new Date().toISOString().replace(/\D/g, "").slice(0,14)}-${randomBytes(5).toString("hex")}`;
  const directory = assertWithin(root, path.join(root, token));
  const names = [...new Set([`data_${targetSide}`, ...await videoNames(targetSide), ...replacements.map(item => item.name),
    ...(targetSide === "dst" ? destinationOutputs : [])])];
  const previousLabel = (await readRoleLabels())[targetSide] ?? null;
  const previousOrigins = {};
  for (const key of originKeys) previousOrigins[key] = await readState(originName(targetSide,key));
  const previousVideo = previousOrigins.Frames ? (await projectStamp())[targetSide+"Video"] : null;
  const plan = [];
  for (const name of names) {
    const current = path.join(PATHS.workspaceRoot,name);
    const replacement = replacements.find(item => item.name === name);
    const old = await plain(current,name === "data_" + targetSide) ? await identity(current) : null;
    const next = replacement ? await identity(replacement.path) : null;
    if (restored && replacement && next!==replacement.expected) throw conflict();
    if (old || next) plan.push({name,old,next});
  }
  const revision=assignmentTargetRevision(PATHS.activeProject.id,targetSide,plan,previousLabel,previousOrigins);
  if (restored) {
    if (restoreRevision(restored,revision)!==expectedTarget) throw staleRestore();
  } else if (expectedTarget !== undefined && revision!==expectedTarget) throw staleTarget();
  await mkdir(directory);
  await mkdir(path.join(directory, "previous"));
  const manifest = { token,projectId:PATHS.activeProject.id,targetSide,label,previousLabel,plan,state:"preparing",createdAt:new Date().toISOString(),
    previous:[],installed:[], previousOrigins,previousVideo,...extra };
  const journal = path.join(directory,"manifest.json");
  const files = await locations(manifest);
  await writeJournal(journal,manifest);
  beginPublication();
  try {
    for (const {name,old,current,backup} of files) {
      if (!old) continue;
      await move(current,backup);
      manifest.previous.push(name);
      await writeJournal(journal,manifest);
    }
    for (const {name,next,source,current} of files) {
      if (!next) continue;
      await move(source,current);
      manifest.installed.push(name);
      await writeJournal(journal,manifest);
    }
    if ((await inspectPlan(manifest)).conflicts.length) throw conflict();
    // Restoring files restores their original review evidence as well.
    if (label && !extra.restores) {
      manifest.label = { ...label, fingerprint:(await roleDatasetSnapshot(targetSide)).fingerprint };
    }
    if (restored?.previousOrigins) {
      manifest.nextOrigins = await originalOrigins(targetSide,restored);
    } else {
      const frames = await frameOrigin(targetSide,token,extra.timelineSha256);
      const stamp = await projectStamp();
      // A selected subset is not a new face-extraction job or cleaning approval.
      manifest.nextOrigins = {Frames:frames,Faces:{jobId:token,unknown:true,
        inputs:{[targetSide+"Frames"]:frames.version},version:stamp[targetSide+"Faces"]}};
    }
    await writeJournal(journal,manifest);
    for (const key of originKeys) await saveState(originName(targetSide,key),manifest.nextOrigins[key]);
    await saveLabel(targetSide,manifest.label);
    manifest.state = "complete";
    await writeJournal(journal,manifest);
    return manifest;
  } catch (error) {
    try { await rollback(manifest,error.code ?? "ROLE_ASSIGNMENT_FAILED"); }
    catch (failure) {
      if (failure.code === "ROLE_RECOVERY_REQUIRED") throw failure;
      throw new AssetError("人物分配未完成，请到待核对事项按原编号恢复","ROLE_RECOVERY_REQUIRED",500,
        {token,originalCode:error.code,rollbackCode:failure.code});
    }
    throw error;
  }
}

export function assignRole(sourceSide, options, {interactive=false}={}) {
  return withMutation(() => {
    const targetSide = sideOf(options?.targetSide ?? sourceSide);
    const assign = () => assignRoleUnlocked(sourceSide, options, interactive);
    if (targetSide === sourceSide) return withAlignedMutation(sourceSide, assign);
    // A cross-side assignment copies both frames and faces before replacing
    // the whole destination. Keep the same acquisition order in both directions.
    return withAlignedMutation("src", () =>
      withAlignedMutation("dst", assign, { wholeSide:true }), { wholeSide:true });
  });
}
async function assignRoleUnlocked(sourceSide, { targetSide = sourceSide, names, fingerprint, name, review, ticket, targetRevision } = {}, interactive) {
  sideOf(sourceSide); sideOf(targetSide);
  if (typeof name !== "string" || !name.trim() || name.trim().length > 60 || /[\u0000-\u001f]/.test(name)) throw new AssetError("请输入 1–60 字的角色名称", "ROLE_NAME_INVALID");
  const snapshot = await roleDatasetSnapshot(sourceSide);
  if (snapshot.fingerprint !== fingerprint) throw new AssetError("素材已变化，请重新分析", "ROLE_DATASET_CHANGED",409);
  if (snapshot.names.length > 2000) names = await reviewedRoleNames(sourceSide,snapshot,review,targetSide===sourceSide);
  if (!Array.isArray(names) || !names.length || names.length > snapshot.names.length || names.some(value => typeof value !== "string" || !imageName.test(value))) throw new AssetError("请选择有效的角色图片", "ROLE_SELECTION_INVALID");
  const available = new Set(snapshot.names);
  if (names.some(value => !available.has(value))) throw new AssetError("所选图片不属于当前数据集", "ROLE_SELECTION_INVALID");
  if (snapshot.names.length <= 2000 && (interactive || ticket))
    names=protectedRoleSelection(sourceSide,snapshot,ticket,names,targetSide===sourceSide);
  if (interactive && targetSide !== sourceSide && !/^[a-f0-9]{64}$/.test(targetRevision)) throw staleTarget();
  await prepareRoot();
  const label = { name:name.trim(), sourceSide, count:new Set(names).size, reviewedAt:new Date().toISOString() };
  if (sourceSide === targetSide) {
    // Read labels before moving any faces, so corrupt/unreadable metadata cannot leave a partial selection.
    const previousLabel=(await readRoleLabels())[sourceSide] ?? null;
    beginPublication();
    const result = await retainAlignedRoles(sourceSide,{ names,fingerprint,review,label,previousLabel });
    if (!result.token) await saveLabel(targetSide,{...label,fingerprint});
    return { ...result, targetSide, name:label.name };
  }
  checkVideoDelivery(targetSide);
  const staging = path.join(root,`stage-${randomBytes(8).toString("hex")}`);
  const stagedData = path.join(staging,`data_${targetSide}`);
  let result;
  let operationError;
  try {
    const sourceData = path.join(PATHS.workspaceRoot,`data_${sourceSide}`);
    await plain(sourceData,true); await plain(path.join(sourceData,"aligned"),true);
    const copies = [];
    async function planCopy(source, target) {
      const info = await plain(source);
      if (!info) throw new AssetError("角色素材已变化，请重新分析", "ROLE_DATASET_CHANGED",409);
      copies.push({source, target, size:info.size});
    }
    // Keep the existing compact name list. Materialize the source/target
    // paths only for the eight faces currently being inspected or copied.
    const faces=[...new Set(names)];
    const sourceFace=file=>path.join(sourceData,"aligned",file);
    let faceBytes=0n;
    await boundedFiles(faces,async file=>{
      const info=await plain(sourceFace(file));
      if (!info) throw new AssetError("角色素材已变化，请重新分析","ROLE_DATASET_CHANGED",409);
      faceBytes+=BigInt(info.size);
    });
    for (const entry of await readdir(sourceData,{withFileTypes:true})) {
      if (entry.name === "frames.timeline.json" || (!entry.name.startsWith(".") && /\.(?:jpe?g|png|tiff?)$/i.test(entry.name)))
        await planCopy(path.join(sourceData,entry.name),path.join(stagedData,entry.name));
    }
    const replacements = [{ name:`data_${targetSide}`, path:stagedData }];
    const [currentVideo] = await uniqueVideos(targetSide);
    for (const video of await uniqueVideos(sourceSide)) {
      const canonical = `data_${targetSide}${path.extname(video).toLowerCase()}`;
      const name = currentVideo?.toLowerCase()===canonical ? currentVideo : canonical;
      const target = path.join(staging,name);
      await planCopy(path.join(PATHS.workspaceRoot,video),target);
      replacements.push({name,path:target});
    }
    await ensureCopySpace(copies.reduce((total, item) => total + BigInt(item.size), faceBytes));
    await mkdir(path.join(stagedData,"aligned"),{recursive:true});
    await boundedFiles(faces,file=>copyVerified({source:sourceFace(file),target:path.join(stagedData,"aligned",file)}));
    await boundedFiles(copies,copyVerified);
    const timelineSha256 = await verifyFrameSet(targetSide,stagedData,replacements.length === 2 ? replacements[1].path : null);
    const origin = await readState(originName(sourceSide,"Frames"));
    if ((!timelineSha256 && origin?.inputs?.[sourceSide+"Timeline"]) ||
        (origin?.timelineSha256 && timelineSha256 !== origin.timelineSha256))
      throw new AssetError("帧时间清单与原帧或视频不一致，请重新提帧","FRAME_TIMELINE_INVALID",409);
    if ((await roleDatasetSnapshot(sourceSide)).fingerprint !== fingerprint) throw new AssetError("素材已变化，请重新分析", "ROLE_DATASET_CHANGED",409);
    const manifest = await transact(targetSide,replacements,label,{sourceSide,stage:path.basename(staging),timelineSha256},undefined,targetRevision);
    result = {targetSide,name:label.name,keptCount:label.count,count:0,assignmentToken:manifest.token,sourcePreserved:true};
  } catch (error) { operationError = error; }
  try {
    // Only discard copies in this operation’s own staging directory.
    const cleanup = assertWithin(root,staging);
    await plain(cleanup,true);
    if (operationError?.code !== "ROLE_RECOVERY_REQUIRED") await rm(cleanup,{recursive:true,force:true});
  } catch {
    // A cleanup failure must not turn a committed assignment into a reported failure,
    // or hide the original reason a copy failed. The retained directory contains copies only.
    if (operationError) operationError.details = { ...operationError.details, cleanupPending:true };
    else result.cleanupPending = true;
  }
  if (operationError) throw operationError;
  return result;
}

export async function listRoleAssignments() {
  const records = await roleRecords();
  const restored = new Set(records.filter(record => ["complete","restored"].includes(record.state)).map(record => record.restores).filter(Boolean));
  const rows = [];
  for (const row of records) {
    const {token,targetSide,createdAt} = row;
    const data = {token,targetSide,createdAt,name:row.label?.name};
    if (rolePending(row)) {
      try {
        const { previous,installed,conflicts,restoreRevision } = await inspectPlan(row);
        rows.push({...data,pending:true,previous,installed,conflicts,restoreRevision,manual:Boolean(conflicts.length)});
      } catch {
        rows.push({...data,pending:true,manual:true,previous:[],installed:[],conflicts:["manifest.json"]});
      }
    } else if (row.state === "complete" && !restored.has(token)) {
      rows.push(hasCompleteRolePlan(row) ? data : {...data,manual:true,conflicts:["manifest.json"]});
    }
  }
  return rows.sort((a,b)=>Number(Boolean(b.pending))-Number(Boolean(a.pending)) || String(b.createdAt).localeCompare(String(a.createdAt)));
}

function restoreRevision(manifest,current) {
  return createHash("sha256").update(JSON.stringify([PATHS.activeProject.id,manifest,current])).digest("hex");
}
const staleRestore=()=>new AssetError("撤回范围已变化，请重新预览并核对当前目标素材。","ROLE_RESTORE_CHANGED",409);

async function restoreRecord(token) {
  if (typeof token!=="string" || !tokenPattern.test(token)) throw new AssetError("恢复记录无效","ROLE_RESTORE_INVALID");
  await plain(PATHS.workspaceRoot,true);
  await plain(PATHS.runtimeRoot,true);
  const records=await roleRecords();
  const manifest=records.find(row=>row.token===token);
  if (!manifest) throw conflict();
  const side=manifest.targetSide;
  // A successful undo is authoritative even if updating the original manifest failed.
  const restored=records.find(row=>row.restores===token && row.targetSide===side &&
    ["complete","restored"].includes(row.state));
  const receipt=manifest.state==="rolled-back" ? {token,targetSide:side,alreadyRestored:true,rolledBack:true}
    : restored ? {token,targetSide:side,alreadyRestored:true,undoToken:restored.token} : null;
  if (!receipt) {
    if (!rolePending(manifest) && manifest.state!=="complete") throw conflict();
    validatePlan(manifest);
    checkVideoDelivery(side);
  }
  return {manifest,side,receipt};
}

async function archivedFiles(row,totals) {
  const directory=path.join(root,row.token,"previous");
  if (!await plain(directory,true)) throw conflict();
  const names=await readdir(directory);
  if (names.length!==row.previous.length || names.some(name=>!row.previous.includes(name))) throw conflict();
  const replacements=[];
  for (const {name,old} of row.plan) {
    if (!old) continue;
    const file=path.join(directory,name);
    if (!await plain(file,name==="data_"+row.targetSide)) throw conflict();
    // On commit transact checks the archived digest in the same walk that builds its plan.
    if (totals && await identity(file,totals)!==old) throw conflict();
    replacements.push({name,path:file,expected:old});
  }
  return replacements;
}

export async function previewRoleRestore(token) {
  const {manifest,side,receipt}=await restoreRecord(token);
  if (receipt) return receipt;
  if (rolePending(manifest)) {
    const {previous,installed,conflicts,restoreRevision}=await inspectPlan(manifest);
    if (conflicts.length) throw conflict();
    return {token,targetSide:side,pending:true,previous,installed,restoreRevision};
  }
  const archive={files:0,bytes:0,paths:manifest.previous};
  await archivedFiles(manifest,archive);
  const current=await inspectTarget(side);
  return {token,targetSide:side,archive,current,restoreRevision:restoreRevision(manifest,current.targetRevision)};
}

export function restoreRoleAssignment(token,approval) {
  return withMutation(async()=>{
    const {side,receipt}=await restoreRecord(token);
    if (receipt) return receipt;
    return withAlignedMutation(side, async()=>{
      const {manifest,receipt}=await restoreRecord(token);
      if (manifest.targetSide!==side) throw conflict();
      if (receipt) return receipt;
      if (rolePending(manifest)) return rollback(manifest,manifest.failure?.code ?? "INTERRUPTED",{restoreRevision:approval?.restoreRevision});
      if (!approval?.restoreRevision) throw staleRestore();
      const replacements=await archivedFiles(manifest);
      const undo=await transact(side,replacements,manifest.previousLabel,{restores:token},manifest,approval.restoreRevision);
      manifest.state="restored";
      manifest.undoToken=undo.token;
      const result={token,targetSide:side,undoToken:undo.token};
      try { await writeJournal(path.join(root,token,"manifest.json"),manifest); }
      catch { result.recoveryRecordPending=true; }
      return result;
    },{wholeSide:true,roleToken:token});
  });
}
