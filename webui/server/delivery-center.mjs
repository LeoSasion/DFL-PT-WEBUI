import { createHash, randomUUID } from "node:crypto";
import { lstat, mkdir, mkdtemp, open, readdir, readFile, rename, writeFile } from "node:fs/promises";
import { Worker } from "node:worker_threads";
import path from "node:path";
import { PATHS } from "./paths.mjs";
import { inspectStorage } from "./system-diagnostics.mjs";
import { runHelperProcess } from "./helper-process.mjs";
import { pendingVideoDelivery, videoRevision } from "./merge-sequence.mjs";
import { listExportHistory } from "./export-history.mjs";
import { stateFile } from "./lineage.mjs";
import { writeJsonFileAtomic } from "./atomic-json.mjs";
import { readEvidence } from "./delivery-evidence.mjs";

const versions = path.join(PATHS.runtimeRoot, "deliveries");
const token = /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/;
const allowed = /^result(?:_mask)?\.(mp4|avi|mov|nut)$/;
const sha256 = /^[0-9a-f]{64}$/;
const digest = data => createHash("sha256").update(data).digest("hex");
const problem = message => Object.assign(new Error(message), { code: "DELIVERY_CHECK", status: 409 });
const invalidPlan = () => problem("副本计划无效或已变化，请刷新后核对。");
const invalidBackup = () => problem("历史成片清单、批次或文件已变化，请保留现场并重新读取。");
const backupId = /^[a-f0-9]{32}$/;
const checkResults = new Map();
function pair(extension) {
  if (extension === "quality") return ["nut","mp4"].flatMap(pair);
  if (!["mp4","avi","mov","nut"].includes(extension)) throw problem("导出格式无效");
  return ["result.", "result_mask."].map(prefix => prefix + extension);
}
async function plain(file, directory = false) {
  const info = await lstat(file);
  if (directory ? !info.isDirectory() : !info.isFile()) throw problem("交付路径已重定向或不是普通文件");
  return info;
}
async function root() {
  await stateFile("delivery-index.json");
  await mkdir(versions, { recursive: true });
  await plain(versions, true);
}
async function inspectVersion(id, { verify = false, signal, report } = {}) {
  const dir = path.join(versions, id);
  const row = { id, urls: [], status: "damaged", file: "receipt.json" };
  try {
    await plain(dir, true);
    const receipt = path.join(dir, row.file);
    if ((await plain(receipt)).size > 4 * 1024 * 1024) return row;
    const raw = await readFile(receipt);
    const record = JSON.parse(raw);
    const { extension, createdAt, label, bytes, members } = record;
    if (record.id !== id || typeof createdAt !== "string" || !Number.isFinite(Date.parse(createdAt))
      || typeof label !== "string" || label.length > 60 || !Number.isSafeInteger(bytes) || bytes <= 0) return row;
    const names = pair(extension);
    const sidecars = names.map(name => name + ".media.json");
    if (members !== undefined && (!members || typeof members !== "object" || Array.isArray(members)
      || Object.keys(members).some(name => ![...names,...sidecars].includes(name))
      || names.some(name => !Object.hasOwn(members,name))
      || (extension === "quality" ? Object.keys(members).length !== 8 :
        Object.keys(members).length !== 2 && Object.keys(members).length !== 4))) return row;
    if (extension === "quality" && (record.schema !== 3 || !record.batchVerified || !members)) return row;
    const recorded = members && Object.values(members).every(member => sha256.test(member?.sha256));
    if (!recorded && (record.schema >= 2 || Object.values(members ?? {}).some(member => member?.sha256 !== undefined))) return row;
    if (record.backup && (!backupId.test(record.backup.id) || !sha256.test(record.backup.revision)
        || !backupId.test(record.backup.batch) || !record.batchVerified || record.projectId !== PATHS.activeProject.id)) return row;
    Object.assign(row, { extension, createdAt, label, bytes, backup:record.backup,
      batchVerified: false,
      integrity:recorded ? "recorded" : "unverified" });
    const files = [];
    let total = 0;
    for (const name of [...names,...sidecars]) {
      row.file = name;
      const optional = sidecars.includes(name) && (!members || !Object.hasOwn(members,name));
      const info = await plain(path.join(dir,name)).catch(error => {
        if (!optional || error.code !== "ENOENT") throw error;
      });
      if (!info) continue;
      if (!info.size || (recorded && info.nlink !== 1) ||
          members && (members[name]?.bytes !== info.size || members[name].mtimeMs !== info.mtimeMs)) return row;
      total += info.size;
      files.push({ name, file:path.join(dir,name), bytes:info.size, revision:videoRevision(info) });
    }
    row.file = "receipt.json";
    if (total !== bytes) return row;
    if (recorded) {
      const revision = digest(JSON.stringify([digest(raw),files.map(item => item.revision)]));
      if (verify) {
        let failed;
        const buffers = transferBuffers(files);
        for (const [index,item] of files.entries()) {
          await report?.({ stage:"核对保留副本", detail:item.name, current:index, total:files.length });
          if (await hashFile(item, signal, buffers) !== members[item.name].sha256) {
            failed = item.name;
            break;
          }
          if (videoRevision(await plain(item.file)) !== item.revision) throw invalidPlan();
        }
        let batchVerified = false;
        if (!failed) {
          // A local checksum alone cannot establish that these two videos
          // were emitted together. Re-read both retained export receipts.
          try {
            const evidence = await batchEvidence(files,signal);
            await checkTrackCounts(files,evidence.audioCounts,signal);
            batchVerified = evidence.batchVerified;
            if ((record.schema === 3 && batchVerified !== record.batchVerified) ||
                record.backup && (!batchVerified || evidence.batch !== record.backup.batch) ||
                (files.length === 2*names.length && names.some(name => evidence.digests[name] !== members[name].sha256)))
              failed = "receipt.json";
          } catch (error) {
            if (error.code !== "DELIVERY_CHECK") throw error;
            failed = "receipt.json";
          }
        }
        signal?.throwIfAborted();
        checkResults.set(id, { revision, failed, batchVerified });
      }
      const check = checkResults.get(id);
      if (check?.revision === revision) {
        if (check.failed) return { ...row, file:check.failed, integrity:"failed" };
        row.integrity = "verified";
        row.batchVerified = check.batchVerified;
      }
    }
    return { ...row, file: null, status: "ready", urls: names.map(name => "/api/desk/version/" + id + "/" + name) };
  } catch (error) {
    if (verify) throw error;
    if (error.code === "ENOENT") row.status = "missing";
    return row;
  }
}

export async function verifySavedDelivery(id, options = {}) {
  if (typeof id !== "string" || !token.test(id)) throw problem("版本或文件无效");
  await root();
  const result = await inspectVersion(id, { ...options, verify:true });
  const after = await inspectVersion(id);
  if (result.integrity !== "verified" || after.integrity !== "verified")
    throw problem("副本未通过完整校验，请保留原件并刷新记录。");
  return after;
}

export async function versionAsset(id, name) {
  if (typeof id !== "string" || !token.test(id) || typeof name !== "string" || !allowed.test(name)) throw problem("版本或文件无效");
  await root();
  const row = await inspectVersion(id);
  if (row.status !== "ready" || !pair(row.extension).includes(name)) throw problem("该版本已损坏或缺少文件");
  return path.join(versions,id,name);
}

export async function listDeliveries() {
  await root();
  const rows = [];
  for (const id of await readdir(versions)) {
    if (token.test(id)) rows.push(await inspectVersion(id));
  }
  return [...await listPendingDeliveries(), ...rows.sort((a,b) => (b.createdAt ?? "").localeCompare(a.createdAt ?? ""))];
}

// One pair per operation, shared only by its sequential member checks.
function transferBuffers(files) {
  const capacity = Math.min(1024 * 1024, Math.max(...files.map(file => file.bytes)));
  return [Buffer.allocUnsafe(capacity), Buffer.allocUnsafe(capacity)];
}

async function writeChunk(output, chunk) {
  let offset = 0;
  while (offset < chunk.length) {
    const { bytesWritten } = await output.write(chunk, offset, chunk.length - offset);
    if (!bytesWritten) throw problem("副本未通过完整校验，请保留原件并刷新记录。");
    offset += bytesWritten;
  }
}

// Keep at most one read and one write in flight. Neither buffer is
// reused until both operations have settled. A copy still gets an
// independent read-back from its final file before advancing the journal.
async function hashFile({ file, bytes }, signal, buffers, { target, progress } = {}) {
  signal?.throwIfAborted();
  const hash = createHash("sha256");
  const input = await open(file,"r");
  let output;
  try {
    if (target) output = await open(target,"wx");
    let count = 0, index = 0, last = Date.now();
    let read = await input.read(buffers[index]);
    while (read.bytesRead) {
      signal?.throwIfAborted();
      count += read.bytesRead;
      if (count > bytes) throw problem("成片或遮罩已变动，请刷新后重新选择");
      const chunk = read.buffer.subarray(0,read.bytesRead);
      index = 1 - index;
      const next = input.read(buffers[index]);
      const write = output && writeChunk(output, chunk);
      hash.update(chunk);
      [read] = await Promise.all([next,write]);
      if (progress && Date.now() - last > 300) { await progress(count); last = Date.now(); }
    }
    signal?.throwIfAborted();
    if (count !== bytes) throw problem("视频与导出记录不匹配，请重新核对");
    await output?.sync();
    return hash.digest("hex");
  } finally {
    await Promise.all([input.close(),output?.close()]);
  }
}

// Only file names and project-relative inventory are durable. Never open a
// caller-supplied path or a path read from an unchecked plan.
async function readPlan(id) {
  if (typeof id !== "string" || !token.test(id)) throw invalidPlan();
  await plain(PATHS.runtimeRoot,true);
  await plain(versions,true);
  const dir = path.join(versions, "pending-" + id);
  await plain(dir, true);
  const file = path.join(dir, "plan.json");
  const info = await plain(file);
  if (info.nlink !== 1 || info.size > 65536) throw invalidPlan();
  const raw = await readFile(file);
  const plan = JSON.parse(raw);
  const { extension, items, createdAt, label, completed } = plan;
  const names = pair(extension);
  const expected = items?.length === 2 ? names : names.flatMap(name => [name, name + ".media.json"]);
  if (plan.schema !== 1 || plan.id !== id || plan.projectId !== PATHS.activeProject.id
      || plan.backup !== undefined && (!backupId.test(plan.backup?.id) || !sha256.test(plan.backup?.revision))
      || typeof label !== "string" || label.length > 60 || typeof createdAt !== "string" || !Number.isFinite(Date.parse(createdAt))
      || !Array.isArray(items) || items.length !== expected.length
      || items.some((item,i) => item.name !== expected[i] || !Number.isSafeInteger(item.bytes)
        || item.bytes <= 0 || !sha256.test(item.sha256) || typeof item.revision !== "string")
      || !Number.isInteger(completed) || completed < 0 || completed > items.length) throw invalidPlan();
  return { plan, revision:digest(raw) };
}

export async function listPendingDeliveries() {
  const rows = [];
  try { await plain(PATHS.runtimeRoot, true); await plain(versions, true); }
  catch (error) { if (error.code === "ENOENT") return rows; throw error; }
  for (const name of await readdir(versions)) {
    if (!name.startsWith("pending-") || !token.test(name.slice(8))) continue;
    const id = name.slice(8);
    const row = { id, pending:true, status:"damaged", urls:[] };
    try {
      const { plan, revision } = await readPlan(id);
      const { extension, label, createdAt, items, completed } = plan;
      Object.assign(row, { status:"pending", extension, label, createdAt, revision, completed, backup:plan.backup,
        total:items.length, bytes:items.reduce((n,x) => n + x.bytes,0), lastCompleted:items[completed-1]?.name });
    } catch { /* Old pending folders without evidence remain visible for manual inspection. */ }
    rows.push(row);
  }
  return rows.sort((a,b) => (b.createdAt ?? "").localeCompare(a.createdAt ?? ""));
}

export async function currentFiles(extension, expected) {
  if (pendingVideoDelivery()) throw problem("交付中断，请先完成编码恢复");
  const files = [];
  for (const name of pair(extension)) {
    const file = path.join(PATHS.workspaceRoot, name);
    const info = await plain(file);
    const revision = videoRevision(info), modifiedAt = info.mtime.toISOString();
    if (!info.size || expected !== undefined && (!Array.isArray(expected) || expected.length !== pair(extension).length
      || !expected.some(y => y?.name === name && y.bytes === info.size && y.modifiedAt === modifiedAt
        && (y.revision === undefined || y.revision === revision)))) throw problem("成片已变动，请刷新后重新选择");
    files.push({ file, name, bytes: info.size, modifiedAt, revision });
    const sidecar = file + ".media.json";
    const meta = await plain(sidecar).catch(error => { if (error.code !== "ENOENT") throw error; });
    const recordRevision = meta ? videoRevision(meta) : null;
    const prior = expected?.find(item => item?.name === name);
    if (prior?.recordRevision !== undefined && prior.recordRevision !== recordRevision)
      throw problem("成片已变动，请刷新后重新选择");
    if (extension === "quality" && !meta) throw problem("整套留存缺少导出记录 · " + name);
    if (meta) files.push({ file: sidecar, name: name + ".media.json", bytes: meta.size, revision: recordRevision });
  }
  if (pendingVideoDelivery()) throw problem("交付中断，请先完成编码恢复");
  return files;
}

async function verifyCurrent(extension, files) {
  if (JSON.stringify(files) !== JSON.stringify(await currentFiles(extension))) {
    throw problem("成片或遮罩已变动，请刷新后重新选择");
  }
}

const formats = new Map([
  ["standard",["mp4"]], ["lossless",["mp4"]], ["avi",["avi"]],
  ["mov-lossless",["mov"]], ["master",["nut"]], ["quality",["nut","mp4"]],
]);

// delivery.json describes the replacing export. Only its "old" keys identify
// what was actually retained. Never fill a missing member from current files.
export async function backupSnapshot(id, expectedRevision) {
  if (typeof id !== "string" || !backupId.test(id)) throw invalidBackup();
  await plain(PATHS.workspaceRoot,true);
  const folder = path.join(PATHS.workspaceRoot,".video-export-backup-"+id);
  await plain(folder,true);
  const file = path.join(folder,"delivery.json");
  const meta = await plain(file);
  if (meta.nlink!==1 || meta.size>16384) throw invalidBackup();
  const raw=await readFile(file);
  const manifest=JSON.parse(raw);
  const extensions=formats.get(manifest.mode);
  const names=extensions?.flatMap(pair).flatMap(name=>[name,name+".media.json"]);
  const ledger = obj => obj && typeof obj==="object" && !Array.isArray(obj)
    && Object.entries(obj).every(([name,value])=>names.includes(name) && typeof value==="string" && sha256.test(value));
  if (!names || manifest.schemaVersion!==1 || manifest.id!==id || !ledger(manifest.new)
    || Object.keys(manifest.new).length!==names.length || !ledger(manifest.old)) throw invalidBackup();
  const old=Object.keys(manifest.old);
  if (!old.length && !expectedRevision) return null;
  const extension=[...extensions,"quality"].find(ext=>pair(ext).length*2===old.length
    && pair(ext).every(name=>old.includes(name) && old.includes(name+".media.json")));
  if (!extension) throw invalidBackup();
  const entries=await readdir(folder);
  if (entries.length!==old.length+1 || entries.some(name=>name!=="delivery.json" && !old.includes(name))) throw invalidBackup();
  const files=[];
  for (const name of names.filter(name=>old.includes(name))) {
    const file=path.join(folder,name);
    const info=await plain(file);
    if (info.nlink!==1 || !info.size) throw invalidBackup();
    files.push({file,name,bytes:info.size,revision:videoRevision(info),digest:manifest.old[name]});
  }
  const revision=digest(JSON.stringify([digest(raw),videoRevision(meta),files.map(f=>f.revision)]));
  if (expectedRevision!==undefined && revision!==expectedRevision) throw invalidBackup();
  return {id,revision,extension,files,createdAt:meta.mtime.toISOString(),bytes:files.reduce((n,f)=>n+f.bytes,0)};
}

export async function listDeliveryBackups() {
  if (pendingVideoDelivery()) throw problem("交付中断，请先完成编码恢复");
  const rows=[];
  for (const folder of await readdir(PATHS.workspaceRoot)) {
    const id=/^\.video-export-backup-([a-f0-9]{32})$/.exec(folder)?.[1];
    if (!id) continue;
    try {
      const row=await backupSnapshot(id);
      if (row) rows.push({...row,files:row.files.map(file=>file.name)});
    } catch { rows.push({id,damaged:true}); }
  }
  if (pendingVideoDelivery()) throw problem("交付中断，请先完成编码恢复");
  return rows.sort((a,b)=>(b.createdAt??"").localeCompare(a.createdAt??""));
}

// The only public rename is the final directory commit. Move incomplete
// streams out first. A unique destination also protects remnants of retries.
async function separateFragments(dir,id,members) {
  const allowed=new Set(["plan.json","receipt.json",...Object.keys(members)]);
  let retained;
  for (const name of await readdir(dir)) {
    if (allowed.has(name)) continue;
    if (!/^\.part-.+|\.part$/i.test(name)) throw invalidPlan();
    const file=path.join(dir,name);
    if ((await plain(file)).nlink!==1) throw invalidPlan();
    retained ??= await mkdtemp(path.join(versions,"fragments-"+id+"-"));
    await rename(file,path.join(retained,name));
  }
  if ((await readdir(dir)).some(name=>!allowed.has(name))) throw invalidPlan();
}
function matchTrackCount(name, count, counts) {
  if (name.startsWith("result_mask.") && count) throw problem("遮罩含有音轨，请核对成片与遮罩是否错配");
  if (counts?.[name] !== undefined && counts[name] !== count)
    throw problem("成片音轨数量与导出回执不符，请核对成片和回执");
}

async function checkTrackCounts(files, counts, signal) {
  // The full decode path already has the counts. For copying and rechecking
  // retained outputs only read stream headers. Wait for every probe to exit.
  const videos = files.filter(f => allowed.test(f.name) &&
    (f.name.startsWith("result_mask.") || counts?.[f.name] !== undefined));
  const probes = await Promise.allSettled(videos.map(async item => {
    const result = await runHelperProcess(PATHS.ffprobe, ["-v","error","-protocol_whitelist","file",
      "-show_entries","stream=codec_type","-of","json",item.file], { label:"检查交付音轨", timeoutMs:60000, signal });
    const streams = !result.code && JSON.parse(result.stdout).streams;
    if (!Array.isArray(streams) || !streams.some(s => s.codec_type === "video"))
      throw problem(item.name.startsWith("result_mask.") ? "无法读取遮罩视频" : "无法完整解码交付视频");
    matchTrackCount(item.name, streams.filter(s => s.codec_type === "audio").length, counts);
  }));
  const failed=probes.find(result=>result.status==="rejected");
  if (failed) throw failed.reason;
}

async function batchEvidence(files, signal) {
  const sidecars = files.filter(x => !allowed.test(x.name));
  if (!sidecars.length) return { batchVerified:false, digests:{} };
  const invalid = () => problem("成片与遮罩的批次或角色不匹配，请核对导出结果");
  if (sidecars.length !== files.length / 2 || ![2,4].includes(sidecars.length)) throw invalid();
  signal?.throwIfAborted();
  const paths = sidecars.map(x => x.file);
  // Bound inline parsing to small receipts. Full timelines still use the worker.
  const worker = sidecars.reduce((sum,item) => sum+item.bytes,0) <= 256*1024 ? null :
    new Worker(new URL("./delivery-evidence.mjs", import.meta.url), { workerData: paths });
  const abort = () => void worker?.terminate();
  signal?.addEventListener("abort", abort, { once:true });
  try {
    const records = worker ? await new Promise((resolve,reject) => {
      worker.once("error", () => reject(invalid()));
      worker.once("exit", () => reject(invalid()));
      worker.once("message", resolve);
    }) : await readEvidence(paths).catch(()=>{throw invalid();});
    const videos = files.filter(x => allowed.test(x.name));
    const [a] = records;
    const group = a.delivery;
    const audioCounts = {};
    for (const [i, { audio, sourceAudio, audioPolicy }] of records.entries()) {
      const mask = i % 2 === 1;
      if (audio < 0 || sourceAudio < 0) throw invalid();
      // A mask may still list its source video's tracks. Only the output is silent.
      if (mask && (audio || audioPolicy !== undefined && audioPolicy !== "none")) throw invalid();
      if (!mask && audio !== undefined && sourceAudio !== undefined && audio !== sourceAudio) throw invalid();
      // Older receipts may provide only a source inventory or a silent policy.
      const count = mask ? 0 : audio ?? sourceAudio ?? (audioPolicy === "none" ? 0 : undefined);
      if (audioPolicy !== undefined && count !== undefined && (audioPolicy === "none") !== (count === 0))
        throw invalid();
      audioCounts[videos[i].name] = count;
    }
    if (records.some(r => typeof r.digest !== "string" || !sha256.test(r.digest)) ||
        group?.id !== undefined && (typeof group.id !== "string" || !/^[a-f0-9]{32}$/.test(group.id)) ||
        records.some(r => group?.id !== r.delivery?.id || a.sequence !== r.sequence ||
          group?.referenceSha256 !== r.delivery?.referenceSha256 || group?.mode !== r.delivery?.mode ||
          JSON.stringify(group?.videos) !== JSON.stringify(r.delivery?.videos))) throw invalid();
    const names = formats.get(group?.mode)?.flatMap(pair);
    if (group?.videos !== undefined && (JSON.stringify(names) !== JSON.stringify(group.videos)
        || videos.some(v => !names.includes(v.name)))) throw invalid();
    const bound = records.some(r => r.delivery?.schemaVersion !== undefined || r.member !== undefined);
    if (videos.length === 4 && (!bound || group?.mode !== "quality")) throw invalid();
    if (bound && (!group?.id || !Array.isArray(group.videos) || typeof group.referenceSha256 !== "string" ||
        !sha256.test(group.referenceSha256) || typeof a.sequence !== "string" ||
        !sha256.test(a.sequence) || records.some((r,i) =>
          r.delivery?.schemaVersion !== 2 || r.delivery.sequenceSha256 !== r.sequence ||
          r.member?.name !== videos[i].name || r.member.role !== (i%2 ? "mask" : "video") ||
          r.member.sha256 !== r.digest))) throw invalid();
    return { batchVerified: bound, batch: group?.id,
      audioCounts,
      digests: Object.fromEntries(videos.map((x,i) => [x.name,records[i].digest])) };
  } finally {
    signal?.removeEventListener("abort", abort);
  }
}

async function transfer(files, digests, { target, signal, report, weight = 99,
  total = files.reduce((n,f) => n + f.bytes,0), current = 0, buffers = transferBuffers(files) }) {
  for (const { file, name, bytes } of files) {
    signal?.throwIfAborted();
    const stage = target ? "复制成片与遮罩" : "核对导出校验值";
    const progress = offset => report?.({ stage, detail:name, current:current+offset, total,
      percent:weight * (current+offset) / total });
    await progress(0);
    const digest = await hashFile({file,bytes}, signal, buffers, {target,progress});
    if (digests[name] && digest !== digests[name]) throw problem("视频与导出记录不匹配，请重新核对");
    current += bytes;
  }
}

export async function preserveDelivery({ extension, label, expected, requestId, resumeId, planRevision, backup }, {
  signal, report, operationId, beginCommit, captured, commit = action => action(),
} = {}) {
  const files = captured ?? (backup ? (await backupSnapshot(backup.id,backup.revision)).files : await currentFiles(extension, expected ?? null));
  const verifySource = async () => {
    if (!backup) return verifyCurrent(extension, files);
    if (pendingVideoDelivery()) throw invalidBackup();
    const snapshot=await backupSnapshot(backup.id,backup.revision);
    if (snapshot.extension!==extension || JSON.stringify(files)!==JSON.stringify(snapshot.files)) throw invalidBackup();
  };
  await verifySource();
  const { batchVerified, digests, batch, audioCounts } = await batchEvidence(files, signal);
  if (backup && !batchVerified) throw invalidBackup();
  await checkTrackCounts(files,audioCounts,signal);
  const bytes = files.reduce((n,f) => n + f.bytes,0);
  await root();
  // Replaying a request cannot create another copy even after its operation
  // record ages out. A damaged or empty destination is never overwritten.
  const id = resumeId ?? requestId ?? randomUUID();
  if (typeof id !== "string" || !token.test(id)) throw problem("版本或文件无效");
  const dir = path.join(versions, "pending-" + id);
  const journal = path.join(dir, "plan.json");
  const destination = path.join(versions,id);
  async function assertVacant() {
    const exists = await lstat(destination).catch(error => { if (error.code !== "ENOENT") throw error; });
    if (exists) throw problem("此编号已有副本，请重新读取已保留版本");
  }
  await assertVacant();
  signal?.throwIfAborted();
  const previous = resumeId ? await readPlan(id) : null;
  if (previous && (previous.revision !== planRevision || previous.plan.extension !== extension ||
      previous.plan.label !== label || JSON.stringify(previous.plan.backup)!==JSON.stringify(backup))) throw invalidPlan();
  const completed = previous?.plan.completed ?? 0;
  const remaining = files.slice(completed).reduce((sum,item) => sum + item.bytes, 0);
  if (!(await inspectStorage(PATHS.workspaceRoot, { requiredBytes: remaining })).ready) throw problem("空间不足，无法保留版本");
  const items = [];
  const buffers = transferBuffers(files);
  for (const {name, file, bytes, revision, digest:original} of files) {
    await report?.({ stage:"核对导出校验值", detail:name, current:0, total:bytes, percent:0 });
    signal?.throwIfAborted();
    // Native video hashes come from the export receipts. A resumed operation
    // also re-reads the originals of members already copied.
    const hash = !previous && !backup && digests[name] ? digests[name] : await hashFile({file,bytes}, signal, buffers);
    if (backup && original!==hash) throw invalidBackup();
    if (digests[name] && hash !== digests[name]) throw problem("视频与导出记录不匹配，请重新核对");
    digests[name] = hash;
    items.push({ name, bytes, revision, sha256:hash });
  }
  await verifySource();
  if (previous && JSON.stringify(previous.plan.items) !== JSON.stringify(items)) throw invalidPlan();
  const plan = previous?.plan ?? { schema:1, id, projectId:PATHS.activeProject.id, operationId,
    label:String(label || "").trim().slice(0,60), createdAt:new Date().toISOString(), extension, items, completed:0, ...(backup && {backup}) };
  if (!previous) {
    await mkdir(dir).catch(error => { if (error.code === "EEXIST") throw invalidPlan(); throw error; });
    await writeFile(journal, JSON.stringify(plan), { flag:"wx", flush:true });
  }
  const assertPlan = async () => {
    if (JSON.stringify((await readPlan(id)).plan) !== JSON.stringify(plan)) throw invalidPlan();
  };
  const members = {};
  let current = 0;
  for (const [index, source] of files.entries()) {
    const { name, bytes:size } = source;
    await assertPlan();
    const target = path.join(dir,name);
    const existing = await plain(target).catch(error => { if (error.code !== "ENOENT") throw error; });
    // At most one member may have reached its final name just before the
    // process exited and before its progress update became durable.
    if (existing && (!previous || index > completed)) throw invalidPlan();
    if (!existing) {
      if (index < completed) throw invalidPlan();
      // Interrupted streams retain their unique part files. Only a verified
      // complete copy can take the fixed member name, even on a retry.
      const partial = path.join(dir,".part-" + randomUUID());
      await transfer([source], digests, { target:partial, signal, report, total:bytes, current, buffers });
      await assertPlan();
      if (await lstat(target).catch(error => { if (error.code !== "ENOENT") throw error; })) throw invalidPlan();
      await rename(partial,target);
    }
    const info = await plain(target);
    if (info.nlink !== 1 || info.size !== size || await hashFile({file:target, bytes:size}, signal, buffers) !== digests[name])
      throw problem("副本未通过完整校验，请保留原件并刷新记录。");
    members[name] = { bytes:size, mtimeMs:info.mtimeMs, revision:videoRevision(info), sha256:digests[name] };
    if (index >= completed) {
      await assertPlan();
      plan.completed = index + 1;
      await writeJsonFileAtomic(journal, plan, { flush:true });
    }
    current += size;
  }
  await report?.({ stage:"复核成片与遮罩", detail:"", current:bytes, total:bytes, percent:99 });
  signal?.throwIfAborted();
  const history = backup ? null : (await listExportHistory()).find(record => files.filter(x => allowed.test(x.name)).every(x =>
    record.outputs.some(y => y.name === x.name && y.bytes === x.bytes && y.modifiedAt === x.modifiedAt)));
  const receipt = { schema:3, id, operationId:plan.operationId, requestId:id, createdAt:plan.createdAt, extension, bytes,
    members, batchVerified, label:plan.label, history:history ?? null,
    ...(backup && {projectId:PATHS.activeProject.id,backup:{...backup,batch}}) };
  const receiptFile = path.join(dir,"receipt.json");
  await assertPlan();
  const text = JSON.stringify(receipt);
  await writeFile(receiptFile, text, { flag:"wx", flush:true }).catch(error => {
    if (!previous || error.code !== "EEXIST") throw error;
  });
  return commit(async () => {
    await assertVacant();
    await assertPlan();
    for (const [name, member] of Object.entries(members)) {
      if (videoRevision(await plain(path.join(dir,name))) !== member.revision) throw invalidPlan();
    }
    const info = await plain(receiptFile);
    if (info.nlink !== 1 || info.size > 4 * 1024 * 1024) throw invalidPlan();
    const actual = await readFile(receiptFile,"utf8");
    // An earlier release could already have written its v2 receipt before
    // the final rename. Verify every field but never inherit its batch claim.
    if (actual !== text && !(previous && [true,false].some(value =>
      JSON.stringify({...receipt,schema:2,batchVerified:value}) === actual))) throw invalidPlan();
    await verifySource();
    signal?.throwIfAborted();
    beginCommit?.();
    await separateFragments(dir,id,members);
    await rename(dir,destination);
    return receipt;
  });
}
async function probe(file, signal) {
  const result = await runHelperProcess(PATHS.ffprobe, ["-v","error","-protocol_whitelist","file",
    "-count_frames","-show_entries","format=duration:stream=codec_type,duration,start_time,nb_read_frames,width,height,avg_frame_rate",
    "-of","json",file], { label: "检查交付视频", timeoutMs: 1800000, signal });
  if (result.code) throw problem("无法完整解码交付视频");
  const data = JSON.parse(result.stdout);
  const video = data.streams.find(s => s.codec_type === "video");
  if (!video || !Number(video.nb_read_frames)) throw problem("成片没有可读视频帧");
  const audio = data.streams.filter(s => s.codec_type === "audio");
  const duration = Number(video.duration || data.format?.duration);
  const audioTimings = audio.map((track,i) => {
    const seconds = Number(track.duration);
    const offset = Number(track.start_time) - Number(video.start_time);
    return { track:i + 1, duration:seconds > 0 ? seconds : null,
      drift:duration > 0 && seconds > 0 ? Math.abs(seconds - duration) : null,
      startDelta:Number.isFinite(offset) ? Math.abs(offset) : null };
  });
  const maximum = key => audioTimings.reduce((max,row) =>
    row[key] == null ? max : Math.max(max ?? 0,row[key]), null);
  const [a,b] = video.avg_frame_rate.split("/").map(Number);
  return { name: path.basename(file), frames: Number(video.nb_read_frames), duration: duration || null,
    width: video.width, height: video.height, fps: a / b || null, audio: audio.length > 0, audioCount: audio.length,
    audioTimings, drift: maximum("drift"), startDelta: maximum("startDelta"),
    missingAudioTiming: audioTimings.some(track => track.drift == null || track.startDelta == null),
    decodeError: Boolean(result.stderr.trim()) || audio.some(track => !(Number(track.nb_read_frames) > 0)) };
}
export async function checkDelivery(extension, { signal, report, captured, commit = action => action() } = {}) {
  const files = captured ?? await currentFiles(extension);
  await verifyCurrent(extension, files);
  const { batchVerified, digests, audioCounts } = await batchEvidence(files, signal);
  const videos = files.filter(x => allowed.test(x.name));
  const weight = Object.keys(digests).length ? 20 : 0;
  if (weight) await transfer(videos, digests, { signal, report, weight });
  const results = [];
  for (const item of videos) {
    await report?.({ stage:"逐帧检查视频", detail:item.name, current:results.length, total:videos.length,
      percent:weight + (100 - weight) * results.length / videos.length, etaSeconds:null });
    signal?.throwIfAborted();
    const result = await probe(item.file, signal);
    matchTrackCount(item.name, result.audioCount, audioCounts);
    results.push(result);
  }
  await report?.({ stage:"复核成片与遮罩", detail:"", current:videos.length, total:videos.length, percent:99, etaSeconds:null });
  await commit(() => verifyCurrent(extension, files));
  const issues = [];
  const tolerance = Math.max(0.1, ...results.map(item => 1/(item.fps || 25)));
  for (let i=0;i<results.length;i+=2) {
    const video = results[i], mask = results[i+1];
    if (i && (video.frames !== results[0].frames || video.width !== results[0].width ||
        video.height !== results[0].height)) issues.push("母版与播放版帧数或尺寸不一致");
    if (i && video.audioCount !== results[0].audioCount) issues.push("母版与播放版音轨数量不一致");
    if (video.decodeError || mask.decodeError) issues.push("解码器报告错误");
    if (video.frames !== mask.frames || video.width !== mask.width || video.height !== mask.height) issues.push("遮罩帧数或尺寸不一致");
    if (!video.duration || !mask.duration) issues.push("缺少时长信息");
    else if (Math.abs(video.duration-mask.duration) > tolerance) issues.push("成片与遮罩时长不一致");
    if (video.drift > tolerance || video.startDelta > tolerance) issues.push("音视频起点或时长偏差超出容差");
    if (video.missingAudioTiming) issues.push("缺少音视频时间信息");
    if (!video.audio) issues.push("成片没有音轨，请核对原片");
  }
  const [video,mask] = results;
  const inputs = videos.map(({ name,bytes,modifiedAt,revision }) => ({ name,bytes,modifiedAt,revision,
    recordRevision:files.find(file => file.name === name + ".media.json")?.revision ?? null }));
  const integrity = batchVerified && !issues.length ? "verified" : "review";
  return { extension, integrity, video, mask, ...(results.length>2 && {streams:results}),
    issues:[...new Set(issues)], tolerance, batchVerified, inputs };
}

export async function rollbackDelivery({action,id,revision,confirm}) {
  const apply = action === "rollback";
  if (apply ? confirm !== true || typeof id !== "string" || !/^[0-9a-f]{32}$/.test(id)
      || typeof revision !== "string" || !sha256.test(revision) : action !== "preview")
    throw problem("请重新预检并确认本次导出范围");
  const helper = path.join(PATHS.webuiRoot,"python","delivery_recovery.py");
  const result = await runHelperProcess(PATHS.python, ["-I","-B",helper,PATHS.workspaceRoot,
    ...(apply?[id,revision]:[])], {cwd:PATHS.dflRoot, label:"核对导出前文件", timeoutMs:1800000});
  if (result.code !== 0) throw problem("导出批次、文件或备份已变化，或仍被占用。请重新核对，未确认恢复完成。");
  const row = JSON.parse(result.stdout);
  if (!row || (apply && (!row.recovered || row.id !== id || row.revision !== revision)))
    throw problem("未找到匹配的待恢复导出，请刷新后核对成果。");
  return row;
}

export { recoverySpace } from "./recovery-space.mjs";
