import { createWriteStream } from "node:fs";
import {
  mkdir,
  lstat,
  readdir,
  readFile,
  realpath,
  rename,
  rm,
  stat,
  unlink,
  writeFile,
} from "node:fs/promises";
import { execFile } from "node:child_process";
import { randomBytes } from "node:crypto";
import path from "node:path";
import { pipeline } from "node:stream/promises";
import { Transform } from "node:stream";
import { promisify } from "node:util";
import { PATHS, assertWithin, pathExists } from "./paths.mjs";
import { isDfmPublicationPending } from "./dfm-export.mjs";
import { inspectStorage } from "./system-diagnostics.mjs";
import { listExportHistory } from "./export-history.mjs";
import { inspectRoleLabels } from "./role-assignment-manager.mjs";
import { validateTaeConfig } from "../shared/tae-training-options.mjs";
import { inspectTaeWeights, TAE_VAE_SHA256 } from "./tae-weights.mjs";
import { createTrainingModelKey } from "./training-evaluation-manager.mjs";
import { directFileStats } from "./directory-files.mjs";
import { frameParts, inspectMergeSequence, pendingVideoDelivery } from "./merge-sequence.mjs";

const execFileAsync = promisify(execFile);
const VIDEO_EXTENSIONS = new Set([".avi", ".mkv", ".mov", ".mp4", ".m4v", ".webm"]);
// Match core.pathex.get_image_paths so audit/metadata sidecars are not frames.
const IMAGE_EXTENSIONS = new Set([".jpg", ".jpeg", ".png", ".tif", ".tiff"]);
const isImageFile = name => IMAGE_EXTENSIONS.has(path.extname(name).toLowerCase());
const REVIEW_IMAGE_NAME = /^[^<>:"/\\|?*\u0000-\u001f]{1,250}\.(?:jpe?g|png|tiff?)$/i;
const REVIEW_SLOTS = Object.freeze({
  "src-frame": path.join(PATHS.workspaceRoot, "data_src"),
  "dst-frame": path.join(PATHS.workspaceRoot, "data_dst"),
  merged: path.join(PATHS.workspaceRoot, "data_dst", "merged"),
  mask: path.join(PATHS.workspaceRoot, "data_dst", "merged_mask"),
});
const MAX_VIDEO_BYTES = 100 * 1024 * 1024 * 1024;
const MATERIAL_ARCHIVE_TOKEN = /^\d{14}(?:-[a-f0-9]{10})?$/;
const ARTIFACTS = Object.freeze({
  "result.mp4": path.join(PATHS.workspaceRoot, "result.mp4"),
  "result_mask.mp4": path.join(PATHS.workspaceRoot, "result_mask.mp4"),
  "result.avi": path.join(PATHS.workspaceRoot, "result.avi"),
  "result_mask.avi": path.join(PATHS.workspaceRoot, "result_mask.avi"),
  "result.mov": path.join(PATHS.workspaceRoot, "result.mov"),
  "result_mask.mov": path.join(PATHS.workspaceRoot, "result_mask.mov"),
  "result.nut": path.join(PATHS.workspaceRoot, "result.nut"),
  "result_mask.nut": path.join(PATHS.workspaceRoot, "result_mask.nut"),
});
const MEDIA_RECORDS = Object.freeze(Object.fromEntries(Object.keys(ARTIFACTS)
  .map(name => [`${name}.media.json`, `${ARTIFACTS[name]}.media.json`])));

export class WorkspaceError extends Error {
  constructor(message, code = "WORKSPACE_ERROR", status = 400, details) {
    super(message);
    this.name = "WorkspaceError";
    this.code = code;
    this.status = status;
    this.details = details;
  }
}

async function describeFile(target) {
  if (!(await pathExists(target))) return null;
  const fileStat = await stat(target);
  if (!fileStat.isFile()) return null;
  return {
    name: path.basename(target),
    path: target,
    extension: path.extname(target).toLowerCase(),
    bytes: fileStat.size,
    modifiedAt: fileStat.mtime.toISOString(),
  };
}

async function findMaterial(side) {
  const entries = await readdir(PATHS.workspaceRoot, { withFileTypes: true });
  const prefix = `data_${side}`;
  const entry = entries
    .filter((candidate) => candidate.isFile())
    .find((candidate) => (
      candidate.name.toLowerCase().startsWith(`${prefix}.`)
      && VIDEO_EXTENSIONS.has(path.extname(candidate.name).toLowerCase())
    ));
  if (!entry) return null;
  const target = path.join(PATHS.workspaceRoot, entry.name);
  return describeVideo(target);
}

const videoMetadataCache = new Map();
async function describeVideo(target) {
  const material = await describeFile(target);
  if (!material || !(await pathExists(PATHS.ffprobe))) return material;
  const key = `${target}:${material.bytes}:${material.modifiedAt}`;
  if (videoMetadataCache.has(key)) return videoMetadataCache.get(key);
  try {
    const { stdout } = await execFileAsync(PATHS.ffprobe, [
      "-v",
      "error",
      "-show_entries",
      "format=duration:stream=codec_type,width,height,avg_frame_rate",
      "-of",
      "json",
      target,
    ], { windowsHide: true, timeout: 15000, maxBuffer: 1024 * 1024 });
    const probe = JSON.parse(stdout);
    const video = probe.streams?.find((stream) => stream.codec_type === "video");
    const result = {
      ...material,
      durationSeconds: Number(probe.format?.duration) || null,
      width: Number(video?.width) || null,
      height: Number(video?.height) || null,
      frameRate: video?.avg_frame_rate ?? null,
    };
    if (videoMetadataCache.size >= 24) videoMetadataCache.clear();
    videoMetadataCache.set(key, result);
    return result;
  } catch {
    return material;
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

function validateMaterialArchiveToken(token) {
  if (!MATERIAL_ARCHIVE_TOKEN.test(token ?? "")) {
    throw new WorkspaceError("素材归档标识无效", "MATERIAL_ARCHIVE_INVALID");
  }
  return token;
}

async function writeArchiveManifest(directory, manifest) {
  const target = path.join(directory, "manifest.json");
  const temporary = `${target}.${process.pid}.${Date.now()}.tmp`;
  await writeFile(temporary, `${JSON.stringify(manifest, null, 2)}\n`, "utf8");
  await rename(temporary, target);
}

async function verifyMaterialArchiveDirectory(directory) {
  const info = await lstat(directory);
  if (!info.isDirectory() || info.isSymbolicLink()) {
    throw new WorkspaceError("素材归档目录不安全", "MATERIAL_ARCHIVE_UNSAFE", 400);
  }
  const [workspaceRealPath, directoryRealPath] = await Promise.all([
    realpath(PATHS.workspaceRoot),
    realpath(directory),
  ]);
  try {
    assertWithin(workspaceRealPath, directoryRealPath, "素材归档目录");
  } catch {
    throw new WorkspaceError("素材归档目录超出工作区", "MATERIAL_ARCHIVE_UNSAFE", 400);
  }
  return directory;
}

async function ensureSafeMaterialArchiveRoot(side) {
  await verifyMaterialArchiveDirectory(PATHS.runtimeRoot);
  const segments = [
    PATHS.archiveRoot,
    path.join(PATHS.archiveRoot, "materials"),
    path.join(PATHS.archiveRoot, "materials", side),
  ];
  for (const directory of segments) {
    await mkdir(directory, { recursive: true });
    await verifyMaterialArchiveDirectory(directory);
  }
  return segments.at(-1);
}

async function archiveMaterialFile(side, material) {
  const token = materialArchiveToken();
  const archiveRoot = await ensureSafeMaterialArchiveRoot(side);
  const directory = path.join(archiveRoot, token);
  const archivedPath = path.join(directory, material.name);
  await mkdir(directory, { recursive: true });
  await verifyMaterialArchiveDirectory(directory);
  await rename(material.path, archivedPath);
  const manifest = {
    schemaVersion: 1,
    token,
    side,
    originalName: material.name,
    archivedAt: new Date().toISOString(),
    bytes: material.bytes,
  };
  try {
    await writeArchiveManifest(directory, manifest);
  } catch (error) {
    await rollbackArchivedMaterial({
      ...manifest,
      directory,
      archivedPath,
      originalPath: material.path,
    });
    throw error;
  }
  return { ...manifest, directory, archivedPath, originalPath: material.path };
}

export async function rollbackArchivedMaterial(archive, {
  renameFile = rename,
  removeDirectory = rm,
} = {}) {
  try {
    await renameFile(archive.archivedPath, archive.originalPath);
  } catch {
    throw new WorkspaceError(
      "素材回滚失败；恢复副本已保留，请停止覆盖并检查恢复历史",
      "MATERIAL_ROLLBACK_FAILED",
      500,
      { token: archive.token, side: archive.side },
    );
  }
  await removeDirectory(archive.directory, { recursive: true, force: true }).catch(() => {});
}

async function readMaterialArchive(side, token) {
  validateMaterialSide(side);
  validateMaterialArchiveToken(token);
  const modernDirectory = path.join(PATHS.archiveRoot, "materials", side, token);
  const legacyDirectory = path.join(PATHS.archiveRoot, "materials", token);
  for (const directory of [modernDirectory, legacyDirectory]) {
    if (!(await pathExists(directory))) continue;
    await verifyMaterialArchiveDirectory(directory);
    let manifest = null;
    try {
      manifest = JSON.parse(await readFile(path.join(directory, "manifest.json"), "utf8"));
    } catch {
      // Legacy archives predate manifests; the allowlisted filename is sufficient.
    }
    const entries = await readdir(directory, { withFileTypes: true });
    const expectedPrefix = `data_${side}.`;
    const file = entries.find((entry) => (
      entry.isFile()
      && entry.name.toLowerCase().startsWith(expectedPrefix)
      && VIDEO_EXTENSIONS.has(path.extname(entry.name).toLowerCase())
    ));
    if (!file) continue;
    const archivedPath = path.join(directory, file.name);
    const fileStat = await stat(archivedPath);
    return {
      token,
      side,
      originalName: file.name,
      archivedAt: manifest?.archivedAt ?? fileStat.mtime.toISOString(),
      bytes: fileStat.size,
      directory,
      archivedPath,
    };
  }
  throw new WorkspaceError("素材归档不存在", "MATERIAL_ARCHIVE_MISSING", 404);
}

export async function listWorkspaceMaterialArchives(side) {
  validateMaterialSide(side);
  const root = path.join(PATHS.archiveRoot, "materials");
  if (!(await pathExists(root))) return [];
  await verifyMaterialArchiveDirectory(root);
  const candidates = [];
  const modernRoot = path.join(root, side);
  if (await pathExists(modernRoot)) {
    await verifyMaterialArchiveDirectory(modernRoot);
    const entries = await readdir(modernRoot, { withFileTypes: true });
    candidates.push(...entries
      .filter((entry) => entry.isDirectory() && MATERIAL_ARCHIVE_TOKEN.test(entry.name))
      .map((entry) => entry.name));
  }
  const legacyEntries = await readdir(root, { withFileTypes: true });
  candidates.push(...legacyEntries
    .filter((entry) => entry.isDirectory() && MATERIAL_ARCHIVE_TOKEN.test(entry.name))
    .map((entry) => entry.name));
  const unique = [...new Set(candidates)].sort().reverse().slice(0, 200);
  const records = await Promise.all(unique.map((token) => readMaterialArchive(side, token).catch(() => null)));
  return records.filter(Boolean).map(({ directory: _directory, archivedPath: _archivedPath, ...record }) => record);
}

export async function restoreWorkspaceMaterial(side, token) {
  const archive = await readMaterialArchive(side, token);
  const existing = await findMaterial(side);
  let undoArchive = null;
  if (existing) undoArchive = await archiveMaterialFile(side, existing);
  const target = path.join(PATHS.workspaceRoot, archive.originalName);
  try {
    await rename(archive.archivedPath, target);
  } catch (error) {
    if (undoArchive) {
      await rollbackArchivedMaterial(undoArchive);
    }
    throw error;
  }
  await rm(archive.directory, { recursive: true, force: true }).catch(() => {});
  return {
    side,
    token,
    restored: await describeFile(target),
    undoToken: undoArchive?.token ?? null,
  };
}

function taeInitialization(record) {
  if (record?.kind !== "tae-pretraining" || record.vae_sha256 !== TAE_VAE_SHA256
      || typeof record.model_name !== "string" || !/^[^<>:"/\\|?*\u0000-\u001f]{1,64}$/.test(record.model_name)
      || !Number.isSafeInteger(record.iteration) || record.iteration < 0
      || typeof record.checkpoint_sha256 !== "string" || !/^[a-f0-9]{64}$/.test(record.checkpoint_sha256)) return null;
  const { kind, model_name, iteration, checkpoint_sha256, vae_sha256 } = record;
  return { kind, model_name, iteration, checkpoint_sha256, vae_sha256 };
}

export async function discoverModels(workspaceRoot = PATHS.workspaceRoot) {
  const modelDirectory = path.join(workspaceRoot, "model");
  const xsegDirectory = path.join(workspaceRoot, "xseg_model");
  const grouped = [];
  const rootStats = await lstat(modelDirectory).catch(error => { if (error.code !== "ENOENT") throw error; });
  const entries = rootStats?.isDirectory() && !rootStats.isSymbolicLink()
    ? await readdir(modelDirectory, { withFileTypes: true }) : [];
  for (const entry of entries) {
    if (!entry.isDirectory() || entry.isSymbolicLink()) continue;
    const directory = assertWithin(modelDirectory, path.join(modelDirectory, entry.name), "ME 模型目录");
    try {
      const metadataFile = path.join(directory, "metadata.json");
      const metadataStat = await lstat(metadataFile);
      if (!metadataStat.isFile() || metadataStat.size > 65536) continue;
      const metadata = JSON.parse(await readFile(metadataFile, "utf8"));
      const family = metadata.model_class;
      const checkpointName = family === "TAE" ? "tae.pt" : "me.pt";
      const expectedFormat = family === "TAE" ? "tae-liae-pytorch" : "me-pytorch";
      if (!["ME", "TAE"].includes(family) || metadata.format !== expectedFormat || metadata.version !== 1
          || (metadata.modelClass !== undefined && metadata.modelClass !== family)
          || metadata.name !== entry.name || metadata.checkpoint !== checkpointName
          || !Number.isInteger(metadata.iteration) || metadata.iteration < 0
          || !metadata.config || typeof metadata.config !== "object" || Array.isArray(metadata.config)) continue;
      if (family === "TAE") {
        if (metadata.vae_sha256 !== TAE_VAE_SHA256) continue;
        if (!["identity", "pretraining"].includes(metadata.training_mode ?? "identity")) continue;
        try { metadata.config = validateTaeConfig(metadata.config); } catch { continue; }
      }
      const checkpoint = await lstat(path.join(directory, checkpointName));
      if (!checkpoint.isFile() || checkpoint.size <= 0) continue;
      const contents = await readdir(directory, { withFileTypes: true });
      const names = new Set(contents.map(file => file.name.toLowerCase()));
      const other = family === "TAE" ? "me" : "tae";
      if (names.has(other + ".pt") || names.has("." + other + "-restore.json")) continue;
      const restorePending = names.has("." + family.toLowerCase() + "-restore.json");
      const files = contents.filter(file => file.isFile()).map(file => file.name).sort();
      grouped.push({ name: entry.name, type: family, format: expectedFormat, ready: !restorePending, restorePending,
        fileCount: files.length, bytes: checkpoint.size + metadataStat.size,
        modifiedAt: checkpoint.mtime.toISOString(), files,
        iteration: metadata.iteration, config: metadata.config, evaluationModelKey: createTrainingModelKey(entry.name, family),
        ...(family === "TAE" ? { modelClass: family, vae_weights: metadata.vae_weights, vae_sha256: metadata.vae_sha256,
          initialization: taeInitialization(metadata.initialization),
          training_mode: metadata.training_mode ?? "identity", pretraining_data: metadata.pretraining_data ?? "" } : {}) });
    } catch (error) {
      // Incomplete/invalid model instances must never be offered as resumable checkpoints.
      if (!["ENOENT", "ENOTDIR"].includes(error?.code) && !(error instanceof SyntaxError)) throw error;
    }
  }
  // XSeg is an auxiliary segmentation tool; it is independent of the ME face model.
  const xsegEntries = await pathExists(xsegDirectory) ? await readdir(xsegDirectory, { withFileTypes: true }) : [];
  const xsegStats = await directFileStats(xsegDirectory, name => /^XSeg_\d+\.pth$/i.test(name));
  const xsegGroups = new Map();
  const fixedXsegFiles = xsegEntries.filter(entry => entry.isFile() && /^XSeg_(?:data\.dat|\d+(?:_opt)?\.pth)$/i.test(entry.name));
  if (fixedXsegFiles.length) {
    const files = await Promise.all(fixedXsegFiles.map(async entry => ({ name: entry.name, stat: await stat(path.join(xsegDirectory, entry.name)) })));
    const metadata = files.find(file => file.name === "XSeg_data.dat");
    xsegGroups.set("XSeg", { name: "XSeg", type: "XSeg", fileCount: files.length,
      bytes: files.reduce((total, file) => total + file.stat.size, 0), files: files.map(file => file.name).sort(),
      ready: Boolean(metadata?.stat.size > 0 && xsegStats.bytes > 0),
      modifiedAt: files.map(file => file.stat.mtime.toISOString()).sort().at(-1) ?? null });
  }
  for (const entry of xsegEntries) {
    if (!entry.isFile()) continue;
    const match = entry.name.match(/^(.+)_(XSeg)_/i);
    if (!match) continue;
    const fileStat = await stat(path.join(xsegDirectory, entry.name));
    const current = xsegGroups.get(match[1]) ?? { name: match[1], type: "XSeg", fileCount: 0, bytes: 0, files: [], ready: false, modifiedAt: null };
    current.fileCount += 1; current.bytes += fileStat.size; current.files.push(entry.name);
    if (/_data\.dat$/i.test(entry.name) && fileStat.size > 0 && xsegStats.bytes > 0) current.ready = true;
    const modifiedAt = fileStat.mtime.toISOString();
    if (!current.modifiedAt || modifiedAt > current.modifiedAt) current.modifiedAt = modifiedAt;
    xsegGroups.set(match[1], current);
  }
  const modelStats = { count: grouped.length, bytes: grouped.reduce((sum, model) => sum + model.bytes, 0),
    modifiedAt: grouped.map(model => model.modifiedAt).sort().at(-1) ?? null };
  const familyStats = family => {
    const selected = grouped.filter(model => model.type === family);
    return { count: selected.length, bytes: selected.reduce((sum, model) => sum + model.bytes, 0),
      modifiedAt: selected.map(model => model.modifiedAt).sort().at(-1) ?? null };
  };
  const models = [...grouped, ...xsegGroups.values()].sort((a, b) => (b.modifiedAt ?? "").localeCompare(a.modifiedAt ?? ""));
  return { models, modelStats, meStats: familyStats("ME"), taeStats: familyStats("TAE"),
    xsegStats: xsegStats.bytes > 0 ? xsegStats : { ...xsegStats, count: 0 } };
}

export async function inspectExportReadiness() {
  const modelInfo = await discoverModels();
  const models = modelInfo.models.filter(model => ["ME", "TAE"].includes(model.type)).map(model => ({
    ...model, dataFileCount: 1, weightFileCount: 1, supported: true,
    commandId: `export.dfm_${model.type.toLowerCase()}`, blockers: model.restorePending ? ["请先在备份中重试恢复"] : [],
  }));
  const outputs = [];
  for (const model of models) {
    for (const name of model.files.filter(name => /\.(?:dfm|onnx)$/i.test(name))) {
      const directory = path.join(PATHS.workspaceRoot, "model", model.name);
      if (await isDfmPublicationPending(directory, name)) continue;
      const fileStat = await stat(path.join(directory, name));
      let bundleBytes = fileStat.size;
      let bundleFiles = 1;
      try {
        const receiptPath = path.join(directory, name + ".export.json");
        if ((await stat(receiptPath)).size > 4 * 1024 * 1024) throw new Error("Oversized DFM receipt");
        const receipt = JSON.parse(await readFile(receiptPath, "utf8"));
        if (receipt.version !== 1 || !Array.isArray(receipt.files) || receipt.files.length > 64
            || !receipt.files.some(item => item.name === name)) throw new Error("Invalid DFM receipt");
        let total = 0;
        for (const item of receipt.files) {
          if (typeof item.name !== "string" || path.basename(item.name) !== item.name || /[\\/:]/.test(item.name)) throw new Error("Invalid bundle filename");
          const member = await lstat(path.join(directory, item.name));
          if (!member.isFile() || member.isSymbolicLink() || member.size !== item.bytes) throw new Error("Incomplete DFM bundle");
          total += member.size;
        }
        bundleBytes = total;
        bundleFiles = receipt.files.length;
      } catch { /* Older standalone DFM files have no receipt; retain their size. */ }
      if (await isDfmPublicationPending(directory, name)) continue;
      outputs.push({ name: `${model.name}/${name}`, bytes: bundleBytes, graphBytes: fileStat.size, bundleFiles,
        modifiedAt: fileStat.mtime.toISOString() });
    }
  }
  return { modelCount: models.length, readyCount: models.filter(model => model.ready).length, outputCount: outputs.length, models, outputs };
}

export async function listMergeReview({ offset = 0, limit = 120 } = {}) {
  const review = {
    offset: Math.max(0, Math.min(Number.MAX_SAFE_INTEGER, Math.trunc(Number(offset) || 0))),
    limit: Math.max(1, Math.min(240, Math.trunc(Number(limit) || 120))),
  };
  const report = await inspectMergeSequence({ review });
  const url = (slot, name) => name && REVIEW_IMAGE_NAME.test(name)
    ? `/api/workspace/review/${slot}/${encodeURIComponent(name)}` : null;
  return {
    ...report,
    items: report.items.map(({ name, merged, mask, complete }) => ({
      name, complete, sourceUrl: url("dst-frame", name), mergedUrl: url("merged", merged), maskUrl: url("mask", mask),
    })),
  };
}

export function resolveReviewAsset(slot, encodedName) {
  const directory = REVIEW_SLOTS[slot];
  if (!directory) {
    throw new WorkspaceError("复核资源槽不在允许列表", "REVIEW_SLOT_INVALID", 404);
  }
  let name;
  try {
    name = decodeURIComponent(encodedName);
  } catch {
    throw new WorkspaceError("复核资源文件名无效", "REVIEW_NAME_INVALID");
  }
  if (!REVIEW_IMAGE_NAME.test(name) || path.basename(name) !== name) {
    throw new WorkspaceError("复核资源文件名不在允许范围", "REVIEW_NAME_INVALID");
  }
  return path.join(directory, name);
}

export async function resolveWorkspaceMaterial(side) {
  if (!["src", "dst"].includes(side)) {
    throw new WorkspaceError("素材类型不受支持", "SIDE_INVALID");
  }
  const material = await findMaterial(side);
  if (!material) {
    throw new WorkspaceError("工作区素材尚未导入", "MATERIAL_MISSING", 404);
  }
  return material.path;
}

export async function inspectWorkspace() {
  const inventories = [new Map(), new Map(), new Map()];
  const countFrames = index => name => {
    if (!isImageFile(name)) return false;
    inventories[index].set(frameParts(name).join("\0"), path.parse(name).name.toLowerCase());
    return true;
  };
  const pending = pendingVideoDelivery();
  const [
    srcMaterial,
    dstMaterial,
    srcFrames,
    dstFrames,
    srcFaces,
    dstFaces,
    merged,
    mergedMask,
    modelInfo,
    taeWeights,
    discoveredOutputs,
    storage,
  ] = await Promise.all([
    findMaterial("src"),
    findMaterial("dst"),
    directFileStats(path.join(PATHS.workspaceRoot, "data_src"), isImageFile),
    directFileStats(path.join(PATHS.workspaceRoot, "data_dst"), countFrames(0)),
    directFileStats(path.join(PATHS.workspaceRoot, "data_src", "aligned"), isImageFile),
    directFileStats(path.join(PATHS.workspaceRoot, "data_dst", "aligned"), isImageFile),
    directFileStats(path.join(PATHS.workspaceRoot, "data_dst", "merged"), countFrames(1)),
    directFileStats(path.join(PATHS.workspaceRoot, "data_dst", "merged_mask"), countFrames(2)),
    discoverModels(),
    inspectTaeWeights(),
    pending ? [] : Promise.all(Object.values(ARTIFACTS).map(async target => {
      const video = await describeVideo(target);
      if (video && await pathExists(`${target}.media.json`)) video.mediaRecordUrl = `/api/workspace/artifacts/${encodeURIComponent(`${video.name}.media.json`)}`;
      return video;
    })),
    inspectStorage(PATHS.workspaceRoot).catch((error) => ({
      ready: null,
      error: error?.code ?? "STORAGE_UNAVAILABLE",
      sampledAt: new Date().toISOString(),
    })),
  ]);
  const videoDeliveryPending = pending ?? pendingVideoDelivery();
  const outputFiles = videoDeliveryPending ? [] : discoveredOutputs;
  const frameIdsMatch = dstFrames.count > 0 && dstFrames.count === merged.count && dstFrames.count === mergedMask.count
    && inventories.every(index => index.size === dstFrames.count)
    && [...inventories[0].keys()].every(key => inventories[0].get(key) === inventories[1].get(key)
      && inventories[0].get(key) === inventories[2].get(key));
  return {
    root: PATHS.workspaceRoot,
    videoDeliveryPending,
    exportHistory: await listExportHistory(),
    roles: await inspectRoleLabels(),
    materials: { src: srcMaterial, dst: dstMaterial },
    datasets: {
      srcFrames,
      dstFrames,
      srcFaces,
      dstFaces,
      merged,
      mergedMask,
    },
    models: modelInfo.models,
    taeWeights,
    outputs: outputFiles.filter(Boolean).map((file) => ({
      ...file,
      url: `/api/workspace/artifacts/${encodeURIComponent(file.name)}`,
    })),
    storage,
    readiness: {
      materials: Boolean(srcMaterial && dstMaterial),
      frames: srcFrames.count > 0 && dstFrames.count > 0,
      faces: srcFaces.count > 0 && dstFaces.count > 0,
      xseg: modelInfo.xsegStats.count > 0,
      model: modelInfo.models.some(model => model.ready && ["ME", "TAE"].includes(model.type)),
      me: modelInfo.models.some(model => model.ready && model.type === "ME"),
      tae: modelInfo.models.some(model => model.ready && model.type === "TAE"),
      merged: frameIdsMatch,
      frameIdsMatch,
      encoded: ["mp4", "avi", "mov", "nut"].some(extension =>
        [`result.${extension}`, `result_mask.${extension}`].every(name => outputFiles.some(file => file?.name === name))),
    },
  };
}

function createLimitTransform() {
  let bytes = 0;
  return new Transform({
    transform(chunk, _encoding, callback) {
      bytes += chunk.length;
      if (bytes > MAX_VIDEO_BYTES) {
        callback(new WorkspaceError("视频文件超过 100 GB 限制", "VIDEO_TOO_LARGE", 413));
        return;
      }
      callback(null, chunk);
    },
  });
}

export async function importWorkspaceVideo(side, request, {
  encodedFileName,
  replace = false,
  inspectStorageFn = inspectStorage,
} = {}) {
  validateMaterialSide(side);
  let fileName;
  try {
    fileName = path.basename(decodeURIComponent(encodedFileName ?? ""));
  } catch {
    throw new WorkspaceError("视频文件名无效", "FILE_NAME_INVALID");
  }
  const extension = path.extname(fileName).toLowerCase();
  if (!VIDEO_EXTENSIONS.has(extension)) {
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
  const existing = await findMaterial(side);
  if (existing && !replace) {
    throw new WorkspaceError(
      `${side.toUpperCase()} 视频已存在；请确认更换后重试`,
      "MATERIAL_EXISTS",
      409,
      { existing: existing.name },
    );
  }

  const importDirectory = path.join(PATHS.runtimeRoot, "imports");
  await mkdir(importDirectory, { recursive: true });
  const temporary = path.join(
    importDirectory,
    `${side}-${Date.now()}-${randomBytes(5).toString("hex")}.upload`,
  );
  try {
    await pipeline(request, createLimitTransform(), createWriteStream(temporary, { flags: "wx" }));
  } catch (error) {
    await unlink(temporary).catch(() => {});
    throw error;
  }

  const archived = existing ? await archiveMaterialFile(side, existing) : null;
  const target = path.join(PATHS.workspaceRoot, `data_${side}${extension}`);
  try {
    await rename(temporary, target);
  } catch (error) {
    let rollbackError = null;
    if (archived) await rollbackArchivedMaterial(archived).catch((cause) => { rollbackError = cause; });
    await unlink(temporary).catch(() => {});
    if (rollbackError) throw rollbackError;
    throw error;
  }
  return {
    ...(await describeFile(target)),
    archiveToken: archived?.token ?? null,
  };
}

export function resolveWorkspaceArtifact(name) {
  const target = ARTIFACTS[name] ?? MEDIA_RECORDS[name];
  if (!target) {
    throw new WorkspaceError("输出文件不在允许列表中", "ARTIFACT_NOT_ALLOWED", 404);
  }
  if (pendingVideoDelivery()) {
    throw new WorkspaceError("视频发布未完成，请重新执行同一导出以恢复", "VIDEO_DELIVERY_PENDING", 409);
  }
  return target;
}
