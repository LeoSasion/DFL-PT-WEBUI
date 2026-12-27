import { pendingSaveInfo, readCheckpointMetadata, savePending } from "./checkpoint-metadata.mjs";
import { usableArtifact } from "../shared/workflow-steps.mjs";
import { cachedView, viewsSuspended } from "./view-cache.mjs";
import { inspectLineage } from "./lineage.mjs";
import { currentMaterial, pendingMaterials, WorkspaceError } from "./material-guard.mjs";
export { WorkspaceError, listWorkspaceMaterialArchives, importWorkspaceVideo,
  restoreWorkspaceMaterial, rollbackArchivedMaterial } from "./material-guard.mjs";
import { lstat, readdir, readFile, stat } from "node:fs/promises";
import { execFile } from "node:child_process";
import path from "node:path";
import { promisify } from "node:util";
import { PATHS, assertWithin, pathExists } from "./paths.mjs";
import { isDfmPublicationPending } from "./dfm-export.mjs";
import { inspectStorage } from "./system-diagnostics.mjs";
import { listExportHistory } from "./export-history.mjs";
import { inspectRoleLabels, readStableRoleView } from "./role-assignment-manager.mjs";
import { validateTaeConfig } from "../shared/tae-training-options.mjs";
import { inspectTaeWeights, TAE_VAE_SHA256 } from "./tae-weights.mjs";
import { createTrainingModelKey } from "./training-evaluation-manager.mjs";
import { directFileStats } from "./directory-files.mjs";
import { inspectMergeSequence, pendingVideoDelivery, videoRevision } from "./merge-sequence.mjs";
import { inspectWorkspaceImages } from "./workspace-image-inventory.mjs";
import { frameVersion } from "./review-progress.mjs";

const execFileAsync = promisify(execFile);
const REVIEW_IMAGE_NAME = /^[^<>:"/\\|?*\u0000-\u001f]{1,250}\.(?:jpe?g|png|tiff?)$/i;
const REVIEW_SLOTS = Object.freeze({
  "src-frame": path.join(PATHS.workspaceRoot, "data_src"),
  "dst-frame": path.join(PATHS.workspaceRoot, "data_dst"),
  merged: path.join(PATHS.workspaceRoot, "data_dst", "merged"),
  mask: path.join(PATHS.workspaceRoot, "data_dst", "merged_mask"),
});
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

async function describeFile(target) {
  const fileStat = await stat(target).catch(error => {
    if (error.code !== "ENOENT") throw error;
  });
  if (!fileStat?.isFile()) return null;
  return {
    name: path.basename(target),
    path: target,
    extension: path.extname(target).toLowerCase(),
    bytes: fileStat.size,
    modifiedAt: fileStat.mtime.toISOString(),
    ...(Object.hasOwn(ARTIFACTS, path.basename(target)) ? { revision: videoRevision(fileStat) } : {}),
  };
}

export async function findMaterial(side, options) {
  const current = await currentMaterial(side);
  return current && describeVideo(current.path, current, options);
}

const videoMetadataCache = new Map();
async function describeVideo(target, current, { passive = false } = {}) {
  const material = current ?? await describeFile(target);
  if (!material) return null;
  const key = `${target}:${material.bytes}:${material.modifiedAt}:${material.revision ?? ""}`;
  if (videoMetadataCache.has(key)) return videoMetadataCache.get(key);
  // A passive refresh must not open another player on files being moved.
  // Share one read per revision, including concurrent refreshes across tabs.
  if (passive && viewsSuspended()) return material;
  const reading = probeVideo(target, material).catch(() => {
    if (videoMetadataCache.get(key) === reading) videoMetadataCache.delete(key);
    return material;
  });
  if (videoMetadataCache.size >= 24) videoMetadataCache.delete(videoMetadataCache.keys().next().value);
  videoMetadataCache.set(key, reading);
  return reading;
}

async function probeVideo(target, material) {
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
  return {
    ...material,
    durationSeconds: Number(probe.format?.duration) || null,
    width: Number(video?.width) || null,
    height: Number(video?.height) || null,
    frameRate: video?.avg_frame_rate ?? null,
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
  const grouped = [], pendingSaves = [];
  const rootStats = await lstat(modelDirectory).catch(error => { if (error.code !== "ENOENT") throw error; });
  const entries = rootStats?.isDirectory() && !rootStats.isSymbolicLink()
    ? await readdir(modelDirectory, { withFileTypes: true }) : [];
  for (const entry of entries) {
    if (!entry.isDirectory() || entry.isSymbolicLink()) continue;
    const directory = assertWithin(modelDirectory, path.join(modelDirectory, entry.name), "ME 模型目录");
    try {
      if (await savePending(directory)) {
        pendingSaves.push(await pendingSaveInfo(directory));
        continue;
      }
      const { metadata, bytes, modifiedAt } = await readCheckpointMetadata(directory);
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
      const contents = await readdir(directory, { withFileTypes: true });
      const names = new Set(contents.map(file => file.name.toLowerCase()));
      const other = family === "TAE" ? "me" : "tae";
      if (names.has(".checkpoint-save") || names.has(other + ".pt") || names.has("." + other + "-restore.json")) continue;
      const restorePending = names.has("." + family.toLowerCase() + "-restore.json");
      const files = contents.filter(file => file.isFile()).map(file => file.name).sort();
      grouped.push({ name: entry.name, type: family, format: expectedFormat, ready: !restorePending, restorePending,
        fileCount: files.length, bytes, modifiedAt, files,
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
  return { models, pendingSaves, modelStats, meStats: familyStats("ME"), taeStats: familyStats("TAE"),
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

export async function listMergeReview({ offset = 0, limit = 120, browse = false } = {}) {
  const review = {
    offset: Math.max(0, Math.min(Number.MAX_SAFE_INTEGER, Math.trunc(Number(offset) || 0))),
    limit: Math.max(1, Math.min(240, Math.trunc(Number(limit) || 120))),
  };
  let report;
  if (browse) {
    // Page through an in-memory block, not through a full checksum pass per click.
    const block = 32000, start = Math.floor(review.offset / block) * block;
    const directories = [REVIEW_SLOTS["dst-frame"], REVIEW_SLOTS.merged, REVIEW_SLOTS.mask];
    const index = await cachedView("review", directories, start, async () => {
      const data = await inspectMergeSequence({ review: { browse: true, offset: start, limit: block + 240 } });
      const state = { verification: data.sequenceVerification };
      if (state.verification.provenance === "pending") {
        void cachedView("review-check", directories, "check", () => inspectMergeSequence({ review: { offset: 0, limit: 1 } }))
          .then(result => { state.verification = result.sequenceVerification; })
          .catch(error => { state.verification = { provenance: "invalid", error: error.message }; });
      }
      return { data, state };
    }, 2);
    const i = review.offset - start;
    report = { ...index.data, ...review, items: index.data.items.slice(i, i + review.limit),
      sequenceVerification: index.state.verification };
  } else report = await inspectMergeSequence({ review });
  const url = (slot, name) => name && REVIEW_IMAGE_NAME.test(name)
    ? `/api/workspace/review/${slot}/${encodeURIComponent(name)}` : null;
  return {
    ...report,
    ...(browse && { projectId: PATHS.activeProject.id, revision: frameVersion(await inspectWorkspaceImages(PATHS.workspaceRoot, { passive:true })) }),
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
  const material = await currentMaterial(side);
  if (!material) {
    throw new WorkspaceError("工作区素材尚未导入", "MATERIAL_MISSING", 404);
  }
  return material.path;
}

export function inspectWorkspace() {
  return readStableRoleView(readWorkspace);
}

async function readWorkspace() {
  const pending = pendingVideoDelivery();
  const interrupted = await pendingMaterials();
  const available = side => interrupted.some(row=>row.side===side) ? null : findMaterial(side,{passive:true});
  const [
    srcMaterial,
    dstMaterial,
    images,
    modelInfo,
    taeWeights,
    discoveredOutputs,
    storage,
  ] = await Promise.all([
    available("src"),
    available("dst"),
    inspectWorkspaceImages(PATHS.workspaceRoot, { passive: true }),
    discoverModels(),
    inspectTaeWeights(),
    pending ? [] : Promise.all(Object.values(ARTIFACTS).map(async target => {
      const video = await describeVideo(target, null, { passive: true });
      if (!video) return null;
      const info = await lstat(target + ".media.json").catch(error => { if (error.code !== "ENOENT") throw error; });
      return { ...video, recordRevision:info?.isFile() ? videoRevision(info) : null,
        ...(info?.isFile() && { mediaRecordUrl:`/api/workspace/artifacts/${encodeURIComponent(`${video.name}.media.json`)}` }) };
    })),
    inspectStorage(PATHS.workspaceRoot).catch((error) => ({
      ready: null,
      error: error?.code ?? "STORAGE_UNAVAILABLE",
      sampledAt: new Date().toISOString(),
    })),
  ]);
  const { datasets, frameIdsMatch } = images;
  const lineage = await inspectLineage(images).catch(() => null);
  const usable = key => usableArtifact(lineage, key);
  const videoDeliveryPending = pending ?? pendingVideoDelivery();
  const outputFiles = videoDeliveryPending ? [] : discoveredOutputs;
  const { srcFrames, dstFrames, srcFaces, dstFaces } = datasets;
  return {
    root: PATHS.workspaceRoot,
    projectId: PATHS.activeProject.id,
    videoDeliveryPending,
    lineage,
    exportHistory: await listExportHistory(),
    roles: await inspectRoleLabels(),
    materials: { src: srcMaterial, dst: dstMaterial },
    pendingMaterials: interrupted,
    datasets,
    models: modelInfo.models,
    pendingSaves: modelInfo.pendingSaves,
    taeWeights,
    outputs: outputFiles.filter(Boolean).map((file) => ({
      ...file,
      url: `/api/workspace/artifacts/${encodeURIComponent(file.name)}`,
    })),
    storage,
    readiness: {
      materials: Boolean(srcMaterial && dstMaterial),
      frames: usable("srcFrames") && usable("dstFrames") && srcFrames.count > 0 && dstFrames.count > 0,
      faces: usable("srcFaces") && usable("dstFaces") && srcFaces.count > 0 && dstFaces.count > 0,
      xseg: modelInfo.xsegStats.count > 0,
      model: modelInfo.models.some(model => model.ready && ["ME", "TAE"].includes(model.type)),
      me: modelInfo.models.some(model => model.ready && model.type === "ME"),
      tae: modelInfo.models.some(model => model.ready && model.type === "TAE"),
      merged: frameIdsMatch && usable("merged"),
      frameIdsMatch,
      encoded: ["mp4", "avi", "mov", "nut"].some(extension => usable("encoded-" + extension) &&
        [`result.${extension}`, `result_mask.${extension}`].every(name => outputFiles.some(file => file?.name === name))),
    },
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
