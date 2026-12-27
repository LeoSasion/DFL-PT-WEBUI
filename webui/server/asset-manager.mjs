import { withAlignedMutation } from "./media-mutation.mjs";
import { issueRoleWindow, reviewedRoleNames, reviewProgress, protectedRoleSelection } from "./review-progress.mjs";
import { planQuarantine, matchesPlan, commitQuarantine, finishQuarantine } from "./quarantine-journal.mjs";
import { restoreQuarantine, rollbackQuarantine, mapImages, revision as digest } from "./quarantine-restore.mjs";
import { cachedView, watchedVersion } from "./view-cache.mjs";
import {
  copyFile,
  lstat,
  mkdir,
  readdir,
  realpath,
  rename,
  writeFile,
} from "node:fs/promises";
import { constants } from "node:fs";
import { createHash, randomBytes } from "node:crypto";
import { runHelperProcess } from "./helper-process.mjs";
import { createJsonProgressReader } from "./progress-reader.mjs";
import path from "node:path";
import { buildDflEnvironment } from "./environment.mjs";
import { PATHS, assertWithin, pathExists } from "./paths.mjs";
import { sha256File } from "./hash-file.mjs";
import { cleaningLog, trackAlignedEdit } from "./cleaning.mjs";

import {
  AssetError, IMAGE_NAME, QUARANTINE_TOKEN, alignedDirectory, quarantineDirectory, decodeImageName,
  lstatIfPresent, inspectAlignedDirectory, verifyAlignedDirectory, resolveExistingAlignedImage,
  inspectAlignedFile, sameFileIdentity, openVerifiedImage, ensureSafeAlignedDirectory,
  verifyQuarantineRoot, createQuarantineTokenDirectory, recoveryToken, resolveAlignedImage, resolveQuarantinedImage,
} from "./asset-files.mjs";

export { AssetError, resolveAlignedImage, resolveQuarantinedImage };
export { streamAlignedImage, streamAlignedPoster, streamQuarantinedImage } from "./asset-files.mjs";
const MAX_HELPER_OUTPUT = 4 * 1024 * 1024;
const ANALYSIS_CACHE_TTL_MS = 30_000;
const MAX_ANALYSIS_CACHE_ENTRIES = 64;
const analysisCache = new Map();
// Annotation JSON can include an encoded mask. Keep just a few recently
// opened files, independently of the audit and similarity caches.
const annotationCache = new Map();
const MAX_ANNOTATION_ENTRIES = 8;


async function runAssetHelper(args, input, { signal, onProgress, timeoutMs = 120_000 } = {}) {
  const progress = createJsonProgressReader(onProgress);
  const result = await runHelperProcess(PATHS.python, [path.join(PATHS.webuiRoot, "python", "dfl_asset_tool.py"), ...args], {
    cwd: PATHS.dflRoot, env: buildDflEnvironment("current"), input, signal, timeoutMs,
    label: "DFL 分析", maxBytes: MAX_HELPER_OUTPUT,
    onStderr: progress.write,
  });
  progress.end();
  if (result.code !== 0) throw new AssetError(result.stderr.split(/\r?\n/).filter(line => !line.startsWith("DFL_PROGRESS ")).join("\n").trim() || "读取 DFL 元数据失败", "DFL_METADATA_FAILED", 422);
  try { return JSON.parse(result.stdout); } catch { throw new AssetError("DFL 分析响应不是有效 JSON", "DFL_METADATA_INVALID", 500); }
}

let pageReaders = 0;
const waitingPages = [];
async function readPage(args, reader, page) {
  if (pageReaders >= 2) {
    if (waitingPages.length >= 12) throw new AssetError("素材分页繁忙，请稍后重试", "PAGE_BUSY", 429);
    await new Promise(resolve => waitingPages.push(resolve));
  } else pageReaders++;
  // Fast paging can overlap the prior annotation with a fresh 200-image
  // decode. Waiting through that decode is cheaper than starting a second
  // Python process. A new page still has its own shorter fallback deadline.
  try { return (await reader?.read(page, { waitMs: page.inspect ? 600 : 250 })) ?? await runAssetHelper(args); }
  finally { if (waitingPages.length) waitingPages.shift()(); else pageReaders--; }
}

export async function listAlignedAssets(side, { offset = 0, limit = 60, first = false, generation = null, locate = null } = {}, reader) {
  const directory = await verifyAlignedDirectory(side);
  const missing = () => new AssetError("未找到这张图片，请刷新后核对", "IMAGE_MISSING",404);
  if (!directory) {
    if (locate) throw missing();
    if (generation) throw new AssetError("分析期间素材已变化，请重新分析", "PAGE_CHANGED", 409);
    return { side, total: 0, offset: 0, limit, items: [] };
  }
  offset = Math.max(Number(offset) || 0, 0);
  limit = Math.min(Math.max(Number(limit) || 60, 1), 200);
  if (!Number.isSafeInteger(offset) || !Number.isInteger(limit)) {
    throw new AssetError("缩略图分页参数无效", "PAGE_INVALID");
  }
  const group = "thumbs-" + side;
  const stale = () => new AssetError("分析期间素材已变化，请重新分析", "PAGE_CHANGED", 409);
  const version = (reader || first || generation || locate) ? await watchedVersion(group, directory) : null;
  if (generation && version !== generation) throw stale();
  if (first && version) limit = Math.min(60, limit);
  const result = locate ? await readPage(["list","--thumbnails","--directory",directory,
    "--limit",String(limit),"--locate="+decodeImageName(encodeURIComponent(locate))],
    reader, { side, offset, limit, locate, generation:version })
    : await cachedView(group, [directory], JSON.stringify([offset, limit]), listingVersion => readPage([
    "list", "--thumbnails", "--directory", directory, "--offset", String(offset), "--limit", String(limit),
  ], reader, { side, offset, limit, generation: listingVersion ?? null }), 192, page =>
    page.items.reduce((sum,item) => sum + 512 + (item.thumbnail?.length || 0)
      + 2 * (item.name.length + String(item.sourceFilename ?? "").length), 0));
  if (locate && !result.items?.some(item=>item.name===locate)) throw missing();
  if (version && await watchedVersion(group, directory) !== version) throw stale();
  return {
    side,
    ...result,
    ...(version && (first || generation) ? { generation:version } : {}),
    items: result.items.map((item) => ({
      ...item,
      imageUrl: `/api/assets/${side}/aligned/${encodeURIComponent(item.name)}`,
    })),
  };
}

export async function summarizeXSegLabels(side) {
  const directory = await verifyAlignedDirectory(side);
  if (!directory) {
    return {
      side,
      total: 0,
      polygonCount: 0,
      appliedMaskCount: 0,
      usableLabelCount: 0,
      invalidCount: 0,
    };
  }
  return {
    side,
    ...await runAssetHelper(["xseg-label-summary", "--directory", directory]),
  };
}

async function cachedAnalysis(side, key, refresh, loader, { fingerprint } = {}) {
  const cacheKey = `${side}:${key}`;
  const cached = analysisCache.get(cacheKey);
  if (!refresh && cached && Date.now() - cached.createdAt < ANALYSIS_CACHE_TTL_MS
      && (fingerprint === undefined || cached.value.fingerprint === fingerprint)) {
    return { ...cached.value, cached: true };
  }
  const value = await loader();
  analysisCache.set(cacheKey, { createdAt: Date.now(), value });
  while (analysisCache.size > MAX_ANALYSIS_CACHE_ENTRIES) {
    analysisCache.delete(analysisCache.keys().next().value);
  }
  return { ...value, cached: false };
}

export function invalidateAnalysis(side) {
  for (const key of analysisCache.keys()) {
    if (key.startsWith(`${side}:`)) analysisCache.delete(key);
  }
  for (const key of annotationCache.keys()) {
    if (key.startsWith(`${side}:`)) annotationCache.delete(key);
  }
}

export async function buildAlignedPoseAtlas(side, { signal, onProgress } = {}) {
  const directory = await verifyAlignedDirectory(side);
  if (!directory) {
    return {
      side,
      total: 0,
      validCount: 0,
      invalidCount: 0,
      lowQualityCount: 0,
      meanSharpness: 0,
      coverage: 0,
      occupiedCells: 0,
      cellCount: 117,
      lowQualityThreshold: 0.24,
      yawTicks: [-90, -75, -60, -45, -30, -15, 0, 15, 30, 45, 60, 75, 90],
      pitchTicks: [60, 45, 30, 15, 0, -15, -30, -45, -60],
      cells: [],
    };
  }
  const result = await runAssetHelper(
    ["atlas", "--directory", directory],
    undefined,
    { signal, onProgress, timeoutMs: 600_000 },
  );
  return {
    side,
    ...result,
    cells: result.cells.map((cell) => ({
      ...cell,
      samples: cell.samples.map((sample) => ({
        ...sample,
        hasDflMetadata: true,
        polygonCount: 0,
        pointCount: 0,
        imageUrl: `/api/assets/${side}/aligned/${encodeURIComponent(sample.name)}`,
      })),
    })),
  };
}


export async function buildAlignedSimilarityGroups(
  side,
  { refresh = false, threshold = 0.86, limit = 500, offset = 0, compareOffset = null,
    signal, onProgress } = {},
) {
  const parameters = normalizeSimilarityParameters({ threshold, limit, offset, compareOffset });
  const { threshold: safeThreshold, limit: safeLimit, offset: safeOffset,
    compareOffset: safeCompareOffset, windowSize, mode } = parameters;
  signal?.throwIfAborted();
  const directory = await verifyAlignedDirectory(side);
  const before = await roleDatasetSnapshot(side, { signal });
  if (!directory) {
    return {
      side, workspaceKey: PATHS.workspaceRoot, threshold: safeThreshold, total: 0, analyzedCount: 0, invalidCount: 0,
      truncated: false, groupCount: 0, groupedCount: 0, ungroupedCount: 0,
      method: "dct-hsv-edge-ssim-complete-link-v2", groups: [], cached: false,
      fingerprint: before.fingerprint, mode, offset: safeOffset,
      compareOffset: safeCompareOffset, limit: safeLimit, windowSize,
      pageCount: 0, pageIndex: Math.floor(safeOffset / windowSize),
      comparePageIndex: safeCompareOffset === null ? null : Math.floor(safeCompareOffset / windowSize),
      hasPrevious: safeOffset > 0, hasNext: false, selectedCount: 0,
      windows: [safeOffset, ...(safeCompareOffset === null ? [] : [safeCompareOffset])]
        .map((windowOffset, batch) => ({ batch, offset: windowOffset, count: 0,
          analyzedCount: 0, invalidCount: 0, start: null, end: null })),
    };
  }
  const result = await cachedAnalysis(
    side,
    `similarity:${JSON.stringify([safeThreshold, safeLimit, safeOffset, safeCompareOffset])}`,
    refresh,
    async () => ({ ...await runAssetHelper([
      "similarity", "--directory", directory, "--threshold", String(safeThreshold),
      "--limit", String(safeLimit), "--offset", String(safeOffset),
      ...(safeCompareOffset === null ? [] : ["--compare-offset", String(safeCompareOffset)]),
    ], undefined, { signal, onProgress, timeoutMs: 600_000 }), fingerprint: before.fingerprint }),
    { fingerprint: before.fingerprint },
  );
  const after = await roleDatasetSnapshot(side, { signal });
  if (before.fingerprint !== after.fingerprint) {
    invalidateAnalysis(side);
    throw new AssetError("分析期间素材已变化，请重新分析", "SIMILARITY_DATASET_CHANGED", 409);
  }
  return {
    side,
    ...result,
    workspaceKey: PATHS.workspaceRoot,
    groups: result.groups.map((group) => ({
      ...group,
      members: group.members.map((member) => ({
        ...member,
        imageUrl: `/api/assets/${side}/aligned/${encodeURIComponent(member.name)}`,
      })),
    })),
  };
}

function normalizeSimilarityParameters({ threshold = 0.86, limit = 500, offset = 0,
  compareOffset = null } = {}) {
  const numeric = (value, fallback, label, integer = false) => {
    const number = value === undefined || value === null ? fallback : Number(value);
    if ((value !== undefined && value !== null && !["number", "string"].includes(typeof value))
        || (typeof value === "string" && !value.trim())
        || !Number.isFinite(number) || (integer && !Number.isSafeInteger(number))) {
      throw new AssetError(`${label}需要有效${integer ? "整数" : "数值"}`, "SIMILARITY_PARAMETERS_INVALID");
    }
    return number;
  };
  const safeThreshold = Math.min(Math.max(numeric(threshold, 0.86, "相似阈值"), 0.72), 0.98);
  const safeLimit = Math.min(Math.max(numeric(limit, 500, "分析上限", true), 2), 500);
  const safeOffset = numeric(offset, 0, "批次起点", true);
  const safeCompareOffset = compareOffset === undefined || compareOffset === null
    ? null : numeric(compareOffset, 0, "比较批次起点", true);
  if (safeOffset < 0 || (safeCompareOffset !== null && safeCompareOffset < 0)) {
    throw new AssetError("批次起点不能为负数", "SIMILARITY_PARAMETERS_INVALID");
  }
  const windowSize = safeCompareOffset === null ? safeLimit : Math.min(Math.floor(safeLimit / 2), 250);
  if (safeCompareOffset !== null && Math.abs(safeOffset - safeCompareOffset) < windowSize) {
    throw new AssetError("请选择两个不重叠的图片批次", "SIMILARITY_WINDOWS_OVERLAP");
  }
  return { threshold: safeThreshold, limit: safeLimit, offset: safeOffset,
    compareOffset: safeCompareOffset, windowSize, mode: safeCompareOffset === null ? "batch" : "paired" };
}

// Review marks require a fresh full inventory but no file contents. The helper
// enumerates metadata in a single directory walk on Windows. Require a match
// with the independent listing and the exact version the user reviewed.
// All assignments, moves and unsupported environments keep the full verifier.
export async function roleReviewSnapshot(side, reader, expected) {
  if (!reader || !expected) return roleDatasetSnapshot(side);
  const root = await inspectAlignedDirectory(side);
  if (!root) return roleDatasetSnapshot(side);
  const summary = (await reader.read({side,roleInventory:true}))?.snapshot;
  if (summary?.fingerprint === expected) {
    const names = (await readdir(root.directory)).filter(name => IMAGE_NAME.test(name))
      .sort((a,b) => a.localeCompare(b,"en"));
    if (summary.namesSha256 === createHash("sha256").update(JSON.stringify(names)).digest("hex")) {
      const {fingerprint}=summary;
      const after = await inspectAlignedDirectory(side);
      if (fingerprint === expected && after && root.directoryRealPath === after.directoryRealPath
          && sameFileIdentity(root.directoryInfo,after.directoryInfo)
          && root.directoryInfo.mtimeNs === after.directoryInfo.mtimeNs
          && root.directoryInfo.ctimeNs === after.directoryInfo.ctimeNs) return {names, fingerprint};
    }
  }
  return roleDatasetSnapshot(side);
}

export async function roleDatasetSnapshot(side, { includeIdentities = false, signal } = {}) {
  signal?.throwIfAborted();
  const root = await inspectAlignedDirectory(side);
  signal?.throwIfAborted();
  if (!root) return { names: [], fingerprint: createHash("sha256").update("[]").digest("hex"),
    ...(includeIdentities ? { identities: new Map() } : {}) };
  const entries = await readdir(root.directory);
  signal?.throwIfAborted();
  const names = entries.filter(name => IMAGE_NAME.test(name)).sort((a, b) => a.localeCompare(b, "en"));
  const identities = includeIdentities ? new Map() : null;
  const digest = createHash("sha256").update("[");
  // Each scan is fresh. Hash the original JSON rows in order, keeping only a
  // bounded batch of stat results unless a reviewed move needs file identities.
  const batchSize = 16;
  for (let start = 0; start < names.length; start += batchSize) {
    const batch = await Promise.allSettled(names.slice(start, start + batchSize).map(name =>
      inspectAlignedFile(path.join(root.directory, name), root.directoryRealPath)));
    // Let the current file checks settle before releasing the operation lock.
    signal?.throwIfAborted();
    for (const [index, result] of batch.entries()) {
      if (result.status === "rejected") throw result.reason;
      const name = names[start + index];
      const info = result.value;
      if (start + index) digest.update(",");
      digest.update(JSON.stringify([name, String(info.size), String(info.mtimeNs), String(info.ctimeNs)]));
      identities?.set(name, info);
    }
  }
  const after = await inspectAlignedDirectory(side);
  signal?.throwIfAborted();
  if (!after || after.directoryRealPath !== root.directoryRealPath
      || after.directoryInfo.mtimeNs !== root.directoryInfo.mtimeNs
      || after.directoryInfo.ctimeNs !== root.directoryInfo.ctimeNs
      || !sameFileIdentity(root.directoryInfo, after.directoryInfo)) {
    throw new AssetError("分析期间素材已变化，请重新分析", "ROLE_DATASET_CHANGED", 409);
  }
  return { names, fingerprint: digest.update("]").digest("hex"),
    ...(includeIdentities ? { identities } : {}) };
}

function sameReviewedImage(info, expected, { afterMove = false } = {}) {
  return Boolean(expected) && info.isFile() && !info.isSymbolicLink()
    && sameFileIdentity(info, expected) && info.size === expected.size
    && info.mtimeNs === expected.mtimeNs && (afterMove || info.ctimeNs === expected.ctimeNs);
}

// Bound anonymous analysis results to the latest window per side. Never
// reuse an authorization ticket, a review revision, or a filesystem snapshot.
const lastRoleWindow=new Map();
async function verifyRoleWindow(directory,names,signal) {
  const digest = createHash("sha256");
  for (let i = 0; i < names.length; i += 8) {
    signal?.throwIfAborted();
    // A failed read must not return control to a writer while other files in
    // this batch are still open.
    const batch = await Promise.allSettled(names.slice(i, i + 8).map(async name => {
      const { fileHandle } = await openVerifiedImage(path.join(directory, name), "aligned 图片", "ALIGNED_PATH_UNSAFE");
      try {
        signal?.throwIfAborted();
        const hash = createHash("sha256");
        for await (const bytes of fileHandle.createReadStream({ autoClose:false, signal })) hash.update(bytes);
        return hash.digest();
      } finally { await fileHandle.close(); }
    }));
    signal?.throwIfAborted();
    for (const result of batch) {
      if (result.status === "rejected") throw result.reason;
      digest.update(result.value);
    }
  }
  return digest.digest("hex");
}

export async function buildAlignedRoleGroups(side, { threshold = 0.5, offset = 0, signal, onProgress, reserveGpu } = {}) {
  const value = Number(threshold);
  if (!Number.isFinite(value) || value < 0.3 || value > 0.85) {
    throw new AssetError("角色相似阈值需要在 0.30–0.85 之间", "ROLE_THRESHOLD_INVALID");
  }
  const before = await roleDatasetSnapshot(side, { signal });
  if (!Number.isSafeInteger(offset) || offset < 0 || offset % 2000 || (offset && offset >= before.names.length))
    throw new AssetError("人物分析范围无效", "ROLE_WINDOW_INVALID");
  const names = before.names.slice(offset, offset + 2000);
  const directory = await verifyAlignedDirectory(side);
  signal?.throwIfAborted();
  const key=JSON.stringify([directory,before.fingerprint,value,offset]);
  const last=lastRoleWindow.get(side);
  const hit=last?.key===key && Date.now()-last.time<10*60_000
    && await verifyRoleWindow(directory,names,signal)===last.result.windowDigest;
  let result;
  if (hit) result = structuredClone(last.result);
  else if (directory && names.length) {
    const release = names.length >= 128 && reserveGpu?.();
    try {
      result = await runAssetHelper([
        "roles", "--directory", directory, "--threshold", String(value), "--limit", "2000", "--role-window",
      ], { names, total:before.names.length, allowCuda:Boolean(release) }, { signal, onProgress, timeoutMs: 600_000 });
    } finally {
      if (release) release();
    }
  } else result = {
    total: 0, analyzedCount: 0, invalidCount: 0, invalid: [], groupCount: 0, groups: [], truncated: false,
  };
  const after = await roleDatasetSnapshot(side, { signal });
  if (before.fingerprint !== after.fingerprint) {
    throw new AssetError("分析期间素材已变化，请重新分析", "ROLE_DATASET_CHANGED", 409);
  }
  signal?.throwIfAborted();
  if (!hit && result.windowDigest && !result.invalidCount)
    lastRoleWindow.set(side,{key,result:structuredClone(result),time:Date.now()});
  const scope = { kind:"roles", side, threshold:value, total:before.names.length, version:before.fingerprint };
  const progress = result.truncated ? await reviewProgress({scope}) : null;
  signal?.throwIfAborted();
  const analyzed = names.length ? issueRoleWindow(scope,offset,names,result) : null;
  const batch = result.truncated ? {scope, ...analyzed, ...progress} : null;
  return { ...result, cached: hit, side, offset, batch, ticket:analyzed?.ticket, fingerprint: after.fingerprint,
    groups: result.groups.map((group) => ({ ...group, members: group.members.map((member) => ({
      ...member, imageUrl: `/api/assets/${side}/aligned/${encodeURIComponent(member.name)}`,
    })) })) };
}

export async function retainAlignedRoles(side, { names, fingerprint, review, label, previousLabel, ticket, interactive=false } = {}) {
  if (!review && (!Array.isArray(names) || !names.length || names.length > 2000
      || names.some(name => typeof name !== "string" || !IMAGE_NAME.test(name)))) {
    throw new AssetError("请先选择要保留的角色图片", "ROLE_SELECTION_INVALID");
  }
  const snapshot = await roleDatasetSnapshot(side);
  if (snapshot.fingerprint !== fingerprint) throw new AssetError("素材已变化，请重新分析", "ROLE_DATASET_CHANGED", 409);
  if (snapshot.names.length > 2000) names = await reviewedRoleNames(side,snapshot,review,true);
  else if (interactive || ticket) names=protectedRoleSelection(side,snapshot,ticket,names,true);
  if (!Array.isArray(names) || !names.length || names.length > snapshot.names.length
      || names.some((name) => typeof name !== "string" || !IMAGE_NAME.test(name))) {
    throw new AssetError("请先选择要保留的角色图片", "ROLE_SELECTION_INVALID");
  }
  const available = new Set(snapshot.names);
  if (names.some((name) => !available.has(name))) {
    throw new AssetError("所选图片不属于当前数据集", "ROLE_SELECTION_INVALID");
  }
  const keep = new Set(names);
  const excluded = snapshot.names.filter((name) => !keep.has(name));
  const result = excluded.length
    ? await quarantineAlignedImages(side, excluded, {
      maximum:snapshot.names.length, label, previousLabel, reviewedRoleFingerprint:fingerprint,
    })
    : { side, count: 0, token: null, recoverable: true };
  return { ...result, keptCount: keep.size };
}

export async function buildAlignedPoseProbe(side, { datasetPath } = {}) {
  let directory;
  if (datasetPath !== undefined) {
    if (typeof datasetPath !== "string" || !path.isAbsolute(datasetPath)) {
      throw new AssetError("评测人脸集路径必须是项目内绝对路径", "ALIGNED_PATH_UNSAFE", 400);
    }
    directory = assertWithin(PATHS.workspaceRoot, path.resolve(datasetPath), "评测人脸集");
    try {
      assertWithin(await realpath(PATHS.workspaceRoot), await realpath(directory), "评测人脸集");
    } catch {
      throw new AssetError("评测人脸集超出项目工作区或不存在", "ALIGNED_PATH_UNSAFE", 400);
    }
  } else {
    directory = await verifyAlignedDirectory(side);
  }
  if (!directory) {
    return {
      schemaVersion: 1,
      side,
      datasetFingerprint: null,
      totalCount: 0,
      validCount: 0,
      invalidCount: 0,
      sampleCount: 0,
      maxSamples: 180,
      maxSamplesPerCell: 3,
      yawTicks: [-90, -75, -60, -45, -30, -15, 0, 15, 30, 45, 60, 75, 90],
      pitchTicks: [60, 45, 30, 15, 0, -15, -30, -45, -60],
      cells: [],
      samples: [],
    };
  }
  return runAssetHelper([
    "probe-manifest",
    "--directory",
    directory,
    "--side",
    side,
  ], undefined, { timeoutMs: 600_000 });
}

export async function auditAlignedAssets(side, {
  refresh = false, offset = 0, limit = 120, signal, onProgress,
} = {}) {
  const directory = await verifyAlignedDirectory(side);
  const safeOffset = Math.max(Number(offset) || 0, 0);
  const safeLimit = Math.min(Math.max(Number(limit) || 120, 1), 500);
  if (!directory) {
    return {
      side,
      total: 0,
      offset: safeOffset,
      limit: safeLimit,
      analyzedCount: 0,
      validMetadataCount: 0,
      invalidMetadataCount: 0,
      maskedCount: 0,
      xsegSharpnessCount: 0,
      usableCount: 0,
      issueItemCount: 0,
      severeIssueCount: 0,
      uniqueSourceCount: 0,
      duplicateSourceGroupCount: 0,
      meanQualityScore: 0,
      meanSharpness: 0,
      meanFullSharpness: 0,
      issueCounts: {},
      items: [],
      cached: false,
    };
  }
  const result = await cachedAnalysis(side, `audit:${safeOffset}:${safeLimit}`, refresh, async () => ({
    ...await runAssetHelper([
      "audit",
      "--directory",
      directory,
      "--offset",
      String(safeOffset),
      "--limit",
      String(safeLimit),
    ], undefined, { signal, onProgress, timeoutMs: 600_000 }),
    reviewId: randomBytes(16).toString("hex"),
  }));
  return {
    side,
    ...result,
    items: result.items.map(({ reviewSha256, ...item }) => ({
      ...item,
      imageUrl: `/api/assets/${side}/aligned/${encodeURIComponent(item.name)}?v=${reviewSha256}`,
    })),
  };
}

export async function inspectAlignedPack(side, { refresh = false, signal } = {}) {
  const directory = await verifyAlignedDirectory(side);
  if (!directory) {
    return { side, present: false, status: "aligned_missing", warnings: [], cached: false };
  }
  const result = await cachedAnalysis(side, "pack", refresh, () => (
    runAssetHelper(["pack-inspect", "--directory", directory], undefined, { signal })
  ));
  return { side, ...result };
}

export async function inspectExtractionCoverage(
  side,
  { refresh = false, offset = 0, limit = 120, signal, onProgress } = {},
) {
  const directory = await verifyAlignedDirectory(side);
  const frames = path.join(PATHS.workspaceRoot, `data_${side}`);
  const safeOffset = Math.max(Number(offset) || 0, 0);
  const safeLimit = Math.min(Math.max(Number(limit) || 120, 1), 500);
  if (!directory || !(await pathExists(frames))) {
    return {
      side,
      total: 0,
      offset: safeOffset,
      limit: safeLimit,
      analyzedCount: 0,
      coveredCount: 0,
      uncoveredCount: 0,
      multiFaceCount: 0,
      orphanAlignmentCount: 0,
      items: [],
      cached: false,
    };
  }
  const result = await cachedAnalysis(side, `coverage:${safeOffset}:${safeLimit}`, refresh, () => (
    runAssetHelper([
      "coverage",
      "--frames",
      frames,
      "--directory",
      directory,
      "--offset",
      String(safeOffset),
      "--limit",
      String(safeLimit),
    ], undefined, { signal, onProgress, timeoutMs: 600_000 })
  ));
  return {
    side,
    ...result,
    items: result.items.map((item) => ({
      ...item,
      frameUrl: `/api/workspace/review/${side}-frame/${encodeURIComponent(item.name)}`,
      faces: item.faces.map((face) => ({
        ...face,
        alignedUrl: `/api/assets/${side}/aligned/${encodeURIComponent(face.alignedName)}`,
      })),
    })),
  };
}

export async function inspectAlignedAnnotation(side, encodedName, receiptId, reader) {
  const target = await resolveExistingAlignedImage(side, encodedName);
  const { fileHandle, fileInfo } = await openVerifiedImage(target, "aligned 图片", "ALIGNED_PATH_UNSAFE");
  const hash = createHash("sha256");
  try {
    for await (const chunk of fileHandle.createReadStream({ autoClose: false })) hash.update(chunk);
  } finally {
    await fileHandle.close();
  }
  // A mask can change in place without changing the filename, size or mtime.
  // Only share successful reads of the same verified source, never a write.
  const fingerprint = hash.digest("hex");
  const key = `${side}:${target}`;
  let entry = annotationCache.get(key);
  if (!entry || entry.fingerprint !== fingerprint || !sameReviewedImage(fileInfo, entry.fileInfo)
      || Date.now() - entry.createdAt >= ANALYSIS_CACHE_TTL_MS) {
    entry = { createdAt: Date.now(), fingerprint, fileInfo, result: readPage(["inspect", "--file", target], reader, { side, inspect:path.basename(target) }) };
    annotationCache.set(key, entry);
    if (annotationCache.size > MAX_ANNOTATION_ENTRIES) annotationCache.delete(annotationCache.keys().next().value);
  }
  try {
    const result = await entry.result;
    const current = await lstatIfPresent(target, { bigint: true });
    if (!current || !sameReviewedImage(current, fileInfo)) {
      throw new AssetError("分析期间素材已变化，请重新分析", "ALIGNED_IMAGE_CHANGED", 409);
    }
    if (result.revision !== fingerprint) throw editConflict();
    if (receiptId) {
      const receipt = (await cleaningLog(side)).find(row => row.kind === "annotation" &&
        row.verified && row.token === receiptId && row.name === path.basename(target) && row.updated === fingerprint);
      if (!receipt) throw editConflict();
      return { saved: true, recovered: true, polygonCount: result.polygons.length, revision: fingerprint };
    }
    return structuredClone(result);
  } catch (error) {
    if (annotationCache.get(key) === entry) annotationCache.delete(key);
    throw error;
  }
}

function editConflict() {
  return new AssetError("图片已变化，请保留草稿并刷新核对", "ALIGNED_IMAGE_CHANGED", 409);
}
async function checkRevision(target, revision, short = false) {
  if (typeof revision !== "string" || !(short ? /^[a-f0-9]{20}$/ : /^[a-f0-9]{64}$/).test(revision)
      || !(await sha256File(target)).startsWith(revision)) throw editConflict();
}

export async function saveAlignedAnnotation(side, encodedName, payload, reader, publisher) {
  const target = await resolveExistingAlignedImage(side, encodedName);
  if (typeof payload?.requestId !== "string" || !/^[a-f0-9-]{36}$/.test(payload.requestId))
    throw new AssetError("标注请求编号无效，请刷新后再保存", "EDIT_REQUEST_INVALID", 400);
  await checkRevision(target, payload.revision);
  publisher?.warm();
  const result = await trackAlignedEdit(side, target, "annotation", async stage => {
    const prepared = await reader?.read({side, inspect:path.basename(target), compose:payload});
    if (!prepared || prepared.requiresFile)
      return runAssetHelper(["save", "--file", target, "--stage-file",stage],payload);
    const {jpeg,...result} = prepared;
    await writeFile(stage,Buffer.from(jpeg,"base64"),{flag:"wx",flush:true});
    return result;
  },payload.requestId,{revision:payload.revision,reader,replace:publisher?.replace.bind(publisher)});
  invalidateAnalysis(side);
  return { ...result, revision: result.cleaning.updated };
}

export async function previewAlignedRepair(side, encodedName, payload) {
  const target = await resolveExistingAlignedImage(side, encodedName);
  await checkRevision(target, payload?.revision);
  const frames = path.join(PATHS.workspaceRoot, `data_${side}`);
  return runAssetHelper(["alignment-preview", "--file", target, "--frames", frames], payload);
}

export async function applyAlignedRepair(side, encodedName, payload) {
  const target = await resolveExistingAlignedImage(side, encodedName);
  await checkRevision(target, payload?.revision);
  if (!/^[a-f0-9]{64}$/.test(payload?.sourceRevision)) throw editConflict();
  const frames = path.join(PATHS.workspaceRoot, `data_${side}`);
  const token = recoveryToken();
  const backupDirectory = assertWithin(PATHS.runtimeRoot,
    path.join(PATHS.runtimeRoot, "alignment-backups", side, token), "对齐恢复目录");
  await mkdir(backupDirectory, { recursive: true });
  await requireOrdinaryPath(backupDirectory, true);
  const result = await trackAlignedEdit(side, target, "alignment", stage => runAssetHelper([
    "alignment-apply", "--file", target, "--frames", frames,
    "--backup-directory", backupDirectory, "--stage-file", stage,
  ], payload), token,{ revision:payload.revision, sourceRevision:payload.sourceRevision });
  invalidateAnalysis(side);
  return { side, token, ...result, recoverable: true };
}

function repairRoot(side, undo) {
  alignedDirectory(side);
  return path.join(PATHS.runtimeRoot, undo ? "alignment-restores" : "alignment-backups", side);
}

async function requireOrdinaryPath(file, directory = false) {
  const stat = await lstat(file);
  if (stat.isSymbolicLink() || !(directory ? stat.isDirectory() : stat.isFile())
      || path.normalize(await realpath(file)) !== path.normalize(await realpath(PATHS.runtimeRoot) + path.sep +
         path.relative(PATHS.runtimeRoot, file))) {
    throw new AssetError("对齐恢复路径无效", "ALIGNMENT_BACKUP_INVALID");
  }
}

export async function listAlignedRepairBackups(side) {
  const result = [];
  for (const undo of [false, true]) {
    const root = repairRoot(side, undo);
    if (!(await pathExists(root))) continue;
    await requireOrdinaryPath(root, true);
    for (const entry of await readdir(root, { withFileTypes: true })) {
      if (!entry.isDirectory() || !QUARANTINE_TOKEN.test(entry.name)) continue;
      const dir = path.join(root, entry.name);
      await requireOrdinaryPath(dir, true);
      for (const file of await readdir(dir, { withFileTypes: true })) {
        if (file.isFile() && IMAGE_NAME.test(file.name)) result.push({ side, token: entry.name, name: file.name, undo });
      }
    }
  }
  return result.sort((a,b) => b.token.localeCompare(a.token));
}

export async function previewRepairRestore(side, token, encodedName, undo = false) {
  if (!QUARANTINE_TOKEN.test(token)) throw new AssetError("对齐备份记录无效", "ALIGNMENT_BACKUP_INVALID");
  const target = resolveAlignedImage(side, encodedName);
  const name = path.basename(target);
  const backup = assertWithin(PATHS.runtimeRoot, path.join(repairRoot(side, undo), token, name), "对齐备份");
  await requireOrdinaryPath(backup);
  const exists = await lstatIfPresent(target);
  if (exists) await resolveExistingAlignedImage(side, encodedName);
  return { side, name, token, undo, currentRevision: exists ? await sha256File(target) : null,
    backupRevision: await sha256File(backup) };
}

export async function restoreAlignedRepair(side, token, encodedName, payload) {
  return withAlignedMutation(side, () => applyRepairRestore(side, token, encodedName, payload));
}

async function applyRepairRestore(side, token, encodedName, payload) {
  const undo = payload?.undo === true;
  const reviewed = await previewRepairRestore(side, token, encodedName, undo);
  if (payload?.currentRevision !== reviewed.currentRevision || payload?.backupRevision !== reviewed.backupRevision)
    throw editConflict();
  await ensureSafeAlignedDirectory(side);
  const target = resolveAlignedImage(side, encodedName), { name } = reviewed;
  const backup = path.join(repairRoot(side, undo), token, name);
  const undoToken = reviewed.currentRevision ? recoveryToken() : null;
  return trackAlignedEdit(side, target, "alignment-restore", async temporary => {
    if (undoToken) {
      const destination = path.join(repairRoot(side, true), undoToken);
      await mkdir(destination, { recursive: true });
      await requireOrdinaryPath(destination, true);
      const copy = path.join(destination, name);
      await copyFile(target, copy, constants.COPYFILE_EXCL);
      await checkRevision(copy, reviewed.currentRevision);
    }
    await copyFile(backup, temporary, constants.COPYFILE_EXCL);
    return { side, token, name, restored:true, undoToken, preparedSha256:reviewed.backupRevision };
  }, token,{ revision:reviewed.currentRevision }).finally(() => invalidateAnalysis(side));
}

export async function trackAnnotation({ side, previous, current }) {
  const a = await resolveExistingAlignedImage(side, encodeURIComponent(previous));
  const b = await resolveExistingAlignedImage(side, encodeURIComponent(current));
  return runAssetHelper(["track-annotation", "--previous", a, "--file", b]);
}

export async function restoreBatch(options) {
  const {side} = options;
  if (!options.apply) return restoreQuarantine(options);
  return withAlignedMutation(side, () => restoreQuarantine(options)).finally(() => invalidateAnalysis(side));
}

export async function inspectQuarantinedAnnotation(side, token, encodedName) {
  const target = await resolveQuarantinedImage(side, token, encodedName);
  return runAssetHelper(["inspect", "--file", target]);
}


export async function quarantineAlignedImage(side, encodedName, revision) {
  const name = decodeImageName(encodedName);
  const { token, cleaning } = await quarantineAlignedImages(side, [name], { revision });
  return { side, token, name, recoverable: true, cleaning };
}

async function reviewedAuditFiles(side, names, review) {
  // Only the server's bounded audit cache defines eligible names and hashes.
  const entry = typeof review.id === "string" && [...analysisCache].find(([key, cached]) =>
    key.startsWith(side + ":audit:") && cached.value.reviewId === review.id);
  if (!entry || review.side !== side || review.workspaceKey !== PATHS.workspaceRoot
      || new Set(names).size !== names.length) {
    throw new AssetError("本批复核已失效，请刷新分析后重新勾选。", "AUDIT_REVIEW_INVALID", 409);
  }
  const items = new Map(entry[1].value.items.map(item => [item.name, item.reviewSha256]));
  const identities = new Map();
  for (const name of names) {
    if (typeof name !== "string" || !items.has(name)) {
      throw new AssetError("只能隔离本批已审计的图片。", "AUDIT_SELECTION_INVALID", 409);
    }
    const file = await resolveExistingAlignedImage(side, encodeURIComponent(name));
    const info = await lstat(file, { bigint: true });
    if (await sha256File(file) !== items.get(name)
        || !sameReviewedImage(await lstat(file, { bigint: true }), info)) {
      throw new AssetError("图片已变化，请刷新分析后重新勾选。", "AUDIT_IMAGE_CHANGED", 409);
    }
    identities.set(name, info);
  }
  return identities;
}

export async function quarantineAlignedImages(side, names, options = {}) {
  return withAlignedMutation(side, () => applyQuarantine(side,names,options));
}

async function applyQuarantine(side, names, { maximum = 500, review, revision, label, previousLabel, reviewedRoleFingerprint }) {
  if (!Array.isArray(names) || !names.length || names.length > maximum) {
    throw new AssetError(`批量隔离需要 1–${maximum} 个文件`, "QUARANTINE_BATCH_INVALID");
  }
  const uniqueNames = [...new Set(names.map((name) => String(name)))];
  let reviewedFingerprint = null;
  let reviewedIdentities = null;
  if (review?.kind === "quality-audit") {
    reviewedIdentities = await reviewedAuditFiles(side, names, review);
  } else if (review !== undefined) {
    if (!review || typeof review !== "object" || Array.isArray(review)
        || typeof review.fingerprint !== "string" || !/^[a-f0-9]{64}$/.test(review.fingerprint)
        || review.side !== side || review.workspaceKey !== PATHS.workspaceRoot
        || names.some((name) => typeof name !== "string")) {
      throw new AssetError("相似图复核记录不属于当前项目与数据集，请重新分析", "SIMILARITY_REVIEW_INVALID", 409);
    }
    const snapshot = await roleDatasetSnapshot(side, { includeIdentities: true });
    if (snapshot.fingerprint !== review.fingerprint) {
      throw new AssetError("素材已变化，请重新分析后隔离", "SIMILARITY_DATASET_CHANGED", 409);
    }
    const result = await buildAlignedSimilarityGroups(side, normalizeSimilarityParameters(review));
    if (result.fingerprint !== review.fingerprint) {
      throw new AssetError("素材已变化，请重新分析后隔离", "SIMILARITY_DATASET_CHANGED", 409);
    }
    const eligible = new Set(result.groups.flatMap((group) => group.members
      .filter((member) => !member.representative).map((member) => member.name)));
    if (uniqueNames.some((name) => !eligible.has(name))) {
      throw new AssetError("只能隔离本次候选组中已复核的非代表图", "SIMILARITY_SELECTION_INVALID", 409);
    }
    reviewedFingerprint = result.fingerprint;
    reviewedIdentities = snapshot.identities;
  }
  const root=await inspectAlignedDirectory(side);
  if (!root) throw new AssetError("aligned 图片不存在","IMAGE_MISSING",404);
  const targets=await mapImages(uniqueNames,async name=>{
    const target=resolveAlignedImage(side,encodeURIComponent(name));
    await inspectAlignedFile(target,root.directoryRealPath);
    return target;
  });
  if (reviewedFingerprint !== null
      && (await roleDatasetSnapshot(side)).fingerprint !== reviewedFingerprint) {
    throw new AssetError("素材已变化，请重新分析后隔离", "SIMILARITY_DATASET_CHANGED", 409);
  }
  const { token, directory: destinationDirectory } = await createQuarantineTokenDirectory(side);
  let role;
  if (reviewedRoleFingerprint) {
    const current=await roleDatasetSnapshot(side,{includeIdentities:true});
    if (current.fingerprint!==reviewedRoleFingerprint)
      throw new AssetError("素材已变化，请重新分析","ROLE_DATASET_CHANGED",409);
    reviewedIdentities=current.identities;
    const excluded=new Set(uniqueNames);
    const retained=[...current.identities].filter(([name])=>!excluded.has(name));
    if (label) {
      const fingerprint=digest(retained.map(([name,info])=>[name,String(info.size),String(info.mtimeNs),String(info.ctimeNs)]));
      role={label:{...label,fingerprint},previousLabel:previousLabel ?? null,reviewedRoleFingerprint};
    }
  }
  const plan=await planQuarantine(side,token,uniqueNames,role);
  const moved = [];
  let cleaning;
  try {
    // Token creation awaits filesystem work after the earlier review check.
    // Check again before moving, and retain each selected file's identity for
    // later moves; our own completed moves will change the whole inventory.
    if (reviewedFingerprint !== null
        && (await roleDatasetSnapshot(side)).fingerprint !== reviewedFingerprint) {
      throw new AssetError("素材已变化，请重新分析后隔离", "SIMILARITY_DATASET_CHANGED", 409);
    }
    if (reviewedRoleFingerprint && (await roleDatasetSnapshot(side)).fingerprint!==reviewedRoleFingerprint)
      throw new AssetError("素材已变化，请重新分析","ROLE_DATASET_CHANGED",409);
    for (const [index,target] of targets.entries()) {
      const name = path.basename(target);
      if (reviewedIdentities !== null) await resolveExistingAlignedImage(side, encodeURIComponent(name));
      if (revision !== undefined) await checkRevision(target, revision, true);
      const destination = path.join(destinationDirectory, name);
      const [exists,info]=await Promise.all([lstatIfPresent(destination),lstat(target,{bigint:true})]);
      if (reviewedIdentities !== null && !sameReviewedImage(info,reviewedIdentities.get(name)))
        throw new AssetError("所选图片在隔离前已变化，请重新分析后隔离", "SIMILARITY_DATASET_CHANGED", 409);
      if (exists || !matchesPlan(info,plan.items[index]))
        throw new AssetError("图片已变化，请刷新分析后重新勾选。","QUARANTINE_IMAGE_CHANGED",409);
      await rename(target, destination);
      moved.push(name);
      if (reviewedIdentities !== null
          && !sameReviewedImage(await lstat(destination, { bigint: true }), reviewedIdentities.get(name), { afterMove: true })) {
        throw new AssetError("所选图片在隔离期间已变化，请检查恢复记录", "SIMILARITY_DATASET_CHANGED", 409);
      }
    }
    cleaning = await commitQuarantine(plan);
  } catch (error) {
    invalidateAnalysis(side);
    if (error.code==="QUARANTINE_PENDING") throw error;
    const rollbackErrors = [];
    for (const [index,name] of moved.entries()) {
      try {
        const file=path.join(destinationDirectory,name);
        if (!matchesPlan(await lstat(file,{bigint:true}),plan.items[index],true)
            || await sha256File(file)!==plan.items[index].sha) {
          throw new AssetError("恢复区图片已变化，原文件保留；请检查恢复记录", "QUARANTINE_IMAGE_CHANGED", 409);
        }
        await rollbackQuarantine(side, token, name);
      } catch (failure) {
        rollbackErrors.push({ name, code: failure.code ?? "QUARANTINE_ROLLBACK_FAILED" });
      }
    }
    invalidateAnalysis(side);
    if (rollbackErrors.length) {
      throw new AssetError("隔离未完成，部分图片保留在恢复区；请先检查恢复记录", "QUARANTINE_RECOVERY_REQUIRED", 500,
        { side, token, originalCode: error.code ?? "QUARANTINE_MOVE_FAILED", rollbackErrors });
    }
    if ((await readdir(destinationDirectory)).some(name=>IMAGE_NAME.test(name)))
      throw new AssetError("隔离结果待核对，请前往空间与恢复核对后继续","QUARANTINE_PENDING",409);
    await finishQuarantine(plan);
    throw error;
  }
  invalidateAnalysis(side);
  return { side, token, names: moved, count: moved.length, recoverable: true, cleaning };
}

export async function listAlignedQuarantine(side, { offset = 0, limit = 60 } = {}) {
  const safeOffset = Math.max(Number(offset) || 0, 0);
  const safeLimit = Math.min(Math.max(Number(limit) || 60, 1), 200);
  const root = await verifyQuarantineRoot(side);
  if (!root) {
    return { side, total: 0, offset: safeOffset, limit: safeLimit, items: [] };
  }
  const result = await runAssetHelper([
    "quarantine-list",
    "--directory",
    root,
    "--offset",
    String(safeOffset),
    "--limit",
    String(safeLimit),
  ]);
  return {
    side,
    ...result,
    items: result.items.map((item) => ({
      ...item,
      imageUrl: (
        `/api/assets/${side}/quarantine/${encodeURIComponent(item.token)}`
        + `/${encodeURIComponent(item.name)}`
      ),
    })),
  };
}

export function previewAlignedRestore(side, token, encodedName, revision) {
  return restoreQuarantine({side,token},{name:decodeImageName(encodedName),revision});
}

export async function restoreAlignedImage(side, token, encodedName, {revision,previewRevision,confirmImport}={}) {
  const name = decodeImageName(encodedName);
  return withAlignedMutation(side, async () => {
    const {cleaning} = await restoreQuarantine({side,token,apply:true,previewRevision,confirmImport}, {name,revision});
    return {side,token,name,restored:true,cleaning};
  }).finally(() => invalidateAnalysis(side));
}
