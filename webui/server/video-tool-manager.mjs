import { runHelperProcess } from "./helper-process.mjs";
import { checkRoleWrites, withAlignedMutation } from "./media-mutation.mjs";
import { frameOrigin, verifyFrameSet, projectStamp, rememberLegacy, readState } from "./lineage.mjs";
import { checkedDirectory, checksum, conflict, optionalStat, readRecord } from "./video-transaction.mjs";
import { IMAGE_NAME, ARCHIVE_TOKEN, FRAME_TIMELINE, archiveOrigin, archiveReady, frameFiles, listFrameArchives, publishFrames, frameReceipt } from "./frame-transaction.mjs";
export { listFrameArchives } from "./frame-transaction.mjs";
import { randomBytes } from "node:crypto";
import { sha256File } from "./hash-file.mjs";
import { mkdir, rm, stat } from "node:fs/promises";
import path from "node:path";
import { PATHS, assertWithin, pathExists, readJson, writeJsonAtomic } from "./paths.mjs";
import { requireStepSpace } from "./workflow-storage.mjs";
import { findMaterial, resolveWorkspaceMaterial } from "./workspace-manager.mjs";

const SEGMENT_ID = /^seg-[a-f0-9]{10}$/;
const MAX_SEGMENTS = 100;

export class VideoToolError extends Error {
  constructor(message, code = "VIDEO_TOOL_ERROR", status = 400, details) {
    super(message);
    this.name = "VideoToolError";
    this.code = code;
    this.status = status;
    this.details = details;
  }
}

function assertSide(side) {
  if (!new Set(["src", "dst"]).has(side)) {
    throw new VideoToolError("素材类型不受支持", "SIDE_INVALID");
  }
}

function videoRoot() {
  return path.join(PATHS.runtimeRoot, "video");
}

function manifestPath(side, kind) {
  assertSide(side);
  return assertWithin(videoRoot(), path.join(videoRoot(), `${side}-${kind}.json`), "视频清单");
}

function finite(value) {
  return Number.isFinite(Number(value)) ? Number(value) : null;
}

export function normalizeSegments(segments, duration) {
  if (!Array.isArray(segments) || segments.length > MAX_SEGMENTS) {
    throw new VideoToolError(`分段数量必须在 0–${MAX_SEGMENTS} 之间`, "SEGMENTS_INVALID");
  }
  const normalized = segments.map((segment, index) => {
    const start = finite(segment?.start);
    const end = finite(segment?.end);
    if (start === null || end === null || start < 0 || end <= start || (!segment?.sourceFrameRange && end - start < 0.08)) {
      throw new VideoToolError(`第 ${index + 1} 个分段时间范围无效`, "SEGMENT_RANGE_INVALID");
    }
    if (duration && end > duration + 0.05) {
      throw new VideoToolError(`第 ${index + 1} 个分段超出视频时长`, "SEGMENT_RANGE_INVALID");
    }
    let sourceFrameRange;
    if (segment?.sourceFrameRange != null) {
      const range = segment.sourceFrameRange;
      if (!/^[a-f0-9]{64}$/.test(range.sourceSha256) || !Number.isInteger(range.startIndex) || range.startIndex < 0
          || !Number.isInteger(range.endIndexExclusive) || range.endIndexExclusive <= range.startIndex
          || !Number.isInteger(range.startPts) || !Number.isInteger(range.endPts) || range.endPts <= range.startPts
          || !Array.isArray(range.timeBase) || range.timeBase.length !== 2 || range.timeBase.some(value => !Number.isInteger(value) || value <= 0)) {
        throw new VideoToolError("场景分段的原始帧范围无效", "SEGMENT_RANGE_INVALID");
      }
      sourceFrameRange = { sourceSha256: range.sourceSha256, startIndex: range.startIndex,
        endIndexExclusive: range.endIndexExclusive, startPts: range.startPts, endPts: range.endPts, timeBase: [...range.timeBase] };
    }
    return {
      id: SEGMENT_ID.test(segment?.id) ? segment.id : `seg-${randomBytes(5).toString("hex")}`,
      start,
      end,
      label: String(segment?.label ?? `片段 ${index + 1}`).trim().slice(0, 48) || `片段 ${index + 1}`,
      selected: segment?.selected !== false,
      ...(sourceFrameRange ? { sourceFrameRange } : {}),
    };
  });
  return normalized.sort((a, b) => a.start - b.start || a.end - b.end);
}

async function fingerprintMaterial(target) {
  const fileStat = await stat(target);
  const digest = await sha256File(target);
  const after = await stat(target);
  if (after.size !== fileStat.size || after.mtimeMs !== fileStat.mtimeMs) {
    throw new VideoToolError("素材在读取时发生变化，请重新检查", "VIDEO_SOURCE_CHANGED", 409);
  }
  return {
    name: path.basename(target),
    bytes: fileStat.size,
    modifiedAtMs: Math.round(fileStat.mtimeMs),
    sha256: digest,
  };
}

function sameMaterial(manifest, fingerprint) {
  return manifest?.material?.name === fingerprint.name
    && manifest.material.bytes === fingerprint.bytes
    && manifest.material.sha256 === fingerprint.sha256;
}

export async function sceneCapabilities() {
  const { stdout } = await runProcess(PATHS.python, [
    path.join(PATHS.webuiRoot, "python", "scene_detection.py"), "--capabilities",
  ], { timeoutMs: 60_000 });
  return JSON.parse(stdout);
}

export function bindSceneCuts(timeline, detection) {
  if (!detection || detection.schemaVersion !== 2 || detection.source?.sha256 !== timeline.source?.sha256) {
    return { ...timeline, sceneDetectionApplied: false, sceneDetectionReason: "没有与当前素材 SHA256 绑定的场景结果" };
  }
  const base = JSON.stringify(detection.timeBase);
  const cuts = detection.cuts ?? [];
  if (!Array.isArray(cuts) || !Number.isInteger(detection.sourceFrameCount)
      || cuts.some((cut, index) => !Number.isInteger(cut.sourceFrameIndex) || cut.sourceFrameIndex <= 0
        || cut.sourceFrameIndex >= detection.sourceFrameCount || !Number.isInteger(cut.pts)
        || JSON.stringify(cut.timeBase) !== base || (index && cuts[index - 1].sourceFrameIndex >= cut.sourceFrameIndex))) {
    throw new VideoToolError("场景整数帧索引或时间基无效", "SCENE_TIMELINE_INVALID", 422);
  }
  let previous;
  const frames = timeline.frames.map(frame => {
    if (JSON.stringify(frame.timeBase) !== base || !Number.isInteger(frame.sourceFrameIndex)) {
      throw new VideoToolError("提帧和场景检测的源时间线不一致", "SCENE_TIMELINE_INVALID", 422);
    }
    let low = 0, high = cuts.length;
    while (low < high) { const middle = (low + high) >>> 1; if (cuts[middle].sourceFrameIndex <= frame.sourceFrameIndex) low = middle + 1; else high = middle; }
    if (low && cuts[low - 1].sourceFrameIndex === frame.sourceFrameIndex && cuts[low - 1].pts !== frame.pts) {
      throw new VideoToolError("场景边界的整数 PTS 与提帧不一致", "SCENE_TIMELINE_INVALID", 422);
    }
    const result = { ...frame, shotId: low,
      cutBefore: !previous || previous.shotId !== low || previous.segmentIndex !== frame.segmentIndex
        || frame.sourceFrameIndex <= previous.sourceFrameIndex };
    previous = result;
    return result;
  });
  return { ...timeline, frames, sceneDetectionApplied: true, sceneDetection: {
    schemaVersion: 2, sourceSha256: detection.source.sha256, algorithm: detection.algorithm,
    parameters: detection.parameters, cutCount: cuts.length, cuts,
  } };
}

async function runProcess(executable, args, { timeoutMs = 30 * 60_000, signal, onStderr } = {}) {
  const result = await runHelperProcess(executable, args, { timeoutMs, signal, onStderr, label: "视频工具", maxBytes: 8 * 1024 * 1024 });
  if (result.code !== 0) throw new VideoToolError(result.stderr.trim() || "视频工具执行失败", "VIDEO_TOOL_FAILED", 422);
  return result;
}


async function readManifest(side, kind) {
  const target = manifestPath(side, kind);
  if (!(await pathExists(target))) return null;
  try {
    return await readJson(target);
  } catch {
    return null;
  }
}

function segmentConflict() {
  throw new VideoToolError("原片或分段清单已变化，已保留当前草稿。请核对后重新载入。","SEGMENT_VERSION_CHANGED",409);
}
async function segmentManifestFor(side) {
  if (!await checkedDirectory(videoRoot())) return null;
  const file = manifestPath(side,"segments");
  const row = await readRecord(file);
  if (row === null && !await optionalStat(file)) return null;
  if (!row || row.schemaVersion!==1 || row.side!==side || !Array.isArray(row.segments) || !row.material?.sha256) segmentConflict();
  return row;
}
function versions(material,manifest) {
  return {sourceSha256:material.sha256,segmentVersion:checksum(manifest)};
}
async function checkVersion(side,options) {
  const video = await findMaterial(side);
  if (!video) segmentConflict();
  const fingerprint = await fingerprintMaterial(video.path);
  const manifest = await segmentManifestFor(side);
  if (options.sourceSha256!==fingerprint.sha256 || options.segmentVersion!==checksum(manifest) ||
      (Array.isArray(options.segments) && options.segments.some(row=>row?.sourceFrameRange && row.sourceFrameRange.sourceSha256!==fingerprint.sha256))) segmentConflict();
  return {video,fingerprint,manifest};
}
function frameId() {
  return new Date().toISOString().replace(/\D/g, "").slice(0,14)+"-"+randomBytes(5).toString("hex");
}
function replay(result,requestHash) {
  if (result.status === "unknown") return false;
  if (result.status!=="committed" || result.requestHash!==requestHash) conflict();
  return true;
}

export async function inspectVideoTimeline(side) {
  assertSide(side);
  const material = await findMaterial(side);
  if (!material) {
    return { side, material: null, scenes: [], segments: [], archives: await listFrameArchives(side), sceneThreshold: 0.32, sceneAlgorithm: "ffmpeg" };
  }
  const fingerprint = await fingerprintMaterial(material.path);
  const [sceneManifest, segmentManifest, archives, capabilities] = await Promise.all([
    readManifest(side, "scenes"),
    segmentManifestFor(side),
    listFrameArchives(side),
    sceneCapabilities(),
  ]);
  const currentScenes = sameMaterial(sceneManifest, fingerprint) ? sceneManifest : null;
  return {
    side,
    material: {
      ...material,
      path: undefined,
      url: `/api/workspace/materials/${side}`,
    },
    ...versions(fingerprint,segmentManifest),
    scenes: currentScenes?.scenes ?? [],
    sceneThreshold: currentScenes?.threshold ?? 0.32,
    sceneAlgorithm: currentScenes?.algorithm ?? "ffmpeg",
    sceneSummary: currentScenes ? { total: currentScenes.total, truncated: currentScenes.truncated,
      displayed: currentScenes.scenes.length, sourceFrameCount: currentScenes.sourceFrameCount,
      cutCount: currentScenes.cuts.length, sourceSha256: currentScenes.source.sha256 } : null,
    sceneAlgorithms: capabilities.algorithms,
    segments: sameMaterial(segmentManifest, fingerprint) ? segmentManifest.segments ?? [] : [],
    archives,
  };
}

export async function detectVideoScenes(side, { algorithm = "ffmpeg", threshold, signal, onProgress } = {}) {
  assertSide(side);
  if (!["ffmpeg", "adaptive", "transnetv2"].includes(algorithm)) throw new VideoToolError("场景算法无效", "SCENE_ALGORITHM_INVALID");
  const safeThreshold = threshold == null ? ({ ffmpeg: 0.32, adaptive: 3, transnetv2: 0.5 })[algorithm] : Number(threshold);
  if (!Number.isFinite(safeThreshold) || safeThreshold < 0 || safeThreshold > (algorithm === "adaptive" ? 255 : 1)
      || (algorithm === "adaptive" && safeThreshold === 0)) throw new VideoToolError("场景算法阈值无效", "SCENE_THRESHOLD_INVALID");
  if (!(await pathExists(PATHS.ffmpeg))) {
    throw new VideoToolError("内置 ffmpeg 不存在", "FFMPEG_MISSING", 503);
  }
  const material = await resolveWorkspaceMaterial(side);
  const fingerprint = await fingerprintMaterial(material);
  const { stdout } = await runProcess(PATHS.python, [
    path.join(PATHS.webuiRoot, "python", "scene_detection.py"), "--source", material,
    "--ffmpeg", PATHS.ffmpeg, "--ffprobe", PATHS.ffprobe, "--algorithm", algorithm, "--threshold", String(safeThreshold),
  ], { signal, onStderr: chunk => onProgress?.({ stage: "检测视频场景", message: chunk.toString().trim() }) });
  const detection = JSON.parse(stdout);
  const after = await fingerprintMaterial(material);
  if (detection.schemaVersion !== 2 || detection.source?.sha256 !== fingerprint.sha256 || after.sha256 !== fingerprint.sha256
      || !Array.isArray(detection.scenes) || !Array.isArray(detection.cuts)) throw new VideoToolError("场景结果与当前素材不一致", "VIDEO_SOURCE_CHANGED", 409);
  if (signal?.aborted) throw new VideoToolError("场景检测已取消", "OPERATION_CANCELLED", 409);
  const manifest = {
    ...detection,
    side,
    material: fingerprint,
    threshold: safeThreshold,
    analyzedAt: new Date().toISOString(),
    scenes: detection.scenes.map((scene, index) => ({ ...scene, id: `scene-${String(index + 1).padStart(3, "0")}` })),
  };
  await mkdir(videoRoot(), { recursive: true });
  await writeJsonAtomic(manifestPath(side, "scenes"), manifest);
  return { side, threshold: safeThreshold, algorithm, scenes: manifest.scenes,
    sceneSummary: { total: detection.total, truncated: detection.truncated, displayed: manifest.scenes.length,
      sourceFrameCount: detection.sourceFrameCount, cutCount: detection.cuts.length, sourceSha256: detection.source.sha256 } };
}

export async function saveVideoSegments(side, options = {}) {
  assertSide(side);
  return withAlignedMutation(side,async()=>{
    const {video,fingerprint} = await checkVersion(side,options);
    const segments = normalizeSegments(options.segments,Number(video.durationSeconds)||0);
    const manifest = {schemaVersion:1,side,material:fingerprint,updatedAt:new Date().toISOString(),
      revision:randomBytes(16).toString("hex"),segments};
    await checkedDirectory(videoRoot(),true);
    if (checksum(await segmentManifestFor(side))!==options.segmentVersion ||
        (await findMaterial(side))?.revision!==video.revision) segmentConflict();
    await writeJsonAtomic(manifestPath(side,"segments"),manifest);
    return {side,segments,...versions(fingerprint,manifest)};
  });
}

export async function extractVideoSegments(side, options = {}) {
  assertSide(side);
  const {segments,fps=0,requestId:token=frameId()} = options;
  const requestHash = checksum([side,segments,fps,options.sourceSha256,options.segmentVersion]);
  const receipt = await frameReceipt(side,token);
  if (replay(receipt,requestHash)) return {...receipt,token};
  await checkRoleWrites(side);
  const {video,fingerprint:sourceFingerprint,manifest:savedSegments} = await checkVersion(side,options);
  if (!(await pathExists(PATHS.ffmpeg))) throw new VideoToolError("内置 ffmpeg 不存在","FFMPEG_MISSING",503);
  const material = video.path, duration = Number(video.durationSeconds) || 0;
  if (segments == null && !sameMaterial(savedSegments, sourceFingerprint)) {
    throw new VideoToolError("分段清单属于其他素材，请重新保存", "VIDEO_SOURCE_CHANGED", 409);
  }
  await requireStepSpace(side+".extract_frames");
  const requested = segments ?? savedSegments.segments;
  const selected = normalizeSegments(requested, duration).filter((segment) => segment.selected);
  if (!selected.length) throw new VideoToolError("至少选择一个分段", "SEGMENTS_EMPTY");
  const safeFps = Number(fps) === 0 ? 0 : Math.min(Math.max(Number(fps) || 0, 1), 60);
  const root = videoRoot();
  const staging = assertWithin(root, path.join(root, "staging", `${side}-${token}`), "提帧暂存目录");
  await checkedDirectory(path.dirname(staging),true);
  await mkdir(staging);
  try {
    // The native extractor records the decoded integer PTS and real source
    // frame index. Drop-only sampling does not manufacture CFR duplicates.
    await runProcess(PATHS.python, [
      path.join(path.dirname(PATHS.dflMain), "core", "media_timeline.py"),
      "--source", material, "--output", staging, "--ffmpeg", PATHS.ffmpeg,
      "--ffprobe", PATHS.ffprobe, "--fps", String(safeFps), "--segments-json", JSON.stringify(selected),
    ]);
    const timing = await readJson(path.join(staging, FRAME_TIMELINE));
    if (timing.source?.sha256 !== sourceFingerprint.sha256
        || (await fingerprintMaterial(material)).sha256 !== sourceFingerprint.sha256) {
      throw new VideoToolError("提帧期间素材发生变化", "VIDEO_SOURCE_CHANGED", 409);
    }
    if (side === "dst") {
      for (let i = 1; i < timing.frames.length; i++) {
        const a = timing.frames[i-1], b = timing.frames[i];
        if (a.sourceFrameIndex >= b.sourceFrameIndex || a.pts >= b.pts)
          throw new VideoToolError(`DST 第 ${a.segmentIndex+1}、${b.segmentIndex+1} 段的原帧或时间戳冲突，请调整分段`,
            "SEGMENT_TIMELINE_CONFLICT",409,{segments:[a.segmentIndex+1,b.segmentIndex+1],sourceFrameIndex:b.sourceFrameIndex,pts:b.pts});
      }
    }
    const detection = await readManifest(side, "scenes");
    const annotatedTiming = bindSceneCuts(timing, sameMaterial(detection, sourceFingerprint) ? detection : null);
    await writeJsonAtomic(path.join(staging, FRAME_TIMELINE), annotatedTiming);
    await requireStepSpace(side+".extract_frames");
    const result = await installFrames(side,staging,token,true,requestHash,()=>checkVersion(side,options));
    return {side,token,segmentCount:selected.length,...result,fps:safeFps,timingManifest:FRAME_TIMELINE,
      imageFormat:"png",sceneDetectionApplied:annotatedTiming.sceneDetectionApplied};
  } catch (error) {
    if (["HELPER_STOP_UNCONFIRMED","FRAME_RECOVERY_REQUIRED"].includes(error.code))
      error.details = { ...error.details, retainedStaging: staging };
    else await rm(staging,{recursive:true,force:true}).catch(()=>{});
    throw error;
  }
}

async function installFrames(side,source,token,extract,requestHash,verify) {
  return withAlignedMutation(side,async()=>{
    const incoming = await frameFiles(source);
    const count = names => names.filter(name=>IMAGE_NAME.test(name)).length;
    if (!count(incoming)) throw new VideoToolError("帧归档为空","FRAME_ARCHIVE_EMPTY",409);
    const record = path.join(source,archiveOrigin);
    const prior = await readRecord(record);
    if (extract ? Boolean(prior) : !await archiveReady(side,path.basename(source),prior,incoming)) conflict();
    const timing = incoming.includes(FRAME_TIMELINE) && await readJson(path.join(source,FRAME_TIMELINE));
    // Older archives may have no original timing evidence. Restore them only
    // as unverified, without assigning the current video's provenance.
    const digest = timing && (extract || timing.kind || timing.schemaVersion)
      ? await verifyFrameSet(side,source,(await findMaterial(side))?.path) : null;
    if ((extract && !digest) || (prior?.timelineSha256 && prior.timelineSha256 !== digest))
      throw new VideoToolError("帧时间清单与原帧或视频不一致，请重新提帧","FRAME_TIMELINE_INVALID",409);
    const directory = path.join(PATHS.workspaceRoot,"data_"+side);
    await checkedDirectory(directory,true);
    const current = await frameFiles(directory);
    const key = "origin-"+side+"Frames.json";
    const stamp = await projectStamp();
    await rememberLegacy(stamp);
    const origin = await readState(key);
    const oldTimeline = current.includes(FRAME_TIMELINE) && await readJson(path.join(directory,FRAME_TIMELINE));
    const timelineSha256 = oldTimeline?.kind === "extracted-frames" ? await sha256File(path.join(directory,FRAME_TIMELINE)) : null;
    const verified = digest && (extract || prior?.timelineSha256 === digest);
    return publishFrames({side,id:token,sourceToken:extract ? null : path.basename(source),
      origin,timelineSha256,digest:verified ? digest : null,prior,requestHash,verify});
  });
}

export async function restoreFrameArchive(side, token, {requestId:undoToken=frameId()}={}) {
  assertSide(side);
  if (typeof token!=="string" || !ARCHIVE_TOKEN.test(token)) throw new VideoToolError("帧归档令牌无效", "FRAME_ARCHIVE_INVALID");
  const source = path.join(PATHS.archiveRoot,"frames",side,token);
  const requestHash = checksum([side,token]);
  const receipt = await frameReceipt(side,undoToken);
  if (!await checkedDirectory(source)) throw new VideoToolError("帧归档不存在", "FRAME_ARCHIVE_MISSING",404);
  const {frameCount,originVerified} = replay(receipt,requestHash) ? receipt :
    await installFrames(side,source,undoToken,false,requestHash);
  return {side,token,restoredFrameCount:frameCount,undoToken,recoverable:true,originVerified};
}
