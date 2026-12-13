import { createHash } from "node:crypto";
import { sha256File } from "./hash-file.mjs";
import { lstat, readFile, realpath, readdir } from "node:fs/promises";
import path from "node:path";
import { PATHS, assertWithin, pathExists } from "./paths.mjs";
import { TAE_VAE_SHA256 } from "./tae-weights.mjs";
import { frameParts } from "./merge-sequence.mjs";

const JOB_ID = /^[a-z0-9][a-z0-9-]{5,63}$/i;
const HASH = /^[a-f0-9]{64}$/;
const IMAGE_NAME = /^[^/\\:\u0000-\u001f]+\.(?:png|jpe?g|tiff?)$/i;

export class MergePreviewError extends Error {
  constructor(message, code = "MERGE_PREVIEW_INVALID", status = 409) {
    super(message); this.code = code; this.status = status;
  }
}

export function mergePreviewDirectory(jobId) {
  if (!JOB_ID.test(jobId ?? "")) throw new MergePreviewError("小样任务标识不合法", "MERGE_PREVIEW_ID_INVALID", 400);
  return assertWithin(PATHS.runtimeRoot, path.join(PATHS.runtimeRoot, "merge-previews", jobId), "合成小样目录");
}

export async function assertMergePreviewLocation(jobId) {
  const directory = mergePreviewDirectory(jobId);
  const workspaceReal = await realpath(PATHS.workspaceRoot);
  for (const candidate of [PATHS.runtimeRoot, path.dirname(directory), directory, path.join(directory, "merged"), path.join(directory, "merged_mask")]) {
    if (!(await pathExists(candidate))) continue;
    const info = await lstat(candidate);
    if (!info.isDirectory() || info.isSymbolicLink()) {
      throw new MergePreviewError("小样目录必须是当前项目中的普通受管目录");
    }
    try { assertWithin(workspaceReal, await realpath(candidate), "小样目录"); }
    catch { throw new MergePreviewError("小样目录超出当前项目"); }
  }
  return directory;
}

async function verifyImage(directory, name, expectedHash) {
  if (!IMAGE_NAME.test(name ?? "") || !HASH.test(expectedHash ?? "")) throw new MergePreviewError("小样回执成员或哈希无效");
  return verifyFile(assertWithin(directory, path.join(directory, name), "小样图像"), expectedHash);
}

async function verifyFile(target, expectedHash) {
  if (!HASH.test(expectedHash ?? "")) throw new MergePreviewError("小样回执哈希无效");
  const info = await lstat(target).catch(() => null);
  if (!info?.isFile() || info.isSymbolicLink()) throw new MergePreviewError("小样图像缺失或路径已变化");
  try { assertWithin(await realpath(PATHS.workspaceRoot), await realpath(target), "小样成员"); }
  catch { throw new MergePreviewError("小样成员超出当前项目"); }
  const digest = await sha256File(target);
  const after = await lstat(target).catch(() => null);
  if (digest !== expectedHash || !after || ["dev", "ino", "size", "mtimeMs", "ctimeMs"].some(key => info[key] !== after[key]))
    throw new MergePreviewError("小样素材或结果已变化，请重新生成独立小样", "MERGE_PREVIEW_SOURCE_CHANGED");
  return target;
}

async function loadAudit(jobId) {
  const directory = await assertMergePreviewLocation(jobId);
  const auditPath = path.join(directory, "merged", "merge.audit.json");
  const info = await lstat(auditPath).catch(() => null);
  if (!info?.isFile() || info.isSymbolicLink()) throw new MergePreviewError("小样尚未生成可读取回执", "MERGE_PREVIEW_PENDING", 404);
  if (info.size > 2 * 1024 * 1024) throw new MergePreviewError("小样回执过大");
  let audit;
  try { audit = JSON.parse(await readFile(auditPath, "utf8")); } catch { throw new MergePreviewError("小样回执无法读取"); }
  const preview = audit?.preview;
  if (audit?.kind !== "merge-quality-audit" || preview?.kind !== "bounded-independent-preview"
    || !Number.isInteger(preview.frameStart) || preview.frameStart < 1
    || !Number.isInteger(preview.frameCount) || preview.frameCount < 1 || preview.frameCount > 20
    || !Array.isArray(audit.frames) || audit.frames.length !== preview.frameCount
    || audit.frames.some(frame => !IMAGE_NAME.test(frame?.file ?? "") || !Array.isArray(frame.alignments))
    || new Set(audit.frames.map(frame => path.parse(frame.file).name.toLowerCase())).size !== preview.frameCount
    || !["prepared", "complete", "incomplete", "failed"].includes(audit.status)) throw new MergePreviewError("小样回执范围或状态无效");
  // Only the original ME workflow emitted untyped receipts.
  if (preview.modelClass === undefined && preview.checkpoint === undefined && preview.vaeSha256 === undefined) {
    preview.modelClass = "ME";
    preview.checkpoint = "me.pt";
  }
  if (!["ME", "TAE"].includes(preview.modelClass) || preview.checkpoint !== preview.modelClass.toLowerCase() + ".pt"
      || (preview.modelClass === "ME" && preview.vaeSha256 !== undefined)
      || (preview.modelClass === "TAE" && (preview.vaeSha256 !== TAE_VAE_SHA256
        || !Number.isInteger(preview.checkpointIteration) || preview.checkpointIteration < 0
        || !HASH.test(preview.alignedInventorySha256 ?? ""))))
    throw new MergePreviewError("小样模型族、检查点或编码器记录无效");
  return { directory, audit };
}

async function imageInventory(directory, frameOrder) {
  const info = await lstat(directory).catch(() => null);
  if (!info?.isDirectory() || info.isSymbolicLink()) throw new MergePreviewError("小样素材目录缺失或路径已变化");
  try { assertWithin(await realpath(PATHS.workspaceRoot), await realpath(directory), "小样素材目录"); }
  catch { throw new MergePreviewError("小样素材目录超出当前项目"); }
  const entries = await readdir(directory, { withFileTypes: true });
  // Compare by Unicode code point as in Python, not by the host locale.
  const compareNames = (left, right) => {
    const a = [...left].map(char => char.codePointAt(0)), b = [...right].map(char => char.codePointAt(0));
    for (let index = 0; index < Math.min(a.length, b.length); index++) if (a[index] !== b[index]) return a[index] - b[index];
    return a.length - b.length;
  };
  const numeric = frameOrder === "numeric-stem-v1";
  const names = entries.filter(entry => entry.isFile() && IMAGE_NAME.test(entry.name)
    && (!numeric || !entry.name.startsWith("."))).map(entry => entry.name);
  if (numeric) {
    const parts = new Map(names.map(name => [name, frameParts(name)]));
    names.sort((left, right) => {
      const a = parts.get(left), b = parts.get(right);
      for (let i = 0; i < Math.min(a.length, b.length); i++) {
        if (i % 2 && a[i].length !== b[i].length) return a[i].length - b[i].length;
        if (a[i] !== b[i]) return compareNames(a[i], b[i]);
      }
      return a.length - b.length;
    });
  } else names.sort(compareNames);
  const inventoryHash = createHash("sha256").update(names.join("\n"), "utf8").digest("hex");
  return { names, inventoryHash };
}

async function verifyModel(preview) {
  if (typeof preview.modelName !== "string" || /[/\\:*?"<>|\u0000-\u001f]/.test(preview.modelName)
      || !preview.modelName.trim() || /[. ]$/.test(preview.modelName)) throw new MergePreviewError("小样模型记录无效");
  const root = path.join(PATHS.workspaceRoot, "model");
  const model = assertWithin(root, path.join(root, preview.modelName));
  for (const directory of [root, model]) {
    const info = await lstat(directory).catch(() => null);
    if (!info?.isDirectory() || info.isSymbolicLink()) throw new MergePreviewError("小样模型目录缺失或路径已变化");
  }
  await verifyFile(path.join(model, preview.checkpoint), preview.modelSha256);
  if (preview.modelClass === "TAE") {
    const file = path.join(model, "metadata.json");
    const info = await lstat(file).catch(() => null);
    const metadata = info?.isFile() && !info.isSymbolicLink() && info.size <= 65536
      ? await readFile(file, "utf8").then(JSON.parse).catch(() => null) : null;
    if (metadata?.model_class !== "TAE" || (metadata.modelClass !== undefined && metadata.modelClass !== "TAE")
        || metadata.checkpoint !== preview.checkpoint || metadata.name !== preview.modelName
        || metadata.iteration !== preview.checkpointIteration || metadata.vae_sha256 !== preview.vaeSha256)
      throw new MergePreviewError("TAEQI2.1 模型或编码器已变化，请重新生成小样", "MERGE_PREVIEW_SOURCE_CHANGED");
  }
}

export async function inspectMergePreview(jobId) {
  const { directory, audit } = await loadAudit(jobId);
  const sourcePath = path.join(PATHS.workspaceRoot, "data_dst");
  const { names, inventoryHash } = await imageInventory(sourcePath, audit.preview.frameOrder);
  if (names.length !== audit.preview.totalSourceFrames || inventoryHash !== audit.preview.sourceFrameInventorySha256
      || audit.preview.frameStart - 1 + audit.preview.frameCount > names.length
      || names.slice(audit.preview.frameStart - 1, audit.preview.frameStart - 1 + audit.preview.frameCount).some((name, index) => name !== audit.frames[index]?.file)) throw new MergePreviewError("DST 帧清单或小样范围已变化，请重新生成小样", "MERGE_PREVIEW_SOURCE_CHANGED");
  await verifyModel(audit.preview);
  const timeline = path.join(sourcePath, "frames.timeline.json");
  if (audit.timeline?.status === "bound") await verifyFile(timeline, audit.timeline.sha256);
  if (audit.timeline?.status === "missing-timeline" && await pathExists(timeline))
    throw new MergePreviewError("DST 时间轴已变化，请重新生成小样", "MERGE_PREVIEW_SOURCE_CHANGED");
  if (typeof audit.preview.alignedPath !== "string") throw new MergePreviewError("小样人脸集记录无效");
  const alignedPath = assertWithin(PATHS.workspaceRoot, path.resolve(PATHS.workspaceRoot, audit.preview.alignedPath), "小样人脸集");
  if (audit.preview.alignedInventorySha256 !== undefined &&
      (await imageInventory(alignedPath)).inventoryHash !== audit.preview.alignedInventorySha256)
    throw new MergePreviewError("小样人脸集清单已变化，请重新生成小样", "MERGE_PREVIEW_SOURCE_CHANGED");
  const items = [];
  for (const frame of audit.frames) {
    await verifyImage(path.join(PATHS.workspaceRoot, "data_dst"), frame.file, frame.sourceSha256);
    for (const alignment of frame.alignments ?? []) {
      if (alignment.storage !== "plain") throw new MergePreviewError("小样必须使用解包后的人脸集");
      await verifyImage(alignedPath, alignment.file, alignment.sha256);
      if (alignment.reviewedMask) await verifyFile(path.join(alignedPath, "mask-assist-provenance.json"), alignment.reviewedReceiptSha256);
    }
    const resultName = `${path.parse(frame.file).name}.png`;
    const complete = HASH.test(frame.outputSha256 ?? "") && HASH.test(frame.outputMaskSha256 ?? "");
    if (complete) {
      await verifyImage(path.join(directory, "merged"), resultName, frame.outputSha256);
      await verifyImage(path.join(directory, "merged_mask"), resultName, frame.outputMaskSha256);
    } else if (audit.status === "complete") throw new MergePreviewError("完整小样回执缺少结果哈希");
    const base = `/api/tools/merge-preview/${encodeURIComponent(jobId)}`;
    items.push({ name: frame.file, resultName, complete, sourceUrl: `${base}/source/${encodeURIComponent(frame.file)}`,
      mergedUrl: complete ? `${base}/merged/${encodeURIComponent(resultName)}` : null,
      maskUrl: complete ? `${base}/mask/${encodeURIComponent(resultName)}` : null });
  }
  return { jobId, status: audit.status, preview: audit.preview, configuration: audit.configuration,
    outputLocation: `.webui/merge-previews/${jobId}/`, completeCount: items.filter(item => item.complete).length, items };
}

export async function resolveMergePreviewAsset(jobId, slot, encodedName) {
  let name;
  try { name = decodeURIComponent(encodedName); } catch { throw new MergePreviewError("图像名称编码无效", "MERGE_PREVIEW_NAME_INVALID", 400); }
  if (!IMAGE_NAME.test(name) || !["source", "merged", "mask"].includes(slot)) throw new MergePreviewError("小样图像请求无效", "MERGE_PREVIEW_NAME_INVALID", 400);
  const { directory, audit } = await loadAudit(jobId);
  const frame = audit.frames.find(item => slot === "source" ? item.file === name : `${path.parse(item.file).name}.png` === name);
  if (!frame) throw new MergePreviewError("图像不属于此小样回执", "MERGE_PREVIEW_MEMBER_MISSING", 404);
  const target = slot === "source" ? assertWithin(path.join(PATHS.workspaceRoot, "data_dst"), path.join(PATHS.workspaceRoot, "data_dst", name))
    : assertWithin(directory, path.join(directory, slot === "mask" ? "merged_mask" : "merged", name));
  const expectedHash = slot === "source" ? frame.sourceSha256 : slot === "mask" ? frame.outputMaskSha256 : frame.outputSha256;
  const info = await lstat(target).catch(() => null);
  if (!info?.isFile() || info.isSymbolicLink() || info.size > 32 * 1024 * 1024) throw new MergePreviewError("小样图像缺失、过大或路径已变化");
  try { assertWithin(await realpath(PATHS.workspaceRoot), await realpath(target), "小样图像"); }
  catch { throw new MergePreviewError("小样图像超出当前项目"); }
  const bytes = await readFile(target);
  if (createHash("sha256").update(bytes).digest("hex") !== expectedHash) throw new MergePreviewError("小样图像已变化，请重新生成", "MERGE_PREVIEW_SOURCE_CHANGED");
  // Serve exactly the verified bytes rather than reopening a path after hashing.
  return { bytes, path: target, name, mimeType: /\.png$/i.test(name) ? "image/png" : /\.jpe?g$/i.test(name) ? "image/jpeg" : "image/tiff" };
}
