import path from "node:path";
import { createHash } from "node:crypto";
import { lstat, readdir } from "node:fs/promises";
import { PATHS } from "./paths.mjs";
import { readState, saveState } from "./project-state.mjs";
export { stateFile, readState, saveState } from "./project-state.mjs";
import { latestCleaning, faceVersion, acceptedOrigin } from "./cleaning.mjs";
import { inspectWorkspaceImages } from "./workspace-image-inventory.mjs";
import { steps, workflowStep, outputKeys } from "../shared/workflow-steps.mjs";
import { invalidateViews } from "./view-cache.mjs";
import { CommandValidationError } from "./command-validation.mjs";
import { captureMergeSource, defaultFaces, verifyMergeSource } from "./merge-source.mjs";
import { runHelperProcess } from "./helper-process.mjs";
import { sha256File } from "./hash-file.mjs";

const customFaces = row => row?.faceset && row.faceset.path?.toLowerCase() !== defaultFaces;

export async function projectStamp(images, latestBySide, root = PATHS.workspaceRoot) {
  const { versions, frameIdsMatch } = images ?? await inspectWorkspaceImages(root);
  const stamp = { ...versions, srcVideo: null, dstVideo: null, merged: frameIdsMatch ?
    [versions.merged, versions.mergedMask].join("/") : null };
  for (const side of ["src", "dst"]) {
    const timing = await lstat(path.join(root,"data_"+side,"frames.timeline.json"),{bigint:true})
      .catch(error=>{ if (error.code !== "ENOENT") throw error; });
    if (timing && !timing.isFile()) throw new Error("帧时间清单路径无效");
    stamp[side+"Timeline"] = timing ? [timing.size,timing.mtimeNs,timing.ino].join("/") : null;
    const key = side + "Faces";
    if (stamp[key]) stamp[key] = faceVersion(stamp[key], latestBySide instanceof Map ? latestBySide.get(side) : await latestCleaning(side));
  }
  const files = (await readdir(root)).filter(name =>
    /^(data_(src|dst)\.(avi|mkv|mov|mp4|m4v|webm|nut)|result(_mask)?\.(avi|mp4|mov|nut))$/i.test(name)).sort();
  for (const name of files) {
    const info = await lstat(path.join(root, name), { bigint: true });
    if (!info.isFile()) continue;
    const lower = name.toLowerCase();
    const key = lower.startsWith("data_") ? lower.slice(5,8) + "Video" : lower;
    const identity = [name, info.size, info.mtimeNs, info.ctimeNs, info.ino].join("/");
    stamp[key] = stamp[key] ? stamp[key] + "|" + identity : identity;
  }
  for (const ext of ["mp4","mov","avi","nut"]) {
    const a = stamp["result." + ext], b = stamp["result_mask." + ext];
    if (a && b) stamp["encoded-" + ext] = a + "/" + b;
  }
  return stamp;
}
export function assess(stamp, receipts, incomplete = false) {
  const states = {};
  for (const key of ["srcFrames","dstFrames","srcFaces","dstFaces","merged", ...["mp4","mov","avi","nut"].map(e => "encoded-" + e)]) {
    const row = receipts[key];
    const upstream = key.endsWith("Faces") ? [key.slice(0,3)+"Frames"] :
      key === "merged" ? (customFaces(row) ? ["dstFrames"] : ["dstFrames","dstFaces"]) : key.startsWith("encoded-") ? ["merged"] : [];
    const changed = (row?.unconfirmed ? "dstFaces" : undefined)
      ?? upstream.find(k => ["stale","incomplete"].includes(states[k]?.status))
      ?? Object.keys(row?.inputs ?? {}).find(k => stamp[k] !== row.inputs[k]);
    const missing = key === "merged" && incomplete || key.startsWith("encoded-") &&
      (stamp["result." + key.slice(8)] || stamp["result_mask." + key.slice(8)]);
    const status = !stamp[key] ? missing || row ? "incomplete" : "empty"
      : changed || row && row.version !== stamp[key] ? "stale"
      : !row || row.unknown ? "unknown" : "current";
    states[key] = { status, changed, jobId: row?.jobId };
  }
  return states;
}
export async function lineageReceipts(approvals) {
  const keys = ["srcFrames","dstFrames","srcFaces","dstFaces","merged","encoded-mp4","encoded-mov","encoded-avi","encoded-nut"];
  const receipts = Object.fromEntries(await Promise.all(keys.map(async key =>
    [key, await readState("origin-" + key + ".json")])));
  for (const key of ["srcFaces", "dstFaces"])
    receipts[key] = acceptedOrigin(receipts[key], approvals?.[key]);
  // Never fall back to a legacy, unverified export after an interrupted merge
  // or an error publishing its origin. A matching origin settles the intent.
  const intent = await readState("merge-source.json");
  if (intent && (!intent.jobId || intent.jobId !== receipts.merged?.jobId ||
      !intent.sha256 || intent.sha256 !== receipts.merged?.faceset?.sha256))
    receipts.merged = { ...receipts.merged, unconfirmed:true };
  return receipts;
}
export async function inspectLineage(images) {
  const receipts = await lineageReceipts((await readState("workflow.json"))?.acceptedCleaning);
  return assess(await projectStamp(images), receipts, Boolean(images.versions.merged || images.versions.mergedMask));
}

// A valid merge audit covers the source frames, outputs and masks, but says
// nothing about changes to the aligned faces since that merge. Check both.
export async function checkEncodeSource(stamp, expected) {
  const receipts = await lineageReceipts((await readState("workflow.json"))?.acceptedCleaning);
  const { status } = assess(stamp, receipts).merged;
  if (!stamp.merged) throw new CommandValidationError("合成序列不完整，请核对原帧、合成帧和遮罩。", "MERGE_SEQUENCE_INVALID");
  if (status === "stale") throw new CommandValidationError(
    "合成输入或产物已经变动，请在素材管理中核对来源", "MERGE_SOURCE_STALE");
  const receipt = receipts.merged;
  let digest;
  if (receipt?.faceset) {
    await verifyMergeSource(receipt.faceset);
    digest = receipt.faceset.sha256;
  } else if (stamp.dstFaces) {
    // A legacy receipt cannot certify the original bytes. Still freeze the
    // contents seen by this preflight through publication.
    digest = (await captureMergeSource(defaultFaces)).source.sha256;
  }
  const version = createHash("sha256").update(JSON.stringify([
    status, stamp.dstVideo, stamp.dstFrames, stamp.dstTimeline, customFaces(receipt) ? null : stamp.dstFaces, stamp.merged, digest,
  ])).digest("hex");
  if (expected !== undefined && expected !== version) throw new CommandValidationError(
    "预检后合成素材已变化，请重新核对。", "MERGE_SOURCE_CHANGED");
  return version;
}
// A legacy project has no receipt. Capture only what was present immediately
// before an upstream replacement, without retroactively declaring it verified.
export async function rememberLegacy(stamp) {
  const visited = new Set();
  for (const rule of Object.values(steps)) {
    const [key] = outputKeys(rule);
    if (key === "preview" || !stamp[key] || visited.has(key)) continue;
    visited.add(key);
    const name = "origin-" + key + ".json";
    if (!await readState(name)) await saveState(name, {
      inputs: Object.fromEntries(rule.inputs.filter(k => stamp[k]).map(k => [k,stamp[k]])),
      version: stamp[key], unknown: true,
    });
  }
}

const frameError = () => Object.assign(new Error("帧时间清单与原帧或视频不一致，请重新提帧"),{code:"FRAME_TIMELINE_INVALID",status:409});

export async function verifyFrameSet(side,directory,video) {
  const marker = path.join(directory,"frames.timeline.json");
  const info = await lstat(marker).catch(error=>{ if (error.code !== "ENOENT") throw error; });
  if (!info) return null;
  if (!info.isFile() || !video) throw frameError();
  const digest = await sha256File(marker);
  const { code } = await runHelperProcess(PATHS.python,["-B",path.join(PATHS.dflRoot,"core","media_timeline.py"),
    "--source",video,"--output",directory,"--ffmpeg",PATHS.ffmpeg,"--ffprobe",PATHS.ffprobe,"--verify-frames",side],
    {label:"核对帧时间清单",timeoutMs:30*60_000});
  if (code !== 0 || digest !== await sha256File(marker)) throw frameError();
  return digest;
}

export async function frameOrigin(side,jobId,timelineSha256,priorJobId) {
  const stamp = await projectStamp();
  const video = side+"Video", timeline = side+"Timeline";
  if (timelineSha256 && (!stamp[video] || !stamp[timeline] ||
      timelineSha256 !== await sha256File(path.join(PATHS.workspaceRoot,"data_"+side,"frames.timeline.json")))) throw frameError();
  return {jobId,priorJobId,timelineSha256,unknown:!timelineSha256,
    inputs:{[video]:stamp[video],[timeline]:stamp[timeline]},version:stamp[side+"Frames"]};
}

export async function recordOrigin(job) {
  const step = workflowStep(job.commandId);
  if (!step || step.output === "preview") return;
  invalidateViews();
  if (job.state !== "succeeded" || !job.inputStamp) return;
  await rememberLegacy(job.inputStamp);
  const stamp = await projectStamp();
  const [key] = outputKeys(step);
  const inputs = Object.fromEntries(step.inputs.map(k => [k,job.inputStamp[k]]));
  if (key.endsWith("Frames")) {
    const timeline = key.slice(0,3)+"Timeline";
    if (stamp[timeline]) inputs[timeline] = stamp[timeline];
  }
  const faceset = key === "merged" && job.mergeSource;
  if (faceset) {
    await verifyMergeSource(faceset);
    if (customFaces({faceset})) delete inputs.dstFaces;
  }
  const custom = key === "merged" && !faceset && job.parameters?.dstFaceset && job.parameters.dstFaceset !== defaultFaces;
  for (const id of outputKeys(step)) {
    if (!stamp[id] || stamp[id] === job.inputStamp[id]) {
      if (faceset) throw new CommandValidationError("未能确认合成帧和遮罩已更新，请核对本次合成。","MERGE_SOURCE_STALE");
      continue;
    }
    await saveState("origin-" + id + ".json", { inputs, version: stamp[id], jobId: job.id,
      ...(faceset && { faceset }),
      unknown: Boolean(custom || Object.values(inputs).some(v => !v)) });
  }
}
