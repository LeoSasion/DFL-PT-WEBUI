import { faceModelFamily } from "./tae-training-configuration.js";
import { activeJobStates } from "./job-presentation.js";
import { isReadyFaceModel, modelNavigation } from "./training-context.js";

const count = (workspace, key) => Number(workspace?.datasets?.[key]?.count ?? 0);
const hasFaces = (workspace, side) => count(workspace, `${side}Faces`) > 0;
const hasFrames = (workspace, side) => count(workspace, `${side}Frames`) > 0;

// These are discovery facts, not media/checkpoint integrity verification. The
// task preflight remains responsible for validating individual input members.
export function getWorkflowArtifactState(workspace) {
  const readiness = workspace?.readiness ?? {};
  const mergedCount = count(workspace, "merged");
  const maskCount = count(workspace, "mergedMask");
  const countsKnown = workspace?.datasets?.merged != null && workspace?.datasets?.mergedMask != null;
  const mergedAvailable = countsKnown ? mergedCount > 0 && maskCount > 0 : Boolean(readiness.merged);
  const partialMerge = countsKnown && (mergedCount > 0 || maskCount > 0)
    && (mergedCount !== maskCount || readiness.frameIdsMatch === false);
  return {
    meAvailable: workspace?.models?.some(model => faceModelFamily(model) === "ME" && isReadyFaceModel(model)) ?? Boolean(readiness.me),
    taeAvailable: workspace?.models?.some(model => faceModelFamily(model) === "TAE" && isReadyFaceModel(model)) ?? Boolean(readiness.tae),
    mergedAvailable,
    mergedCount,
    maskCount,
    countsKnown,
    partialMerge,
    exportConfiguredReady: mergedAvailable && !partialMerge,
    encodedAvailable: !workspace?.videoDeliveryPending && Boolean(readiness.encoded || workspace?.outputs?.some(output => !output.name?.includes("_mask"))),
    evidence: "file-discovery",
  };
}

// Heartbeats and sampled console metrics arrive independently. A single job
// only advances. A resumed checkpoint starts another job with its own cursor.
export function currentTrainingIteration(job) {
  const values = [job?.health?.iteration, job?.latestMetric?.iteration, job?.health?.savedIteration]
    .filter(value => Number.isSafeInteger(value) && value >= 0);
  return values.length ? Math.max(...values) : null;
}

// Both trainers save before publishing "finished" at the target. A previous
// checkpoint at that same step cannot confirm this run.
function hasTargetCheckpoint(job, model) {
  if (!["train.me", "train.tae"].includes(job?.commandId) || job.state !== "succeeded"
      || job.exitCode !== 0 || job.signal || job.error || job.exitUnconfirmed
      || job.stopReason || job.stopRequestedAt || job.parameters?.stopAtTarget !== true) return false;
  const { targetIterations: target, forceModelName } = job.parameters;
  const health = job.health;
  if (!Number.isSafeInteger(target) || target <= 0 || !forceModelName
      || model?.name !== forceModelName || model.ready !== true || model.restorePending
      || faceModelFamily(model) !== (job.commandId === "train.me" ? "ME" : "TAE")
      || model.iteration !== target || health?.phase !== "finished" || health.iteration !== target) return false;
  const started = Date.parse(job.startedAt);
  const modified = Date.parse(model.modifiedAt);
  const finished = Date.parse(health.heartbeatAt);
  if (!(started < modified && modified <= finished && finished <= Date.parse(job.endedAt))) return false;

  // Older jobs omit both save fields. Never fall back if a save record is
  // present but incomplete or contradicts the current checkpoint.
  if ("savedIteration" in health || "savedAt" in health) {
    const saved = Date.parse(health.savedAt);
    return health.savedIteration === target && started < saved && saved <= finished;
  }
  return job.latestMetric?.iteration === target && job.latestMetric.targetIterations === target;
}

export function getTrainingSaveStatus(job, savedModel) {
  const historyAvailable = Boolean(savedModel && savedModel.ready !== false && !savedModel.restorePending);
  let saveState = "unknown";
  let detail = job ? "最近任务的结束状态不代表本次检查点已经保存；请检查模型文件与任务日志。" : "还没有本次训练任务的保存记录。";
  if (hasTargetCheckpoint(job, savedModel)) {
    return { historyAvailable, saveState: "confirmed", active: false,
      historyLabel: "最近任务已完成", detail: "本次保存与退出已确认" };
  }
  if (job?.state === "stopping") {
    saveState = "pending";
    detail = "正在等待 Trainer 保存并退出；完成前不要将当前预览视为已保存成果。";
  } else if (["train.me", "train.tae"].includes(job?.commandId) && job?.state === "cancelled" && job.stopReason === "safe-stop") {
    saveState = "confirmed";
    detail = job.commandId === "train.tae" ? "最近 TAEQI2.1 任务已收到保存并退出确认；模型完整性仍由使用前检查确认。" : "最近 ME 任务已收到保存并退出确认；模型完整性仍由使用前检查确认。";
  } else if (["safe-stop-timeout", "safe-stop-unconfirmed", "force-kill"].includes(job?.stopReason)) {
    saveState = "unconfirmed";
    detail = historyAvailable
      ? "已有历史检查点仍可查看；最近任务的本次保存未确认，请先检查恢复点与日志。"
      : "最近任务的本次保存未确认，请检查模型目录与日志后再继续。";
  } else if (job?.stopReason === "safe-stop-before-start") {
    saveState = "not-started";
    detail = "任务在训练开始前停止，没有产生本次训练保存。";
  } else if (activeJobStates.has(job?.state)) {
    detail = "正在运行的任务与磁盘上的历史检查点分别记录；当前预览不代表已保存。";
  }
  return { historyAvailable, saveState, detail, active: activeJobStates.has(job?.state),
    historyLabel: historyAvailable ? "检测到历史检查点" : "尚未检测到历史检查点" };
}

export function getUsageReadiness({ serviceState, health, telemetry, release } = {}) {
  const runtime = health?.runtime;
  const checks = release?.readiness;
  const toolsReady = checks?.toolsReady ?? (runtime ? Boolean(runtime.pythonAvailable && runtime.currentAvailable && runtime.pytorchAvailable) : null);
  const trainingReady = checks?.trainingReady ?? null;
  return {
    webReady: serviceState === "online",
    toolsReady,
    toolsVerified: checks?.toolsReady != null && checks?.toolsStatus !== "resource-presence-checked",
    trainingReady,
    gpuDetected: Boolean(telemetry?.available && telemetry.gpus?.length),
  };
}

export function getNextWorkflowStep(workspace, snapshotCount = 0, canEvaluate = false, environment = {}, navigation = modelNavigation(workspace?.models)) {
  if (!workspace) return { stage: "material", task: "extract", label: "读取项目与素材状态", target: "workspace", pending: true };
  const readiness = workspace.readiness ?? {};
  const artifacts = getWorkflowArtifactState(workspace);
  if (workspace.videoDeliveryPending) return { stage: "encode", task: "export", label: "检查未完成的导出", target: "export" };
  // An existing deliverable remains useful without original training inputs or
  // two diagnostics snapshots. Full navigation is available independently.
  if (artifacts.encodedAvailable) return { stage: "encode", task: "export", label: "查看项目成果", target: "export" };
  if (artifacts.exportConfiguredReady && workspace.materials && !workspace.materials.dst) {
    return { stage: "material", task: "extract", label: "导入 DST 素材", target: "workspace" };
  }
  if (artifacts.exportConfiguredReady) return environment.toolsReady === false
    ? { stage: "encode", task: "export", label: "检查导出工具资源与运行环境", target: "settings" }
    : { stage: "encode", task: "export", label: "导出母版与播放版", commandId: "encode.quality" };
  if (navigation.state === "recovery") return { stage: "train", task: "me", label: "查看模型恢复点", target: "workspace" };
  const hasModel = artifacts.meAvailable || artifacts.taeAvailable;
  if (navigation.state === "missing" && !hasModel) {
    return { stage: "train", task: "me", label: "原模型未找到，请重新选择模型", target: "choose-training" };
  }
  const choose = ["ambiguous", "missing"].includes(navigation.state)
    || (!navigation.family && artifacts.taeAvailable && artifacts.meAvailable);
  const merge = choose ? { target: "choose-merge" }
    : { commandId: navigation.family === "TAE" || (!artifacts.meAvailable && artifacts.taeAvailable) ? "merge.tae" : "merge.me" };
  if (artifacts.partialMerge) return { stage: "merge", task: "merge", label: "检查并补齐合成序列", ...merge };
  if (artifacts.meAvailable || artifacts.taeAvailable) {
    if (snapshotCount < 2 && canEvaluate && artifacts.meAvailable && navigation.family !== "TAE") return { stage: "diagnose", task: "diagnose", label: "生成质量评估快照", target: "diagnostics" };
    return environment.toolsReady === false
      ? { stage: "merge", task: "merge", label: "检查合成工具资源与运行环境", target: "settings" }
      : { stage: "merge", task: "merge", label: "检查模型并配置合成", ...merge };
  }
  const missing = ["src", "dst"].filter(side => !workspace.materials?.[side] && !hasFrames(workspace, side) && !hasFaces(workspace, side));
  if (missing.length && !readiness.materials && !readiness.faces) {
    return { stage: "material", task: "extract", label: `导入 ${missing.map(side => side.toUpperCase()).join(" / ")} 素材`, target: "workspace" };
  }
  const setup = environment.toolsReady === false
    ? { stage: "material", task: "extract", label: "检查工具资源与运行环境", target: "settings" }
    : null;
  const frameSide = ["src", "dst"].find(side => !hasFaces(workspace, side) && !hasFrames(workspace, side));
  if (!readiness.faces && !readiness.frames && frameSide) {
    return setup ?? { stage: "frames", task: "extract", label: `提取 ${frameSide.toUpperCase()} 视频帧`, commandId: `${frameSide}.extract_frames` };
  }
  if (!readiness.faces && !(hasFaces(workspace, "src") && hasFaces(workspace, "dst"))) {
    const side = hasFaces(workspace, "src") ? "dst" : "src";
    return setup ?? { stage: "faces", task: side, label: `提取 ${side.toUpperCase()} aligned 人脸`, commandId: `${side}.extract_faces` };
  }
  const training = () => setup ?? (environment.trainingReady === false
    ? { stage: "train", task: "me", label: "检查 GPU 训练条件", target: "settings" }
    : navigation.family === "TAE" ? { stage: "train", task: "me", label: "配置 TAEQI2.1 并检查训练条件", commandId: "train.tae" }
    : { stage: "train", task: "me", label: "配置 ME 并检查训练条件", commandId: "train.me" });
  if (!workspace.roles?.src?.current || !workspace.roles?.dst?.current) return { stage: "clean", task: "sort", label: "选择人物", target: "roles" };
  return training();
}
