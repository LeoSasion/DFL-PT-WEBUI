import { readdirSync } from "node:fs";
import { sha256File } from "./hash-file.mjs";
import { lstat, readdir, readFile, realpath, stat } from "node:fs/promises";
import { runHelperProcess } from "./helper-process.mjs";
import path from "node:path";
import { buildDflEnvironment } from "./environment.mjs";
import { summarizeXSegLabels } from "./asset-manager.mjs";
import { PATHS, assertWithin, pathExists } from "./paths.mjs";
import { createTrainingModelKey } from "./training-evaluation-manager.mjs";
import { getGpuTelemetry } from "./telemetry.mjs";
import { RestorationManager } from "./restoration-manager.mjs";
import { bestFacesetManager } from "./best-faceset-manager.mjs";
import { mergePreviewDirectory, assertMergePreviewLocation, inspectMergePreview } from "./merge-preview-manager.mjs";
import { ME_CONFIG_PARAMETERS, ME_DEFAULT_CONFIG, configFromParameters, validateMeConfig } from "../shared/me-training-options.mjs";
import { TAE_CONFIG_PARAMETERS, TAE_DEFAULT_CONFIG, configFromTaeParameters, validateTaeConfig } from "../shared/tae-training-options.mjs";
import { verifyTaeDependencies } from "./tae-dependencies.mjs";
import { verifyExtremeExport, verifyDfmReceipt } from "./dfm-export.mjs";

const GPU_PARAMETERS = [
  {
    id: "gpuIndexes",
    label: "GPU 索引",
    type: "text",
    default: "",
    placeholder: "留空自动选择，例如 0 或 0,1",
    help: "仅接受逗号分隔的数字；留空时交给 DFL 自动选择。",
    format: "gpu-indexes",
    advanced: true,
  },
  {
    id: "cpuOnly",
    label: "仅使用 CPU",
    type: "boolean",
    default: false,
    help: "调试兼容性时使用；速度通常明显更慢。",
    advanced: true,
  },
];

const FRAME_PARAMETERS = [
  {
    id: "outputExt",
    label: "帧图片格式",
    type: "select",
    default: "png",
    options: [
      { value: "png", label: "PNG（推荐）" },
      { value: "jpg", label: "JPG（更省空间）" },
    ],
  },
  {
    id: "fps",
    label: "每秒提取帧数",
    type: "number",
    default: 0,
    min: 0,
    max: 240,
    integer: true,
    help: "0 表示沿用原视频完整帧率。",
  },
];

const FACE_PARAMETERS = [
  {
    id: "detector",
    label: "检测器",
    type: "select",
    default: "yolo26s-face",
    options: [
      { value: "s3fd", label: "S3FD（当前兼容基线）" },
      { value: "yolo11m-face", label: "YOLO11m-face（H3CE 对照基线）" },
      { value: "yolo12l-face", label: "YOLO12l-face（质量候选）" },
      { value: "yolo26s-face", label: "YOLO26s-face（推荐）" },
      { value: "manual", label: "手动" },
    ],
    help: "新提取推荐 YOLO26s，已通过固定难例与 Astra 视觉复核；S3FD 可用于旧流程兼容。缺少本地权重时会阻止启动。",
  },
  {
    id: "landmarkModel", label: "关键点方案", type: "select", default: "tufa",
    options: [{ value: "tufa", label: "TUFA（推荐）" }, { value: "fan", label: "FAN（旧流程兼容）" }],
    help: "普通人脸使用原生 TUFA68 对齐，同时保留 TUFA98 眼嘴审核；HEAD 使用真实 FAN3D 对齐与 TUFA98 审核。已有 aligned 不会被自动改写。",
  },
  {
    id: "faceType",
    label: "人脸类型",
    type: "select",
    default: "whole_face",
    options: [
      { value: "whole_face", label: "whole_face" },
      { value: "full_face", label: "full_face" },
      { value: "half_face", label: "half_face" },
      { value: "head", label: "head" },
      { value: "mark_only", label: "mark_only" },
    ],
  },
  {
    id: "imageSize",
    label: "人脸图片尺寸",
    type: "select",
    default: 512,
    options: [
      { value: 128, label: "128 px（快速测试）" },
      { value: 256, label: "256 px" },
      { value: 512, label: "512 px（推荐）" },
      { value: 768, label: "768 px" },
      { value: 1024, label: "1024 px" },
    ],
  },
  {
    id: "maxFaces",
    label: "每帧最大人脸数",
    type: "number",
    default: 1,
    min: 1,
    max: 32,
    integer: true,
  },
  {
    id: "jpegQuality",
    label: "JPEG 质量",
    type: "number",
    default: 100,
    min: 50,
    max: 100,
    integer: true,
    advanced: true,
  },
  ...GPU_PARAMETERS,
];

const FRAME_FACE_PARAMETERS = [
  ...FACE_PARAMETERS,
  {
    id: "outputDebug", label: "写入调试图片", type: "boolean", default: false, advanced: true,
    help: "将人脸框和关键点图片写入 aligned_debug。关闭时保留已有调试图片。",
  },
];

async function verifyDebugDirectory(side, context) {
  if (context.launchMode !== "guided" || !context.parameters?.outputDebug) return;
  const directory = path.join(PATHS.workspaceRoot, `data_${side}`, "aligned_debug");
  try {
    if ((await lstat(directory)).isDirectory() && !(await readdir(directory)).length) return;
  } catch (error) {
    if (error.code === "ENOENT") return;
    throw error;
  }
  throw new CommandValidationError("请先移走已有的 aligned_debug 目录，或关闭写入调试图片。", "DEBUG_DIRECTORY_OCCUPIED");
}

async function verifyLandmarkSelection(context = {}) {
  if (context.parameters?.landmarkModel !== "tufa") return;
  try {
    const { code, stdout, stderr } = await runHelperProcess(PATHS.python, [
      path.join(PATHS.internalRoot, "DeepFaceLab", "facelib", "LandmarkCandidates.py"),
      "--verify-assets", "--model", "tufa", "--face-type", context.parameters.faceType ?? "whole_face",
    ], { cwd: PATHS.repositoryRoot, env: buildDflEnvironment("current"), timeoutMs: 60_000, maxBytes: 256 * 1024, label: "关键点资产校验" });
    if (code !== 0) throw new Error(stderr);
    if (JSON.parse(stdout.trim()).ok !== true) throw new Error("资产验证未通过");
  } catch (error) {
    throw new CommandValidationError("TUFA 关键点资产或依赖未通过校验；请先准备官方本地资产，或明确选择 FAN 兼容方案。", "VISION_LANDMARK_ASSET_INVALID", { reason: String(error.stderr ?? error.message).slice(0, 600) });
  }
}

async function verifyDetectorSelection(context = {}) {
  const id = context.parameters?.detector;
  if (!id || ["s3fd", "manual"].includes(id)) return;
  const catalog = JSON.parse(await readFile(path.join(PATHS.repositoryRoot, "tools", "vision-model-candidates.json"), "utf8"));
  const expected = catalog.detectorAssets.find(asset => asset.id === id);
  const research = path.join(PATHS.repositoryRoot, "workspace", ".vision-models");
  const installed = path.join(PATHS.internalRoot, "vision_models", "production", id);
  const directory = await pathExists(installed) ? installed : research;
  if (directory === installed) {
    const info = await lstat(directory);
    if (!info.isDirectory() || info.isSymbolicLink()) throw new CommandValidationError("已安装视觉资产目录无效", "VISION_ASSET_INVALID");
  }
  let manifest;
  try { manifest = JSON.parse(await readFile(path.join(directory, ...(directory === installed ? ["assets.json"] : ["detectors", "assets.json"])), "utf8")); }
  catch { throw new CommandValidationError("检测器资源未准备；请使用项目安装器导入已校验的视觉资源包。", "VISION_ASSET_MISSING"); }
  const matches = manifest.models?.filter(item => item.id === id) ?? [];
  if (manifest.schemaVersion !== 1 || !expected || matches.length !== 1)
    throw new CommandValidationError("检测器候选没有唯一的有效资产记录", "VISION_ASSET_MISSING");
  const asset = matches[0];
  if (["sha256", "sizeBytes", "runtime", "task", "scale", "architecture", "family"].some(key => asset[key] !== expected[key]) || typeof asset.path !== "string")
    throw new CommandValidationError("检测器资产协议与固定来源不符", "VISION_ASSET_INVALID");
  const target = assertWithin(directory, path.resolve(directory, asset.path));
  const resolved = await realpath(target);
  assertWithin(directory, resolved);
  const info = await stat(resolved);
  if (!info.isFile() || info.size !== expected.sizeBytes)
    throw new CommandValidationError("检测器权重与固定来源大小不符", "VISION_ASSET_INVALID");
  if (await sha256File(resolved) !== expected.sha256)
    throw new CommandValidationError("检测器权重与固定来源散列不符", "VISION_ASSET_INVALID");
}

async function verifyFaceEnhancement(modelId) {
  if (!["mambairv2", "realesrgan-x4plus"].includes(modelId)) throw new CommandValidationError("请选择 MambaIRv2 或 Real-ESRGAN", "PARAMETER_INVALID");
  const script = "import sys,json;sys.path.insert(0,sys.argv[1]);from facelib.FaceEnhancement import validate_enhancement_assets;print(json.dumps(validate_enhancement_assets(sys.argv[2])))";
  const result = await runHelperProcess(PATHS.python, ["-c", script, PATHS.dflRoot, modelId], {
    cwd: PATHS.repositoryRoot, env: buildDflEnvironment("current"), timeoutMs: 60_000, maxBytes: 256 * 1024, label: "人脸修复资源校验",
  });
  if (result.code !== 0) throw new CommandValidationError("人脸修复资源或可选依赖尚未准备，请在安装器中导入修复资源与依赖", "FACE_ENHANCEMENT_UNAVAILABLE", { reason: result.stderr.slice(-600) });
  return JSON.parse(result.stdout);
}

const SORT_PARAMETERS = [
  {
    id: "method",
    label: "旧批次排序方式",
    type: "select",
    default: "quality-coverage",
    options: [
      { value: "quality-coverage", label: "批次质量分项与姿态 / 眼口排序（最多 500 张）" },
      { value: "final-fast", label: "姿态覆盖 + 源框尺寸代理（非清晰度评分）" },
      { value: "final", label: "姿态覆盖 + CPBD 清晰度" },
      { value: "origname", label: "origname（恢复原顺序）" },
      { value: "blur", label: "blur" },
      { value: "motion-blur", label: "motion-blur" },
      { value: "face-yaw", label: "face-yaw" },
      { value: "face-pitch", label: "face-pitch" },
      { value: "face-source-rect-size", label: "face-source-rect-size" },
      { value: "hist", label: "hist" },
      { value: "hist-dissim", label: "hist-dissim" },
      { value: "brightness", label: "brightness" },
      { value: "hue", label: "hue" },
      { value: "black", label: "black" },
      { value: "oneface", label: "oneface" },
      { value: "absdiff", label: "absdiff" },
    ],
  },
  { id: "dryRun", label: "仅预览排序计划", type: "boolean", default: false, help: "预览源/目标与归档清单，素材保留。" },
  { id: "targetCount", label: "批次质量排序保留上限", type: "number", default: 2000, min: 1, max: 500000, integer: true, help: "仅作用于当前批次；超过本批数量时全部保留。选择代表性训练集请使用「质量方案 → 最佳训练人脸」。原件与历史排序恢复记录保留。" },
  { id: "offset", label: "质量排序批次起点（从 0 开始）", type: "number", default: 0, min: 0, max: 500000, integer: true, help: "仅用于批次质量排序；范围外保留原名与原字节。" },
  { id: "limit", label: "本批质量排序数量", type: "number", default: 500, min: 1, max: 500, integer: true, help: "本轮最多 500 张，范围与全部分项写入回执；完整训练集选择使用最佳训练人脸。" },
];

const TRAIN_PARAMETERS = [
  {
    id: "targetIterations",
    label: "进度估算目标",
    type: "number",
    default: 100000,
    min: 1,
    max: 100000000,
    integer: true,
    help: "仅估算进度和剩余时间；达到后仍会继续训练，需要手动安全停止。",
  },
  {
    id: "forceModelName",
    label: "指定模型名称",
    type: "text",
    default: "",
    placeholder: "留空时由 DFL 询问或选择",
    format: "model-name",
    advanced: true,
  },
  {
    id: "silentStart",
    label: "静默继续最近模型",
    type: "boolean",
    default: false,
    help: "自动选择最佳 GPU 和最近使用的模型。",
  },
  ...GPU_PARAMETERS,
];

const ME_TRAIN_PARAMETERS = [
  ...ME_CONFIG_PARAMETERS,
  ...TRAIN_PARAMETERS.map(parameter => parameter.id === "forceModelName"
    ? { ...parameter, group: "workflow", placeholder: "输入新模型名称或选择已保存模型" }
    : parameter.id === "silentStart"
      ? { ...parameter, group: "workflow", label: "继续所选模型", help: "仅继续明确选择的 ME PyTorch 检查点。" }
      : parameter.id === "gpuIndexes"
        ? { ...parameter, group: "workflow", label: "GPU 索引", help: "支持单卡或多卡，例如 0 或 0,1；batch 必须至少为 GPU 数量。" }
        : parameter.id === "targetIterations"
          ? { ...parameter, group: "workflow", label: "目标迭代", help: "总迭代目标；仅在启用自动停止时作为停止上限。" }
        : { ...parameter, group: "workflow" }),
  { id: "allowConfigChange", label: "允许续训配置变更", group: "workflow", type: "boolean", default: false,
    help: "确认后应用配置差异；网络结构始终不可更改。" },
  { id: "resetOptimizer", label: "重置优化器", group: "workflow", type: "boolean", default: false,
    help: "丢弃优化器历史；保留网络及兼容的判别器权重。" },
  { id: "resetDataState", label: "重置采样状态", group: "workflow", type: "boolean", default: false,
    help: "更换人脸集或预训练阶段时使用；同时清空困难样本回放。" },
  { id: "initializeFrom", label: "从现有模型初始化", group: "workflow", type: "text", default: "", format: "model-name",
    help: "新模型仅复制当前项目所选模型的网络权重，迭代和优化器重新开始。" },
  { id: "pretrainingDataDir", label: "预训练人脸集", group: "workflow", type: "text", default: "", maxLength: 1024, format: "workspace-path",
    placeholder: "例如 pretrain/aligned 或 pretrain/faceset.pak", help: "当前项目 workspace 内的文件夹、PAK 或 ZIP。" },
  { id: "srcFaceset", label: "SRC 人脸集", group: "workflow", type: "text", default: "data_src/aligned", maxLength: 1024, format: "workspace-path" },
  { id: "dstFaceset", label: "DST 人脸集", group: "workflow", type: "text", default: "data_dst/aligned", maxLength: 1024, format: "workspace-path" },
  { id: "evaluationSrcFaceset", label: "独立评测 SRC 人脸集", group: "workflow", type: "text", default: "", maxLength: 1024, format: "workspace-path",
    placeholder: "例如 holdout/src 或 holdout/src.pak", help: "可选；与评测 DST 一起填写。仅用于质量诊断快照，不参与训练。" },
  { id: "evaluationDstFaceset", label: "独立评测 DST 人脸集", group: "workflow", type: "text", default: "", maxLength: 1024, format: "workspace-path",
    placeholder: "例如 holdout/dst 或 holdout/dst.zip", help: "留空时默认从训练人脸集抽取固定样本；使用独立评测集时请确保样本不重叠。" },
  { id: "stopAtTarget", label: "达到目标后自动保存并停止", group: "workflow", type: "boolean", default: false,
    help: "关闭时目标迭代仅用于进度估算；开启时作为总迭代上限。" },
  { id: "debugSamples", label: "仅检查采样", group: "workflow", type: "boolean", default: false,
    help: "输出增强与遮罩图，不执行训练，也不覆盖检查点。" },
];

const ME_IMPORT_PARAMETERS = [
  { id: "forceModelName", label: "新模型名称", group: "workflow", type: "text", default: "", format: "model-name" },
  { id: "sourceDirectory", label: "旧 TF 模型目录", group: "workflow", type: "text", default: "", maxLength: 1024, format: "local-path",
    help: "填写本机已有目录的绝对路径；仅读取旧模型网络权重。" },
  { id: "legacyModelName", label: "旧模型文件前缀", group: "workflow", type: "text", default: "", format: "model-name",
    placeholder: "例如 actor_ME", help: "需与 actor_ME_encoder.npy 等文件的前缀完全一致。" },
  ...ME_CONFIG_PARAMETERS.filter(parameter => parameter.structural || parameter.configKey === "batch_size"),
];

const TAE_VAE_PARAMETER = { id: "vae_weights", label: "TAEQI2.1 基础 权重", group: "workflow", type: "text",
  default: "", maxLength: 2048, format: "local-path", placeholder: "本机 .safetensors 的绝对路径",
  help: "留空使用本机随附权重；续训沿用检查点路径。文件须匹配已验证的 TAEQI2.1 版本。" };
const TAE_TRAIN_PARAMETERS = [
  ...TAE_CONFIG_PARAMETERS,
  { id: "pretraining", label: "通用底模预训练", group: "workflow", type: "boolean", default: false,
    help: "从一个素材池为两路独立采样，自动留出验证样本；继续训练时保留此模式。" },
  ...ME_TRAIN_PARAMETERS.filter(item => ["forceModelName", "silentStart", "srcFaceset", "dstFaceset",
    "pretrainingDataDir", "gpuIndexes", "cpuOnly", "resetDataState", "stopAtTarget", "targetIterations"].includes(item.id)).map(item => ({
      ...item, ...(item.id === "silentStart" ? { help: "仅继续明确选择的 TAE 检查点，保持已保存配置。" } : {}),
      ...(item.id === "gpuIndexes" ? { help: "TAE 当前支持单张 CUDA GPU；CPU 模式使用 FP32，耗时和内存较高。" } : {}),
    })),
  TAE_VAE_PARAMETER,
  { id: "maxMinutes", label: "本次训练时限（分钟）", group: "workflow", type: "number", default: 60,
    min: .01, max: 1440, help: "数据检查完成后开始计时；到达时限后在当前更新结束时保存停止。" },
  { id: "stopAtUtc", label: "固定截止时间（可选，含时区）", group: "workflow", type: "text", default: "",
    help: "续训可沿用原截止时间，素材检查也计入剩余时间；格式示例：2026-10-17T07:47:50+08:00。到时保存停止，与分钟时限取较早者。" },
];

const TAE_VAE_SHA256 = "6578b31cc5e336233a2c842eba61b56425bbcac97c7088705f7c7db93291887e";
async function requireTaeWeights(value) {
  const selected = value || process.env.TAE_VAE_WEIGHTS || PATHS.taeWeights;
  if (typeof selected !== "string" || !path.isAbsolute(selected) || !/\.safetensors$/i.test(selected)) {
    throw new CommandValidationError("请选择本机 TAEQI2.1 .safetensors 权重的绝对路径", "TAE_VAE_MISSING");
  }
  const file = path.resolve(selected);
  await requireFile(file, "TAEQI2.1 基础 权重不存在", "TAE_VAE_MISSING");
  if (!(await stat(file)).size) throw new CommandValidationError("TAEQI2.1 基础 权重为空", "TAE_VAE_INVALID");
  // The Python loader verifies the pinned digest before constructing TAE. Avoid
  // hashing the asset repeatedly during read-only form preflight.
  return file;
}

async function requireTaeRuntime() {
  try { await verifyTaeDependencies(); }
  catch (error) { throw new CommandValidationError(error.message, error.code); }
}

async function requireTaeCheckpoint(name) {
  const directory = meModelDirectory(name);
  const checkpoint = path.join(directory, "tae.pt");
  await requireFile(checkpoint, "所选 TAE 检查点不存在", "MODEL_MISSING");
  if (!(await stat(checkpoint)).size) throw new CommandValidationError("所选 TAE 检查点为空", "MODEL_INVALID");
  let metadata;
  try {
    const file = path.join(directory, "metadata.json");
    if ((await stat(file)).size > 65536) throw new Error("metadata too large");
    metadata = JSON.parse(await readFile(file, "utf8"));
    if (metadata.format !== "tae-liae-pytorch" || metadata.version !== 1 || !["TAE"].includes(metadata.model_class)
      || metadata.name !== name || metadata.checkpoint !== "tae.pt"
      || !Number.isInteger(metadata.iteration) || metadata.iteration < 0 || metadata.vae_sha256 !== TAE_VAE_SHA256) throw new Error("metadata mismatch");
    metadata.config = validateTaeConfig(metadata.config);
    metadata.training_mode ??= "identity";
    if (!["identity", "pretraining"].includes(metadata.training_mode)) throw new Error("invalid training mode");
  } catch {
    throw new CommandValidationError("所选模型不是有效的 TAE 检查点", "MODEL_INVALID");
  }
  return metadata;
}

async function inspectTaeTrainingIntent(context) {
  if (context.launchMode !== "guided") throw new CommandValidationError("TAE 训练需要使用任务向导", "PARAMETER_INVALID");
  const parameters = context.parameters;
  const directory = meModelDirectory(parameters.forceModelName);
  const metadata = parameters.silentStart ? await requireTaeCheckpoint(parameters.forceModelName) : null;
  if (!metadata) {
    const names = await readdir(path.dirname(directory)).catch(error => { if (error.code === "ENOENT") return []; throw error; });
    if (names.some(name => name.toLocaleLowerCase("en-US") === parameters.forceModelName.toLocaleLowerCase("en-US"))) {
      throw new CommandValidationError("模型名称已存在，请选择继续所选模型或使用新名称", "MODEL_EXISTS");
    }
  }
  const explicit = context.requestedParameterIds ? Object.fromEntries(context.requestedParameterIds.map(id => [id, parameters[id]])) : parameters;
  const pretraining = Object.hasOwn(explicit, "pretraining") ? parameters.pretraining : metadata?.training_mode === "pretraining";
  if (metadata && (pretraining ? "pretraining" : "identity") !== metadata.training_mode) {
    throw new CommandValidationError("继续训练须保留模型的普通训练／通用预训练模式", "MODEL_CONFIG_INCOMPATIBLE");
  }
  const config = configFromTaeParameters(explicit, metadata?.config ?? TAE_DEFAULT_CONFIG);
  try { validateTaeConfig(config); } catch (error) { throw new CommandValidationError(error.message, "PARAMETER_INVALID"); }
  const changes = metadata ? Object.keys(config).filter(key => config[key] !== metadata.config[key]) : [];
  const incompatible = changes.filter(key => !["decoder_mode", "decoder_lr_multiplier", "precision", "batch_size", "ct_mode", "training_mask_mode", "random_warp", "learning_rate", "eyes_mouth_weight"].includes(key));
  if (incompatible.length) throw new CommandValidationError(`TAE 续训须保持检查点配置：${incompatible.join(", ")}`, "MODEL_CONFIG_INCOMPATIBLE");
  if (parameters.stopAtUtc && (!/(Z|[+-]\d{2}:\d{2})$/.test(parameters.stopAtUtc)
    || !Number.isFinite(Date.parse(parameters.stopAtUtc)) || Date.parse(parameters.stopAtUtc) <= Date.now())) {
    throw new CommandValidationError("固定截止时间须为含时区的未来 ISO 时间", "PARAMETER_INVALID");
  }
  if (parameters.gpuIndexes?.includes(",")) throw new CommandValidationError("TAE 当前只支持一张 CUDA GPU", "PARAMETER_INVALID");
  const vae_weights = await requireTaeWeights(parameters.vae_weights || metadata?.vae_weights);
  return { config, changes, newOptimizationStage: changes.length > 0, resumed: Boolean(metadata), vae_weights,
    pretraining, pretrainingDataDir: parameters.pretrainingDataDir || metadata?.pretraining_data || "" };
}

function meModelDirectory(name) {
  if (typeof name !== "string" || !name || name.length > 64 || name.trim() !== name
      || /[/\\:*?"<>|\u0000-\u001f]/.test(name) || /[. ]$/.test(name)
      || /^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)/i.test(name)) {
    throw new CommandValidationError("请选择 ME 模型或输入有效的新模型名称", "PARAMETER_INVALID");
  }
  return assertWithin(path.join(PATHS.workspaceRoot, "model"), path.join(PATHS.workspaceRoot, "model", name), "ME 模型目录");
}

async function requireMeCheckpoint(name) {
  const directory = meModelDirectory(name);
  await requireFile(path.join(directory, "me.pt"), "所选 ME 检查点不存在，请重新选择模型", "MODEL_MISSING");
  if (!(await stat(path.join(directory, "me.pt"))).size) throw new CommandValidationError("所选 ME 检查点为空", "MODEL_INVALID");
  let metadata;
  try {
    const file = path.join(directory, "metadata.json");
    if ((await stat(file)).size > 65536) throw new Error("metadata too large");
    metadata = JSON.parse(await readFile(file, "utf8"));
  } catch {
    throw new CommandValidationError("所选 ME 模型元数据不可读取", "MODEL_INVALID");
  }
  if (metadata.format !== "me-pytorch" || metadata.version !== 1 || metadata.model_class !== "ME"
      || metadata.name !== name || metadata.checkpoint !== "me.pt") {
    throw new CommandValidationError("所选模型不是受支持的 ME PyTorch 检查点", "MODEL_INVALID");
  }
  return metadata;
}

async function isMeDebugDirectory(directory) {
  const entries = await readdir(directory, { withFileTypes: true }).catch(() => []);
  if (entries.length !== 2 || entries.some(entry => !entry.isFile() || !["debug-src.png", "debug-dst.png"].includes(entry.name))) return false;
  return (await Promise.all(entries.map(entry => stat(path.join(directory, entry.name))))).every(info => info.size > 0);
}

async function inspectMeTrainingIntent(context) {
  const parameters = context.parameters ?? {};
  if (context.launchMode !== "guided") {
    throw new CommandValidationError("ME PyTorch 训练需要在任务向导中明确选择模型与设备", "PARAMETER_INVALID");
  }
  const directory = meModelDirectory(parameters.forceModelName);
  const metadata = parameters.silentStart ? await requireMeCheckpoint(parameters.forceModelName) : null;
  if (!metadata && await pathExists(directory) && !(await isMeDebugDirectory(directory))) {
    throw new CommandValidationError("模型目录已存在，请选择继续所选模型或使用新名称", "MODEL_EXISTS");
  }
  if (parameters.silentStart && parameters.initializeFrom) {
    throw new CommandValidationError("续训不能同时从另一模型初始化", "PARAMETER_INVALID");
  }
  const initial = parameters.initializeFrom ? await requireMeCheckpoint(parameters.initializeFrom) : null;
  const base = { ...ME_DEFAULT_CONFIG, ...(metadata?.config ?? initial?.config ?? {}), ...(initial ? { pretrain: false } : {}) };
  const explicit = context.requestedParameterIds
    ? Object.fromEntries(context.requestedParameterIds.map(id => [id, parameters[id]])) : parameters;
  const config = configFromParameters(explicit, base);
  try { validateMeConfig(config); } catch (error) {
    throw new CommandValidationError(error.message, "PARAMETER_INVALID");
  }
  const changes = metadata ? ME_CONFIG_PARAMETERS.filter(item => base[item.configKey] !== config[item.configKey])
    .map(item => ({ field: item.configKey, previous: base[item.configKey], next: config[item.configKey] })) : [];
  const structural = changes.filter(change => ME_CONFIG_PARAMETERS.find(item => item.configKey === change.field)?.structural);
  if (structural.length) {
    throw new CommandValidationError(`续训不能修改网络结构：${structural.map(item => item.field).join(", ")}`, "MODEL_CONFIG_INCOMPATIBLE", { changes: structural });
  }
  if (changes.length && !parameters.allowConfigChange) {
    throw new CommandValidationError(`续训配置已改变，请启用允许配置变更：${changes.map(item => item.field).join(", ")}`, "MODEL_CONFIG_CHANGE_REQUIRED", { changes });
  }
  if (changes.some(change => change.field === "adabelief") && !parameters.resetOptimizer) {
    throw new CommandValidationError("切换 AdaBelief/RMSprop 需要重置优化器", "OPTIMIZER_RESET_REQUIRED");
  }
  if (changes.some(change => ["gan_dims", "gan_patch_size"].includes(change.field)) && !base.pretrain && !config.pretrain
      && base.gan_power > 0 && config.gan_power > 0 && !parameters.resetOptimizer) {
    throw new CommandValidationError("改变已训练的 GAN 网络尺寸需要重置优化器", "OPTIMIZER_RESET_REQUIRED");
  }
  if (changes.some(change => change.field === "pretrain") && !parameters.resetDataState) {
    throw new CommandValidationError("切换预训练阶段需要重置采样状态", "DATA_RESET_REQUIRED");
  }
  if (parameters.cpuOnly && (config.use_fp16 || config.use_bf16)) throw new CommandValidationError("FP16 / BF16 混合精度训练需要 CUDA，请关闭仅使用 CPU 或混合精度", "PARAMETER_INVALID");
  const indexes = parameters.gpuIndexes ? parameters.gpuIndexes.split(",").map(Number) : [];
  if (new Set(indexes).size !== indexes.length) throw new CommandValidationError("GPU 索引不能重复", "PARAMETER_INVALID");
  if (!parameters.cpuOnly && indexes.length > config.batch_size) throw new CommandValidationError("Batch size 必须至少为 GPU 数量", "PARAMETER_INVALID");
  let initializeFrom = null;
  if (initial) {
    const initialConfig = { ...ME_DEFAULT_CONFIG, ...initial.config };
    const mismatches = ME_CONFIG_PARAMETERS.filter(item => item.structural && initialConfig[item.configKey] !== config[item.configKey]);
    if (mismatches.length) throw new CommandValidationError(`初始化模型网络结构不匹配：${mismatches.map(item => item.configKey).join(", ")}`, "MODEL_CONFIG_INCOMPATIBLE");
    initializeFrom = meModelDirectory(parameters.initializeFrom);
  }
  return { config, changes, initializeFrom, resumed: Boolean(metadata) };
}

function resolveWorkspacePath(value, label) {
  if (typeof value !== "string" || !value.trim() || /[\u0000-\u001f]/.test(value)) {
    throw new CommandValidationError(`${label}路径不能为空或包含控制字符`, "PARAMETER_INVALID");
  }
  try { return assertWithin(PATHS.workspaceRoot, path.resolve(PATHS.workspaceRoot, value), label); }
  catch { throw new CommandValidationError(`${label}必须位于当前项目 workspace 内`, "PARAMETER_INVALID"); }
}

async function requireMeFaceset(value, label) {
  const target = resolveWorkspacePath(value, label);
  await bestFacesetManager.requireSelected(target);
  if (!(await pathExists(target))) throw new CommandValidationError(`${label}不存在`, "INPUT_MISSING", { path: target });
  try { assertWithin(await realpath(PATHS.workspaceRoot), await realpath(target), label); }
  catch { throw new CommandValidationError(`${label}链接指向当前项目 workspace 外`, "PARAMETER_INVALID"); }
  const info = await stat(target);
  if (info.isFile()) {
    if (!/\.(pak|zip)$/i.test(target) || !info.size) throw new CommandValidationError(`${label}必须是非空 PAK 或 ZIP`, "INPUT_EMPTY");
    return { path: target, packed: true };
  }
  if (!info.isDirectory()) throw new CommandValidationError(`${label}必须是文件夹、PAK 或 ZIP`, "INPUT_MISSING");
  for (const name of ["faceset.pak", "faceset.zip"]) {
    const file = path.join(target, name);
    if (await pathExists(file)) {
      try { assertWithin(await realpath(PATHS.workspaceRoot), await realpath(file), label); }
      catch { throw new CommandValidationError(`${label}打包文件链接指向当前项目 workspace 外`, "PARAMETER_INVALID"); }
      const archiveInfo = await stat(file);
      if (!archiveInfo.isFile() || !archiveInfo.size) throw new CommandValidationError(`${label}打包文件为空或无效`, "INPUT_EMPTY");
      return { path: target, packed: true };
    }
  }
  const folders = [target];
  let images = false;
  while (folders.length) {
    const folder = folders.pop();
    for (const entry of await readdir(folder, { withFileTypes: true })) {
      if (entry.isSymbolicLink()) throw new CommandValidationError(`${label}不能包含链接；请选择 workspace 内实际人脸集`, "PARAMETER_INVALID");
      if (entry.isDirectory()) folders.push(path.join(folder, entry.name));
      if (!images && entry.isFile() && /\.(jpg|jpeg)$/i.test(entry.name) && (await stat(path.join(folder, entry.name))).size) images = true;
    }
  }
  if (!images) throw new CommandValidationError(`${label}没有非空 aligned JPG 或 faceset.pak/zip`, "INPUT_EMPTY");
  return { path: target, packed: false };
}

async function inspectTrainingResources(parameters = {}) {
  if (parameters.cpuOnly) {
    return {
      available: true,
      mode: "cpu",
      severity: "warning",
      summary: "CPU 模式可用于兼容性验证，但不适合长时间训练",
      recommendation: { resolution: 128, batchSize: 2 },
    };
  }
  const telemetry = await getGpuTelemetry().catch(() => null);
  if (!telemetry?.available || !telemetry.gpus?.length) {
    return {
      available: false,
      mode: "gpu",
      severity: "warning",
      summary: telemetry?.error ?? "无法读取 GPU 显存，请在终端确认训练配置",
      recommendation: { resolution: 128, batchSize: 2 },
    };
  }
  const requested = String(parameters.gpuIndexes ?? "")
    .split(",")
    .map((value) => Number.parseInt(value.trim(), 10))
    .filter(Number.isInteger);
  const candidates = requested.length
    ? telemetry.gpus.filter((gpu) => requested.includes(gpu.index))
    : telemetry.gpus;
  const gpu = [...(candidates.length ? candidates : telemetry.gpus)]
    .sort((left, right) => (right.memoryTotalMiB ?? 0) - (left.memoryTotalMiB ?? 0))[0];
  const totalGiB = Math.max(0, Number(gpu.memoryTotalMiB ?? 0) / 1024);
  const freeGiB = Math.max(0, Number(gpu.memoryTotalMiB ?? 0) - Number(gpu.memoryUsedMiB ?? 0)) / 1024;
  const recommendation = totalGiB < 6
    ? { resolution: 128, batchSize: 2 }
    : totalGiB < 8
      ? { resolution: 160, batchSize: 4 }
      : totalGiB < 12
        ? { resolution: 192, batchSize: 4 }
        : totalGiB < 16
          ? { resolution: 256, batchSize: 4 }
          : { resolution: 320, batchSize: 6 };
  return {
    available: true,
    mode: "gpu",
    severity: freeGiB < 2 ? "warning" : "info",
    summary: freeGiB < 2
      ? "当前空闲显存偏低，建议关闭占用 GPU 的程序后再启动"
      : "建议值是安全起点，最终配置仍以 DFL 实际显存占用为准",
    gpu: {
      index: gpu.index,
      name: gpu.name,
      totalGiB: Number(totalGiB.toFixed(1)),
      freeGiB: Number(freeGiB.toFixed(1)),
    },
    recommendation,
  };
}

const MERGE_PARAMETERS = [
  { id: "dstFaceset", label: "DST 人脸集", type: "text", default: "data_dst/aligned", maxLength: 1024, format: "workspace-path",
    help: "选择与本次合成匹配的 aligned 文件夹，也可使用已复核的修复或遮罩副本。" },
  {
    id: "forceModelName",
    label: "指定模型名称",
    type: "text",
    default: "",
    placeholder: "留空时在终端选择",
    format: "model-name",
  },
  {
    id: "mode",
    label: "合成模式",
    type: "select",
    default: "overlay",
    options: [
      { value: "overlay", label: "overlay（推荐）" },
      { value: "hist-match", label: "hist-match" },
      { value: "seamless", label: "seamless" },
      { value: "seamless-hist-match", label: "seamless-hist-match" },
      { value: "raw-rgb", label: "raw-rgb" },
      { value: "raw-predict", label: "raw-predict" },
      { value: "original", label: "original" },
    ],
  },
  {
    id: "maskMode",
    label: "遮罩模式",
    type: "select",
    default: 4,
    options: [
      { value: 1, label: "dst" },
      { value: 2, label: "learned-prd" },
      { value: 3, label: "learned-dst" },
      { value: 4, label: "learned-prd × learned-dst（推荐）" },
      { value: 5, label: "learned-prd + learned-dst" },
      { value: 6, label: "XSeg-prd" },
      { value: 7, label: "XSeg-dst" },
      { value: 8, label: "XSeg-prd × XSeg-dst" },
      { value: 9, label: "learned × XSeg 组合" },
      { value: 10, label: "已复核 DST 遮罩（要求原帧绑定）" },
      { value: 11, label: "learned-prd × 已复核 DST 遮罩" },
    ],
  },
  {
    id: "workers",
    label: "工作线程",
    type: "number",
    default: 8,
    min: 1,
    max: 128,
    integer: true,
  },
  {
    id: "erodeMask",
    label: "遮罩侵蚀",
    type: "number",
    default: 0,
    min: -400,
    max: 400,
    integer: true,
    advanced: true,
  },
  {
    id: "blurMask",
    label: "遮罩羽化",
    type: "number",
    default: 0,
    min: 0,
    max: 400,
    integer: true,
    advanced: true,
  },
  {
    id: "motionBlur",
    label: "动态模糊",
    type: "number",
    default: 0,
    min: 0,
    max: 100,
    integer: true,
    advanced: true,
  },
  {
    id: "faceScale",
    label: "头像缩放",
    type: "number",
    default: 0,
    min: -50,
    max: 50,
    integer: true,
    advanced: true,
  },
  {
    id: "colorTransfer",
    label: "颜色迁移",
    type: "select",
    default: "robust-lab",
    options: [
      { value: "none", label: "关闭" },
      { value: "rct", label: "rct" },
      { value: "lct", label: "lct" },
      { value: "mkl", label: "mkl" },
      { value: "mkl-m", label: "mkl-m" },
      { value: "idt", label: "idt" },
      { value: "idt-m", label: "idt-m" },
      { value: "sot-m", label: "sot-m" },
      { value: "mix-m", label: "mix-m" },
      { value: "robust-lab", label: "稳健 Lab 前景统计" },
      { value: "lab-quantile", label: "Lab 前景分位数" },
    ],
    advanced: true,
  },
  { id: "randomSeed", label: "颜色随机种子", type: "number", default: 0, min: 0, max: 4294967295, integer: true, advanced: true },
  { id: "geometryMode", label: "中心与尺度稳定", type: "select", default: "off", advanced: true,
    options: [{ value: "off", label: "关闭" }, { value: "bounded-center-scale", label: "有界中心与尺度（保留眼嘴表情）" }] },
  { id: "geometryStrength", label: "稳定强度", type: "number", default: 50, min: 0, max: 100, integer: true, advanced: true },
  { id: "blendMode", label: "边缘融合", type: "select", default: "legacy", advanced: true,
    options: [{ value: "legacy", label: "原有融合" }, { value: "distance", label: "距离场羽化" }, { value: "multiband", label: "多频段融合" }] },
  { id: "blendWidth", label: "边缘宽度（脸尺寸 %）", type: "number", default: 4, min: 0, max: 20, integer: true, advanced: true },
  {
    id: "sharpenMode",
    label: "锐化模式",
    type: "select",
    default: 0,
    options: [
      { value: 0, label: "关闭" },
      { value: 1, label: "box" },
      { value: 2, label: "gaussian" },
    ],
    advanced: true,
  },
  {
    id: "sharpenAmount",
    label: "锐化力度",
    type: "number",
    default: 0,
    min: -100,
    max: 100,
    integer: true,
    advanced: true,
  },
  {
    id: "superResolution",
    label: "超分辨率",
    type: "number",
    default: 0,
    min: 0,
    max: 100,
    integer: true,
    advanced: true,
  },
  { id: "superResolutionModel", label: "预测脸修复模型", type: "select", default: "mambairv2", advanced: true,
    options: [{ value: "mambairv2", label: "MambaIRv2 Large x4" }, { value: "realesrgan-x4plus", label: "Real-ESRGAN x4plus" }],
    help: "仅在超分辨率力度大于零时使用；与源帧修复分别评测。" },
  {
    id: "imageDenoise",
    label: "图片降噪",
    type: "number",
    default: 0,
    min: 0,
    max: 500,
    integer: true,
    advanced: true,
  },
  {
    id: "bicubicDegrade",
    label: "双三次降低",
    type: "number",
    default: 0,
    min: 0,
    max: 100,
    integer: true,
    advanced: true,
  },
  {
    id: "colorDegrade",
    label: "颜色降低",
    type: "number",
    default: 0,
    min: 0,
    max: 100,
    integer: true,
    advanced: true,
  },
  ...GPU_PARAMETERS,
];

const CUT_PARAMETERS = [
  {
    id: "fromTime",
    label: "开始时间",
    type: "text",
    default: "00:00:00.000",
    placeholder: "00:00:00.000",
    format: "time-code",
  },
  {
    id: "toTime",
    label: "结束时间",
    type: "text",
    default: "",
    placeholder: "留空直到视频结尾",
    format: "time-code",
  },
  {
    id: "audioTrackId",
    label: "音轨编号",
    type: "number",
    default: 0,
    min: 0,
    max: 32,
    integer: true,
    advanced: true,
  },
  {
    id: "bitrate",
    label: "视频码率",
    type: "number",
    default: 16,
    min: 1,
    max: 200,
    integer: true,
    suffix: "Mbps",
  },
];

const DENOISE_PARAMETERS = [
  {
    id: "factor",
    label: "降噪强度",
    type: "number",
    default: 5,
    min: 1,
    max: 20,
    integer: true,
  },
];

const PACK_PARAMETERS = [
  {
    id: "archiveType",
    label: "打包格式",
    type: "select",
    default: "pak",
    options: [
      { value: "pak", label: "PAK（DFL 原生）" },
      { value: "zip", label: "ZIP" },
    ],
  },
];

export class CommandValidationError extends Error {
  constructor(message, code = "COMMAND_VALIDATION_FAILED", details) {
    super(message);
    this.name = "CommandValidationError";
    this.code = code;
    this.status = 400;
    this.details = details;
  }
}

function appendValue(args, flag, value) {
  if (value === undefined || value === null || value === "") return;
  args.push(flag, String(value));
}

function appendBoolean(args, flag, value) {
  if (value === true) args.push(flag);
}

function buildMergeEnvironment(profile, context) {
  if (context.launchMode !== "guided") return buildDflEnvironment(profile);
  const parameters = context.parameters;
  return buildDflEnvironment(profile, {
    DFL_WEB_MERGE_CONFIG: JSON.stringify({
      mode: parameters.mode,
      maskMode: parameters.maskMode,
      workers: parameters.workers,
      erodeMask: parameters.erodeMask,
      blurMask: parameters.blurMask,
      motionBlur: parameters.motionBlur,
      faceScale: parameters.faceScale,
      colorTransfer: parameters.colorTransfer,
      randomSeed: parameters.randomSeed,
      geometryMode: parameters.geometryMode,
      geometryStrength: parameters.geometryStrength,
      blendMode: parameters.blendMode,
      blendWidth: parameters.blendWidth,
      sharpenMode: parameters.sharpenMode,
      sharpenAmount: parameters.sharpenAmount,
      superResolution: parameters.superResolution,
      superResolutionModel: parameters.superResolutionModel,
      imageDenoise: parameters.imageDenoise,
      bicubicDegrade: parameters.bicubicDegrade,
      colorDegrade: parameters.colorDegrade,
    }),
  });
}

async function requireMergeXseg(context = {}) {
  // Guided learned/landmark masks never invoke the lazy XSeg predictor.
  if (context.launchMode === "guided" && [1, 2, 3, 4, 5, 10, 11].includes(Number(context.parameters?.maskMode))) return { xsegDirectory: null };
  const directories = [
    path.join(PATHS.workspaceRoot, "xseg_model"),
    path.join(PATHS.internalRoot, "model_generic_xseg"),
  ];
  for (const directory of directories) {
    const checkpoint = path.join(directory, "XSeg_256.pth");
    if (!(await pathExists(checkpoint))) continue;
    const checkpointStat = await stat(checkpoint);
    if (checkpointStat.isFile() && checkpointStat.size > 0) return { xsegDirectory: directory };
  }
  if (context.launchMode !== "guided") return { xsegDirectory: null };
  throw new CommandValidationError(
    "当前遮罩模式需要 XSeg_256.pth 权重；请先训练项目 XSeg，补齐内置权重，或改用 learned-prd × learned-dst（模式 4）等 learned 遮罩",
    "XSEG_MODEL_MISSING",
    { directories, maskMode: context.parameters?.maskMode },
  );
}

export async function requireFile(target, message, code = "INPUT_MISSING") {
  if (!(await pathExists(target)) || !(await stat(target)).isFile()) {
    throw new CommandValidationError(message, code, { path: target });
  }
}

export async function requireDirectoryWithFiles(target, message, code = "INPUT_MISSING") {
  if (!(await pathExists(target)) || !(await stat(target)).isDirectory()) {
    throw new CommandValidationError(message, code, { path: target });
  }
  const entries = await readdir(target);
  if (!entries.some((entry) => !entry.startsWith("."))) {
    throw new CommandValidationError(message, code === "INPUT_MISSING" ? "INPUT_EMPTY" : code, { path: target });
  }
}

async function requireNonEmptyFile(target, message) {
  if (!(await pathExists(target))) {
    throw new CommandValidationError(message, "OUTPUT_MISSING", { path: target });
  }
  const fileStat = await stat(target);
  if (!fileStat.isFile() || fileStat.size === 0) {
    throw new CommandValidationError(message, "OUTPUT_EMPTY", { path: target });
  }
}

async function requireDirectoryMatching(target, pattern, message, code = "INPUT_MISSING") {
  await requireDirectoryWithFiles(target, message, code);
  const entries = await readdir(target);
  if (!entries.some((entry) => pattern.test(entry))) {
    throw new CommandValidationError(message, code, { path: target });
  }
}

export function validateXSegTrainingLabels(srcSummary, dstSummary) {
  const srcCount = Number(srcSummary?.usableLabelCount) || 0;
  const dstCount = Number(dstSummary?.usableLabelCount) || 0;
  if (srcCount + dstCount === 0) {
    throw new CommandValidationError(
      "未检测到可训练的 XSeg 标注。请先在 SRC 或 DST 数据集中打开 XSeg Web 遮罩编辑器，至少保存 1 张多边形标注；也可以使用已写入图片的 XSeg 遮罩。",
      "XSEG_LABELS_MISSING",
      { srcLabelCount: srcCount, dstLabelCount: dstCount },
    );
  }
  return { srcLabelCount: srcCount, dstLabelCount: dstCount };
}

function findWorkspaceVideo(name) {
  const entries = readdirSync(PATHS.workspaceRoot, { withFileTypes: true });
  return entries
    .filter((entry) => entry.isFile() && new RegExp(`^${name}\\.[^.]+$`, "i").test(entry.name))
    .map((entry) => path.join(PATHS.workspaceRoot, entry.name))
    .sort((a, b) => a.localeCompare(b))[0];
}

function datasetDirectory(side) {
  return path.join(PATHS.workspaceRoot, `data_${side}`, "aligned");
}

function buildDatasetUtility({
  id,
  label,
  shortLabel,
  side,
  args,
  parameters = [],
  locks,
  allowEmpty = false,
  validate = null,
  interactive = true,
}) {
  return {
    id,
    label,
    shortLabel,
    description: `${side.toUpperCase()} aligned 的固定白名单工具。`,
    profile: "current",
    category: "dataset",
    stage: "clean",
    side,
    interactive,
    parameters,
    controls: [],
    locks: locks ?? [`workspace:data_${side}_aligned`],
    async preflight(context) {
      await requireFile(PATHS.python, "内置 Python 不存在，请在启动器中修复依赖", "RUNTIME_MISSING");
      await requireFile(PATHS.dflMain, "current DeepFaceLab 入口不存在，请检查项目更新", "PROJECT_INCOMPLETE");
      if (!allowEmpty) await requireDirectoryWithFiles(
        datasetDirectory(side),
        `${side.toUpperCase()} aligned 人脸集不存在或为空`,
      );
      return await validate?.(context);
    },
    build(context) {
      return {
        executable: PATHS.python,
        args: [PATHS.dflMain, ...args(datasetDirectory(side), context.parameters)],
        env: buildDflEnvironment("current"),
      };
    },
    async postflight() {
      await requireDirectoryWithFiles(
        datasetDirectory(side),
        `${side.toUpperCase()} aligned 工具已结束，但数据集为空`,
      );
    },
  };
}

function createDatasetUtilityDefinitions() {
  const result = {};
  for (const side of ["src", "dst"]) {
    const upper = side.toUpperCase();
    const add = (suffix, options) => {
      const id = `${side}.${suffix}`;
      result[id] = buildDatasetUtility({ id, side, ...options });
    };
    add("landmarks_debug", {
      label: `${upper} landmarks 检查图`,
      shortLabel: `${upper} 检查图`,
      args: (directory) => [
        "util", "--input-dir", directory, "--add-landmarks-debug-images",
      ],
    });
    add("faces_resize", {
      label: `调整 ${upper} aligned 尺寸`,
      shortLabel: `${upper} 缩放`,
      args: (directory) => ["facesettool", "resize", "--input-dir", directory],
    });
    add("faces_enhance", {
      label: `高清修复 ${upper} aligned`,
      shortLabel: `${upper} 修复`,
      interactive: false,
      parameters: [
        { id: "enhancementModel", label: "Aligned 修复模型", type: "select", default: "mambairv2", options: [
          { value: "mambairv2", label: "MambaIRv2 Large x4" }, { value: "realesrgan-x4plus", label: "Real-ESRGAN x4plus" }] },
        { id: "offset", label: "批次起点（从 0 开始）", type: "number", default: 0, min: 0, max: 500000, integer: true },
        { id: "limit", label: "本批修复数量", type: "number", default: 500, min: 1, max: 500, integer: true,
          help: "独立完整副本保留全部未选择人脸；增强结果需要复核。" }, ...GPU_PARAMETERS],
      locks: [`workspace:data_${side}_aligned`, "gpu"],
      validate: context => verifyFaceEnhancement(context.parameters.enhancementModel),
      args: (directory, parameters) => {
        const values = ["facesettool", "enhance", "--input-dir", directory];
        appendValue(values, "--force-gpu-idxs", parameters.gpuIndexes);
        appendBoolean(values, "--cpu-only", parameters.cpuOnly);
        appendValue(values, "--enhancement-model", parameters.enhancementModel);
        appendValue(values, "--offset", parameters.offset);
        appendValue(values, "--limit", parameters.limit);
        return values;
      },
    });
    add("faces_pack", {
      label: `打包 ${upper} aligned`,
      shortLabel: `${upper} 打包`,
      parameters: PACK_PARAMETERS,
      args: (directory, parameters) => [
        "util",
        "--input-dir",
        directory,
        "--pack-faceset",
        "--archive-type",
        parameters.archiveType,
      ],
    });
    add("faces_unpack", {
      label: `解包 ${upper} aligned`,
      shortLabel: `${upper} 解包`,
      args: (directory) => ["util", "--input-dir", directory, "--unpack-faceset"],
    });
    add("recover_names", {
      label: `恢复 ${upper} 原始文件名`,
      shortLabel: `${upper} 恢复名`,
      parameters: [{ id: "dryRun", label: "仅预览恢复计划", type: "boolean", default: false }],
      args: (directory, parameters) => [
        "util", "--input-dir", directory, "--recover-original-aligned-filename",
        ...(parameters.dryRun ? ["--dry-run"] : []),
      ],
    });
    add("metadata_save", {
      label: `保存 ${upper} faceset 元数据`,
      shortLabel: `${upper} 元数据保存`,
      args: (directory) => ["util", "--input-dir", directory, "--save-faceset-metadata"],
    });
    add("metadata_restore", {
      label: `恢复 ${upper} faceset 元数据`,
      shortLabel: `${upper} 元数据恢复`,
      parameters: [{ id: "dryRun", label: "仅预览恢复计划", type: "boolean", default: false }],
      args: (directory, parameters) => ["util", "--input-dir", directory, "--restore-faceset-metadata", ...(parameters.dryRun ? ["--dry-run"] : [])],
    });
    const receiptPath = parameters => {
      if (!/^faceset-[a-f0-9]{32}$/.test(parameters.batchId) || !["trash", "history"].includes(parameters.historyKind))
        throw new CommandValidationError("请选择实际批次回执；批次编号格式无效", "FACESET_RECEIPT_INVALID");
      return path.join(datasetDirectory(side) + "_" + parameters.historyKind, parameters.batchId, "receipt.json");
    };
    add("recover_batch", {
      label: `恢复 ${upper} 排序或元数据批次`, shortLabel: `${upper} 批次恢复`, allowEmpty: true,
      parameters: [
        { id: "historyKind", label: "批次记录位置", type: "select", default: "trash", options: [{ value: "trash", label: "排序归档 aligned_trash" }, { value: "history", label: "恢复历史 aligned_history" }] },
        { id: "batchId", label: "批次编号", type: "text", default: "", maxLength: 40, placeholder: "faceset- 后接 32 位批次编号" },
        { id: "dryRun", label: "仅预览恢复冲突", type: "boolean", default: true, help: "取消勾选后按 SHA 恢复原件；后来编辑的文件不会被覆盖。" },
      ],
      validate: async context => {
        const receipt = receiptPath(context.parameters);
        await requireFile(receipt, "此项目没有该批次回执", "FACESET_RECEIPT_MISSING");
        if (await realpath(receipt) !== path.resolve(receipt)) throw new CommandValidationError("批次路径含链接", "FACESET_RECEIPT_INVALID");
        return { receipt };
      },
      args: (directory, parameters) => ["util", "--input-dir", directory, "--recover-receipt", receiptPath(parameters), ...(parameters.dryRun ? ["--dry-run"] : [])],
    });
  }
  return result;
}

function buildXsegUtility({ id, label, shortLabel, side, action, modelDirectory }) {
  const requiresModel = action === "apply";
  return {
    id,
    label,
    shortLabel,
    description: `${side.toUpperCase()} aligned 的 XSeg ${label}操作。`,
    profile: "current",
    category: "mask",
    stage: "mask",
    side,
    interactive: true,
    parameters: [],
    controls: [],
    locks: [
      `workspace:data_${side}_aligned`,
      ...(requiresModel ? [modelDirectory === "custom" ? "workspace:xseg_model" : "gpu"] : []),
    ],
    async preflight() {
      await requireFile(PATHS.python, "内置 Python 不存在，请在启动器中修复依赖", "RUNTIME_MISSING");
      await requireFile(PATHS.dflMain, "current DeepFaceLab 入口不存在，请检查项目更新", "PROJECT_INCOMPLETE");
      await requireDirectoryWithFiles(
        datasetDirectory(side),
        `${side.toUpperCase()} aligned 人脸集不存在或为空`,
      );
      if (requiresModel) {
        const directory = modelDirectory === "custom"
          ? path.join(PATHS.workspaceRoot, "xseg_model")
          : path.join(PATHS.internalRoot, "model_generic_xseg");
        await requireDirectoryMatching(
          directory,
          /^XSeg_256\.(?:pth|npy)$/i,
          `${modelDirectory === "custom" ? "自定义" : "内置"} XSeg 模型不存在`,
          modelDirectory === "custom" ? "MODEL_MISSING" : "BUNDLED_MODEL_MISSING",
        );
      }
    },
    build() {
      const values = [PATHS.dflMain, "xseg", action, "--input-dir", datasetDirectory(side)];
      if (requiresModel) {
        values.push(
          "--model-dir",
          modelDirectory === "custom"
            ? path.join(PATHS.workspaceRoot, "xseg_model")
            : path.join(PATHS.internalRoot, "model_generic_xseg"),
        );
      }
      return {
        executable: PATHS.python,
        args: values,
        env: buildDflEnvironment("current"),
      };
    },
    async postflight() {
      await requireDirectoryWithFiles(
        datasetDirectory(side),
        `${side.toUpperCase()} aligned 操作已结束，但数据集为空`,
      );
    },
  };
}

function createXsegUtilityDefinitions() {
  const result = {};
  for (const side of ["src", "dst"]) {
    const upper = side.toUpperCase();
    const entries = [
      ["apply_builtin", `应用内置 XSeg 到 ${upper}`, `${upper} 内置遮罩`, "apply", "builtin"],
      ["remove_labels", `移除 ${upper} 手绘标签`, `${upper} 移除手绘`, "remove_labels"],
      ["remove_mask", `移除 ${upper} 应用遮罩`, `${upper} 移除遮罩`, "remove"],
      ["fetch_labels", `提取 ${upper} 已标注人脸`, `${upper} 提取标注`, "fetch"],
    ];
    for (const [suffix, label, shortLabel, action, modelDirectory] of entries) {
      const id = `xseg.${side}_${suffix}`;
      result[id] = buildXsegUtility({
        id,
        label,
        shortLabel,
        side,
        action,
        modelDirectory,
      });
    }
  }
  return result;
}

function buildModelExport(model, profile, label) {
  const id = `export.dfm_${model.toLowerCase()}`;
  return {
    id,
    label: `导出 ${label} DFM`,
    shortLabel: `${label} DFM`,
    description: `导出 ${label} DFM：正常导出或 FP8 / FP4 极致量化。大模型自动配套外置权重，无 2GB 总量限制。`,
    profile,
    category: "model",
    stage: "encode",
    side: "both",
    interactive: false,
    parameters: [TRAIN_PARAMETERS.find(parameter => parameter.id === "forceModelName"),
      { id: "exportMode", label: "DFM 导出模式", type: "select", default: "normal", options: [
        { value: "normal", label: "正常导出" }, { value: "extreme", label: "极致量化（FP8 / FP4）" }],
        help: "正常导出保持浮点精度。极致量化需要 Blackwell + TensorRT，使用真实 DST 人脸校准，不能直接用于旧版 DeepFaceLive。训练权重不变。" },
      { id: "calibrationDir", label: "量化校准人脸集", type: "text", default: "data_dst/aligned", maxLength: 512, advanced: true,
        help: "仅极致量化使用；当前项目内的 DST aligned 文件夹或 PAK / ZIP，至少 8 张。" },
      { id: "calibrationSamples", label: "校准样本上限", type: "number", integer: true, min: 8, max: 512, default: 64, advanced: true },
      ...(model === "TAE" ? [TAE_VAE_PARAMETER] : []), ...GPU_PARAMETERS],
    controls: [],
    locks: ["workspace:model", "workspace:data_dst_aligned", "gpu"],
    async preflight(context = {}) {
      await requireFile(PATHS.python, "内置 Python 不存在，请在启动器中修复依赖", "RUNTIME_MISSING");
      await requireFile(
        PATHS.dflMain,
        `${profile} DeepFaceLab 入口不存在，请检查项目更新`,
        "PROJECT_INCOMPLETE",
      );
      const parameters = context.parameters ?? {};
      const metadata = model === "TAE" ? await requireTaeCheckpoint(parameters.forceModelName)
        : await requireMeCheckpoint(parameters.forceModelName);
      const result = {};
      if (model === "TAE") {
        await requireTaeRuntime();
        result.vae_weights = await requireTaeWeights(parameters.vae_weights || metadata.vae_weights);
      }
      if (parameters.gpuIndexes?.includes(",")) throw new CommandValidationError("DFM 导出只使用一张 GPU", "PARAMETER_INVALID");
      if (parameters.exportMode === "extreme") {
        if (parameters.cpuOnly) throw new CommandValidationError("极致量化需要 Blackwell GPU，不能选择仅 CPU", "PARAMETER_INVALID");
        try { result.quantization = await verifyExtremeExport({ gpuIndex: parameters.gpuIndexes || "0" }); }
        catch (error) { throw new CommandValidationError(error.message, "DFM_QUANTIZATION_UNAVAILABLE"); }
        result.calibrationDir = (await requireMeFaceset(parameters.calibrationDir, "量化校准人脸集")).path;
      }
      return result;
    },
    build(context) {
      return {
        executable: PATHS.python,
        args: [
          PATHS.dflMain,
          "exportdfm",
          "--model-dir",
          path.join(PATHS.workspaceRoot, "model"),
          "--model",
          model,
          "--force-model-name", context.parameters.forceModelName,
          "--export-mode", context.parameters.exportMode || "normal",
          ...(context.jobId ? ["--export-id", context.jobId] : []),
          ...(context.parameters.exportMode === "extreme" ? ["--calibration-dir",
            context.preflight?.calibrationDir || resolveWorkspacePath(context.parameters.calibrationDir, "校准人脸集"),
            "--calibration-samples", String(context.parameters.calibrationSamples)] : []),
          ...(model === "TAE" && (context.preflight?.vae_weights || context.parameters.vae_weights)
            ? ["--vae-weights", context.preflight?.vae_weights || context.parameters.vae_weights] : []),
          ...(context.parameters.cpuOnly ? ["--cpu-only"] : []),
          ...(context.parameters.gpuIndexes ? ["--force-gpu-idxs", context.parameters.gpuIndexes] : []),
        ],
        env: buildDflEnvironment(profile),
      };
    },
    async postflight(context) {
      await verifyDfmReceipt(meModelDirectory(context.parameters.forceModelName),
        { family: model, mode: context.parameters.exportMode || "normal", jobId: context.jobId });
    },
  };
}

function buildModelMerge(model, profile, label) {
  const id = `merge.${model.toLowerCase()}`;
  return {
    id,
    label: `合成 ${label} 人脸`,
    shortLabel: `${label} 合成`,
    description: `使用 ${label} 模型生成 merged 与 merged_mask 图片序列。`,
    profile,
    category: "merge",
    stage: "merge",
    side: "dst",
    interactive: true,
    parameters: [...MERGE_PARAMETERS, ...(model === "TAE" ? [TAE_VAE_PARAMETER] : [
      { id: "previewJobId", label: "已复核小样任务", type: "text", default: "", advanced: true, maxLength: 64,
        help: "从小样采用参数时自动绑定，预检会再次检查素材、模型和参数一致性；普通合成可留空。" }])],
    controls: [],
    locks: ["workspace:model", "workspace:data_dst_merged", "gpu"],
    async preflight(context = {}) {
      await requireFile(PATHS.python, "内置 Python 不存在，请在启动器中修复依赖", "RUNTIME_MISSING");
      await requireFile(
        PATHS.dflMain,
        `${profile} DeepFaceLab 入口不存在，请检查项目更新`,
        "PROJECT_INCOMPLETE",
      );
      await requireDirectoryWithFiles(path.join(PATHS.workspaceRoot, "data_dst"), "DST 视频帧不存在");
      const faceset = await requireMeFaceset(context.parameters?.dstFaceset || "data_dst/aligned", "DST 合成人脸集");
      if (faceset.packed) throw new CommandValidationError("合成人脸集需要解包后的 aligned 文件夹", "PARAMETER_INVALID");
      const modelMetadata = model === "TAE" ? await requireTaeCheckpoint(context.parameters?.forceModelName)
        : await requireMeCheckpoint(context.parameters?.forceModelName);
      if (model === "TAE") await requireTaeRuntime();
      const vae_weights = model === "TAE" ? await requireTaeWeights(context.parameters?.vae_weights || modelMetadata.vae_weights) : null;
      if (model === "TAE" && context.parameters?.gpuIndexes?.includes(",")) throw new CommandValidationError("TAE 当前只支持一张 GPU", "PARAMETER_INVALID");
      if (context.parameters?.previewJobId) {
        const preview = await inspectMergePreview(context.parameters.previewJobId);
        if (preview.status !== "complete" || preview.completeCount !== preview.items.length
            || preview.preview.modelName !== context.parameters.forceModelName
            || path.resolve(PATHS.workspaceRoot, preview.preview.alignedPath).toLocaleLowerCase("en-US") !== path.resolve(faceset.path).toLocaleLowerCase("en-US")) {
          throw new CommandValidationError("小样与本次模型或人脸集不一致，请重新生成小样或清除绑定后检查普通合成", "MERGE_PREVIEW_CONFIG_CHANGED");
        }
        const expected = JSON.parse(buildMergeEnvironment(profile, context).DFL_WEB_MERGE_CONFIG);
        const recorded = preview.preview.requestedParameters;
        if (!recorded || Object.keys(expected).some(key => recorded[key] !== expected[key])) {
          throw new CommandValidationError("本次合成参数已与小样不同，请重新生成小样或清除绑定后检查普通合成", "MERGE_PREVIEW_CONFIG_CHANGED");
        }
      }
      if (Number(context.parameters?.superResolution) > 0) await verifyFaceEnhancement(context.parameters.superResolutionModel);
      return { ...await requireMergeXseg(context), dstFaceset: faceset.path, ...(vae_weights ? { vae_weights } : {}) };
    },
    build(context) {
      const args = [
        PATHS.dflMain,
        "merge",
        "--input-dir",
        path.join(PATHS.workspaceRoot, "data_dst"),
        "--output-dir",
        path.join(PATHS.workspaceRoot, "data_dst", "merged"),
        "--output-mask-dir",
        path.join(PATHS.workspaceRoot, "data_dst", "merged_mask"),
        "--aligned-dir",
        context.preflight?.dstFaceset ?? resolveWorkspacePath(context.parameters.dstFaceset || "data_dst/aligned", "DST 合成人脸集"),
        "--model-dir",
        path.join(PATHS.workspaceRoot, "model"),
        "--model",
        model,
      ];
      appendValue(args, "--xseg-dir", context.preflight?.xsegDirectory);
      appendValue(args, "--force-model-name", context.parameters.forceModelName);
      appendValue(args, "--force-gpu-idxs", context.parameters.gpuIndexes);
      appendBoolean(args, "--cpu-only", context.parameters.cpuOnly);
      return {
        executable: PATHS.python,
        args,
        env: { ...buildMergeEnvironment(profile, context), ...(model === "TAE"
          ? { TAE_VAE_WEIGHTS: context.preflight?.vae_weights || context.parameters.vae_weights || process.env.TAE_VAE_WEIGHTS || "" } : {}) },
      };
    },
    async postflight() {
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "data_dst", "merged"),
        `${label} 合成结束，但 merged 目录没有图片`,
      );
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "data_dst", "merged_mask"),
        `${label} 合成结束，但 merged_mask 目录没有图片`,
      );
    },
  };
}

function buildMergePreview() {
  const merge = buildModelMerge("ME", "current", "ME");
  return {
    ...merge,
    id: "merge.preview_me",
    label: "生成 ME 合成小样",
    shortLabel: "合成小样",
    description: "使用当前合成参数处理明确范围内的 1–20 帧，保存独立结果与遮罩，供全片合成前复核。",
    parameters: [
      { id: "frameStart", label: "起始帧", type: "number", integer: true, min: 1, max: 100000000, default: 1, help: "按 DST 帧文件名排序，从第 1 帧开始计数。" },
      { id: "frameCount", label: "小样帧数", type: "number", integer: true, min: 1, max: 20, default: 5, help: "最多 20 帧；输出到独立目录，不能直接作为全片导出输入。" },
      ...MERGE_PARAMETERS,
    ],
    locks: ["workspace:model", "workspace:data_dst", "workspace:merge-preview", "gpu"],
    async preflight(context = {}) {
      if (context.launchMode !== "guided") throw new CommandValidationError("合成小样必须使用引导模式确认帧范围与合成参数", "LAUNCH_MODE_INVALID");
      const result = await merge.preflight(context);
      const entries = await readdir(path.join(PATHS.workspaceRoot, "data_dst"), { withFileTypes: true });
      const frameTotal = entries.filter(entry => entry.isFile() && /\.(png|jpe?g|tiff?)$/i.test(entry.name)).length;
      const { frameStart, frameCount } = context.parameters;
      if (frameStart - 1 + frameCount > frameTotal) throw new CommandValidationError(`小样范围 ${frameStart}–${frameStart + frameCount - 1} 超出 ${frameTotal} 张 DST 帧，请调整范围`, "PARAMETER_OUT_OF_RANGE");
      await assertMergePreviewLocation("preflight-check");
      return { ...result, frameTotal, preview: true };
    },
    build(context) {
      const result = merge.build(context);
      const directory = mergePreviewDirectory(context.jobId);
      const replace = (flag, value) => { result.args[result.args.indexOf(flag) + 1] = value; };
      replace("--output-dir", path.join(directory, "merged"));
      replace("--output-mask-dir", path.join(directory, "merged_mask"));
      result.args.push("--preview-frame-start", String(context.parameters.frameStart), "--preview-frame-count", String(context.parameters.frameCount));
      return result;
    },
    async postflight(context) {
      const result = await inspectMergePreview(context.jobId);
      if (result.status !== "complete" || result.completeCount !== context.parameters.frameCount) throw new CommandValidationError("独立合成小样不完整，请查看任务日志", "MERGE_PREVIEW_INCOMPLETE");
    },
  };
}

function buildAdditionalEncode(id, label, mode, extension) {
  return {
    id,
    label,
    shortLabel: label,
    description: `生成 result.${extension} 与 result_mask.${extension}。`,
    profile: "current",
    category: "encode",
    stage: "encode",
    side: "dst",
    interactive: true,
    parameters: [],
    controls: [],
    locks: ["workspace:data_dst_merged", "workspace:result"],
    async preflight() {
      await requireFile(PATHS.python, "内置 Python 不存在，请在启动器中修复依赖", "RUNTIME_MISSING");
      await requireFile(PATHS.dflMain, "current DeepFaceLab 入口不存在，请检查项目更新", "PROJECT_INCOMPLETE");
      if (!(await findWorkspaceVideo("data_dst"))) {
        throw new CommandValidationError("未找到 workspace/data_dst.* 参考视频", "INPUT_MISSING");
      }
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "data_dst", "merged"),
        "merged 图片序列不存在或为空",
      );
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "data_dst", "merged_mask"),
        "merged_mask 图片序列不存在或为空",
      );
    },
    build() {
      return {
        executable: process.execPath,
        args: [path.join(PATHS.serverDirectory, "encode-mp4.mjs"), mode],
        env: buildDflEnvironment("current"),
      };
    },
    async postflight() {
      await requireNonEmptyFile(
        path.join(PATHS.workspaceRoot, `result.${extension}`),
        `编码结束，但 result.${extension} 不存在或为空`,
      );
      await requireNonEmptyFile(
        path.join(PATHS.workspaceRoot, `result_mask.${extension}`),
        `编码结束，但 result_mask.${extension} 不存在或为空`,
      );
    },
  };
}

async function completedRestoration(side, taskId) {
  if (typeof taskId !== "string" || !/^rst-[a-f0-9]{32}$/.test(taskId))
    throw new CommandValidationError("请选择已完成的修复记录", "RESTORATION_TASK_INVALID");
  const manager = new RestorationManager();
  const recordPath = await manager.safePath(path.join(manager.root, "tasks", `${taskId}.json`));
  const task = JSON.parse(await readFile(recordPath, "utf8"));
  if (task.taskId !== taskId || task.side !== side) throw new CommandValidationError("修复记录不属于当前数据侧", "RESTORATION_TASK_INVALID");
  manager.tasks.set(taskId, task);
  return manager.resolveOutputDirectory(taskId);
}

function buildRestoredExtraction(side) {
  return {
    id: `${side}.extract_restored`, label: `提取 ${side.toUpperCase()} 修复副本人脸`, shortLabel: "修复副本提取",
    description: "从已完成修复记录重新提取，保存为独立 aligned 数据集；保留原帧与原 aligned。",
    profile: "current", category: "extract", stage: "faces", side, interactive: true,
    parameters: [{ id: "restorationTaskId", label: "修复记录", type: "text", default: "", maxLength: 36 }, ...FACE_PARAMETERS],
    controls: [], locks: [`workspace:data_${side}_aligned`, "gpu"],
    async preflight(context = {}) {
      await requireFile(PATHS.python, "内置 Python 不存在", "RUNTIME_MISSING");
      await requireFile(PATHS.dflMain, "提取入口不存在", "PROJECT_INCOMPLETE");
      await completedRestoration(side, context.parameters.restorationTaskId);
      await verifyDetectorSelection(context);
      await verifyLandmarkSelection(context);
      if (await pathExists(path.join(PATHS.workspaceRoot, `data_${side}`, "aligned_restored", context.parameters.restorationTaskId)))
        throw new CommandValidationError("该修复记录已提取，请使用已有副本人脸集", "RESTORED_FACESET_EXISTS");
    },
    build(context) {
      return { executable: process.execPath, args: [path.join(PATHS.serverDirectory, "extract-restored.mjs"), side, JSON.stringify(context.parameters)], env: buildDflEnvironment("current") };
    },
    async postflight({ parameters }) {
      await requireDirectoryWithFiles(path.join(PATHS.workspaceRoot, `data_${side}`, "aligned_restored", parameters.restorationTaskId), "修复副本提取未产生 aligned");
    },
  };
}

function buildVideoCut(side) {
  const upper = side.toUpperCase();
  return {
    id: `video.cut_${side}`,
    label: `剪切 ${upper} 视频`,
    shortLabel: `${upper} 剪切`,
    description: `剪切 workspace/data_${side}.*；DFL 会在工作区生成剪切结果。`,
    profile: "current",
    category: "video",
    stage: "material",
    side,
    interactive: true,
    parameters: CUT_PARAMETERS,
    controls: [],
    locks: [`workspace:data_${side}`],
    async preflight() {
      await requireFile(PATHS.python, "内置 Python 不存在，请在启动器中修复依赖", "RUNTIME_MISSING");
      await requireFile(PATHS.dflMain, "current DeepFaceLab 入口不存在，请检查项目更新", "PROJECT_INCOMPLETE");
      if (!(await findWorkspaceVideo(`data_${side}`))) {
        throw new CommandValidationError(`未找到 ${upper} 视频`, "INPUT_MISSING");
      }
    },
    build(context) {
      const inputFile = findWorkspaceVideo(`data_${side}`);
      if (!inputFile) {
        throw new CommandValidationError(`未找到 ${upper} 视频`, "INPUT_MISSING");
      }
      const args = [
        PATHS.dflMain,
        "videoed",
        "cut-video",
        "--input-file",
        inputFile,
      ];
      appendValue(args, "--from-time", context.parameters.fromTime);
      appendValue(args, "--to-time", context.parameters.toTime);
      appendValue(args, "--audio-track-id", context.parameters.audioTrackId);
      appendValue(args, "--bitrate", context.parameters.bitrate);
      return {
        executable: PATHS.python,
        args,
        env: buildDflEnvironment("current"),
      };
    },
    async postflight() {},
  };
}

const definitions = Object.freeze({
  "src.extract_restored": buildRestoredExtraction("src"),
  "dst.extract_restored": buildRestoredExtraction("dst"),
  "runtime.prepare_vision": {
    id: "runtime.prepare_vision", label: "准备视觉依赖", shortLabel: "视觉依赖",
    description: "下载并校验提帧、切脸与角色分组需要的固定版本依赖，仅写入项目目录。",
    profile: "current", category: "utility", stage: "clean", interactive: false,
    parameters: [], controls: [], locks: ["runtime:vision", "gpu", "workspace:model", "workspace:data_src", "workspace:data_dst", "workspace:data_dst_merged", "workspace:result"],
    async preflight() {
      await requireFile(path.join(PATHS.repositoryRoot, "tools", "prepare-vision-runtime.ps1"), "视觉依赖准备脚本缺失", "PROJECT_INCOMPLETE");
    },
    build() { return {
      executable: "powershell.exe",
      args: ["-NoProfile", "-ExecutionPolicy", "Bypass", "-File", path.join(PATHS.repositoryRoot, "tools", "prepare-vision-runtime.ps1"), "-ProjectRoot", PATHS.repositoryRoot],
      env: buildDflEnvironment("current"),
    }; },
    async postflight() {
      for (const target of [PATHS.ffmpeg, PATHS.ffprobe, path.join(PATHS.internalRoot, "vision_models", "face_recognition_sface_2021dec.onnx")]) {
        await requireFile(target, "视觉依赖准备未完成", "RUNTIME_MISSING");
      }
    },
  },
  "src.extract_frames": {
    id: "src.extract_frames",
    label: "提取 SRC 视频帧",
    shortLabel: "SRC 拆帧",
    description: "从 workspace/data_src.* 提取源视频帧。",
    profile: "current",
    category: "extract",
    stage: "frames",
    side: "src",
    interactive: true,
    parameters: FRAME_PARAMETERS,
    controls: [],
    locks: ["workspace:data_src"],
    async preflight() {
      await requireFile(PATHS.python, "内置 Python 不存在，请在启动器中修复依赖", "RUNTIME_MISSING");
      await requireFile(PATHS.dflMain, "current DeepFaceLab 入口不存在，请检查项目更新", "PROJECT_INCOMPLETE");
      const sourceVideo = await findWorkspaceVideo("data_src");
      if (!sourceVideo) {
        throw new CommandValidationError(
          "未找到 workspace/data_src.* 源视频",
          "INPUT_MISSING",
          { path: path.join(PATHS.workspaceRoot, "data_src.*") },
        );
      }
    },
    build(context) {
      const args = [
        PATHS.dflMain,
        "videoed",
        "extract-video",
        "--input-file",
        path.join(PATHS.workspaceRoot, "data_src.*"),
        "--output-dir",
        path.join(PATHS.workspaceRoot, "data_src"),
      ];
      appendValue(args, "--output-ext", context.parameters.outputExt);
      appendValue(args, "--fps", context.parameters.fps);
      return {
        executable: PATHS.python,
        args,
        env: buildDflEnvironment("current"),
      };
    },
    async postflight() {
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "data_src"),
        "SRC 拆帧命令已结束，但没有生成视频帧",
      );
    },
  },
  "src.extract_faces": {
    id: "src.extract_faces",
    label: "提取 SRC 人脸",
    shortLabel: "SRC 人脸",
    description: "使用所选检测器从 SRC 帧提取 aligned 人脸。",
    profile: "current",
    category: "extract",
    stage: "faces",
    side: "src",
    interactive: true,
    parameters: FRAME_FACE_PARAMETERS,
    controls: [],
    locks: ["workspace:data_src_aligned", "gpu"],
    async preflight(context = {}) {
      await verifyDebugDirectory("src", context);
      await requireFile(PATHS.python, "内置 Python 不存在，请在启动器中修复依赖", "RUNTIME_MISSING");
      await requireFile(PATHS.dflMain, "current DeepFaceLab 入口不存在，请检查项目更新", "PROJECT_INCOMPLETE");
      await verifyDetectorSelection(context);
      await verifyLandmarkSelection(context);
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "data_src"),
        "workspace/data_src 不存在或没有帧",
      );
    },
    build(context) {
      const args = [
        PATHS.dflMain,
        "extract",
        "--input-dir",
        path.join(PATHS.workspaceRoot, "data_src"),
        "--output-dir",
        path.join(PATHS.workspaceRoot, "data_src", "aligned"),
      ];
      appendValue(args, "--detector", context.parameters.detector);
      appendValue(args, "--landmark-model", context.parameters.landmarkModel);
      appendValue(args, "--face-type", context.parameters.faceType);
      appendValue(args, "--image-size", context.parameters.imageSize);
      appendValue(args, "--max-faces-from-image", context.parameters.maxFaces);
      appendValue(args, "--jpeg-quality", context.parameters.jpegQuality);
      if (context.launchMode === "guided") args.push(context.parameters.outputDebug ? "--output-debug" : "--no-output-debug");
      appendValue(args, "--force-gpu-idxs", context.parameters.gpuIndexes);
      appendBoolean(args, "--cpu-only", context.parameters.cpuOnly);
      return {
        executable: PATHS.python,
        args,
        env: buildDflEnvironment("current"),
      };
    },
    async postflight() {
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "data_src", "aligned"),
        "SRC 人脸提取命令已结束，但 aligned 目录没有产物",
      );
    },
  },
  "dst.extract_frames": {
    id: "dst.extract_frames",
    label: "提取 DST 视频帧",
    shortLabel: "DST 拆帧",
    description: "从 workspace/data_dst.* 提取目标视频帧。",
    profile: "current",
    category: "extract",
    stage: "frames",
    side: "dst",
    interactive: true,
    parameters: FRAME_PARAMETERS,
    controls: [],
    locks: ["workspace:data_dst"],
    async preflight() {
      await requireFile(PATHS.python, "内置 Python 不存在，请在启动器中修复依赖", "RUNTIME_MISSING");
      await requireFile(PATHS.dflMain, "current DeepFaceLab 入口不存在，请检查项目更新", "PROJECT_INCOMPLETE");
      const targetVideo = await findWorkspaceVideo("data_dst");
      if (!targetVideo) {
        throw new CommandValidationError(
          "未找到 workspace/data_dst.* 目标视频",
          "INPUT_MISSING",
          { path: path.join(PATHS.workspaceRoot, "data_dst.*") },
        );
      }
    },
    build(context) {
      const args = [
        PATHS.dflMain,
        "videoed",
        "extract-video",
        "--input-file",
        path.join(PATHS.workspaceRoot, "data_dst.*"),
        "--output-dir",
        path.join(PATHS.workspaceRoot, "data_dst"),
      ];
      appendValue(args, "--output-ext", context.parameters.outputExt);
      appendValue(args, "--fps", context.parameters.fps);
      return {
        executable: PATHS.python,
        args,
        env: buildDflEnvironment("current"),
      };
    },
    async postflight() {
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "data_dst"),
        "DST 拆帧命令已结束，但没有生成视频帧",
      );
    },
  },
  "dst.extract_faces": {
    id: "dst.extract_faces",
    label: "提取 DST 人脸",
    shortLabel: "DST 人脸",
    description: "使用所选检测器从 DST 帧提取 aligned 人脸。",
    profile: "current",
    category: "extract",
    stage: "faces",
    side: "dst",
    interactive: true,
    parameters: FRAME_FACE_PARAMETERS,
    controls: [],
    locks: ["workspace:data_dst_aligned", "gpu"],
    async preflight(context = {}) {
      await verifyDebugDirectory("dst", context);
      await requireFile(PATHS.python, "内置 Python 不存在，请在启动器中修复依赖", "RUNTIME_MISSING");
      await requireFile(PATHS.dflMain, "current DeepFaceLab 入口不存在，请检查项目更新", "PROJECT_INCOMPLETE");
      await verifyDetectorSelection(context);
      await verifyLandmarkSelection(context);
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "data_dst"),
        "workspace/data_dst 不存在或没有帧",
      );
    },
    build(context) {
      const args = [
        PATHS.dflMain,
        "extract",
        "--input-dir",
        path.join(PATHS.workspaceRoot, "data_dst"),
        "--output-dir",
        path.join(PATHS.workspaceRoot, "data_dst", "aligned"),
      ];
      appendValue(args, "--detector", context.parameters.detector);
      appendValue(args, "--landmark-model", context.parameters.landmarkModel);
      appendValue(args, "--face-type", context.parameters.faceType);
      appendValue(args, "--image-size", context.parameters.imageSize);
      appendValue(args, "--max-faces-from-image", context.parameters.maxFaces);
      appendValue(args, "--jpeg-quality", context.parameters.jpegQuality);
      if (context.launchMode === "guided") args.push(context.parameters.outputDebug ? "--output-debug" : "--no-output-debug");
      appendValue(args, "--force-gpu-idxs", context.parameters.gpuIndexes);
      appendBoolean(args, "--cpu-only", context.parameters.cpuOnly);
      return {
        executable: PATHS.python,
        args,
        env: buildDflEnvironment("current"),
      };
    },
    async postflight() {
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "data_dst", "aligned"),
        "DST 人脸提取命令已结束，但 aligned 目录没有产物",
      );
    },
  },
  "train.tae": {
    id: "train.tae", label: "训练 TAEQI2.1", shortLabel: "TAEQI2.1",
    description: "冻结 Encoder，训练 LIAE Inter；Decoder 支持冻结、末段和全量三档。",
    profile: "pytorch", category: "training", stage: "train", side: "both", interactive: true,
    parameters: TAE_TRAIN_PARAMETERS, controls: ["save", "preview", "close"], locks: ["workspace:model", "gpu"],
    async preflight(context = {}) {
      await requireFile(PATHS.python, "内置 Python 不存在，请在启动器中修复依赖", "RUNTIME_MISSING");
      await requireFile(PATHS.taeMain, "TAE PyTorch 入口不存在，请检查项目更新", "PROJECT_INCOMPLETE");
      await requireTaeRuntime();
      const training = await inspectTaeTrainingIntent(context);
      if (training.pretraining && !training.pretrainingDataDir) {
        throw new CommandValidationError("请选择通用预训练人脸集", "PARAMETER_INVALID");
      }
      const pool = training.pretraining ? await requireMeFaceset(training.pretrainingDataDir, "预训练人脸集") : null;
      const src = pool ?? await requireMeFaceset(context.parameters.srcFaceset || "data_src/aligned", "SRC 人脸集");
      const dst = pool ?? await requireMeFaceset(context.parameters.dstFaceset || "data_dst/aligned", "DST 人脸集");
      Object.assign(training, { srcFaceset: src.path, dstFaceset: dst.path, pretrainingDataDir: pool?.path ?? null });
      const resources = await inspectTrainingResources(context.parameters);
      resources.recommendation = { resolution: training.config.resolution, batchSize: training.config.batch_size };
      resources.summary = "显示当前资源状态；TAE 配置沿用本次选择，实际占用以训练记录为准。";
      return { training, resources,
        evaluation: { enabled: false, reason: "TAE 暂未接入 ME 姿态评测快照" } };
    },
    build(context) {
      const parameters = context.parameters;
      const training = context.preflight?.training ?? { config: configFromTaeParameters(parameters), pretraining: parameters.pretraining };
      const pool = training.pretraining ? resolveWorkspacePath(training.pretrainingDataDir || parameters.pretrainingDataDir, "预训练人脸集") : null;
      const args = [PATHS.taeMain, "web-train",
        "--src", pool ?? training.srcFaceset ?? resolveWorkspacePath(parameters.srcFaceset || "data_src/aligned", "SRC 人脸集"),
        "--dst", pool ?? training.dstFaceset ?? resolveWorkspacePath(parameters.dstFaceset || "data_dst/aligned", "DST 人脸集"),
        "--model", meModelDirectory(parameters.forceModelName), "--name", parameters.forceModelName,
        "--config-json", JSON.stringify(training.config), "--steps", "0",
        "--max-minutes", String(parameters.maxMinutes),
        "--device", parameters.cpuOnly ? "cpu" : parameters.gpuIndexes ? `cuda:${parameters.gpuIndexes}` : "cuda",
      ];
      appendValue(args, "--vae-weights", training.vae_weights || parameters.vae_weights || process.env.TAE_VAE_WEIGHTS);
      appendValue(args, "--stop-at-utc", parameters.stopAtUtc);
      appendBoolean(args, "--pretraining", training.pretraining);
      appendBoolean(args, "--resume", parameters.silentStart);
      appendBoolean(args, "--reset-data-state", parameters.resetDataState);
      if (parameters.stopAtTarget) appendValue(args, "--target-iterations", parameters.targetIterations);
      return { executable: PATHS.python, args, env: buildDflEnvironment("pytorch", {
        DFL_WEB_CONTROL_FILE: context.controlFile, DFL_WEB_PREVIEW_FILE: context.previewFile,
        DFL_WEB_CONTROL_ACK_FILE: context.controlAckFile,
      }), evaluation: { enabled: false, reason: "TAE 暂未接入 ME 姿态评测快照" } };
    },
    async postflight(context) { await requireTaeCheckpoint(context.parameters.forceModelName); },
  },
  "train.me": {
    id: "train.me",
    label: "训练 ME",
    shortLabel: "ME",
    description: "训练 ME 模型，可查看预览、保存模型并继续训练。",
    profile: "pytorch",
    category: "training",
    stage: "train",
    side: "both",
    interactive: true,
    parameters: ME_TRAIN_PARAMETERS,
    controls: ["save", "backup", "preview", "evaluate", "close"],
    locks: ["workspace:model", "gpu"],
    async preflight(context = {}) {
      await requireFile(PATHS.python, "内置 Python 不存在，请在启动器中修复依赖", "RUNTIME_MISSING");
      await requireFile(PATHS.meMain, "ME PyTorch 入口不存在，请检查项目更新", "PROJECT_INCOMPLETE");
      const training = await inspectMeTrainingIntent(context);
      const parameters = context.parameters;
      if (training.config.pretrain && !parameters.pretrainingDataDir) {
        throw new CommandValidationError("预训练阶段必须选择预训练人脸集", "PARAMETER_INVALID");
      }
      const pretraining = training.config.pretrain
        ? await requireMeFaceset(parameters.pretrainingDataDir, "预训练人脸集") : null;
      const src = pretraining ?? await requireMeFaceset(parameters.srcFaceset || "data_src/aligned", "SRC 人脸集");
      const dst = pretraining ?? await requireMeFaceset(parameters.dstFaceset || "data_dst/aligned", "DST 人脸集");
      Object.assign(training, { srcFaceset: src.path, dstFaceset: dst.path, pretrainingDataDir: pretraining?.path ?? null });
      const holdoutRequested = Boolean(parameters.evaluationSrcFaceset || parameters.evaluationDstFaceset);
      if (Boolean(parameters.evaluationSrcFaceset) !== Boolean(parameters.evaluationDstFaceset)) {
        throw new CommandValidationError("独立评测需要同时填写 SRC 与 DST 人脸集", "PARAMETER_INVALID");
      }
      const evaluationSrc = holdoutRequested
        ? await requireMeFaceset(parameters.evaluationSrcFaceset, "独立评测 SRC 人脸集") : src;
      const evaluationDst = holdoutRequested
        ? await requireMeFaceset(parameters.evaluationDstFaceset, "独立评测 DST 人脸集") : dst;
      if (holdoutRequested) {
        const physical = async value => {
          const resolved = await realpath(value);
          return process.platform === "win32" ? resolved.toLowerCase() : resolved;
        };
        const overlaps = (left, right) => {
          const relative = path.relative(left, right);
          return relative === "" || (relative !== ".." && !relative.startsWith(`..${path.sep}`)
            && !path.isAbsolute(relative));
        };
        const trainingPaths = await Promise.all([src.path, dst.path].map(physical));
        const evaluationPaths = await Promise.all([evaluationSrc.path, evaluationDst.path].map(physical));
        if (evaluationPaths.some(evalPath => trainingPaths.some(trainPath =>
          overlaps(trainPath, evalPath) || overlaps(evalPath, trainPath)))) {
          throw new CommandValidationError("独立评测人脸集不能与训练人脸集使用相同或嵌套路径", "PARAMETER_INVALID");
        }
      }
      const resources = await inspectTrainingResources(context.parameters);
      const modelName = context.parameters?.forceModelName;
      if (!modelName) {
        return {
          resources, training,
          evaluation: {
            enabled: false,
            reason: "姿态评测需要在引导模式中明确指定 ME 模型名称",
          },
        };
      }
      if (!context.trainingEvaluationManager) {
        if (holdoutRequested) throw new CommandValidationError("独立评测需要本地姿态评测管理器", "EVALUATION_UNAVAILABLE");
        return {
          resources, training,
          evaluation: {
            enabled: false,
            reason: "本地姿态评测管理器不可用",
          },
        };
      }
      try {
        const modelKey = createTrainingModelKey(modelName, "ME");
        const manifest = await context.trainingEvaluationManager.createOrReuseManifest(
          modelKey,
          { modelName, modelClass: "ME", srcFaceset: evaluationSrc.path, dstFaceset: evaluationDst.path },
        );
        const existing = await context.trainingEvaluationManager.listSnapshots(modelKey);
        return {
          resources, training,
          evaluation: {
            enabled: true,
            modelKey,
            manifestId: manifest.manifestId,
            manifestPath: context.trainingEvaluationManager.manifestPath(
              modelKey,
              manifest.manifestId,
            ),
            evaluationRoot: context.trainingEvaluationManager.modelDirectory(modelKey),
            srcFaceset: evaluationSrc.path,
            dstFaceset: evaluationDst.path,
            existingSnapshotIds: existing.snapshots.map((snapshot) => snapshot.snapshotId),
          },
        };
      } catch (error) {
        if (holdoutRequested) throw error;
        return {
          resources, training,
          evaluation: {
            enabled: false,
            reason: error instanceof Error ? error.message : "姿态评测集生成失败",
          },
        };
      }
    },
    build(context) {
      const parameters = context.parameters;
      const training = context.preflight?.training ?? { config: configFromParameters(parameters) };
      const args = [PATHS.meMain, "web-train",
        "--src", training.srcFaceset ?? resolveWorkspacePath(parameters.srcFaceset || "data_src/aligned", "SRC 人脸集"),
        "--dst", training.dstFaceset ?? resolveWorkspacePath(parameters.dstFaceset || "data_dst/aligned", "DST 人脸集"),
        "--model", meModelDirectory(parameters.forceModelName),
        "--name", parameters.forceModelName,
        "--config-json", JSON.stringify(training.config), "--steps", "0",
        "--device", parameters.cpuOnly ? "cpu" : parameters.gpuIndexes ? `cuda:${parameters.gpuIndexes}` : "cuda",
      ];
      appendBoolean(args, "--resume", parameters.silentStart);
      appendBoolean(args, "--allow-config-change", parameters.allowConfigChange);
      appendBoolean(args, "--reset-optimizer", parameters.resetOptimizer);
      appendBoolean(args, "--reset-data-state", parameters.resetDataState);
      appendBoolean(args, "--debug-samples", parameters.debugSamples);
      appendValue(args, "--initialize-from", training.initializeFrom ?? (parameters.initializeFrom ? meModelDirectory(parameters.initializeFrom) : ""));
      appendValue(args, "--pretraining-data-dir", training.pretrainingDataDir
        ?? (parameters.pretrainingDataDir ? resolveWorkspacePath(parameters.pretrainingDataDir, "预训练人脸集") : ""));
      if (parameters.stopAtTarget) appendValue(args, "--target-iterations", parameters.targetIterations);
      const evaluation = context.preflight?.evaluation ?? {
        enabled: false,
        reason: "姿态评测预检尚未运行",
      };
      const evaluationEnvironment = evaluation.enabled
        ? {
            DFL_WEB_EVAL_MANIFEST: evaluation.manifestPath,
            DFL_WEB_EVAL_ROOT: evaluation.evaluationRoot,
            DFL_WEB_EVAL_MODEL_KEY: evaluation.modelKey,
            DFL_WEB_EVAL_SRC: evaluation.srcFaceset ?? training.srcFaceset,
            DFL_WEB_EVAL_DST: evaluation.dstFaceset ?? training.dstFaceset,
            DFL_WEBUI_PYTHON: path.join(PATHS.webuiRoot, "python"),
          }
        : {};
      return {
        executable: PATHS.python,
        args,
        env: buildDflEnvironment("pytorch", {
          DFL_WEB_CONTROL_FILE: context.controlFile,
          DFL_WEB_PREVIEW_FILE: context.previewFile,
          DFL_WEB_CONTROL_ACK_FILE: context.controlAckFile,
          ...evaluationEnvironment,
        }),
        evaluation: evaluation.enabled
          ? {
              enabled: true,
              modelKey: evaluation.modelKey,
              manifestId: evaluation.manifestId,
              existingSnapshotIds: evaluation.existingSnapshotIds,
            }
          : { enabled: false, reason: evaluation.reason },
      };
    },
    async postflight(context) {
      if (context.parameters.debugSamples) {
        const directory = meModelDirectory(context.parameters.forceModelName);
        await requireNonEmptyFile(path.join(directory, "debug-src.png"), "SRC 采样检查未生成图片");
        await requireNonEmptyFile(path.join(directory, "debug-dst.png"), "DST 采样检查未生成图片");
        return;
      }
      await requireMeCheckpoint(context.parameters.forceModelName);
    },
  },
  "model.import_me_tf": {
    id: "model.import_me_tf", label: "导入旧 TF ME 网络权重", shortLabel: "导入 ME",
    description: "读取旧 ME 的 NumPy 网络权重并创建 PyTorch 模型；迭代、优化器和采样状态从零开始。",
    profile: "pytorch", category: "model", stage: "train", side: "both", interactive: false,
    parameters: ME_IMPORT_PARAMETERS, controls: [], locks: ["workspace:model"],
    async preflight(context = {}) {
      if (context.launchMode !== "guided") throw new CommandValidationError("导入 ME 需要在任务向导中指定来源及网络结构", "PARAMETER_INVALID");
      await requireFile(PATHS.python, "内置 Python 不存在，请在启动器中修复依赖", "RUNTIME_MISSING");
      await requireFile(PATHS.meMain, "ME PyTorch 入口不存在，请检查项目更新", "PROJECT_INCOMPLETE");
      const parameters = context.parameters;
      const destination = meModelDirectory(parameters.forceModelName);
      if (await pathExists(destination)) throw new CommandValidationError("目标模型目录已存在，请使用新名称", "MODEL_EXISTS");
      meModelDirectory(parameters.legacyModelName);
      if (!parameters.sourceDirectory || !path.isAbsolute(parameters.sourceDirectory)) {
        throw new CommandValidationError("旧 TF 模型目录必须是本机绝对路径", "PARAMETER_INVALID");
      }
      const sourceDirectory = path.resolve(parameters.sourceDirectory);
      await requireDirectoryWithFiles(sourceDirectory, "旧 TF 模型目录不存在或为空");
      const config = configFromParameters(parameters);
      try { validateMeConfig(config); } catch (error) { throw new CommandValidationError(error.message, "PARAMETER_INVALID"); }
      const components = config.archi.startsWith("df")
        ? ["encoder", "inter", "decoder_src", "decoder_dst"] : ["encoder", "inter_AB", "inter_B", "decoder"];
      for (const component of components) {
        const file = path.join(sourceDirectory, `${parameters.legacyModelName}_${component}.npy`);
        await requireFile(file, `缺少旧 ME 网络组件：${path.basename(file)}`, "MODEL_MISSING");
        if (!(await stat(file)).size) throw new CommandValidationError(`旧 ME 网络组件为空：${path.basename(file)}`, "MODEL_INVALID");
      }
      return { training: { config, changes: [], sourceDirectory, legacyModelName: parameters.legacyModelName, destination, networkOnly: true } };
    },
    build(context) {
      const parameters = context.parameters;
      const training = context.preflight?.training ?? { config: configFromParameters(parameters) };
      return { executable: PATHS.python, args: [PATHS.meMain, "import-tf",
        "--source", training.sourceDirectory ?? path.resolve(parameters.sourceDirectory),
        "--name", parameters.legacyModelName,
        "--model", meModelDirectory(parameters.forceModelName), "--config-json", JSON.stringify(training.config)],
      env: buildDflEnvironment("pytorch") };
    },
    async postflight(context) { await requireMeCheckpoint(context.parameters.forceModelName); },
  },
  "src.sort_faces": {
    id: "src.sort_faces",
    label: "排序 SRC aligned",
    shortLabel: "SRC 排序",
    description: "可恢复的旧 SRC 批次排序。选择完整代表性训练子集请使用「质量方案 → 最佳训练人脸」。",
    profile: "current",
    category: "sort",
    stage: "clean",
    side: "src",
    interactive: true,
    parameters: SORT_PARAMETERS,
    controls: [],
    locks: ["workspace:data_src_aligned"],
    async preflight() {
      await requireFile(PATHS.python, "内置 Python 不存在，请在启动器中修复依赖", "RUNTIME_MISSING");
      await requireFile(PATHS.dflMain, "current DeepFaceLab 入口不存在，请检查项目更新", "PROJECT_INCOMPLETE");
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "data_src", "aligned"),
        "SRC aligned 人脸集不存在或为空",
      );
    },
    build(context) {
      const args = [
        PATHS.dflMain,
        "sort",
        "--input-dir",
        path.join(PATHS.workspaceRoot, "data_src", "aligned"),
      ];
      appendValue(args, "--by", context.parameters.method);
      appendBoolean(args, "--dry-run", context.parameters.dryRun);
      appendValue(args, "--target-count", context.parameters.targetCount);
      appendValue(args, "--offset", context.parameters.offset);
      appendValue(args, "--limit", context.parameters.limit);
      return {
        executable: PATHS.python,
        args,
        env: buildDflEnvironment("current"),
      };
    },
    async postflight() {
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "data_src", "aligned"),
        "SRC 排序已结束，但 aligned 目录为空",
      );
    },
  },
  "dst.sort_faces": {
    id: "dst.sort_faces",
    label: "排序 DST aligned",
    shortLabel: "DST 排序",
    description: "可恢复的旧 DST 批次排序。选择完整代表性训练子集请使用「质量方案 → 最佳训练人脸」。",
    profile: "current",
    category: "sort",
    stage: "clean",
    side: "dst",
    interactive: true,
    parameters: SORT_PARAMETERS,
    controls: [],
    locks: ["workspace:data_dst_aligned"],
    async preflight() {
      await requireFile(PATHS.python, "内置 Python 不存在，请在启动器中修复依赖", "RUNTIME_MISSING");
      await requireFile(PATHS.dflMain, "current DeepFaceLab 入口不存在，请检查项目更新", "PROJECT_INCOMPLETE");
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "data_dst", "aligned"),
        "DST aligned 人脸集不存在或为空",
      );
    },
    build(context) {
      const args = [
        PATHS.dflMain,
        "sort",
        "--input-dir",
        path.join(PATHS.workspaceRoot, "data_dst", "aligned"),
      ];
      appendValue(args, "--by", context.parameters.method);
      appendBoolean(args, "--dry-run", context.parameters.dryRun);
      appendValue(args, "--target-count", context.parameters.targetCount);
      appendValue(args, "--offset", context.parameters.offset);
      appendValue(args, "--limit", context.parameters.limit);
      return {
        executable: PATHS.python,
        args,
        env: buildDflEnvironment("current"),
      };
    },
    async postflight() {
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "data_dst", "aligned"),
        "DST 排序已结束，但 aligned 目录为空",
      );
    },
  },
  "xseg.train": {
    id: "xseg.train",
    label: "训练 XSeg",
    shortLabel: "XSeg 训练",
    description: "训练项目固定的 XSeg 辅助遮罩模型；已有检查点会继续使用。",
    profile: "legacy",
    category: "training",
    stage: "mask",
    side: "both",
    interactive: true,
    parameters: TRAIN_PARAMETERS.filter(parameter => !["forceModelName", "silentStart"].includes(parameter.id)),
    controls: ["save", "backup", "preview", "close"],
    locks: ["workspace:xseg_model", "gpu"],
    async preflight() {
      await requireFile(PATHS.python, "内置 Python 不存在，请在启动器中修复依赖", "RUNTIME_MISSING");
      await requireFile(PATHS.dflMain, "legacy DeepFaceLab 入口不存在，请检查项目更新", "PROJECT_INCOMPLETE");
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "data_src", "aligned"),
        "SRC aligned 人脸集不存在或为空",
      );
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "data_dst", "aligned"),
        "DST aligned 人脸集不存在或为空",
      );
      const [srcLabels, dstLabels] = await Promise.all([
        summarizeXSegLabels("src"),
        summarizeXSegLabels("dst"),
      ]);
      return { xsegLabels: validateXSegTrainingLabels(srcLabels, dstLabels) };
    },
    build(context) {
      const args = [
        PATHS.dflMain,
        "train",
        "--training-data-src-dir",
        path.join(PATHS.workspaceRoot, "data_src", "aligned"),
        "--training-data-dst-dir",
        path.join(PATHS.workspaceRoot, "data_dst", "aligned"),
        "--pretraining-data-dir",
        path.join(PATHS.workspaceRoot, "pretrain_faces"),
        "--model-dir",
        path.join(PATHS.workspaceRoot, "xseg_model"),
        "--model",
        "XSeg",
        "--no-preview",
      ];
      appendValue(args, "--force-model-name", context.parameters.forceModelName);
      appendValue(args, "--force-gpu-idxs", context.parameters.gpuIndexes);
      appendBoolean(args, "--cpu-only", context.parameters.cpuOnly);
      appendBoolean(args, "--silent-start", context.parameters.silentStart);
      return {
        executable: PATHS.python,
        args,
        env: buildDflEnvironment("legacy", {
          DFL_WEB_CONTROL_FILE: context.controlFile,
          DFL_WEB_PREVIEW_FILE: context.previewFile,
        }),
      };
    },
    async postflight() {
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "xseg_model"),
        "XSeg 训练已结束，但 workspace/xseg_model 中没有模型文件",
      );
    },
  },
  "xseg.apply_src": {
    id: "xseg.apply_src",
    label: "应用 XSeg 到 SRC",
    shortLabel: "XSeg → SRC",
    description: "把 workspace/xseg_model 中的自定义遮罩应用到 SRC aligned。",
    profile: "current",
    category: "mask",
    stage: "mask",
    side: "src",
    interactive: true,
    parameters: [],
    controls: [],
    locks: ["workspace:data_src_aligned", "workspace:xseg_model", "gpu"],
    async preflight() {
      await requireFile(PATHS.python, "内置 Python 不存在，请在启动器中修复依赖", "RUNTIME_MISSING");
      await requireFile(PATHS.dflMain, "current DeepFaceLab 入口不存在，请检查项目更新", "PROJECT_INCOMPLETE");
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "data_src", "aligned"),
        "SRC aligned 人脸集不存在或为空",
      );
      await requireDirectoryMatching(
        path.join(PATHS.workspaceRoot, "xseg_model"),
        /^XSeg_256\.(?:pth|npy)$/i,
        "XSeg 模型目录不存在或为空",
        "MODEL_MISSING",
      );
    },
    build() {
      return {
        executable: PATHS.python,
        args: [
          PATHS.dflMain,
          "xseg",
          "apply",
          "--input-dir",
          path.join(PATHS.workspaceRoot, "data_src", "aligned"),
          "--model-dir",
          path.join(PATHS.workspaceRoot, "xseg_model"),
        ],
        env: buildDflEnvironment("current"),
      };
    },
    async postflight() {
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "data_src", "aligned"),
        "XSeg SRC 应用已结束，但 aligned 目录为空",
      );
    },
  },
  "xseg.apply_dst": {
    id: "xseg.apply_dst",
    label: "应用 XSeg 到 DST",
    shortLabel: "XSeg → DST",
    description: "把 workspace/xseg_model 中的自定义遮罩应用到 DST aligned。",
    profile: "current",
    category: "mask",
    stage: "mask",
    side: "dst",
    interactive: true,
    parameters: [],
    controls: [],
    locks: ["workspace:data_dst_aligned", "workspace:xseg_model", "gpu"],
    async preflight() {
      await requireFile(PATHS.python, "内置 Python 不存在，请在启动器中修复依赖", "RUNTIME_MISSING");
      await requireFile(PATHS.dflMain, "current DeepFaceLab 入口不存在，请检查项目更新", "PROJECT_INCOMPLETE");
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "data_dst", "aligned"),
        "DST aligned 人脸集不存在或为空",
      );
      await requireDirectoryMatching(
        path.join(PATHS.workspaceRoot, "xseg_model"),
        /^XSeg_256\.(?:pth|npy)$/i,
        "XSeg 模型目录不存在或为空",
        "MODEL_MISSING",
      );
    },
    build() {
      return {
        executable: PATHS.python,
        args: [
          PATHS.dflMain,
          "xseg",
          "apply",
          "--input-dir",
          path.join(PATHS.workspaceRoot, "data_dst", "aligned"),
          "--model-dir",
          path.join(PATHS.workspaceRoot, "xseg_model"),
        ],
        env: buildDflEnvironment("current"),
      };
    },
    async postflight() {
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "data_dst", "aligned"),
        "XSeg DST 应用已结束，但 aligned 目录为空",
      );
    },
  },
  "encode.mp4": {
    id: "encode.mp4",
    label: "导出 MP4",
    shortLabel: "MP4 导出",
    description: "依次编码 result.mp4（含原视频音频）和无损 result_mask.mp4。",
    profile: "current",
    category: "encode",
    stage: "encode",
    side: "dst",
    interactive: true,
    parameters: [
      {
        id: "bitrate",
        label: "视频码率",
        type: "number",
        default: 16,
        min: 1,
        max: 200,
        integer: true,
        suffix: "Mbps",
      },
    ],
    controls: [],
    locks: ["workspace:data_dst_merged", "workspace:result"],
    async preflight() {
      await requireFile(PATHS.python, "内置 Python 不存在，请在启动器中修复依赖", "RUNTIME_MISSING");
      await requireFile(PATHS.dflMain, "current DeepFaceLab 入口不存在，请检查项目更新", "PROJECT_INCOMPLETE");
      await requireFile(
        path.join(PATHS.serverDirectory, "encode-mp4.mjs"),
        "Web Runtime 编码器入口不存在",
        "PROJECT_INCOMPLETE",
      );
      const targetVideo = await findWorkspaceVideo("data_dst");
      if (!targetVideo) {
        throw new CommandValidationError(
          "未找到 workspace/data_dst.* 参考视频",
          "INPUT_MISSING",
          { path: path.join(PATHS.workspaceRoot, "data_dst.*") },
        );
      }
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "data_dst", "merged"),
        "merged 图片序列不存在或为空",
      );
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "data_dst", "merged_mask"),
        "merged_mask 图片序列不存在或为空",
      );
    },
    build(context) {
      return {
        executable: process.execPath,
        args: [
          path.join(PATHS.serverDirectory, "encode-mp4.mjs"),
          "standard",
          String(context.parameters.bitrate ?? ""),
        ],
        env: buildDflEnvironment("current"),
      };
    },
    async postflight() {
      await requireNonEmptyFile(
        path.join(PATHS.workspaceRoot, "result.mp4"),
        "编码已结束，但 result.mp4 不存在或为空",
      );
      await requireNonEmptyFile(
        path.join(PATHS.workspaceRoot, "result_mask.mp4"),
        "编码已结束，但 result_mask.mp4 不存在或为空",
      );
    },
  },
  "encode.mp4_lossless": {
    id: "encode.mp4_lossless",
    label: "导出 MP4（YUV 编码无损）",
    shortLabel: "MP4 CRF 0",
    description: "以 CRF 0 编码 MP4；保持编码后的 YUV 样本，RGB 转换和 AAC 音频不保证无损。",
    profile: "current",
    category: "encode",
    stage: "encode",
    side: "dst",
    interactive: true,
    parameters: [],
    controls: [],
    locks: ["workspace:data_dst_merged", "workspace:result"],
    async preflight() {
      await definitions["encode.mp4"].preflight();
    },
    build() {
      return {
        executable: process.execPath,
        args: [path.join(PATHS.serverDirectory, "encode-mp4.mjs"), "lossless"],
        env: buildDflEnvironment("current"),
      };
    },
    async postflight() {
      await definitions["encode.mp4"].postflight();
    },
  },
  ...createDatasetUtilityDefinitions(),
  ...createXsegUtilityDefinitions(),
  "video.cut_src": buildVideoCut("src"),
  "video.cut_dst": buildVideoCut("dst"),
  "dst.denoise_frames": {
    id: "dst.denoise_frames",
    label: "降噪 DST 图片帧",
    shortLabel: "DST 降噪",
    description: "使用 DFL 视频工具对 data_dst 图片序列做时域降噪。",
    profile: "current",
    category: "video",
    stage: "frames",
    side: "dst",
    interactive: true,
    parameters: DENOISE_PARAMETERS,
    controls: [],
    locks: ["workspace:data_dst"],
    async preflight() {
      await requireFile(PATHS.python, "内置 Python 不存在，请在启动器中修复依赖", "RUNTIME_MISSING");
      await requireFile(PATHS.dflMain, "current DeepFaceLab 入口不存在，请检查项目更新", "PROJECT_INCOMPLETE");
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "data_dst"),
        "DST 图片帧不存在或为空",
      );
    },
    build(context) {
      return {
        executable: PATHS.python,
        args: [
          PATHS.dflMain,
          "videoed",
          "denoise-image-sequence",
          "--input-dir",
          path.join(PATHS.workspaceRoot, "data_dst"),
          "--factor",
          String(context.parameters.factor),
        ],
        env: buildDflEnvironment("current"),
      };
    },
    async postflight() {
      await requireDirectoryWithFiles(
        path.join(PATHS.workspaceRoot, "data_dst"),
        "DST 降噪结束，但图片帧目录为空",
      );
    },
  },
  "export.dfm_me": buildModelExport("ME", "current", "ME"),
  "export.dfm_tae": buildModelExport("TAE", "current", "TAEQI2.1"),
  "merge.me": buildModelMerge("ME", "current", "ME"),
  "merge.tae": buildModelMerge("TAE", "current", "TAEQI2.1"),
  "merge.preview_me": buildMergePreview(),
  "encode.avi": buildAdditionalEncode("encode.avi", "导出 AVI", "avi", "avi"),
  "encode.master": {
    ...buildAdditionalEncode("encode.master", "导出 RGB 母版", "master", "nut"),
    description: "生成 FFV1 RGB 母版 result.nut 与 result_mask.nut；回读校验像素、帧时间和音轨，并保存 .media.json。",
    async postflight() {
      await buildAdditionalEncode("encode.master", "导出 RGB 母版", "master", "nut").postflight();
      for (const name of ["result.nut.media.json", "result_mask.nut.media.json"])
        await requireNonEmptyFile(path.join(PATHS.workspaceRoot, name), `母版缺少媒体校验记录：${name}`);
    },
  },
  "encode.quality": {
    ...buildAdditionalEncode("encode.quality", "导出母版与播放版", "quality", "mp4"),
    description: "先生成并验证 FFV1 RGB 母版，再生成高质量 MP4 播放版；保留成片、遮罩与媒体记录。",
    async postflight() {
      for (const extension of ["nut", "mp4"]) {
        await buildAdditionalEncode("encode.quality", "导出母版与播放版", "quality", extension).postflight();
        for (const prefix of ["result", "result_mask"])
          await requireNonEmptyFile(path.join(PATHS.workspaceRoot, `${prefix}.${extension}.media.json`), "导出缺少媒体校验记录");
      }
    },
  },
  "encode.mov_lossless": buildAdditionalEncode(
    "encode.mov_lossless",
    "导出无损 MOV",
    "mov-lossless",
    "mov",
  ),
});

export function listCommands() {
  return Object.values(definitions).map((definition) => ({
    id: definition.id,
    label: definition.label,
    shortLabel: definition.shortLabel,
    description: definition.description,
    profile: definition.profile,
    category: definition.category,
    stage: definition.stage,
    side: definition.side,
    interactive: definition.interactive,
    parameters: definition.parameters ?? [],
    controls: definition.controls,
    locks: definition.locks,
  }));
}

function requireDefinition(commandId) {
  if (typeof commandId !== "string" || !Object.hasOwn(definitions, commandId)) {
    throw new CommandValidationError("不支持的命令", "COMMAND_NOT_ALLOWED");
  }
  return definitions[commandId];
}

export async function preflightCommand(commandId, context = {}) {
  const definition = requireDefinition(commandId);
  const result = await definition.preflight(context);
  return { definition, result };
}

function validateParameterValue(schema, value) {
  if (schema.type === "boolean") {
    if (typeof value !== "boolean") {
      throw new CommandValidationError(`${schema.label} 必须是布尔值`, "PARAMETER_INVALID");
    }
    return value;
  }

  if (schema.type === "number") {
    if (schema.configKey && (typeof value === "boolean" || value === null || value === "")) {
      throw new CommandValidationError(`${schema.label} 必须是数字`, "PARAMETER_INVALID");
    }
    const number = typeof value === "number" ? value : Number(value);
    if (!Number.isFinite(number)) {
      throw new CommandValidationError(`${schema.label} 必须是数字`, "PARAMETER_INVALID");
    }
    if (schema.integer && !Number.isInteger(number)) {
      throw new CommandValidationError(`${schema.label} 必须是整数`, "PARAMETER_INVALID");
    }
    if (schema.min !== undefined && number < schema.min) {
      throw new CommandValidationError(
        `${schema.label} 不能小于 ${schema.min}`,
        "PARAMETER_OUT_OF_RANGE",
      );
    }
    if (schema.max !== undefined && number > schema.max) {
      throw new CommandValidationError(
        `${schema.label} 不能大于 ${schema.max}`,
        "PARAMETER_OUT_OF_RANGE",
      );
    }
    return number;
  }

  if (schema.type === "select") {
    if (schema.configKey === "archi" && typeof value === "string" && /^(df|liae)(-[udtc]+)?$/.test(value)
        && new Set(value.split("-")[1] ?? "").size === (value.split("-")[1] ?? "").length) return value;
    const option = schema.options.find((candidate) => String(candidate.value) === String(value));
    if (!option) {
      throw new CommandValidationError(`${schema.label} 的选项不受支持`, "PARAMETER_INVALID");
    }
    return option.value;
  }

  if (schema.type === "text") {
    if (typeof value !== "string" || value.length > (schema.maxLength ?? 120) || /[\u0000-\u001f]/.test(value)) {
      throw new CommandValidationError(`${schema.label} 的格式不合法`, "PARAMETER_INVALID");
    }
    if (value === "") return value;
    if (schema.format === "gpu-indexes" && !/^\d+(,\d+)*$/.test(value)) {
      throw new CommandValidationError(
        `${schema.label} 只接受 0 或 0,1 这类格式`,
        "PARAMETER_INVALID",
      );
    }
    if (
      schema.format === "time-code"
      && !/^(?:\d{1,3}:)?[0-5]?\d:[0-5]\d(?:\.\d{1,3})?$/.test(value)
    ) {
      throw new CommandValidationError(
        `${schema.label} 需使用 HH:MM:SS.mmm 格式`,
        "PARAMETER_INVALID",
      );
    }
    if (
      schema.format === "model-name"
      && (/[/\\:*?"<>|\u0000-\u001f]/.test(value) || value.trim() !== value)
    ) {
      throw new CommandValidationError(
        `${schema.label} 包含不允许的字符`,
        "PARAMETER_INVALID",
      );
    }
    return value;
  }

  throw new CommandValidationError(`未知参数类型：${schema.type}`, "PARAMETER_SCHEMA_INVALID");
}

export function validateCommandParameters(commandId, rawParameters = {}, launchMode = "cli") {
  const definition = requireDefinition(commandId);
  if (!["cli", "guided"].includes(launchMode)) {
    throw new CommandValidationError("启动模式不受支持", "LAUNCH_MODE_INVALID");
  }
  if (rawParameters === null || typeof rawParameters !== "object" || Array.isArray(rawParameters)) {
    throw new CommandValidationError("任务参数必须是对象", "PARAMETERS_INVALID");
  }
  const schemas = definition.parameters ?? [];
  const allowedIds = new Set(schemas.map((schema) => schema.id));
  const unknown = Object.keys(rawParameters).find((key) => !allowedIds.has(key));
  if (unknown) {
    throw new CommandValidationError(`不支持的任务参数：${unknown}`, "PARAMETER_NOT_ALLOWED");
  }
  if (launchMode === "cli") return {};

  return Object.fromEntries(schemas.map((schema) => {
    const value = Object.hasOwn(rawParameters, schema.id)
      ? rawParameters[schema.id]
      : schema.default;
    return [schema.id, validateParameterValue(schema, value)];
  }));
}

export async function prepareCommand(commandId, options = {}) {
  const launchMode = options.launchMode ?? "cli";
  const parameters = validateCommandParameters(
    commandId,
    options.parameters ?? {},
    launchMode,
  );
  const { definition, result: preflight } = await preflightCommand(commandId, {
    launchMode,
    parameters,
    requestedParameterIds: Object.keys(options.parameters ?? {}),
    trainingEvaluationManager: options.trainingEvaluationManager,
  });
  return { definition, launchMode, parameters, preflight };
}

export function buildCommand(definition, context) {
  const launch = definition.build(context);
  return {
    definition,
    launch: {
      ...launch,
      cwd: PATHS.repositoryRoot,
    },
  };
}

export function getCommandDefinition(commandId) {
  return definitions[commandId] ?? null;
}

export function formatCommand(executable, args) {
  const quote = (value) => (/\s|"/.test(value) ? `"${value.replaceAll('"', '\\"')}"` : value);
  return [executable, ...args].map(quote).join(" ");
}
