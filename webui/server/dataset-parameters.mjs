import { GPU_PARAMETERS } from "./media-parameters.mjs";

export const FACE_PARAMETERS = [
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

export const FRAME_FACE_PARAMETERS = [
  ...FACE_PARAMETERS,
  {
    id: "outputDebug", label: "写入调试图片", type: "boolean", default: false, advanced: true,
    help: "将人脸框和关键点图片写入 aligned_debug。关闭时保留已有调试图片。",
  },
];

export const SORT_PARAMETERS = [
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

export const CUT_PARAMETERS = [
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

export const DENOISE_PARAMETERS = [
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

export const PACK_PARAMETERS = [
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
