import { jobHoldsWorkspace, activeOperationStates as ACTIVE_OPERATION_STATES } from "../shared/task-states.mjs";
import { handleDesk } from "./desk-api.mjs";
import { AssetError } from "./asset-files.mjs";
import { listPendingQuarantines, resolvePendingQuarantine } from "./quarantine-journal.mjs";
import { listPendingRestores, resolvePendingRestore } from "./quarantine-restore.mjs";
import { AlignedPublisher, listPendingEdits, resolvePendingEdit } from "./cleaning.mjs";
import { listPendingDeliveries } from "./delivery-center.mjs";
import { applyMediaRecovery, listMediaRecovery, listPendingMediaRecovery, previewMediaRecovery } from "./media-recovery.mjs";
import { WorkflowManager, workflowArchiveExclusions } from "./workflow-manager.mjs";
import { pendingWorkflow } from "./project-activity.mjs";
import { materialReceipt, pendingMaterials, checkMaterial, recoverMaterial } from "./material-guard.mjs";
import { frameReceipt, pendingFrames, checkFrames, recoverFrames } from "./frame-transaction.mjs";
import { suspendViews } from "./view-cache.mjs";
import { createServer } from "node:http";
import { createReadStream } from "node:fs";
import { spawn } from "node:child_process";
import { randomBytes, timingSafeEqual } from "node:crypto";
import { open, readFile, stat } from "node:fs/promises";
import { pipeline } from "node:stream/promises";
import path from "node:path";
import { WebSocketServer } from "ws";
import { attachTerminal } from "./terminal-channel.mjs";
import { releaseVersion } from "../../release/version.mjs";
import { inspectBuild } from "./build-identity.mjs";
import { inspectInstallation } from "../../release/installation.mjs";
import { prepareFeedback } from "../../release/feedback.mjs";
import { inspectToolResources } from "./system-readiness.mjs";
import { checkLocalToolchain } from "./toolchain-check.mjs";
import { assignRole, previewRoleAssignment, listRoleAssignments, previewRoleRestore, restoreRoleAssignment } from "./role-assignment-manager.mjs";
import { reviewProgress } from "./review-progress.mjs";
import {
  auditAlignedAssets,
  applyAlignedRepair,
  buildAlignedPoseAtlas,
  buildAlignedSimilarityGroups,
  buildAlignedRoleGroups,
  retainAlignedRoles,
  inspectAlignedPack,
  inspectAlignedAnnotation,
  inspectQuarantinedAnnotation,
  inspectExtractionCoverage,
  listAlignedAssets,
  listAlignedRepairBackups,
  listAlignedQuarantine,
  previewAlignedRepair,
  quarantineAlignedImage,
  quarantineAlignedImages,
  roleDatasetSnapshot, roleReviewSnapshot,
  previewRepairRestore, restoreAlignedRepair,
  restoreAlignedImage,
  previewAlignedRestore,
  saveAlignedAnnotation,
  streamAlignedImage,
  streamAlignedPoster,
  streamQuarantinedImage,
} from "./asset-manager.mjs";
import { listCommands, prepareCommand } from "./command-registry.mjs";
import { ME_CONFIG_PARAMETERS } from "../shared/me-training-options.mjs";
import { TAE_CONFIG_PARAMETERS } from "../shared/tae-training-options.mjs";
import { describeEnvironment } from "./environment.mjs";
import { DisabledExternalWindowAdapter } from "./external-window-adapter.mjs";
import { JobManager } from "./job-manager.mjs";
import { lookupSubmission, submitOnce, listUnconfirmedSubmissions } from "./job-submissions.mjs";
import { ModelBackupManager } from "./model-backup-manager.mjs";
import { inspectTaeWeights, localTaeWeightsPath } from "./tae-weights.mjs";
import { OperationManager, progressWriter } from "./operation-manager.mjs";
import { ThumbnailReader } from "./thumbnail-reader.mjs";
import { assertHelperStopsConfirmed, closeHelperProcesses } from "./helper-process.mjs";
import { ImageServiceManager } from "./image-service-manager.mjs";
import { RestorationManager } from "./restoration-manager.mjs";
import { createMaskAssistDraft, listMaskAssistDrafts, readMaskAssistDraft, publishMaskAssistCopies, resolveMaskAssistFile } from "./mask-assist-manager.mjs";
import { bestFacesetManager } from "./best-faceset-manager.mjs";
import { projectUiStateManager } from "./project-ui-state-manager.mjs";
import { inspectMergePreview, resolveMergePreviewAsset } from "./merge-preview-manager.mjs";
import { PATHS, pathExists } from "./paths.mjs";
import { ProjectManager } from "./project-manager.mjs";
import { buildDiagnosticSnapshot, inspectStorage } from "./system-diagnostics.mjs";
import { getGpuTelemetry } from "./telemetry.mjs";
import { createTrainingModelKey, TrainingEvaluationManager } from "./training-evaluation-manager.mjs";
import {
  importWorkspaceVideo,
  inspectExportReadiness,
  inspectWorkspace,
  listMergeReview,
  listWorkspaceMaterialArchives,
  resolveReviewAsset,
  resolveWorkspaceArtifact,
  resolveWorkspaceMaterial,
  restoreWorkspaceMaterial,
} from "./workspace-manager.mjs";
import {
  detectVideoScenes,
  extractVideoSegments,
  inspectVideoTimeline,
  listFrameArchives,
  restoreFrameArchive,
  saveVideoSegments,
} from "./video-tool-manager.mjs";

const MAX_BODY_BYTES = 256 * 1024;
const MAX_IMAGE_INPUT_BYTES = 50 * 1024 * 1024;

async function readImageInput(request) {
  const length = Number(request.headers["content-length"]);
  if (Number.isFinite(length) && length > MAX_IMAGE_INPUT_BYTES) {
    throw apiError("单张图片不能超过 50 MB", "IMAGE_INPUT_TOO_LARGE", 413);
  }
  const chunks = [];
  let bytes = 0;
  for await (const chunk of request) {
    bytes += chunk.length;
    if (bytes > MAX_IMAGE_INPUT_BYTES) {
      throw apiError("单张图片不能超过 50 MB", "IMAGE_INPUT_TOO_LARGE", 413);
    }
    chunks.push(chunk);
  }
  if (request.aborted) throw apiError("本地图片暂存已中断", "IMAGE_INPUT_ABORTED", 400);
  return Buffer.concat(chunks, bytes);
}

async function sendImageServiceFile(response, file, { download = false } = {}) {
  // Saved results carry the exact bytes checked against their original digest.
  // Reopening their path could serve a replacement created after verification.
  const bytes = Buffer.isBuffer(file.bytes) ? file.bytes : null;
  const size = bytes ? bytes.length : (await stat(file.path)).size;
  response.writeHead(200, {
    "Content-Type": file.mimeType,
    "Content-Length": size,
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    ...(download ? {
      "Content-Disposition": `attachment; filename="image${path.extname(file.name)}"; filename*=UTF-8''${encodeURIComponent(file.name)}`,
    } : {}),
  });
  if (bytes) { response.end(bytes); return; }
  return pipeline(createReadStream(file.path), response);
}
const TRAIN_CONFIG_KEYS = new Set([...ME_CONFIG_PARAMETERS, ...TAE_CONFIG_PARAMETERS].map(parameter => parameter.configKey));
// Expose confirmation data explicitly rather than forwarding internal preflight state.
function trainingPreflightSummary(training) {
  if (!training) return null;
  const fields = ["initializeFrom", "initialization", "resumed", "srcFaceset", "dstFaceset", "pretrainingDataDir",
    "sourceDirectory", "legacyModelName", "destination", "networkOnly", "newOptimizationStage"];
  return {
    config: Object.fromEntries(Object.entries(training.config ?? {}).filter(([key]) => TRAIN_CONFIG_KEYS.has(key))),
    changes: (training.changes ?? []).map(change => typeof change === "string"
      ? { field: change, next: training.config?.[change] } : change).filter(change => TRAIN_CONFIG_KEYS.has(change.field))
      .map(change => ({ field: change.field, previous: change.previous, next: change.next })),
    ...Object.fromEntries(fields.filter(key => Object.hasOwn(training, key)).map(key => [key, training[key]])),
  };
}
export const LARGE_UPLOAD_REQUEST_TIMEOUT_MS = 12 * 60 * 60 * 1000;
export const PROJECT_RESTART_RETRY_MS = 2_000;
export const SUPPORTED_OPERATION_KINDS = Object.freeze([
  "asset-audit",
  "pose-atlas",
  "similarity",
  "roles",
  "pack",
  "coverage",
  "detect-scenes",
  "mask-assist",
  "mask-publish",
  "best-faceset-init",
  "best-faceset-analyze",
  "best-faceset-select",
  "best-faceset-publish",
  "best-faceset-recover",
  "best-faceset-review-create",
  "best-faceset-review-decide",
  "best-faceset-review-undo",
]);
const OPERATION_KIND_SET = new Set(SUPPORTED_OPERATION_KINDS);
const OPERATION_STAGE_LABELS = Object.freeze({
  "audit-samples": "分析素材质量",
  "coverage-alignments": "关联 aligned 人脸",
  "coverage-frames": "检查源帧覆盖",
  "pose-atlas": "估计姿态与质量",
  "similarity-features": "提取相似度特征",
  "similarity-pairs": "比较相似样本",
  "similarity-groups": "整理相似样本组",
  "role-features": "提取角色特征",
  "role-clusters": "整理角色候选",
});
const RUNTIME_VERSION = releaseVersion.version;
const SESSION_COOKIE = "dfl_web_session";
const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "[::1]", "::1"]);
const DEFAULT_ALLOWED_ORIGINS = new Set([
  "http://127.0.0.1:4173",
  "http://localhost:4173",
  "http://terminal.local:4173",
]);

const MIME_TYPES = new Map([
  [".css", "text/css; charset=utf-8"],
  [".html", "text/html; charset=utf-8"],
  [".ico", "image/x-icon"],
  [".jpeg", "image/jpeg"],
  [".jpg", "image/jpeg"],
  [".js", "text/javascript; charset=utf-8"],
  [".json", "application/json; charset=utf-8"],
  [".png", "image/png"],
  [".svg", "image/svg+xml"],
  [".woff2", "font/woff2"],
]);

function sendJson(response, status, value, headers = {}) {
  response.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store",
    ...headers,
  });
  response.end(JSON.stringify(value));
}

function sendError(response, error) {
  // A partial media response cannot be followed by a JSON error.
  if (response.destroyed || response.headersSent) return response.destroy();
  const status = Number.isInteger(error?.status) ? error.status : 500;
  const message = status >= 500 ? "本地服务发生错误" : error?.message ?? "请求失败";
  sendJson(response, status, {
    ok: false,
    error: {
      code: error?.code ?? "INTERNAL_ERROR",
      message,
      ...(error?.details ? { details: error.details } : {}),
    },
  });
}

function runtimeConflict(message, code, details) {
  const error = new Error(message);
  error.code = code;
  error.status = 409;
  error.details = details;
  return error;
}

function apiError(message, code, status = 400, details) {
  const error = new Error(message);
  error.code = code;
  error.status = status;
  error.details = details;
  return error;
}

function parseRequiredBytes(value) {
  if (value == null || value === "") return 0;
  if (!/^\d+$/.test(String(value))) {
    throw apiError("requiredBytes 必须是非负整数字节数", "REQUIRED_BYTES_INVALID");
  }
  const bytes = Number(value);
  if (!Number.isSafeInteger(bytes)) {
    throw apiError("requiredBytes 超出安全整数范围", "REQUIRED_BYTES_INVALID");
  }
  return bytes;
}

async function sendVideoArtifact(request, response, target) {
  let file;
  try {
    file = await open(target, "r");
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
    return sendJson(response, 404, {
      ok: false,
      error: { code: "ARTIFACT_MISSING", message: "输出文件尚未生成" },
    });
  }
  try {
    // Use one handle for both the length and the bytes. A new delivery may
    // replace this path while a player seeks or changes the selected version.
    const { size } = await file.stat();
    const contentType = {
      ".json":"application/json; charset=utf-8", ".nut":"application/octet-stream",
      ".avi":"video/x-msvideo", ".mov":"video/quicktime",
    }[path.extname(target).toLowerCase()] ?? "video/mp4";
    const range = request.headers.range?.match(/^bytes=(\d*)-(\d*)$/i);
    const headers = { "Content-Type":contentType, "Accept-Ranges":"bytes", "Cache-Control":"no-cache" };
    let start = 0, end = size - 1;
    if (range) {
      const [, lower, upper] = range;
      if (lower) {
        start = Number(lower);
        if (upper) end = Math.min(Number(upper), end);
      } else {
        // A suffix such as bytes=-32 requests the last 32 bytes.
        start = Math.max(0, size - Number(upper));
      }
      if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start > end) {
        response.writeHead(416, { "Content-Range": `bytes */${size}` });
        return response.end();
      }
      headers["Content-Range"] = `bytes ${start}-${end}/${size}`;
    }
    response.writeHead(range ? 206 : 200, { ...headers, "Content-Length":end - start + 1 });
    if (!size) return response.end();
    // Plain pipe() can leave a paused stream holding the previous output
    // open indefinitely on Windows if the browser abandons a range.
    await pipeline(file.createReadStream({start, end, autoClose:false}), response);
  } finally {
    await file.close();
  }
}

async function sendReviewImage(response, target) {
  if (!(await pathExists(target))) {
    return sendJson(response, 404, {
      ok: false,
      error: { code: "REVIEW_IMAGE_MISSING", message: "复核图片尚未生成" },
    });
  }
  const fileStat = await stat(target);
  const extension = path.extname(target).toLowerCase();
  const contentType = extension === ".png"
    ? "image/png"
    : extension === ".webp"
      ? "image/webp"
      : "image/jpeg";
  response.writeHead(200, {
    "Content-Type": contentType,
    "Content-Length": fileStat.size,
    "Cache-Control": "private, max-age=30",
  });
  return pipeline(createReadStream(target), response);
}

function parseCookies(header = "") {
  return Object.fromEntries(
    header
      .split(";")
      .map((item) => item.trim())
      .filter(Boolean)
      .map((item) => {
        const separator = item.indexOf("=");
        return separator === -1
          ? [decodeURIComponent(item), ""]
          : [decodeURIComponent(item.slice(0, separator)), decodeURIComponent(item.slice(separator + 1))];
      }),
  );
}

function safeTokenEqual(left, right) {
  if (typeof left !== "string" || typeof right !== "string") return false;
  const leftBytes = Buffer.from(left);
  const rightBytes = Buffer.from(right);
  return leftBytes.length === rightBytes.length && timingSafeEqual(leftBytes, rightBytes);
}

function isAllowedOrigin(origin, allowedOrigins) {
  if (!origin) return true;
  try {
    const parsed = new URL(origin);
    return ["http:", "https:"].includes(parsed.protocol) && allowedOrigins.has(parsed.origin);
  } catch {
    return false;
  }
}

async function readJsonBody(request) {
  const chunks = [];
  let size = 0;
  for await (const chunk of request) {
    size += chunk.length;
    if (size > MAX_BODY_BYTES) {
      const error = new Error("请求体过大");
      error.code = "REQUEST_TOO_LARGE";
      error.status = 413;
      throw error;
    }
    chunks.push(chunk);
  }
  if (!chunks.length) return {};
  try {
    return JSON.parse(Buffer.concat(chunks).toString("utf8"));
  } catch {
    const error = new Error("JSON 请求体无效");
    error.code = "INVALID_JSON";
    error.status = 400;
    throw error;
  }
}

function isWriteRequest(request) {
  return !["GET", "HEAD", "OPTIONS"].includes(request.method ?? "GET");
}

export class RuntimeServer {
  constructor({
    trainingEvaluationManager = new TrainingEvaluationManager(),
    jobManager = null,
    modelBackupManager = new ModelBackupManager(),
    operationManager = new OperationManager(),
    imageServiceManager = new ImageServiceManager(),
    restorationManager = null,
    facesetManager = bestFacesetManager,
    uiStateManager = projectUiStateManager,
    externalWindowAdapter = new DisabledExternalWindowAdapter(),
    projectManager = new ProjectManager(),
    commandPreparer = prepareCommand,
    onProjectActivation = null,
    requestProcessExit = (code) => process.exit(code),
    requestTimeoutMs = LARGE_UPLOAD_REQUEST_TIMEOUT_MS,
    projectRestartRetryMs = PROJECT_RESTART_RETRY_MS,
    staticRoot = PATHS.staticRoot,
    allowedOrigins = DEFAULT_ALLOWED_ORIGINS,
  } = {}) {
    this.trainingEvaluationManager = trainingEvaluationManager;
    this.workflow = new WorkflowManager(this);
    this.jobManager = jobManager ?? new JobManager({ trainingEvaluationManager });
    this.modelBackupManager = modelBackupManager;
    this.operationManager = operationManager;
    this.imageServiceManager = imageServiceManager;
    this.facesetManager = facesetManager;
    this.uiStateManager = uiStateManager;
    this.restorationActiveTaskId = null;
    this.restorationStartReservation = false;
    this.qualityOperationReservation = null;
    this.restorationManager = restorationManager ?? new RestorationManager({
      assertCanStart: async () => { this.assertQualityOperationIdle({ ignoreRestoration: true, allowAssetAudit: true }); this.restorationStartReservation = true; },
      onActiveChange: taskId => { this.restorationStartReservation = false; this.restorationActiveTaskId = taskId; },
    });
    this.imageServiceInitializationError = null;
    this.externalWindowAdapter = externalWindowAdapter;
    this.projectManager = projectManager;
    this.commandPreparer = commandPreparer;
    this.onProjectActivation = onProjectActivation ?? ((result) => this.scheduleProjectRestart(result));
    this.requestProcessExit = requestProcessExit;
    this.requestTimeoutMs = Math.max(Number(requestTimeoutMs) || LARGE_UPLOAD_REQUEST_TIMEOUT_MS, 5 * 60 * 1000);
    this.projectRestartRetryMs = Math.max(500, Number(projectRestartRetryMs) || PROJECT_RESTART_RETRY_MS);
    this.staticRoot = staticRoot;
    this.allowedOrigins = new Set(allowedOrigins);
    this.sessionToken = randomBytes(32).toString("hex");
    this.instanceId = randomBytes(16).toString("hex");
    this.workspaceMutation = null;
    this.pendingWrites = 0;
    this.projectRestartPending = false;
    this.projectRestartTimer = null;
    this.projectRestartBusyWarningIssued = false;
    this.httpServer = null;
    this.httpSockets = new Set();
    this.webSocketServer = null;
    this.isStopping = false;
  }

  async start({ host = "127.0.0.1", port = 4174 } = {}) {
    if (!LOOPBACK_HOSTS.has(host)) {
      throw new Error("本地运行时只允许监听 loopback 地址");
    }
    this.isStopping = false;
    this.instanceId = randomBytes(16).toString("hex");
    await Promise.all([
      this.jobManager.initialize(),
      this.operationManager.initialize(),
      this.trainingEvaluationManager.initialize(),
      this.restorationManager.initialize(),
      Promise.resolve().then(() => this.imageServiceManager.initialize()).catch(error => {
        // An unreadable optional image-service record must not disable DFL.
        // Preserve the file and report an unknown state on this feature's API.
        this.imageServiceInitializationError = error;
      }),
    ]);
    this.thumbnailReader = new ThumbnailReader();
    this.alignedPublisher = new AlignedPublisher();
    this.webSocketServer = new WebSocketServer({ noServer: true, maxPayload: 64 * 1024 });
    const httpServer = createServer((request, response) => {
      // close() only reaps sockets idle at that instant. Don't let polling
      // tabs reuse a connection that was serving a response during shutdown.
      response.once("finish", () => {
        if (!httpServer.listening) httpServer.closeIdleConnections();
      });
      void this.handleRequest(request, response);
    });
    this.httpServer = httpServer;
    this.httpServer.requestTimeout = this.requestTimeoutMs;
    this.httpServer.on("connection", (socket) => {
      this.httpSockets.add(socket);
      socket.once("close", () => this.httpSockets.delete(socket));
    });
    this.httpServer.on("upgrade", (request, socket, head) => {
      void this.handleUpgrade(request, socket, head);
    });

    await new Promise((resolve, reject) => {
      this.httpServer.once("error", reject);
      this.httpServer.listen(port, host, () => {
        this.httpServer.off("error", reject);
        resolve();
      });
    });
    if (await pathExists(path.join(this.staticRoot, "index.html")) && await pathExists(PATHS.python)) {
      this.thumbnailReader.warm();
    }
    const address = this.address();
    if (address) {
      for (const hostname of ["127.0.0.1", "localhost", "[::1]"]) {
        this.allowedOrigins.add(`http://${hostname}:${address.port}`);
      }
    }
    return address;
  }

  address() {
    const address = this.httpServer?.address();
    return typeof address === "object" && address
      ? { host: address.address, port: address.port }
      : null;
  }

  activeJobs() {
    if (typeof this.jobManager.activeJobs === "function") return this.jobManager.activeJobs();
    return this.jobManager.list().filter(jobHoldsWorkspace);
  }

  activeOperations() {
    return [
      ...this.operationManager.list().filter((operation) => ACTIVE_OPERATION_STATES.has(operation?.status)),
      ...(this.imageServiceManager.activeTasks?.() ?? []),
      ...(this.restorationManager.activeTasks?.() ?? []),
    ];
  }

  scheduleProjectRestart(result) {
    if (!result.restartRequired) return;
    this.projectRestartPending = true;
    this.projectRestartBusyWarningIssued = false;
    this.armProjectRestart(250);
  }

  armProjectRestart(delayMs) {
    if (this.projectRestartTimer) clearTimeout(this.projectRestartTimer);
    this.projectRestartTimer = setTimeout(() => {
      this.projectRestartTimer = null;
      void (async () => {
        const activeJobs = this.activeJobs().filter((job) => !job.runtimeIndependent);
        const activeOperations = this.activeOperations();
        if (activeJobs.length || activeOperations.length) {
          if (!this.projectRestartBusyWarningIssued) {
            this.projectRestartBusyWarningIssued = true;
            this.jobManager.emit?.("warning", {
              message: "项目切换后的计划重启正在等待运行中任务结束，服务不会放弃任务控制权",
              jobId: activeJobs[0]?.id,
              operationId: activeOperations[0]?.id,
            });
          }
          this.armProjectRestart(this.projectRestartRetryMs);
          return;
        }
        try {
          await this.stop({ plannedRestart: true });
          this.requestProcessExit(75);
        } catch (error) {
          if (["RUNTIME_RESTART_JOB_BUSY", "RUNTIME_RESTART_OPERATION_BUSY"].includes(error?.code)) {
            this.armProjectRestart(this.projectRestartRetryMs);
            return;
          }
          this.projectRestartPending = false;
          this.projectRestartBusyWarningIssued = false;
          this.jobManager.emit?.("warning", {
            message: "项目切换后的计划重启失败，请手动重启本地服务",
            error,
          });
        }
      })();
    }, delayMs);
    this.projectRestartTimer.unref?.();
  }

  async stop({ plannedRestart = false } = {}) {
    const activeJobs = this.activeJobs().filter((job) => !job.runtimeIndependent);
    if (plannedRestart && activeJobs.length) {
      throw runtimeConflict(
        "运行中的任务阻止本地服务计划重启；请先安全停止任务",
        "RUNTIME_RESTART_JOB_BUSY",
        { jobIds: activeJobs.map((job) => job.id) },
      );
    }
    const activeOperations = this.activeOperations();
    if (plannedRestart && activeOperations.length) {
      throw runtimeConflict(
        "运行中的后台操作阻止本地服务计划重启；请等待操作完成或取消操作",
        "RUNTIME_RESTART_OPERATION_BUSY",
        { operationIds: activeOperations.map((operation) => operation.id) },
      );
    }
    this.isStopping = true;
    clearTimeout(this.workflow.timer);
    this.workflow.active = null;
    if (!plannedRestart) {
      if (this.projectRestartTimer) clearTimeout(this.projectRestartTimer);
      this.projectRestartTimer = null;
      this.projectRestartPending = false;
      this.projectRestartBusyWarningIssued = false;
    }
    await this.jobManager.flushAll?.();
    const qualityOperations = activeOperations.filter(operation =>
      ["delivery-preserve","mask-publish"].includes(operation.kind) || this.operationManager.get(operation.id)?.cancellable);
    await Promise.all(qualityOperations.map(operation => this.operationManager.cancel(operation.id)));
    await Promise.all(qualityOperations.map(operation => this.operationManager.wait(operation.id)));
    if (this.qualityOperationReservation?.stopUnconfirmed) throw runtimeConflict(
      this.qualityOperationReservation.stopUnconfirmed, this.qualityOperationReservation.stopCode ?? "MASK_STOP_UNCONFIRMED");
    await this.thumbnailReader?.close();
    await this.alignedPublisher?.close();
    await closeHelperProcesses();
    await this.imageServiceManager.close?.();
    await this.restorationManager.close?.();
    for (const client of this.webSocketServer?.clients ?? []) client.close(1001, "服务停止");
    await new Promise((resolve) => {
      if (!this.httpServer?.listening) return resolve();
      this.httpServer.close(() => resolve());
      // Node can miss browser preconnects in its idle HTTP pool. Once the
      // listener is closed, drain anything that has started sending a request.
      for (const socket of this.httpSockets) {
        if (socket.bytesRead === 0) socket.destroy();
      }
    });
    this.webSocketServer?.close();
  }

  requestHasSession(request) {
    const token = parseCookies(request.headers.cookie)[SESSION_COOKIE];
    return safeTokenEqual(token, this.sessionToken);
  }

  assertNoWorkspaceMutation() {
    assertHelperStopsConfirmed();
    if (this.qualityOperationReservation?.stopUnconfirmed) throw runtimeConflict(
      this.qualityOperationReservation.stopUnconfirmed, this.qualityOperationReservation.stopCode ?? "MASK_STOP_UNCONFIRMED");
    if (this.isStopping) throw runtimeConflict("本地服务正在安全停止，请等待重启后再创建任务", "RUNTIME_STOPPING");
    if (this.restorationStartReservation || this.restorationActiveTaskId || this.qualityOperationReservation) {
      throw runtimeConflict("本地质量处理正在运行，请等待完成或安全取消后再操作工作区", "QUALITY_TASK_BUSY", {
        taskId: this.restorationActiveTaskId, operation: this.qualityOperationReservation?.label,
      });
    }
    if (this.projectRestartPending) {
      throw runtimeConflict(
        "项目已切换，正在重启本地服务；请稍候",
        "PROJECT_RESTART_PENDING",
      );
    }
    if (this.workspaceMutation) {
      throw runtimeConflict(
        `工作区正在执行“${this.workspaceMutation}”，请等待完成后重试`,
        "WORKSPACE_MUTATION_BUSY",
        { operation: this.workspaceMutation },
      );
    }
  }
  assertProjectUiWriteAllowed() {
    assertHelperStopsConfirmed();
    if (this.isStopping) throw runtimeConflict("本地服务正在安全停止，请等待重启后再保存选择", "RUNTIME_STOPPING");
    if (this.projectRestartPending) throw runtimeConflict("项目已切换，请等新项目就绪后再保存", "PROJECT_RESTART_PENDING");
    if (this.qualityOperationReservation?.stopUnconfirmed) throw runtimeConflict(
      this.qualityOperationReservation.stopUnconfirmed, this.qualityOperationReservation.stopCode ?? "HELPER_STOP_UNCONFIRMED");
  }

  assertQualityOperationIdle({ ignoreRestoration = false, allowAssetAudit = false } = {}) {
    this.assertNoWorkspaceMutation();
    const operations = ignoreRestoration
      ? [...this.operationManager.list().filter(op => ACTIVE_OPERATION_STATES.has(op.status)), ...(this.imageServiceManager.activeTasks?.() ?? [])]
      : this.activeOperations();
    // An already-running CPU audit only reads the original aligned JPEGs;
    // source restoration writes a separate directory and preserves those bytes.
    const conflicts = operations.filter(operation => !(allowAssetAudit && operation.kind === "asset-audit"));
    if (this.activeJobs().length || conflicts.length)
      throw runtimeConflict("其他任务正在使用工作区或 GPU，请先等待完成或安全停止", "QUALITY_TASK_BUSY");
  }

  async withWorkspaceMutation(operation, callback, { allowActiveJobs = false } = {}) {
    if (!allowActiveJobs) await this.jobManager.refreshTrainerExits?.();
    this.assertNoWorkspaceMutation();
    const activeJobs = this.activeJobs();
    if (!allowActiveJobs && activeJobs.length) {
      const orphan = activeJobs.find(job => job.exitUnconfirmed);
      throw runtimeConflict(
        orphan ? `任务 ${orphan.id} 退出未确认。\n${orphan.error || "请核对进程，退出后刷新任务列表。"}`
          : "运行中的任务会占用工作区；请先安全停止任务再修改素材或数据集",
        "WORKSPACE_JOB_BUSY",
        { jobIds: activeJobs.map((job) => job.id) },
      );
    }
    this.workspaceMutation = operation;
    const releaseViews = suspendViews();
    try {
      return await callback();
    } finally {
      releaseViews();
      this.workspaceMutation = null;
    }
  }

  submitJob(callback) {
    // A retry launches a new process and must take the same reservation as a
    // fresh start. JobManager still decides which active jobs can coexist.
    return this.withWorkspaceMutation("启动任务", callback, { allowActiveJobs: true });
  }

  async readSimilarityReviewState(side) {
    const snapshot = await roleDatasetSnapshot(side);
    return { side, workspaceKey: PATHS.workspaceRoot, names: snapshot.names,
      fingerprint: snapshot.fingerprint };
  }

  reserveRoleGpu() {
    if (process.env.DFL_ROLE_DEVICE === "cpu" || this.activeJobs().length ||
        this.restorationStartReservation || this.restorationActiveTaskId ||
        this.imageServiceManager.activeTasks?.().length || this.qualityOperationReservation ||
        !this.jobManager.acquireLocks) return null;
    const lease = { id: "roles-" + randomBytes(12).toString("hex"), locks: ["gpu"] };
    try {
      this.jobManager.acquireLocks(lease.id, lease.locks);
    } catch (error) {
      if (error.code === "RESOURCE_LOCKED") return null;
      throw error;
    }
    return () => this.jobManager.releaseLocks(lease);
  }

  operationSpec(body = {}) {
    const kind = typeof body.kind === "string" ? body.kind.trim() : "";
    if (!OPERATION_KIND_SET.has(kind)) {
      throw apiError(
        "不支持的后台操作类型",
        "OPERATION_KIND_NOT_ALLOWED",
        400,
        { allowedKinds: SUPPORTED_OPERATION_KINDS },
      );
    }
    const parameters = body.parameters && typeof body.parameters === "object" && !Array.isArray(body.parameters)
      ? body.parameters
      : body;
    const side = body.side ?? parameters.side;
    if (!["src", "dst"].includes(side)) {
      throw apiError("后台操作需要指定 src 或 dst", "OPERATION_SIDE_INVALID");
    }
    const refresh = parameters.refresh === true;
    const definitions = {
      "asset-audit": {
        label: `${side.toUpperCase()} 数据审计`,
        stage: "分析素材质量",
        run: ({ signal, onProgress }) => auditAlignedAssets(side, {
          refresh,
          offset: parameters.offset,
          limit: parameters.limit,
          signal,
          onProgress,
        }),
      },
      "pose-atlas": {
        label: `${side.toUpperCase()} 姿势图谱`,
        stage: "生成姿势图谱",
        run: ({ signal, onProgress }) => buildAlignedPoseAtlas(side, { signal, onProgress }),
      },
      similarity: {
        label: `${side.toUpperCase()} 相似样本分析`,
        stage: "生成相似样本候选",
        run: ({ signal, onProgress }) => buildAlignedSimilarityGroups(side, {
          refresh,
          threshold: parameters.threshold,
          limit: parameters.limit,
          offset: parameters.offset,
          compareOffset: parameters.compareOffset,
          signal,
          onProgress,
        }),
      },
      roles: {
        label: `${side.toUpperCase()} 角色分组`,
        stage: "分析角色候选",
        run: ({ signal, onProgress }) => buildAlignedRoleGroups(side, {
          threshold: parameters.threshold ?? 0.5, offset: parameters.offset, signal, onProgress,
          reserveGpu: () => this.reserveRoleGpu(),
        }),
      },
      pack: {
        label: `${side.toUpperCase()} 对齐包检查`,
        stage: "检查对齐包",
        run: ({ signal }) => inspectAlignedPack(side, { refresh, signal }),
      },
      coverage: {
        label: `${side.toUpperCase()} 提取覆盖检查`,
        stage: "检查提取覆盖",
        run: ({ signal, onProgress }) => inspectExtractionCoverage(side, {
          refresh,
          offset: parameters.offset,
          limit: parameters.limit,
          signal,
          onProgress,
        }),
      },
      "detect-scenes": {
        label: `${side.toUpperCase()} 场景检测`,
        stage: "检测视频场景",
        run: ({ signal, onProgress }) => detectVideoScenes(side, { algorithm: parameters.algorithm, threshold: parameters.threshold, signal, onProgress }),
      },
      "mask-assist": {
        label: `${side.toUpperCase()} BiSeNet 辅助遮罩`, stage: "生成辅助遮罩", exclusive: true,
        run: ({ signal, onProgress }) => createMaskAssistDraft(side, { names: parameters.names, device: parameters.device ?? "cuda", signal, onProgress }),
      },
      "mask-publish": {
        label: `${side.toUpperCase()} 保存遮罩数据集副本`, stage: "保存完整数据集副本", exclusive: true,
        run: ({ signal, onProgress, beginCommit }) => publishMaskAssistCopies(side, parameters.draftId, { reviewed: parameters.reviewed === true, signal, onProgress, beginCommit }),
      },
      "best-faceset-init": {
        label: `${side.toUpperCase()} 最佳训练人脸`, stage: "建立完整数据集计划", exclusive: true,
        run: ({ signal, onProgress }) => this.facesetManager.create(side, { targetCount: parameters.targetCount,
          identityReferences: parameters.identityReferences, qualityModel: parameters.qualityModel, signal, onProgress }),
      },
      "best-faceset-analyze": {
        label: `${side.toUpperCase()} 分批分析训练人脸`, stage: "过滤坏图并累计质量与覆盖特征", exclusive: true,
        run: ({ signal, onProgress }) => parameters.all === true
          ? this.facesetManager.analyzeAll(side, parameters.planId, { device: parameters.device, signal, onProgress })
          : this.facesetManager.analyze(side, parameters.planId, { offset: parameters.offset,
            limit: parameters.limit, device: parameters.device, signal, onProgress }),
      },
      "best-faceset-select": {
        label: `${side.toUpperCase()} 生成代表性训练子集`, stage: "全局选择姿态与表情覆盖", exclusive: true,
        run: ({ signal, onProgress }) => this.facesetManager.select(side, parameters.planId,
          { identityReferences: parameters.identityReferences, signal, onProgress }),
      },
      "best-faceset-publish": {
        label: `${side.toUpperCase()} 保存最佳训练人脸`, stage: parameters.dryRun ? "预演三类结果发布" : "保存三类独立副本", exclusive: true,
        run: ({ signal, onProgress }) => this.facesetManager.publish(side, parameters.planId,
          { dryRun: parameters.dryRun === true, expectedReferences: parameters.expectedReferences, expectedRevision: parameters.expectedRevision, signal, onProgress }),
      },
      "best-faceset-recover": {
        label: `${side.toUpperCase()} 撤回训练子集发布`, stage: parameters.dryRun ? "检查已发布副本" : "保留副本并撤回推荐", exclusive: true,
        run: ({ signal, onProgress }) => this.facesetManager.recover(side, parameters.planId,
          { dryRun: parameters.dryRun === true, signal, onProgress }),
      },
      ...Object.fromEntries(["create", "decide", "undo"].map(action => [`best-faceset-review-${action}`, {
        label: `${side.toUpperCase()} ${action === "create" ? "建立人工复核版本" : action === "undo" ? "撤销人工决定" : "保存人工复核决定"}`,
        stage: "检查素材并保存复核版本", exclusive: true,
        run: ({ signal, onProgress }) => this.facesetManager.review(side, parameters.planId, action,
          { expectedRevision: parameters.expectedRevision, requestId: parameters.requestId, identityReferences: parameters.identityReferences,
            members: parameters.members, decision: parameters.decision, signal, onProgress }),
      }])),
    };
    if (parameters.projectKey != null) this.uiStateManager.project(parameters.projectKey);
    return { kind, side, planId: parameters.planId ?? null, ...definitions[kind] };
  }

  async startOperation(body) {
    const spec = this.operationSpec(body);
    const reservation = spec.exclusive ? { kind: spec.kind, label: spec.label } : null;
    const releaseReservation = () => {
      if (reservation && !reservation.stopUnconfirmed && this.qualityOperationReservation === reservation) this.qualityOperationReservation = null;
    };
    if (spec.exclusive) {
      this.assertQualityOperationIdle();
      this.qualityOperationReservation = reservation;
    } else this.assertNoWorkspaceMutation();
    try { const operation = await this.operationManager.start(
      spec.kind,
      async ({ signal, report, beginCommit }) => {
        try {
        await report({ stage: "准备输入" });
        if (signal.aborted) throw new DOMException("cancelled", "AbortError");
        await report({ stage: spec.stage });
        assertHelperStopsConfirmed();
        const writer = progressWriter(report);
        const onProgress = (update = {}) => writer.push({
          ...update, stage: OPERATION_STAGE_LABELS[update.stage] ?? spec.stage,
        });
        let result;
        try {
          result = await spec.run({ signal, onProgress, beginCommit });
        } catch (error) {
          // Preserve an unconfirmed stop even if the progress log also failed.
          await writer.flush().catch(() => {});
          throw error;
        }
        await writer.flush();
        await report({ stage: "整理结果" });
        return result;
        } catch (error) {
          if (reservation && ["MASK_STOP_UNCONFIRMED", "HELPER_STOP_UNCONFIRMED"].includes(error?.code)) {
            reservation.stopUnconfirmed = error.message; reservation.stopCode = error.code;
          }
          throw error;
        } finally { releaseReservation(); }
      },
      {
        label: spec.label,
        cancellable: spec.cancellable !== false,
        detail: `${spec.side.toUpperCase()} · ${spec.kind}`,
        resultTarget: { projectKey: PATHS.workspaceRoot, side: spec.side, planId: spec.planId },
      },
    );
      // Cancellation before the runner starts still has to release its reservation.
      if (reservation) void this.operationManager.wait(operation.id).finally(releaseReservation).catch(() => {});
      return operation;
    } catch (error) {
      releaseReservation();
      throw error;
    }
  }

  async inspectSystemStorage(requiredBytes) {
    return inspectStorage(PATHS.workspaceRoot, { requiredBytes });
  }

  async buildSystemDiagnostic() {
    const [workspace, telemetry, storage, pythonAvailable, currentAvailable, workspaceAvailable] =
      await Promise.all([
        inspectWorkspace(),
        getGpuTelemetry(),
        inspectStorage(PATHS.workspaceRoot),
        pathExists(PATHS.python),
        pathExists(PATHS.dflMain),
        pathExists(PATHS.workspaceRoot),
      ]);
    return buildDiagnosticSnapshot({
      version: RUNTIME_VERSION,
      installation: await inspectInstallation(PATHS.repositoryRoot),
      workspace: { ...workspace, projectId: PATHS.activeProject.id },
      telemetry,
      storage,
      jobs: this.jobManager.list().map((job) => ({
        ...job,
        status: job.state,
        finishedAt: job.endedAt,
      })),
      runtime: {
        profile: "local",
        pythonAvailable,
        currentAvailable,
        legacyAvailable: currentAvailable,
        workspaceAvailable,
      },
    });
  }

  async listMaterialArchives(side) {
    return listWorkspaceMaterialArchives(side);
  }

  async restoreMaterialArchive(side, token, options) {
    return restoreWorkspaceMaterial(side, token, options);
  }

  async handleRequest(request, response) {
    const writing = isWriteRequest(request);
    if (writing) this.pendingWrites++;
    try {
      if (!isAllowedOrigin(request.headers.origin, this.allowedOrigins)) {
        return sendJson(response, 403, {
          ok: false,
          error: { code: "ORIGIN_NOT_ALLOWED", message: "请求来源不是本机 Web 管理器" },
        });
      }
      if (request.method === "OPTIONS") {
        response.writeHead(204, { Allow: "GET,HEAD,POST,PUT,OPTIONS" });
        return response.end();
      }

      const baseUrl = `http://${request.headers.host ?? "127.0.0.1"}`;
      const url = new URL(request.url ?? "/", baseUrl);
      if (url.pathname.startsWith("/api/")) {
        if (isWriteRequest(request) && !this.requestHasSession(request)) {
          return sendJson(response, 403, {
            ok: false,
            error: { code: "SESSION_REQUIRED", message: "本地服务会话已失效，请刷新页面" },
          });
        }
        if (isWriteRequest(request) && this.isStopping) {
          throw runtimeConflict("本地服务正在安全停止，请等待重启后再创建任务", "RUNTIME_STOPPING");
        }
        // Cookies are shared by tabs. Bind every write (including raw uploads)
        // to the project and runtime that displayed its confirmation.
        if (isWriteRequest(request) || request.headers["x-dfl-project"] || request.headers["x-dfl-instance"]) {
          if (request.headers["x-dfl-project"] !== PATHS.activeProject.id ||
              request.headers["x-dfl-instance"] !== this.instanceId)
            throw runtimeConflict("项目或服务已变化，请保留草稿并刷新页面核对", "PROJECT_CHANGED");
          if (isWriteRequest(request) && this.projectRestartPending)
            throw runtimeConflict("项目已切换，正在重启本地服务；请稍候", "PROJECT_RESTART_PENDING");
        }
        return await this.handleApi(request, response, url);
      }
      return await this.serveStatic(request, response, url);
    } catch (error) {
      return sendError(response, error);
    } finally {
      if (writing) this.pendingWrites--;
    }
  }

  async handleApi(request, response, url) {
    if (request.method === "GET" && url.pathname === "/api/pending-review") {
      const projectId = PATHS.activeProject.id;
      const [edits, media, jobs, deliveries, restores, assignments, quarantines, workflow, materials, frames] = await Promise.all([
        listPendingEdits(this.thumbnailReader), listPendingMediaRecovery(projectId),
        listUnconfirmedSubmissions(this.jobManager), listPendingDeliveries(), listPendingRestores(), listRoleAssignments(), listPendingQuarantines(),
        pendingWorkflow(this.workflow), pendingMaterials(), pendingFrames(),
      ]);
      const roles = assignments.filter(row=>row.pending).map(row=>({...row,id:row.token,side:row.targetSide}));
      if (projectId !== PATHS.activeProject.id) throw new AssetError("项目已变化，请刷新", "PROJECT_CHANGED",409);
      return sendJson(response,200,{ok:true,data:{projectId,workflow,roles,materials,frames,edits:[...edits,...restores,...quarantines],media:media.rows,jobs,deliveries,issues:media.issues}});
    }
    const videoRecovery = url.pathname.match(/^\/api\/video-recovery\/(frames|materials)\/(src|dst)\/([0-9a-f-]{25,36})$/);
    if (videoRecovery) {
      const [,group,side,id] = videoRecovery;
      if (request.method === "GET") {
        const check = group==="frames" ? url.searchParams.has("receipt") ? frameReceipt : checkFrames : checkMaterial;
        return sendJson(response,200,{ok:true,data:await check(side,id)});
      }
      if (request.method === "POST") {
        const body = await readJsonBody(request);
        const recover = group==="frames" ? recoverFrames : recoverMaterial;
        const data = await this.withWorkspaceMutation("核对视频操作",()=>recover(side,id,body.action));
        return sendJson(response,200,{ok:true,data});
      }
    }
    if (request.method === "POST" && url.pathname === "/api/edit-recovery") {
      const body = await readJsonBody(request);
      const data = await this.withWorkspaceMutation("核对编辑回执", () =>
        body.kind==="quarantine" ? resolvePendingQuarantine(body) : body.kind==="restore" ? resolvePendingRestore(body) : resolvePendingEdit(body,this.thumbnailReader));
      return sendJson(response,200,{ok:true,data});
    }
    if (request.method === "GET" && url.pathname === "/api/media-recovery") {
      return sendJson(response, 200, { ok:true, data:await listMediaRecovery(url.searchParams.get("projectId")) });
    }
    if (request.method === "POST" && url.pathname === "/api/media-recovery/preview") {
      return sendJson(response, 200, { ok:true, data:await previewMediaRecovery(await readJsonBody(request)) });
    }
    if (request.method === "POST" && url.pathname === "/api/media-recovery/restore") {
      const body = await readJsonBody(request);
      const data = await this.withWorkspaceMutation("恢复素材批次", () => {
        if (this.activeOperations().length) throw runtimeConflict("后台操作未结束，请稍后恢复", "MEDIA_RECOVERY_BUSY");
        return applyMediaRecovery(body);
      });
      return sendJson(response, 200, { ok:true, data });
    }
    if (url.pathname.startsWith("/api/desk/")) return handleDesk(this, request, response, url,
      { sendJson, sendVideoArtifact, readJsonBody });
    const mergePreview = url.pathname.match(/^\/api\/tools\/merge-preview\/([a-z0-9][a-z0-9-]{5,63})$/i);
    if (request.method === "GET" && mergePreview)
      return sendJson(response, 200, { ok: true, data: await inspectMergePreview(mergePreview[1]) });
    const mergePreviewImage = url.pathname.match(/^\/api\/tools\/merge-preview\/([a-z0-9][a-z0-9-]{5,63})\/(source|merged|mask)\/([^/]+)$/i);
    if (request.method === "GET" && mergePreviewImage)
      return sendImageServiceFile(response, await resolveMergePreviewAsset(mergePreviewImage[1], mergePreviewImage[2], mergePreviewImage[3]));
    const facesetDraft = url.pathname.match(/^\/api\/best-facesets\/(src|dst)\/draft$/);
    if (request.method === "GET" && facesetDraft)
      return sendJson(response, 200, { ok: true, data: await this.uiStateManager.draft(facesetDraft[1], { projectKey: url.searchParams.get("projectKey") }) });
    if (request.method === "POST" && facesetDraft) {
      const body = await readJsonBody(request);
      this.assertProjectUiWriteAllowed();
      return sendJson(response, 200, { ok: true, data: await this.uiStateManager.saveDraft(facesetDraft[1], body) });
    }
    if (request.method === "GET" && url.pathname === "/api/training-inputs")
      return sendJson(response, 200, { ok: true, data: await this.uiStateManager.inputs({ projectKey: url.searchParams.get("projectKey") }) });
    if (request.method === "POST" && url.pathname === "/api/training-inputs") {
      const body = await readJsonBody(request);
      this.assertProjectUiWriteAllowed();
      return sendJson(response, 200, { ok: true, data: await this.uiStateManager.saveInput(body) });
    }
    if (request.method === "GET" && url.pathname === "/api/best-facesets/status")
      return sendJson(response, 200, { ok: true, data: await this.facesetManager.status() });
    const facesetPlans = url.pathname.match(/^\/api\/best-facesets\/(src|dst)\/plans$/);
    if (request.method === "GET" && facesetPlans)
      return sendJson(response, 200, { ok: true, data: await this.facesetManager.list(facesetPlans[1]) });
    const facesetPlan = url.pathname.match(/^\/api\/best-facesets\/(src|dst)\/plans\/(plan-[a-f0-9]{32})$/);
    if (request.method === "GET" && facesetPlan)
      return sendJson(response, 200, { ok: true, data: await this.facesetManager.inspect(facesetPlan[1], facesetPlan[2],
        { offset: Number(url.searchParams.get("offset") ?? 0), limit: Number(url.searchParams.get("limit") ?? 120), status: url.searchParams.get("status"), verifySource: true }) });
    const facesetFile = url.pathname.match(/^\/api\/best-facesets\/(src|dst)\/plans\/(plan-[a-f0-9]{32})\/files\/(\d+)\/(original|published)$/);
    if (request.method === "GET" && facesetFile) {
      const file = await this.facesetManager.file(facesetFile[1], facesetFile[2], Number(facesetFile[3]), facesetFile[4]);
      return sendImageServiceFile(response, file);
    }
    if (request.method === "GET" && url.pathname === "/api/restoration/inputs")
      return sendJson(response, 200, { ok: true, data: await this.restorationManager.listInputs({ side: url.searchParams.get("side"), offset: Number(url.searchParams.get("offset") ?? 0), limit: Number(url.searchParams.get("limit") ?? 500) }) });
    if (request.method === "GET" && url.pathname === "/api/restoration/tasks")
      return sendJson(response, 200, { ok: true, data: await this.restorationManager.listTasks() });
    if (request.method === "POST" && url.pathname === "/api/restoration/tasks")
      return sendJson(response, 201, { ok: true, data: await this.restorationManager.createTask(await readJsonBody(request)) });
    const restorationTask = url.pathname.match(/^\/api\/restoration\/tasks\/([a-z0-9-]+)$/);
    if (request.method === "GET" && restorationTask)
      return sendJson(response, 200, { ok: true, data: await this.restorationManager.getTask(restorationTask[1]) });
    const restorationCancel = url.pathname.match(/^\/api\/restoration\/tasks\/([a-z0-9-]+)\/cancel$/);
    if (request.method === "POST" && restorationCancel)
      return sendJson(response, 200, { ok: true, data: await this.restorationManager.cancelTask(restorationCancel[1]) });
    const restorationImage = url.pathname.match(/^\/api\/restoration\/tasks\/([a-z0-9-]+)\/images\/([^/]+)$/);
    if (request.method === "GET" && restorationImage) {
      const file = await this.restorationManager.resultImage(restorationImage[1], decodeURIComponent(restorationImage[2]));
      if (Buffer.isBuffer(file.buffer)) {
        response.writeHead(200, { "Content-Type": "image/png", "Content-Length": file.buffer.length, "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff" });
        return response.end(file.buffer);
      }
      return sendReviewImage(response, typeof file === "string" ? file : file.path);
    }
    const maskDrafts = url.pathname.match(/^\/api\/mask-assist\/(src|dst)\/drafts$/);
    if (request.method === "GET" && maskDrafts)
      return sendJson(response, 200, { ok: true, data: await listMaskAssistDrafts(maskDrafts[1]) });
    const maskDraft = url.pathname.match(/^\/api\/mask-assist\/(src|dst)\/drafts\/([a-z0-9-]+)$/);
    if (request.method === "GET" && maskDraft)
      return sendJson(response, 200, { ok: true, data: await readMaskAssistDraft(maskDraft[1], maskDraft[2]) });
    const maskFile = url.pathname.match(/^\/api\/mask-assist\/(src|dst)\/drafts\/([a-z0-9-]+)\/files\/(\d+)\/(original|copy|overlay|mask)$/);
    if (request.method === "GET" && maskFile) {
      const file = await resolveMaskAssistFile(maskFile[1], maskFile[2], Number(maskFile[3]), maskFile[4]);
      return sendReviewImage(response, typeof file === "string" ? file : file.path);
    }
    if (url.pathname.startsWith("/api/image-service/") && this.imageServiceInitializationError) {
      throw this.imageServiceInitializationError;
    }
    if (request.method === "GET" && url.pathname === "/api/health") {
      const [pythonAvailable, currentAvailable, workspaceAvailable] =
        await Promise.all([
          pathExists(PATHS.python),
          pathExists(PATHS.dflMain),
          pathExists(PATHS.workspaceRoot),
        ]);
      return sendJson(
        response,
        200,
        {
          ok: true,
          data: {
            service: "DFL-PT-WEBUI Local Runtime",
            instanceId: this.instanceId,
            version: RUNTIME_VERSION,
            loopbackOnly: true,
            runtime: {
              pythonAvailable,
              currentAvailable,
              legacyAvailable: currentAvailable,
              workspaceAvailable,
              current: describeEnvironment("current"),
              legacy: describeEnvironment("legacy"),
              pytorch: describeEnvironment("pytorch"),
              pytorchAvailable: await pathExists(PATHS.meMain),
            },
            project: PATHS.activeProject,
            capabilities: {
              pty: true,
              websocket: true,
              trainerBridge: true,
              persistentLogs: true,
              externalWindows: this.externalWindowAdapter.capabilities(),
            },
          },
        },
        {
          "Set-Cookie": `${SESSION_COOKIE}=${encodeURIComponent(this.sessionToken)}; Path=/; HttpOnly; SameSite=Strict`,
        },
      );
    }

    if (request.method === "GET" && url.pathname === "/api/commands") {
      return sendJson(response, 200, { ok: true, data: listCommands() });
    }
    if (request.method === "GET" && url.pathname === "/api/image-service/settings") {
      return sendJson(response, 200, { ok: true, data: await this.imageServiceManager.settings() });
    }
    if (request.method === "PUT" && url.pathname === "/api/image-service/settings") {
      this.assertNoWorkspaceMutation();
      return sendJson(response, 200, { ok: true, data: await this.imageServiceManager.saveSettings(await readJsonBody(request)) });
    }
    if (request.method === "POST" && url.pathname === "/api/image-service/inputs") {
      this.assertNoWorkspaceMutation();
      return sendJson(response, 201, { ok: true, data: await this.withWorkspaceMutation("暂存图像素材", async () => (
        this.imageServiceManager.stageInput({ name: url.searchParams.get("name"), bytes: await readImageInput(request) })
      ), { allowActiveJobs: true }) });
    }
    if (request.method === "POST" && url.pathname === "/api/image-service/inputs/aligned") {
      const body = await readJsonBody(request);
      return sendJson(response, 201, { ok: true, data: await this.withWorkspaceMutation("暂存已选 aligned 图片", () => (
        this.imageServiceManager.stageAligned({ side: body.side, name: body.name })
      ), { allowActiveJobs: true }) });
    }
    if (request.method === "GET" && url.pathname === "/api/image-service/tasks") {
      return sendJson(response, 200, { ok: true, data: await this.imageServiceManager.listTasks() });
    }
    if (request.method === "POST" && url.pathname === "/api/image-service/tasks") {
      const body = await readJsonBody(request);
      return sendJson(response, 202, { ok: true, data: await this.withWorkspaceMutation("提交图像生成任务", () => (
        this.imageServiceManager.createTask(body)
      ), { allowActiveJobs: true }) });
    }
    const imageTaskCheck = url.pathname.match(/^\/api\/image-service\/tasks\/([a-z0-9_-]{1,128})\/check$/i);
    if (request.method === "POST" && imageTaskCheck) {
      this.assertNoWorkspaceMutation();
      return sendJson(response, 200, { ok: true, data: await this.imageServiceManager.checkTask(imageTaskCheck[1]) });
    }
    const imageResultSave = url.pathname.match(/^\/api\/image-service\/tasks\/([a-z0-9_-]{1,128})\/results\/(\d{1,2})\/save-as$/i);
    if (request.method === "POST" && imageResultSave) {
      const body = await readJsonBody(request);
      return sendJson(response, 201, { ok: true, data: await this.withWorkspaceMutation("图像结果另存", () => (
        this.imageServiceManager.saveResultCopy(imageResultSave[1], Number(imageResultSave[2]), { name: body.name })
      ), { allowActiveJobs: true }) });
    }
    const imageExport = url.pathname.match(/^\/api\/image-service\/exports\/([a-z0-9_-]{1,128})$/i);
    if (request.method === "GET" && imageExport) {
      return sendImageServiceFile(response, await this.imageServiceManager.exportFile(imageExport[1]), { download: true });
    }
    const imageTaskResult = url.pathname.match(/^\/api\/image-service\/tasks\/([a-z0-9_-]{1,128})\/results\/(\d{1,2})$/i);
    if (request.method === "GET" && imageTaskResult) {
      return sendImageServiceFile(response, await this.imageServiceManager.resultFile(imageTaskResult[1], Number(imageTaskResult[2])), {
        download: url.searchParams.get("download") === "1",
      });
    }
    const imageTask = url.pathname.match(/^\/api\/image-service\/tasks\/([a-z0-9_-]{1,128})$/i);
    if (request.method === "GET" && imageTask) {
      const task = await this.imageServiceManager.getTask(imageTask[1]);
      if (!task) throw apiError("图像任务不存在", "IMAGE_TASK_NOT_FOUND", 404);
      return sendJson(response, 200, { ok: true, data: task });
    }
    const imageInput = url.pathname.match(/^\/api\/image-service\/inputs\/([a-z0-9_-]{1,128})$/i);
    if (request.method === "GET" && imageInput) {
      return sendImageServiceFile(response, await this.imageServiceManager.inputFile(imageInput[1]));
    }
    if (request.method === "GET" && url.pathname === "/api/telemetry") {
      return sendJson(response, 200, { ok: true, data: await getGpuTelemetry() });
    }
    if (request.method === "GET" && url.pathname === "/api/workspace") {
      return sendJson(response, 200, { ok: true, data: await inspectWorkspace() });
    }
    const modelBackupMatch = url.pathname.match(/^\/api\/models\/([^/]+)\/backups$/);
    if (request.method === "GET" && modelBackupMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await this.modelBackupManager.list(decodeURIComponent(modelBackupMatch[1]), url.searchParams.get("family")),
      });
    }
    const recoverMatch = url.pathname.match(/^\/api\/models\/([^/]+)\/recover-save$/);
    if (request.method === "POST" && recoverMatch) {
      const { journal } = await readJsonBody(request);
      const data = await this.withWorkspaceMutation("继续模型保存", () =>
        this.modelBackupManager.recoverSave(decodeURIComponent(recoverMatch[1]), journal));
      return sendJson(response, 200, { ok: true, data });
    }
    const retainMatch = url.pathname.match(/^\/api\/models\/([^/]+)\/backups\/retain-evaluation$/);
    if (request.method === "POST" && retainMatch) {
      const { snapshotId } = await readJsonBody(request);
      const name = decodeURIComponent(retainMatch[1]);
      const data = await this.withWorkspaceMutation("保留评测版本", async () => {
        const snapshot = await this.trainingEvaluationManager.getSnapshot(createTrainingModelKey(name, "TAE"), snapshotId);
        return this.modelBackupManager.retain(name, snapshot);
      });
      return sendJson(response, 200, { ok: true, data });
    }
    const modelRestoreMatch = url.pathname.match(/^\/api\/models\/([^/]+)\/backups\/restore$/);
    if (request.method === "POST" && modelRestoreMatch) {
      const body = await readJsonBody(request);
      return sendJson(response, 200, {
        ok: true,
        data: await this.withWorkspaceMutation("恢复模型", () => this.modelBackupManager.restore(
          decodeURIComponent(modelRestoreMatch[1]), body.backupId, body.family,
        )),
      });
    }
    if (request.method === "GET" && url.pathname === "/api/system/storage") {
      const requiredBytes = parseRequiredBytes(url.searchParams.get("requiredBytes"));
      return sendJson(response, 200, {
        ok: true,
        data: await this.inspectSystemStorage(requiredBytes),
      });
    }
    if (request.method === "GET" && url.pathname === "/api/system/diagnostics") {
      return sendJson(response, 200, { ok: true, data: await this.buildSystemDiagnostic() });
    }
    if (request.method === "POST" && url.pathname === "/api/system/toolchain") {
      const body = await readJsonBody(request);
      if (!body || typeof body !== "object" || Array.isArray(body) || Object.keys(body).length) {
        return sendJson(response, 400, { ok: false, error: { code: "INVALID_PARAMETERS", message: "工具链检查不接受参数" } });
      }
      return sendJson(response, 200, { ok: true, data: await checkLocalToolchain() });
    }
    if (request.method === "GET" && url.pathname === "/api/system/release") {
      const [release, readiness] = await Promise.all([inspectBuild(PATHS.repositoryRoot, listCommands()), inspectToolResources(PATHS.repositoryRoot)]);
      return sendJson(response, 200, { ok: true, data: { ...release, readiness } });
    }
    if (request.method === "POST" && url.pathname === "/api/system/feedback") {
      const body = await readJsonBody(request);
      const [release, diagnostics] = await Promise.all([
        inspectBuild(PATHS.repositoryRoot, listCommands()),
        this.buildSystemDiagnostic().catch(() => ({})),
      ]);
      return sendJson(response, 200, { ok: true, data: prepareFeedback({ release, diagnostics, failureStep: body.failureStep }) });
    }
    if (request.method === "GET" && url.pathname === "/api/operations") {
      return sendJson(response, 200, { ok: true, data: this.operationManager.list() });
    }
    if (request.method === "POST" && url.pathname === "/api/operations") {
      return sendJson(response, 202, {
        ok: true,
        data: await this.startOperation(await readJsonBody(request)),
      });
    }
    const operationCancelMatch = url.pathname.match(/^\/api\/operations\/(op-[a-z0-9-]+)\/cancel$/i);
    if (request.method === "POST" && operationCancelMatch) {
      const operation = await this.operationManager.cancel(operationCancelMatch[1]);
      if (!operation) throw apiError("后台操作不存在", "OPERATION_NOT_FOUND", 404);
      return sendJson(response, 200, { ok: true, data: operation });
    }
    const operationMatch = url.pathname.match(/^\/api\/operations\/(op-[a-z0-9-]+)$/i);
    if (request.method === "GET" && operationMatch) {
      const operation = await (this.operationManager.lookup?.(operationMatch[1], {
        waitForDelivery: url.searchParams.get("waitForDelivery") === "1",
      }) ?? this.operationManager.get(operationMatch[1]));
      if (!operation) throw apiError("后台操作不存在", "OPERATION_NOT_FOUND", 404);
      return sendJson(response, 200, { ok: true, data: operation });
    }
    if (request.method === "GET" && url.pathname === "/api/projects") {
      return sendJson(response, 200, { ok: true, data: {
        ...await this.projectManager.list(),
        runningId: PATHS.activeProject.id,
        restartPending: this.projectRestartPending,
      } });
    }
    const practiceVideo = url.pathname.match(/^\/api\/practice\/(result(?:_mask)?\.mp4)$/);
    if (request.method === "GET" && practiceVideo) {
      const { practiceClip } = await import("./practice-project.mjs");
      const clip = await practiceClip(practiceVideo[1]);
      response.writeHead(200,{"Content-Type":"video/mp4","Content-Length":clip.length,"Cache-Control":"no-store"});
      return response.end(clip);
    }
    if (request.method === "POST" && url.pathname === "/api/projects") {
      const body = await readJsonBody(request);
      const create = () => this.projectManager.create(body);
      return sendJson(response, 201, {
        ok: true,
        data: body?.template === "practice" ? await this.withWorkspaceMutation("创建练习项目",create) : await create(),
      });
    }
    const projectRepair = url.pathname.match(/^\/api\/projects\/([a-z0-9][a-z0-9-]{0,47})\/repair$/);
    if (request.method === "POST" && (url.pathname === "/api/projects/associate" || projectRepair)) {
      const body = await readJsonBody(request);
      const data = await this.withWorkspaceMutation("核对项目目录", () => projectRepair
        ? this.projectManager.repair(projectRepair[1], body) : this.projectManager.associate(body));
      return sendJson(response, 200, { ok:true, data });
    }
    const projectActivateMatch = url.pathname.match(/^\/api\/projects\/([a-z0-9][a-z0-9-]{0,47})\/activate$/);
    if (request.method === "POST" && projectActivateMatch) {
      const imageTasks = this.imageServiceManager.activeTasks?.() ?? [];
      if (imageTasks.length) throw runtimeConflict("图像任务正在上传、生成或保存，请等待任务暂停或结束后切换项目", "PROJECT_IMAGE_TASK_BUSY", {
        taskIds: imageTasks.map(task => task.id),
      });
      const result = await this.withWorkspaceMutation("切换项目", () => {
        if (this.activeOperations().some(op => ["delivery-check", "delivery-preserve"].includes(op.kind))) {
          throw runtimeConflict("请先等待成片操作完成或取消后再切换项目", "PROJECT_DELIVERY_BUSY");
        }
        const operations = this.activeOperations();
        if (operations.length) throw runtimeConflict(
          "请先取消或等待后台操作完成，再切换项目（" + operations.map(op => op.label || op.kind || op.id).join("、") + "）",
          "PROJECT_OPERATION_BUSY", { operationIds:operations.map(op => op.id) });
        return this.projectManager.activate(projectActivateMatch[1], this.activeJobs());
      });
      if (result.restartRequired) this.projectRestartPending = true;
      this.onProjectActivation(result);
      return sendJson(response, 200, { ok: true, data: result });
    }
    const evaluationManifestsMatch = url.pathname.match(
      /^\/api\/training-evaluations\/([a-z0-9][a-z0-9_-]{0,63})\/manifests$/,
    );
    if (request.method === "GET" && evaluationManifestsMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await this.trainingEvaluationManager.listManifests(evaluationManifestsMatch[1]),
      });
    }
    const evaluationSnapshotsMatch = url.pathname.match(
      /^\/api\/training-evaluations\/([a-z0-9][a-z0-9_-]{0,63})\/snapshots$/,
    );
    if (request.method === "GET" && evaluationSnapshotsMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await this.trainingEvaluationManager.listSnapshots(evaluationSnapshotsMatch[1]),
      });
    }
    const evaluationArchiveMatch = url.pathname.match(
      /^\/api\/training-evaluations\/([a-z0-9][a-z0-9_-]{0,63})\/archive$/,
    );
    if (request.method === "POST" && evaluationArchiveMatch) {
      const body = await readJsonBody(request);
      return sendJson(response, 200, {
        ok: true,
        data: await this.trainingEvaluationManager.archiveSnapshots(
          evaluationArchiveMatch[1],
          body.snapshotIds,
        ),
      });
    }
    const evaluationRestoreMatch = url.pathname.match(
      /^\/api\/training-evaluations\/([a-z0-9][a-z0-9_-]{0,63})\/restore$/,
    );
    if (request.method === "POST" && evaluationRestoreMatch) {
      const body = await readJsonBody(request);
      return sendJson(response, 200, {
        ok: true,
        data: await this.trainingEvaluationManager.restoreSnapshots(
          evaluationRestoreMatch[1],
          body.snapshotIds,
        ),
      });
    }
    const evaluationSnapshotMatch = url.pathname.match(
      /^\/api\/training-evaluations\/([a-z0-9][a-z0-9_-]{0,63})\/snapshots\/(iter-\d{8,12}-(?:[a-f0-9]{8}|[a-f0-9]{24}))$/,
    );
    if (request.method === "GET" && evaluationSnapshotMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await this.trainingEvaluationManager.getSnapshot(
          evaluationSnapshotMatch[1],
          evaluationSnapshotMatch[2],
        ),
      });
    }
    const evaluationSampleMatch = url.pathname.match(
      /^\/api\/training-evaluations\/([a-z0-9][a-z0-9_-]{0,63})\/snapshots\/(iter-\d{8,12}-(?:[a-f0-9]{8}|[a-f0-9]{24}))\/samples\/((?:src|dst)-p-?\d+-y-?\d+-\d{2})\/(input|reconstruction|swap|target-mask|predicted-mask)$/,
    );
    if (request.method === "GET" && evaluationSampleMatch) {
      const image = await this.trainingEvaluationManager.resolveSnapshotImage(
        evaluationSampleMatch[1],
        evaluationSampleMatch[2],
        evaluationSampleMatch[3],
        evaluationSampleMatch[4],
      );
      if (typeof image === "string") return sendReviewImage(response, image);
      response.writeHead(200, {
        "Content-Type": "image/webp",
        "Content-Length": image.bytes.length,
        "Cache-Control": "no-store",
      });
      return response.end(image.bytes);
    }
    const toolAuditMatch = url.pathname.match(/^\/api\/tools\/assets\/(src|dst)\/audit$/);
    if (request.method === "GET" && toolAuditMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await auditAlignedAssets(toolAuditMatch[1], {
          refresh: url.searchParams.get("refresh") === "1",
          offset: url.searchParams.get("offset"),
          limit: url.searchParams.get("limit"),
        }),
      });
    }
    const toolSimilarityMatch = url.pathname.match(/^\/api\/tools\/assets\/(src|dst)\/similarity$/);
    if (request.method === "GET" && toolSimilarityMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await buildAlignedSimilarityGroups(toolSimilarityMatch[1], {
          refresh: url.searchParams.get("refresh") === "1",
          threshold: url.searchParams.get("threshold"),
          limit: url.searchParams.get("limit"),
          offset: url.searchParams.get("offset"),
          compareOffset: url.searchParams.get("compareOffset"),
        }),
      });
    }
    if (request.method === "POST" && url.pathname === "/api/review-progress") {
      const body = await readJsonBody(request);
      const apply = () => reviewProgress(body, side => roleReviewSnapshot(side, this.thumbnailReader, body.scope?.version));
      const data = body.change ? await this.withWorkspaceMutation("保存复核进度",apply,{allowActiveJobs:true}) : await apply();
      return sendJson(response,200,{ok:true,data});
    }
    if (request.method === "GET" && url.pathname === "/api/roles/assignments") return sendJson(response,200,{ok:true,data:await listRoleAssignments()});
    const restoreRoleMatch = url.pathname.match(/^\/api\/roles\/assignments\/([a-z0-9-]+)\/restore$/);
    if (request.method === "GET" && restoreRoleMatch) return sendJson(response,200,{ok:true,data:await previewRoleRestore(restoreRoleMatch[1])});
    if (request.method === "POST" && restoreRoleMatch) {
      const body=await readJsonBody(request);
      return sendJson(response,200,{ok:true,data:await this.withWorkspaceMutation("恢复角色分配",()=>restoreRoleAssignment(restoreRoleMatch[1],body))});
    }
    const previewRoleMatch = url.pathname.match(/^\/api\/tools\/assets\/(src|dst)\/roles\/preview$/);
    if (request.method==="POST" && previewRoleMatch) {
      const body = await readJsonBody(request);
      return sendJson(response,200,{ok:true,data:await previewRoleAssignment(previewRoleMatch[1],body)});
    }
    const assignRoleMatch = url.pathname.match(/^\/api\/tools\/assets\/(src|dst)\/roles\/assign$/);
    if (request.method === "POST" && assignRoleMatch) {
      const body = await readJsonBody(request);
      return sendJson(response,200,{ok:true,data:await this.withWorkspaceMutation("分配角色",()=>assignRole(assignRoleMatch[1],body,{interactive:true}))});
    }
    const retainRolesMatch = url.pathname.match(/^\/api\/tools\/assets\/(src|dst)\/roles\/retain$/);
    if (request.method === "POST" && retainRolesMatch) {
      const body = await readJsonBody(request);
      return sendJson(response, 200, { ok: true,
        data: await this.withWorkspaceMutation("保留选中角色", () => retainAlignedRoles(retainRolesMatch[1], { names:body.names, fingerprint:body.fingerprint,ticket:body.ticket,interactive:true })),
      });
    }
    const toolPackMatch = url.pathname.match(/^\/api\/tools\/assets\/(src|dst)\/pack$/);
    if (request.method === "GET" && toolPackMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await inspectAlignedPack(toolPackMatch[1], {
          refresh: url.searchParams.get("refresh") === "1",
        }),
      });
    }
    const toolCoverageMatch = url.pathname.match(/^\/api\/tools\/assets\/(src|dst)\/coverage$/);
    if (request.method === "GET" && toolCoverageMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await inspectExtractionCoverage(toolCoverageMatch[1], {
          refresh: url.searchParams.get("refresh") === "1",
          offset: url.searchParams.get("offset"),
          limit: url.searchParams.get("limit"),
        }),
      });
    }
    if (request.method === "POST" && url.pathname === "/api/tools/tae-weights/verify") {
      const body = await readJsonBody(request);
      if (!body || typeof body !== "object" || Array.isArray(body)
          || (body.path !== undefined && body.path !== "" && !localTaeWeightsPath(body.path))) {
        throw apiError("请指定本机 .safetensors 文件的绝对路径，或留空核对默认权重。", "TAE_VAE_INVALID");
      }
      return sendJson(response, 200, { ok: true, data: await inspectTaeWeights(body.path, { verify: true }) });
    }
    if (request.method === "GET" && url.pathname === "/api/tools/export-preflight") {
      return sendJson(response, 200, { ok: true, data: await inspectExportReadiness() });
    }
    if (request.method === "GET" && url.pathname === "/api/tools/merge-review") {
      return sendJson(response, 200, {
        ok: true,
        data: await listMergeReview({
          browse: url.searchParams.get("browse") === "1",
          offset: url.searchParams.get("offset"),
          limit: url.searchParams.get("limit"),
        }),
      });
    }
    const videoTimelineMatch = url.pathname.match(/^\/api\/tools\/video\/(src|dst)\/timeline$/);
    if (request.method === "GET" && videoTimelineMatch) {
      return sendJson(response, 200, { ok: true, data: await inspectVideoTimeline(videoTimelineMatch[1]) });
    }
    const videoScenesMatch = url.pathname.match(/^\/api\/tools\/video\/(src|dst)\/detect-scenes$/);
    if (request.method === "POST" && videoScenesMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await detectVideoScenes(videoScenesMatch[1], await readJsonBody(request)),
      });
    }
    const videoSegmentsMatch = url.pathname.match(/^\/api\/tools\/video\/(src|dst)\/segments$/);
    if (request.method === "PUT" && videoSegmentsMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await saveVideoSegments(videoSegmentsMatch[1], await readJsonBody(request)),
      });
    }
    const videoExtractMatch = url.pathname.match(/^\/api\/tools\/video\/(src|dst)\/extract-segments$/);
    if (request.method === "POST" && videoExtractMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await this.withWorkspaceMutation("分段提帧", async () => (
          extractVideoSegments(videoExtractMatch[1], await readJsonBody(request))
        )),
      });
    }
    const videoArchivesMatch = url.pathname.match(/^\/api\/tools\/video\/(src|dst)\/frame-archives$/);
    if (request.method === "GET" && videoArchivesMatch) {
      return sendJson(response, 200, { ok: true, data: await listFrameArchives(videoArchivesMatch[1]) });
    }
    const videoArchiveRestoreMatch = url.pathname.match(
      /^\/api\/tools\/video\/(src|dst)\/frame-archives\/(\d{14}-[a-f0-9]{10})\/restore$/,
    );
    if (request.method === "POST" && videoArchiveRestoreMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await this.withWorkspaceMutation("恢复帧归档", async () => (
          restoreFrameArchive(videoArchiveRestoreMatch[1], videoArchiveRestoreMatch[2],await readJsonBody(request))
        )),
      });
    }
    const workspaceMaterialMatch = url.pathname.match(/^\/api\/workspace\/materials\/(src|dst)$/);
    if (request.method === "GET" && workspaceMaterialMatch) {
      return sendVideoArtifact(
        request,
        response,
        await resolveWorkspaceMaterial(workspaceMaterialMatch[1]),
      );
    }
    const reviewImageMatch = url.pathname.match(
      /^\/api\/workspace\/review\/(src-frame|dst-frame|merged|mask)\/([^/]+)$/,
    );
    if (request.method === "GET" && reviewImageMatch) {
      return sendReviewImage(
        response,
        resolveReviewAsset(reviewImageMatch[1], reviewImageMatch[2]),
      );
    }
    const alignedListMatch = url.pathname.match(/^\/api\/assets\/(src|dst)\/aligned$/);
    if (request.method === "GET" && alignedListMatch) {
      const page = await listAlignedAssets(alignedListMatch[1], {
        offset: url.searchParams.get("offset"),
        limit: url.searchParams.get("limit"),
        first: url.searchParams.get("first") === "1",
        locate: url.searchParams.get("locate"),
        generation: url.searchParams.get("generation"),
      }, this.thumbnailReader);
      // A speculative read primes the watched cache only. A real navigation
      // still validates the directory and requests the current page.
      return sendJson(response, 200, { ok: true, data: url.searchParams.get("warm") === "1"
        ? { side: page.side, offset: page.offset, total: page.total } : page });
    }
    const alignedPosterMatch = url.pathname.match(/^\/api\/assets\/(src|dst)\/poster$/);
    if (request.method === "GET" && alignedPosterMatch) {
      return streamAlignedPoster(response, alignedPosterMatch[1]);
    }
    const poseAtlasMatch = url.pathname.match(/^\/api\/assets\/(src|dst)\/pose-atlas$/);
    if (request.method === "GET" && poseAtlasMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await buildAlignedPoseAtlas(poseAtlasMatch[1]),
      });
    }
    const alignedAnnotationMatch = url.pathname.match(
      /^\/api\/assets\/(src|dst)\/aligned\/([^/]+)\/annotation$/,
    );
    if (request.method === "GET" && alignedAnnotationMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await inspectAlignedAnnotation(
          alignedAnnotationMatch[1],
          alignedAnnotationMatch[2], url.searchParams.get("receipt"), this.thumbnailReader,
        ),
      });
    }
    if (request.method === "PUT" && alignedAnnotationMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await this.withWorkspaceMutation("保存 XSeg 标注", async () => (
          saveAlignedAnnotation(
            alignedAnnotationMatch[1],
            alignedAnnotationMatch[2],
            await readJsonBody(request), this.thumbnailReader, this.alignedPublisher,
          )
        )),
      });
    }
    const alignedRepairPreviewMatch = url.pathname.match(
      /^\/api\/assets\/(src|dst)\/aligned\/([^/]+)\/alignment-preview$/,
    );
    if (request.method === "POST" && alignedRepairPreviewMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await previewAlignedRepair(
          alignedRepairPreviewMatch[1],
          alignedRepairPreviewMatch[2],
          await readJsonBody(request),
        ),
      });
    }
    const alignedRepairApplyMatch = url.pathname.match(
      /^\/api\/assets\/(src|dst)\/aligned\/([^/]+)\/alignment-apply$/,
    );
    if (request.method === "POST" && alignedRepairApplyMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await this.withWorkspaceMutation("应用对齐修复", async () => (
          applyAlignedRepair(
            alignedRepairApplyMatch[1],
            alignedRepairApplyMatch[2],
            await readJsonBody(request),
          )
        )),
      });
    }
    const alignedRepairBackupsMatch = url.pathname.match(
      /^\/api\/assets\/(src|dst)\/alignment-backups$/,
    );
    if (request.method === "GET" && alignedRepairBackupsMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await listAlignedRepairBackups(alignedRepairBackupsMatch[1]),
      });
    }
    const alignedRepairRestoreMatch = url.pathname.match(
      /^\/api\/assets\/(src|dst)\/alignment-backups\/([0-9]{14}-[a-f0-9]{10})\/([^/]+)\/restore$/,
    );
    if (request.method === "GET" && alignedRepairRestoreMatch) {
      return sendJson(response, 200, { ok:true, data: await previewRepairRestore(
        ...alignedRepairRestoreMatch.slice(1), url.searchParams.get("undo") === "1") });
    }
    if (request.method === "POST" && alignedRepairRestoreMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await this.withWorkspaceMutation("恢复对齐备份", async () => (
          restoreAlignedRepair(
            alignedRepairRestoreMatch[1],
            alignedRepairRestoreMatch[2],
            alignedRepairRestoreMatch[3], await readJsonBody(request),
          )
        )),
      });
    }
    const alignedImageMatch = url.pathname.match(
      /^\/api\/assets\/(src|dst)\/aligned\/([^/]+)$/,
    );
    if (request.method === "GET" && alignedImageMatch) {
      return streamAlignedImage(response, alignedImageMatch[1], alignedImageMatch[2]);
    }
    const similarityReviewStateMatch = url.pathname.match(/^\/api\/assets\/(src|dst)\/similarity-review-state$/);
    if (request.method === "GET" && similarityReviewStateMatch) {
      this.assertNoWorkspaceMutation();
      const data = await this.readSimilarityReviewState(similarityReviewStateMatch[1]);
      // Do not present a read as settled if another write began while it ran.
      this.assertNoWorkspaceMutation();
      return sendJson(response, 200, { ok: true, data });
    }
    const quarantineListMatch = url.pathname.match(/^\/api\/assets\/(src|dst)\/quarantine$/);
    if (request.method === "GET" && quarantineListMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await listAlignedQuarantine(quarantineListMatch[1], {
          offset: url.searchParams.get("offset"),
          limit: url.searchParams.get("limit"),
        }),
      });
    }
    const quarantinedAnnotationMatch = url.pathname.match(
      /^\/api\/assets\/(src|dst)\/quarantine\/([0-9]{14}-[a-f0-9]{10})\/([^/]+)\/annotation$/,
    );
    if (request.method === "GET" && quarantinedAnnotationMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await inspectQuarantinedAnnotation(
          quarantinedAnnotationMatch[1],
          quarantinedAnnotationMatch[2],
          quarantinedAnnotationMatch[3],
        ),
      });
    }
    const quarantinedImageMatch = url.pathname.match(
      /^\/api\/assets\/(src|dst)\/quarantine\/([0-9]{14}-[a-f0-9]{10})\/([^/]+)$/,
    );
    if (request.method === "GET" && quarantinedImageMatch) {
      return streamQuarantinedImage(
        response,
        quarantinedImageMatch[1],
        quarantinedImageMatch[2],
        quarantinedImageMatch[3],
      );
    }
    const quarantineImageMatch = url.pathname.match(
      /^\/api\/assets\/(src|dst)\/aligned\/([^/]+)\/quarantine$/,
    );
    if (request.method === "POST" && quarantineImageMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await this.withWorkspaceMutation("隔离 aligned 图片", async () => (
          quarantineAlignedImage(
            quarantineImageMatch[1],
            quarantineImageMatch[2], (await readJsonBody(request)).revision ?? null,
          )
        )),
      });
    }
    const quarantineBatchMatch = url.pathname.match(/^\/api\/assets\/(src|dst)\/aligned\/quarantine-batch$/);
    if (request.method === "POST" && quarantineBatchMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await this.withWorkspaceMutation("批量隔离 aligned 图片", async () => {
          const body = await readJsonBody(request);
          return quarantineAlignedImages(quarantineBatchMatch[1], body.names, { review: body.review });
        }),
      });
    }
    const restoreImageMatch = url.pathname.match(
      /^\/api\/assets\/(src|dst)\/quarantine\/([0-9]{14}-[a-f0-9]{10})\/([^/]+)\/restore$/,
    );
    if (request.method === "GET" && restoreImageMatch) {
      return sendJson(response, 200, {ok:true, data:await previewAlignedRestore(
        ...restoreImageMatch.slice(1),url.searchParams.get("revision"))});
    }
    if (request.method === "POST" && restoreImageMatch) {
      const {revision,previewRevision,confirmImport} = await readJsonBody(request);
      return sendJson(response, 200, {
        ok: true,
        data: await this.withWorkspaceMutation("恢复 aligned 图片", () => (
          restoreAlignedImage(
            restoreImageMatch[1],
            restoreImageMatch[2],
            restoreImageMatch[3], {revision:revision ?? null,previewRevision,confirmImport},
          )
        )),
      });
    }
    const materialReceiptMatch = url.pathname.match(/^\/api\/workspace\/material-receipts\/([a-f0-9-]{36})$/);
    if (request.method === "GET" && materialReceiptMatch) {
      const data = await materialReceipt(materialReceiptMatch[1]);
      if (data.status === "unknown" && this.workspaceMutation) data.status = "pending";
      return sendJson(response, 200, {ok:true,data});
    }
    const materialOptions = () => ({
      requestId:request.headers["x-material-request"],
      expected:request.headers["x-material-version"],
      archiveRevision:request.headers["x-archive-version"],
      assertIdle:() => {
        this.assertProjectUiWriteAllowed();
        if (this.activeOperations().length || this.activeJobs().length)
          throw runtimeConflict("其他任务正在使用工作区或 GPU，请先等待完成或安全停止", "WORKSPACE_OPERATION_BUSY");
      },
    });
    const materialArchivesMatch = url.pathname.match(/^\/api\/workspace\/material-archives\/(src|dst)$/);
    if (request.method === "GET" && materialArchivesMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await this.listMaterialArchives(materialArchivesMatch[1]),
      });
    }
    const materialRestoreMatch = url.pathname.match(
      /^\/api\/workspace\/material-archives\/(src|dst)\/(\d{14}(?:-[a-f0-9]{10})?)\/restore$/,
    );
    if (request.method === "POST" && materialRestoreMatch) {
      return sendJson(response, 200, {
        ok: true,
        data: await this.withWorkspaceMutation("恢复视频素材", () => (
          this.restoreMaterialArchive(materialRestoreMatch[1], materialRestoreMatch[2], materialOptions())
        )),
      });
    }
    const workspaceImportMatch = url.pathname.match(/^\/api\/workspace\/import\/(src|dst)$/);
    if (request.method === "POST" && workspaceImportMatch) {
      const imported = await this.withWorkspaceMutation("导入视频素材", () => (
        importWorkspaceVideo(workspaceImportMatch[1], request, {
          ...materialOptions(),
          encodedFileName: request.headers["x-file-name"],
          replace: url.searchParams.get("replace") === "1",
        })
      ));
      return sendJson(response, 201, { ok: true, data: imported });
    }
    if (request.method === "POST" && url.pathname === "/api/workspace/reveal") {
      if (process.platform !== "win32") throw apiError("当前系统不支持打开资源管理器", "REVEAL_UNSUPPORTED", 400);
      // No client path or command is accepted. Only this project's fixed root is revealed.
      await new Promise((resolve, reject) => {
        const child = spawn("explorer.exe", [PATHS.workspaceRoot], { windowsHide: true, stdio: "ignore" });
        child.once("error", reject);
        child.once("spawn", () => { child.unref(); resolve(); });
      });
      return sendJson(response, 200, { ok: true, data: { opened: true } });
    }
    const workspaceArtifactMatch = url.pathname.match(
      /^\/api\/workspace\/artifacts\/(result(?:_mask)?\.(?:mp4|avi|mov|nut)(?:\.media\.json)?)$/,
    );
    if (request.method === "GET" && workspaceArtifactMatch) {
      return sendVideoArtifact(
        request,
        response,
        resolveWorkspaceArtifact(workspaceArtifactMatch[1]),
      );
    }
    const commandPreflightMatch = url.pathname.match(
      /^\/api\/commands\/([a-z0-9._-]+)\/preflight$/i,
    );
    if (request.method === "POST" && commandPreflightMatch) {
      const body = await readJsonBody(request);
      const commandId = decodeURIComponent(commandPreflightMatch[1]);
      const prepared = await this.withWorkspaceMutation("检查任务参数", () => (
        this.commandPreparer(commandId, {
          launchMode: body.launchMode,
          parameters: body.parameters,
          trainingEvaluationManager: this.trainingEvaluationManager,
          checkAccess: this.jobManager.checkAccess?.bind(this.jobManager),
        })
      ), { allowActiveJobs: true });
      return sendJson(response, 200, {
        ok: true,
        data: {
          commandId,
          launchMode: prepared.launchMode,
          parameters: prepared.parameters,
          profile: prepared.definition.profile,
          stage: prepared.definition.stage,
          locks: prepared.access?.locks ?? prepared.definition.locks,
          workspaceAccess: prepared.access?.paths ?? [],
          resources: prepared.preflight?.resources ?? null,
          encodeSource: prepared.preflight?.encodeSource,
          training: trainingPreflightSummary(prepared.preflight?.training),
          evaluation: prepared.preflight?.evaluation
            ? {
                enabled: prepared.preflight.evaluation.enabled,
                modelKey: prepared.preflight.evaluation.modelKey,
                manifestId: prepared.preflight.evaluation.manifestId,
                ...(prepared.preflight.evaluation.modelClass === "TAE" ? {
                  checkpointSha256: prepared.preflight.evaluation.checkpointSha256,
                  iteration: prepared.preflight.evaluation.iteration,
                  modelClass: "TAE", mode: prepared.preflight.evaluation.mode,
                } : {}),
                reason: prepared.preflight.evaluation.reason,
              }
            : null,
        },
      });
    }
    if (request.method === "GET" && url.pathname === "/api/jobs") {
      await this.jobManager.refreshTrainerExits?.();
      const view = request.headers["x-dfl-job-window"];
      const data = view === "recent" && this.jobManager.recent ?
        this.jobManager.recent(request.headers["x-dfl-selected-job"]) :
        view === "all" && this.jobManager.history ?
          this.jobManager.history(request.headers["x-dfl-history-version"], this.instanceId,
            request.headers["x-dfl-job-paths"] === "template-v1") : this.jobManager.list();
      return sendJson(response, 200, { ok:true, data });
    }
    const submission = url.pathname.match(/^\/api\/job-submissions\/([a-z0-9-]+)$/i);
    if (request.method === "GET" && submission) {
      return sendJson(response, 200, { ok:true, data:await lookupSubmission(submission[1],this.jobManager) });
    }
    if (["GET","POST"].includes(request.method) && url.pathname === "/api/jobs/archive-completed") {
      const preview = request.method === "POST" ? await readJsonBody(request) : null;
      const archive = async () => {
        const run = await this.workflow.readRun();
        const unfinished = run && !["complete", "ended"].includes(run.status);
        if (unfinished && run.resumeBlocked) throw runtimeConflict(
          "请先核对任务并结束中断的项目流程，再归档任务记录", "WORKFLOW_INTERRUPTED");
        const preserveIds = workflowArchiveExclusions(run);
        return request.method === "GET" ? this.jobManager.previewArchive({ preserveIds })
          : this.jobManager.archiveCompleted({ preserveIds, preview });
      };
      const data = request.method === "GET" ? await archive()
        : await this.withWorkspaceMutation("归档已结束任务", archive, { allowActiveJobs:true });
      return sendJson(response, 200, { ok:true, data });
    }
    if (request.method === "POST" && url.pathname === "/api/jobs") {
      const body = await readJsonBody(request);
      const job = await submitOnce(this, body, null, submissionId => (
        this.jobManager.start(body.commandId, {
          submissionId,
          encodeSource: body.encodeSource,
          cols: body.cols,
          rows: body.rows,
          launchMode: body.launchMode,
          parameters: body.parameters,
        })
      ));
      return sendJson(response, 201, { ok: true, data: job });
    }

    const jobMatch = url.pathname.match(/^\/api\/jobs\/([a-z0-9-]+)$/i);
    if (request.method === "GET" && jobMatch) {
      return sendJson(response, 200, { ok: true, data: this.jobManager.get(jobMatch[1]) });
    }

    const eventMatch = url.pathname.match(/^\/api\/jobs\/([a-z0-9-]+)\/events$/i);
    if (request.method === "GET" && eventMatch) {
      const after = Math.max(Number.parseInt(url.searchParams.get("after") ?? "0", 10) || 0, 0);
      const events = await this.jobManager.eventsAfter(eventMatch[1], after);
      return sendJson(response, 200, { ok: true, data: events });
    }

    const inputMatch = url.pathname.match(/^\/api\/jobs\/([a-z0-9-]+)\/input$/i);
    if (request.method === "POST" && inputMatch) {
      const body = await readJsonBody(request);
      const job = await this.jobManager.sendInput(inputMatch[1], body.input, body);
      return sendJson(response, 200, { ok: true, data: job });
    }

    const controlMatch = url.pathname.match(/^\/api\/jobs\/([a-z0-9-]+)\/control$/i);
    if (request.method === "POST" && controlMatch) {
      const body = await readJsonBody(request);
      const job = await this.jobManager.control(controlMatch[1], body.operation, body.stopRetryId);
      return sendJson(response, 200, { ok: true, data: job });
    }

    const retryMatch = url.pathname.match(/^\/api\/jobs\/([a-z0-9-]+)\/retry$/i);
    if (request.method === "POST" && retryMatch) {
      const body = await readJsonBody(request);
      const job = await submitOnce(this, body, retryMatch[1], submissionId => this.jobManager.retry(retryMatch[1], {
        submissionId,
        cols: body.cols,
        rows: body.rows,
      }));
      return sendJson(response, 201, { ok: true, data: job });
    }

    const previewMatch = url.pathname.match(/^\/api\/jobs\/([a-z0-9-]+)\/preview$/i);
    if (request.method === "GET" && previewMatch) {
      const job = this.jobManager.getInternal(previewMatch[1]);
      if (job.directoryMissing || !(await pathExists(job.previewFile))) {
        return sendJson(response, 404, {
          ok: false,
          error: { code: "PREVIEW_NOT_READY", message: "训练预览尚未生成" },
        });
      }
      const [content, fileStat] = await Promise.all([readFile(job.previewFile), stat(job.previewFile)]);
      response.writeHead(200, {
        "Content-Type": "image/png",
        "Content-Length": content.length,
        "Cache-Control": "no-cache",
        ETag: `"${Math.round(fileStat.mtimeMs)}-${fileStat.size}"`,
      });
      return response.end(content);
    }

    return sendJson(response, 404, {
      ok: false,
      error: { code: "API_NOT_FOUND", message: "接口不存在" },
    });
  }

  async serveStatic(request, response, url) {
    if (!["GET", "HEAD"].includes(request.method ?? "GET")) {
      return sendJson(response, 405, {
        ok: false,
        error: { code: "METHOD_NOT_ALLOWED", message: "方法不允许" },
      });
    }
    if (!(await pathExists(this.staticRoot))) {
      return sendJson(response, 404, {
        ok: false,
        error: { code: "STATIC_BUILD_MISSING", message: "前端尚未构建" },
      });
    }
    const requested = decodeURIComponent(url.pathname);
    const normalized = requested === "/" ? "index.html" : requested.replace(/^\/+/, "");
    let filePath = path.resolve(this.staticRoot, normalized);
    const staticRoot = path.resolve(this.staticRoot).toLocaleLowerCase("en-US");
    if (!filePath.toLocaleLowerCase("en-US").startsWith(`${staticRoot}${path.sep}`)) {
      return sendJson(response, 403, {
        ok: false,
        error: { code: "PATH_NOT_ALLOWED", message: "静态资源路径不允许" },
      });
    }
    if (!(await pathExists(filePath)) || (await stat(filePath)).isDirectory()) {
      filePath = path.join(this.staticRoot, "index.html");
    }
    const content = await readFile(filePath);
    response.writeHead(200, {
      "Content-Type": MIME_TYPES.get(path.extname(filePath).toLowerCase()) ?? "application/octet-stream",
      "Content-Length": content.length,
      "Cache-Control": filePath.endsWith("index.html") ? "no-cache" : "public, max-age=31536000, immutable",
    });
    if (request.method === "HEAD") return response.end();
    return response.end(content);
  }

  async handleUpgrade(request, socket, head) {
    try {
      if (
        !isAllowedOrigin(request.headers.origin, this.allowedOrigins)
        || !this.requestHasSession(request)
      ) {
        socket.write("HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n");
        return socket.destroy();
      }
      const url = new URL(request.url ?? "/", `http://${request.headers.host ?? "127.0.0.1"}`);
      if (url.pathname !== "/ws") {
        socket.write("HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\n");
        return socket.destroy();
      }
      const jobId = url.searchParams.get("jobId");
      if (url.searchParams.get("projectId") !== PATHS.activeProject.id ||
          url.searchParams.get("instanceId") !== this.instanceId || this.projectRestartPending || this.isStopping) {
        socket.write("HTTP/1.1 409 Conflict\r\nConnection: close\r\n\r\n");
        return socket.destroy();
      }
      if (!jobId) {
        socket.write("HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n");
        return socket.destroy();
      }
      this.jobManager.get(jobId);
      this.webSocketServer.handleUpgrade(request, socket, head, (webSocket) => {
        void this.attachWebSocket(webSocket, jobId, url);
      });
    } catch {
      socket.write("HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\n");
      socket.destroy();
    }
  }

  attachWebSocket(webSocket, jobId, url) {
    return attachTerminal(this.jobManager, webSocket, jobId, url);
  }
}
