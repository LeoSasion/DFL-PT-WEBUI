import { EventEmitter } from "node:events";
import { recordExport } from "./export-history.mjs";
import { appendFile, mkdir, open, readdir, rename, stat } from "node:fs/promises";
import path from "node:path";
import { randomBytes } from "node:crypto";
import {
  buildCommand,
  formatCommand,
  getCommandDefinition,
  prepareCommand,
} from "./command-registry.mjs";
import { OutputParser } from "./output-parser.mjs";
import {
  PATHS,
  ensureRuntimeDirectories,
  jobDirectory,
  pathExists,
  readJson,
  writeJsonAtomic,
} from "./paths.mjs";
import { createPtyRunner } from "./pty-runner.mjs";
import { cancelPendingMeLaunch, createMeDetachedRunner, createMeSupervisorToken, prepareMeLaunch } from "./me-detached-runner.mjs";
import { TrainingEvaluationManager } from "./training-evaluation-manager.mjs";
import { workspaceAccess, conflictingAccess } from "./job-workspace-access.mjs";

const ACTIVE_STATES = new Set(["queued", "starting", "running", "waiting_input", "stopping"]);
const TERMINAL_STATES = new Set(["succeeded", "failed", "cancelled", "orphaned"]);
const ALLOWED_CONTROL_OPERATIONS = new Set([
  "save",
  "backup",
  "preview",
  "evaluate",
  "close",
  "force-kill",
]);
const MAX_EVENTS_IN_MEMORY = 1000;
const MAX_INPUT_LENGTH = 8192;
const SAFE_STOP_GRACE_MS = 12_000;
const isFaceTrainingCommand = commandId => ["train.me", "train.tae"].includes(commandId);
const ME_SAFE_STOP_GRACE_MS = 120_000;
const ME_HEARTBEAT_STALE_MS = 30_000;
const ME_PROGRESS_STALE_MS = 300_000;
const ME_BUSY_STALE_MS = 600_000;
export const DEFAULT_EVENT_SEGMENT_BYTES = 4 * 1024 * 1024;
export const DEFAULT_EVENT_READ_LIMIT = 2000;
export const DEFAULT_EVENT_READ_BYTES = 4 * 1024 * 1024;
export const DEFAULT_METADATA_FLUSH_MS = 500;
const EVENT_SEGMENT_PATTERN = /^events\.(\d{6})\.ndjson$/;

const validPid = pid => Number.isSafeInteger(pid) && pid > 0;

// The displayed PID can switch between the launcher and Python. Reattaching
// to an older sidecar record must not erase either process from the exit check.
function rememberProcessIds(job, ...observed) {
  job.pendingProcessIds = [...new Set([...(job.pendingProcessIds ?? []), job.pid, ...observed].filter(validPid))];
}

function processAlive(pid) {
  if (!validPid(pid)) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    // Only ESRCH proves that the process no longer exists. Never send a
    // terminating signal to an identity recovered from an orphaned job.
    return error.code !== "ESRCH";
  }
}

async function tokenlessFailedMeState(job, isProcessAlive) {
  // Older sidecars could write a tokenless failure after a Windows rename
  // error. Recover only a failed terminal state tied to this job's immutable
  // launch descriptor, and only after both known processes have exited.
  let launch;
  let state;
  try {
    [launch, state] = await Promise.all([
      readJson(path.join(job.directory, "me-launch.json")),
      readJson(path.join(job.directory, "me-runner-state.json")),
    ]);
  } catch {
    return null;
  }
  if (launch?.token !== job.meSupervisorToken || state?.token != null
    || state?.status !== "failed" || state.exitCode !== 1
    || !Number.isSafeInteger(job.pid) || job.pid <= 0
    || !Number.isSafeInteger(state.supervisorPid) || state.supervisorPid <= 0
    || isProcessAlive(job.pid) || isProcessAlive(state.supervisorPid)) return null;
  const endedAt = Date.parse(state.endedAt ?? "");
  const stopRequestedAt = Date.parse(job.stopRequestedAt ?? "");
  if (!Number.isFinite(endedAt)
    || (job.state === "stopping" && (!Number.isFinite(stopRequestedAt) || endedAt < stopRequestedAt))) {
    return null;
  }
  return state;
}

function eventSegmentPath(job, index) {
  return path.join(job.directory, `events.${String(index).padStart(6, "0")}.ndjson`);
}

async function inspectEventLogState(directory, eventsFile) {
  let currentEventBytes = 0;
  try {
    currentEventBytes = (await stat(eventsFile)).size;
  } catch {
    // A new or archived job may not have a current segment yet.
  }
  let eventSegmentIndex = 0;
  try {
    for (const entry of await readdir(directory, { withFileTypes: true })) {
      if (!entry.isFile()) continue;
      const match = entry.name.match(EVENT_SEGMENT_PATTERN);
      if (match) eventSegmentIndex = Math.max(eventSegmentIndex, Number(match[1]));
    }
  } catch {
    // The caller already handles an unreadable job directory.
  }
  return { currentEventBytes, eventSegmentIndex };
}

async function readUtf8Tail(target, maxBytes) {
  const handle = await open(target, "r");
  try {
    const fileStat = await handle.stat();
    const length = Math.min(fileStat.size, maxBytes);
    if (length <= 0) return "";
    const start = fileStat.size - length;
    const buffer = Buffer.allocUnsafe(length);
    const { bytesRead } = await handle.read(buffer, 0, length, start);
    let text = buffer.subarray(0, bytesRead).toString("utf8");
    if (start > 0) {
      const firstNewline = text.indexOf("\n");
      text = firstNewline >= 0 ? text.slice(firstNewline + 1) : "";
    }
    return text;
  } finally {
    await handle.close();
  }
}

export class JobError extends Error {
  constructor(message, code = "JOB_ERROR", status = 400, details) {
    super(message);
    this.name = "JobError";
    this.code = code;
    this.status = status;
    this.details = details;
  }
}

function createJobId() {
  const stamp = new Date().toISOString().replace(/\D/g, "").slice(0, 14);
  return `${stamp}-${randomBytes(4).toString("hex")}`;
}

function trainerProgress(heartbeat) {
  const counter = value => Number.isSafeInteger(value) && value >= 0 ? value : null;
  const measure = value => Number.isFinite(value) && value >= 0 ? value : null;
  const savedAt = heartbeat?.savedAt;
  return {
    savedAt: typeof savedAt === "string" && Number.isFinite(Date.parse(savedAt)) ? savedAt : null,
    savedIteration: counter(heartbeat?.savedIteration),
    backupError: typeof heartbeat?.backupError === "string" ? heartbeat.backupError : null,
    backupIteration: counter(heartbeat?.backupIteration),
    wallIterationsPerHour: measure(heartbeat?.wallIterationsPerHour),
    pairedSamplesPerSecond: measure(heartbeat?.pairedSamplesPerSecond),
    lastSaveSeconds: measure(heartbeat?.lastSaveSeconds),
    lastPreviewSeconds: measure(heartbeat?.lastPreviewSeconds),
    lastLoadSeconds: measure(heartbeat?.lastLoadSeconds),
    lastReadSeconds: measure(heartbeat?.lastReadSeconds),
    lastPreprocessSeconds: measure(heartbeat?.lastPreprocessSeconds),
    cudaPeakAllocatedMiB: measure(heartbeat?.cudaPeakAllocatedMiB),
    cudaPeakReservedMiB: measure(heartbeat?.cudaPeakReservedMiB),
    lastStepSeconds: measure(heartbeat?.lastStepSeconds),
    lastBackupSeconds: measure(heartbeat?.lastBackupSeconds),
  };
}

function matchesCheckpoint(job, checkpoint) {
  if (typeof checkpoint !== "string") return false;
  const file = job.commandId === "train.tae" ? "tae.pt" : "me.pt";
  const name = job.parameters?.forceModelName;
  if (!name) return path.basename(checkpoint) === file;
  return path.isAbsolute(checkpoint)
    && path.relative(path.join(PATHS.workspaceRoot, "model", name, file), checkpoint) === "";
}

function conflictsWithTrainerPid(supervisor, heartbeat) {
  // The launcher's PID may differ on Windows. Once the supervisor has
  // identified the trainer, an older supervisor timestamp cannot change it.
  return heartbeat != null && supervisor?.trainerPidSource === "heartbeat"
    && Number.isSafeInteger(supervisor.trainerPid) && supervisor.trainerPid > 0
    && heartbeat.pid !== supervisor.trainerPid;
}

function publicHealth(job) {
  if (job.exitUnconfirmed) return { ...job.health, state: "unknown", reason: job.error };
  if (!job.health || !TERMINAL_STATES.has(job.state)) return job.health ?? null;
  // A final heartbeat is historical evidence, not a live stall after the job
  // has ended. Keep the observation available without changing its stored form.
  return {
    ...job.health,
    state: "inactive",
    reason: null,
    lastObservation: { ...job.health },
  };
}

function publicJob(job) {
  return {
    id: job.id,
    commandId: job.commandId,
    label: job.label,
    shortLabel: job.shortLabel,
    profile: job.profile,
    category: job.category,
    launchMode: job.launchMode,
    parameters: job.parameters,
    controls: job.controls,
    locks: job.locks,
    workspaceAccess: job.workspaceAccess ?? [],
    state: job.state,
    exitUnconfirmed: Boolean(job.exitUnconfirmed),
    runtimeIndependent: isFaceTrainingCommand(job.commandId) && Boolean(job.meSupervisorToken),
    pid: job.pid,
    exitCode: job.exitCode,
    signal: job.signal,
    sequence: job.sequence,
    createdAt: job.createdAt,
    startedAt: job.startedAt,
    endedAt: job.endedAt,
    stopReason: job.stopReason,
    stopRequestedAt: job.stopRequestedAt,
    commandLine: job.commandLine,
    error: job.error,
    latestPrompt: job.latestPrompt,
    latestMetric: job.latestMetric,
    latestProgress: job.latestProgress,
    previewVersion: job.previewVersion,
    latestEvaluationSnapshotId: job.latestEvaluationSnapshotId,
    evaluation: job.evaluation,
    health: publicHealth(job),
    paths: {
      jobDirectory: job.directory,
      events: job.eventsFile,
      preview: job.previewFile,
    },
  };
}

function metadataFromJob(job) {
  return {
    ...publicJob(job),
    health: job.health ?? null,
    meSupervisorToken: job.meSupervisorToken ?? null,
    pendingProcessIds: job.pendingProcessIds ?? [],
    runnerOutputOffset: job.runnerOutputOffset ?? 0,
  };
}

export class JobManager extends EventEmitter {
  constructor({
    runnerFactory = createPtyRunner,
    meRunnerFactory = runnerFactory === createPtyRunner ? createMeDetachedRunner : runnerFactory,
    trainingEvaluationManager = new TrainingEvaluationManager(),
    runTaeInspection,
    now = () => new Date(),
    eventSegmentBytes = DEFAULT_EVENT_SEGMENT_BYTES,
    eventReadLimit = DEFAULT_EVENT_READ_LIMIT,
    eventReadBytes = DEFAULT_EVENT_READ_BYTES,
    metadataFlushMs = DEFAULT_METADATA_FLUSH_MS,
    metadataWriter = writeJsonAtomic,
    isProcessAlive = processAlive,
  } = {}) {
    super();
    this.runnerFactory = runnerFactory;
    this.meRunnerFactory = meRunnerFactory;
    this.trainingEvaluationManager = trainingEvaluationManager;
    this.runTaeInspection = runTaeInspection;
    this.now = now;
    this.eventSegmentBytes = Math.max(Number(eventSegmentBytes) || DEFAULT_EVENT_SEGMENT_BYTES, 1024);
    this.eventReadLimit = Math.max(Number(eventReadLimit) || DEFAULT_EVENT_READ_LIMIT, 1);
    this.eventReadBytes = Math.max(Number(eventReadBytes) || DEFAULT_EVENT_READ_BYTES, 1024);
    this.metadataFlushMs = Math.max(Number(metadataFlushMs) || DEFAULT_METADATA_FLUSH_MS, 10);
    this.metadataWriter = metadataWriter;
    this.isProcessAlive = isProcessAlive;
    this.jobs = new Map();
    this.locks = new Map();
    this.pathReservations = new Map();
  }

  async initialize() {
    await Promise.all([
      ensureRuntimeDirectories(),
      this.trainingEvaluationManager.initialize(),
    ]);
    const entries = await readdir(PATHS.jobsRoot, { withFileTypes: true });
    for (const entry of entries) {
      if (!entry.isDirectory()) continue;
      const directory = jobDirectory(entry.name);
      const metadataFile = path.join(directory, "metadata.json");
      if (!(await pathExists(metadataFile))) continue;
      try {
        const metadata = await readJson(metadataFile);
        const eventsFile = path.join(directory, "events.ndjson");
        const eventLogState = await inspectEventLogState(directory, eventsFile);
        const job = {
          ...metadata,
          directory,
          metadataFile,
          eventsFile,
          controlFile: path.join(directory, "control.jsonl"),
          controlAckFile: path.join(directory, "control-ack.json"),
          previewFile: path.join(directory, "preview.png"),
          runner: null,
          parser: new OutputParser(),
          events: [],
          writeChain: Promise.resolve(),
          eventWriteFailed: false,
          metadataWriteChain: Promise.resolve(),
          metadataTimer: null,
          metadataScheduledPromise: null,
          metadataScheduledResolve: null,
          metadataScheduledReject: null,
          ...eventLogState,
          previewTimer: null,
          healthTimer: null,
          stopTimer: null,
          artifactPollPending: false,
          evaluationSnapshotIds: new Set(metadata.evaluation?.existingSnapshotIds ?? []),
        };
        this.jobs.set(job.id, job);
        // A prior restart can have lost the connection without proving the
        // training process exited. Reacquire the same reservation on restart.
        if (isFaceTrainingCommand(job.commandId) && job.state === "orphaned"
          && (job.exitUnconfirmed || (metadata.exitUnconfirmed === undefined && job.meSupervisorToken))) {
          job.exitUnconfirmed = true;
          job.state = job.stopReason ? "stopping" : "running";
        }
        if (ACTIVE_STATES.has(job.state)) {
          if (isFaceTrainingCommand(job.commandId)) {
            try {
              if (!job.workspaceAccess?.length) {
                // Older metadata predates path reservations. Never drop the
                // model lock if its original inputs can no longer be resolved.
                job.workspaceAccess = await workspaceAccess(getCommandDefinition(job.commandId), job.parameters)
                  .catch(() => [{ path: "", mode: "read", direct: false }]);
              }
              this.acquireLocks(job.id, job.locks, job.workspaceAccess);
              if (!job.meSupervisorToken) throw new Error("缺少训练监督进程标识");
              const runner = await this.meRunnerFactory({
                attach: true,
                directory: job.directory,
                token: job.meSupervisorToken,
                outputOffset: job.runnerOutputOffset ?? 0,
              });
              job.runner = runner;
              rememberProcessIds(job);
              if (job.exitUnconfirmed) {
                job.exitUnconfirmed = false;
                job.error = null;
              }
              job.pid = runner.pid ?? job.pid;
              this.updateMeRunnerState(job, runner.state);
              runner.onState?.((state) => this.updateMeRunnerState(job, state));
              runner.onData((data, offset) => this.handleOutput(job, data, offset));
              runner.onExit(({ exitCode, signal }) => {
                void this.handleExit(job, exitCode, signal);
              });
              this.startPreviewWatcher(job);
              this.startMeHealthWatcher(job);
              if (job.state === "stopping" && job.stopReason === "safe-stop") {
                try {
                  await appendFile(job.controlFile, `${JSON.stringify({
                    operation: "close", requestedAt: job.stopRequestedAt,
                  })}\n`, "utf8");
                } catch (error) {
                  this.emit("warning", { message: "无法重送 ME 安全停止请求", error, jobId: job.id });
                }
                this.armSafeStopTimeout(job);
              } else if (job.state === "stopping"
                && ["force-kill", "safe-stop-timeout"].includes(job.stopReason)) {
                try { await runner.kill(); }
                catch (error) {
                  this.emit("warning", { message: "无法重送 ME 强制停止请求", error, jobId: job.id });
                }
              }
              this.record(job, "job.reconnected", { pid: job.pid });
              await this.persist(job, { force: true });
            } catch (error) {
              if (job.runner) {
                this.emit("warning", { message: "ME 训练已重连，但状态写入失败", error, jobId: job.id });
              } else {
                const exited = await this.trainerExitConfirmed(job);
                const failedState = exited && await tokenlessFailedMeState(job, this.isProcessAlive);
                if (failedState) {
                  job.exitUnconfirmed = false;
                  // This is a supervisor failure, never a confirmed save.
                  job.state = job.stopReason ? "cancelled" : "failed";
                  if (job.stopReason === "safe-stop") job.stopReason = "safe-stop-unconfirmed";
                  job.exitCode = 1;
                  job.signal = failedState.signal ?? null;
                  job.error = `ME 监督状态写入失败：${failedState.error || error.message}`;
                  job.endedAt = failedState.endedAt;
                  this.record(job, "job.warning", {
                    message: "ME 监督进程异常退出；模型保存需独立核对 Trainer close ACK",
                  });
                } else {
                  this.markTrainerOrphaned(job, exited);
                }
                if (exited) this.releaseLocks(job);
                await this.persist(job, { force: true });
              }
            }
          } else {
            job.state = "orphaned";
            job.error = "本地服务曾重启，无法重新取得原 ConPTY 的控制权";
            job.endedAt = this.now().toISOString();
            await this.persist(job, { force: true });
          }
        }
      } catch (error) {
        this.emit("warning", { message: `无法恢复任务 ${entry.name}`, error });
      }
    }
    return this;
  }

  list() {
    return [...this.jobs.values()]
      .sort((a, b) => b.createdAt.localeCompare(a.createdAt))
      .map(publicJob);
  }

  get(jobId) {
    const job = this.jobs.get(jobId);
    if (!job) throw new JobError("任务不存在", "JOB_NOT_FOUND", 404);
    return publicJob(job);
  }

  getInternal(jobId) {
    const job = this.jobs.get(jobId);
    if (!job) throw new JobError("任务不存在", "JOB_NOT_FOUND", 404);
    return job;
  }

  async trainerExitConfirmed(job) {
    // A Windows launcher can exit before its Python child. Keep every observed
    // process as a veto even if the next read loses the heartbeat or sidecar.
    let unreadable = false;
    const [state, heartbeat] = await Promise.all(["me-runner-state.json", "trainer-heartbeat.json"]
      .map(name => readJson(path.join(job.directory, name)).catch(error => {
        if (error.code !== "ENOENT") unreadable = true;
        return null;
      })));
    const trusted = job.meSupervisorToken && state?.token === job.meSupervisorToken;
    // A failed launch handshake can leave metadata without a child PID.
    // Preserve the first observed child if the heartbeat later disappears.
    if (!validPid(job.pid)) {
      if (validPid(heartbeat?.pid)) job.pid = heartbeat.pid;
      else if (trusted && validPid(state.trainerPid)) job.pid = state.trainerPid;
    }
    rememberProcessIds(job, heartbeat?.pid, state?.supervisorPid, state?.launcherPid, state?.trainerPid);
    // A clean sidecar publishes "exited" just before it exits itself. That
    // record covers the supervisor only, never an independently observed child.
    const finishedSupervisor = job.runner?.state?.status === "exited" ? job.runner.state.supervisorPid : null;
    if (job.pendingProcessIds.some(pid => pid !== finishedSupervisor && this.isProcessAlive(pid))) return false;
    if (!unreadable && !validPid(job.pid) && !heartbeat
      && (!state || (trusted && state.status === "starting" && !state.launcherPid))
      && await cancelPendingMeLaunch(job.directory, job.meSupervisorToken)) {
      job.cancelledBeforeSpawn = true;
      return true;
    }
    // A token mismatch must never turn a foreign exit status into evidence of
    // success. With no recorded child PID, require a matching terminal record.
    return validPid(job.pid)
      || Boolean(trusted && ["exited", "failed"].includes(state.status));
  }

  markTrainerOrphaned(job, exited) {
    if (exited && job.cancelledBeforeSpawn) {
      job.state = "failed";
      job.exitUnconfirmed = false;
      job.endedAt = this.now().toISOString();
      job.error = "启动中断，训练进程未启动。请重新配置任务。";
      return;
    }
    job.state = "orphaned";
    job.exitUnconfirmed = !exited;
    job.endedAt = exited ? this.now().toISOString() : null;
    job.error = exited ? "训练进程已退出，失联期间的模型保存未确认"
      : "训练进程失联，尚未确认退出。已保留模型写保护，请核对训练进程与日志。";
    if (exited && job.stopReason === "safe-stop") job.stopReason = "safe-stop-unconfirmed";
  }

  async refreshTrainerExits() {
    for (const job of this.jobs.values()) {
      if (!job.exitUnconfirmed || job.state !== "orphaned") continue;
      const known = job.pendingProcessIds?.length;
      const previousPid = job.pid;
      const exited = await this.trainerExitConfirmed(job);
      if (!job.exitUnconfirmed) continue;
      if (!exited) {
        if (previousPid !== job.pid || known !== job.pendingProcessIds.length) await this.persist(job, { force: true });
        continue;
      }
      this.markTrainerOrphaned(job, true);
      this.releaseLocks(job);
      this.record(job, "job.warning", { message: job.error });
      await this.persist(job, { force: true });
    }
  }

  async start(commandId, options = {}) {
    if (!getCommandDefinition(commandId)) {
      throw new JobError("不支持的命令", "COMMAND_NOT_ALLOWED", 400);
    }

    await this.refreshTrainerExits();
    const guarded = [...this.jobs.values()].find(job => job.exitUnconfirmed);
    if (guarded && getCommandDefinition(commandId).locks.includes("workspace:model")) {
      throw new JobError(guarded.error, "TRAINER_EXIT_UNCONFIRMED", 409, { jobId: guarded.id });
    }
    if (commandId === "train.tae" && options.parameters?.initializeFrom && !options.parameters.initializeSha256) {
      throw new JobError("请先预检并核对底模，再新建身份模型。", "TAE_PARENT_CONFIRMATION_REQUIRED", 409);
    }
    const { definition, launchMode, parameters, preflight } = await prepareCommand(commandId, {
      launchMode: options.launchMode,
      parameters: options.parameters,
      trainingEvaluationManager: this.trainingEvaluationManager,
      runTaeInspection: this.runTaeInspection,
      checkAccess: this.checkAccess.bind(this),
    });
    const id = createJobId();
    const access = await this.checkAccess(definition, parameters, preflight);
    this.acquireLocks(id, access.locks, access.paths);
    const directory = jobDirectory(id);
    const context = {
      jobId: id,
      jobDirectory: directory,
      controlFile: path.join(directory, "control.jsonl"),
      controlAckFile: path.join(directory, "control-ack.json"),
      previewFile: path.join(directory, "preview.png"),
      launchMode,
      parameters,
      preflight,
    };
    let launch;
    try {
      await mkdir(directory, { recursive: true });
      ({ launch } = buildCommand(definition, context));
    } catch (error) {
      this.releaseLocks({ id, locks: access.locks });
      throw error;
    }

    const createdAt = this.now().toISOString();
    const job = {
      id,
      commandId,
      label: definition.label,
      shortLabel: definition.shortLabel,
      profile: definition.profile,
      category: definition.category,
      launchMode,
      parameters,
      controls: definition.controls.filter((operation) => (
        operation !== "evaluate" || launch.evaluation?.enabled
      )),
      locks: access.locks,
      workspaceAccess: access.paths,
      state: "starting",
      pid: null,
      exitCode: null,
      signal: null,
      sequence: 0,
      createdAt,
      startedAt: null,
      endedAt: null,
      stopReason: null,
      stopRequestedAt: null,
      commandLine: formatCommand(launch.executable, launch.args),
      error: null,
      latestPrompt: null,
      latestMetric: null,
      latestProgress: null,
      previewVersion: null,
      latestEvaluationSnapshotId: null,
      evaluation: launch.evaluation ?? null,
      health: isFaceTrainingCommand(commandId)
        ? { state: "unknown", heartbeatAt: null, progressAt: null, reason: "等待训练心跳" }
        : null,
      meSupervisorToken: isFaceTrainingCommand(commandId) ? createMeSupervisorToken() : null,
      runnerOutputOffset: 0,
      directory,
      metadataFile: path.join(directory, "metadata.json"),
      eventsFile: path.join(directory, "events.ndjson"),
      controlFile: context.controlFile,
      controlAckFile: context.controlAckFile,
      previewFile: context.previewFile,
      runner: null,
      parser: new OutputParser(),
      events: [],
      writeChain: Promise.resolve(),
      eventWriteFailed: false,
      metadataWriteChain: Promise.resolve(),
      metadataTimer: null,
      metadataScheduledPromise: null,
      metadataScheduledResolve: null,
      metadataScheduledReject: null,
      currentEventBytes: 0,
      eventSegmentIndex: 0,
      previewTimer: null,
      healthTimer: null,
      stopTimer: null,
      artifactPollPending: false,
      evaluationSnapshotIds: new Set(launch.evaluation?.existingSnapshotIds ?? []),
    };
    this.jobs.set(id, job);
    let preparedLaunch;
    try {
      if (isFaceTrainingCommand(commandId) && this.meRunnerFactory === createMeDetachedRunner) {
        preparedLaunch = await prepareMeLaunch(directory, job.meSupervisorToken, launch);
      }
      await this.persist(job, { force: true });
    } catch {
      this.jobs.delete(id);
      this.releaseLocks(job);
      throw new JobError("无法创建任务元数据", "JOB_PERSIST_FAILED", 500);
    }
    this.record(job, "job.state", { state: "starting" });
    this.record(job, "terminal.output", {
      data: `\u001b[38;2;44;227;159m[WEB]\u001b[0m ${definition.label}\r\n`,
    });
    this.record(job, "terminal.output", {
      data: `\u001b[38;2;126;145;136m[CMD]\u001b[0m ${job.commandLine}\r\n\r\n`,
    });

    try {
      const runnerFactory = isFaceTrainingCommand(commandId) ? this.meRunnerFactory : this.runnerFactory;
      const runner = await runnerFactory({
        preparedLaunch,
        executable: launch.executable,
        args: launch.args,
        cwd: launch.cwd,
        env: isFaceTrainingCommand(commandId)
          ? { ...launch.env, DFL_WEB_HEARTBEAT_FILE: path.join(directory, "trainer-heartbeat.json") }
          : launch.env,
        directory,
        token: job.meSupervisorToken,
        cols: Number.isInteger(options.cols) ? Math.min(Math.max(options.cols, 40), 300) : 120,
        rows: Number.isInteger(options.rows) ? Math.min(Math.max(options.rows, 12), 100) : 30,
      });
      job.runner = runner;
      job.pid = runner.pid ?? null;
      job.startedAt = this.now().toISOString();
      job.state = "running";
      if (isFaceTrainingCommand(commandId)) {
        runner.onState?.((state) => this.updateMeRunnerState(job, state));
      }
      runner.onData((data, offset) => this.handleOutput(job, data, offset));
      runner.onExit(({ exitCode, signal }) => {
        void this.handleExit(job, exitCode, signal);
      });
      if (job.category === "training") this.startPreviewWatcher(job);
      if (isFaceTrainingCommand(commandId)) this.startMeHealthWatcher(job);
      this.record(job, "job.state", { state: "running", pid: job.pid });
      await this.persist(job, { force: true });
      return publicJob(job);
    } catch (error) {
      job.state = "stopping";
      job.error = error instanceof Error ? error.message : String(error);
      job.endedAt = this.now().toISOString();
      const runner = job.runner;
      job.runner = null;
      try { await runner?.kill?.(); }
      catch (killError) { this.emit("warning", { message: "任务启动异常，停止请求未确认", error: killError, jobId: id }); }
      runner?.dispose?.();
      if (job.previewTimer) clearInterval(job.previewTimer);
      if (job.healthTimer) clearInterval(job.healthTimer);
      if (isFaceTrainingCommand(commandId) && (runner || error.supervisorPid)) {
        rememberProcessIds(job, error.supervisorPid, runner?.supervisorPid);
        if (!(await this.trainerExitConfirmed(job))) this.markTrainerOrphaned(job, false);
      }
      if (!job.exitUnconfirmed) {
        job.state = "failed";
        this.releaseLocks(job);
      }
      this.record(job, "job.state", { state: job.state, error: job.error });
      await this.persist(job, { force: true });
      if (job.exitUnconfirmed) throw new JobError(job.error, "TRAINER_EXIT_UNCONFIRMED", 409, { jobId: id });
      throw new JobError(`无法启动任务：${job.error}`, "PROCESS_START_FAILED", 500);
    }
  }

  handleOutput(job, data, outputOffset) {
    if (!data) return;
    this.record(job, "terminal.output", { data: String(data).slice(0, 65536) });
    for (const parsed of job.parser.push(data)) {
      if (parsed.type === "terminal.prompt") {
        job.latestPrompt = parsed.payload.prompt;
        if (job.state === "running") job.state = "waiting_input";
      }
      if (parsed.type === "job.metric") {
        const targetIterations = job.parameters?.targetIterations;
        const iterationTimeMs = parsed.payload.iterationTimeMs;
        parsed.payload = {
          ...parsed.payload,
          targetIterations: Number.isInteger(targetIterations) ? targetIterations : null,
          iterationsPerHour: iterationTimeMs > 0 ? 3_600_000 / iterationTimeMs : null,
          etaSeconds: (
            iterationTimeMs > 0
            && Number.isInteger(targetIterations)
            && targetIterations > parsed.payload.iteration
          )
            ? ((targetIterations - parsed.payload.iteration) * iterationTimeMs) / 1000
            : targetIterations && targetIterations <= parsed.payload.iteration ? 0 : null,
        };
        job.latestMetric = parsed.payload;
      }
      if (parsed.type === "job.progress") {
        parsed.payload = {
          ...parsed.payload,
          updatedAt: this.now().toISOString(),
        };
        job.latestProgress = parsed.payload;
      }
      if (parsed.type === "job.error") job.error = parsed.payload.message;
      this.record(job, parsed.type, parsed.payload);
    }
    if (Number.isSafeInteger(outputOffset)) {
      // Never checkpoint a sidecar log offset before its corresponding events
      // have reached the durable job log. A Web crash can then safely replay.
      void job.writeChain.then(() => {
        if (job.eventWriteFailed) return;
        job.runnerOutputOffset = Math.max(job.runnerOutputOffset ?? 0, outputOffset);
        return this.persist(job);
      }).catch(() => {});
    } else {
      void this.persist(job).catch(() => {});
    }
  }

  async handleExit(job, exitCode, signal) {
    if (TERMINAL_STATES.has(job.state) || job.finishing) return;
    job.finishing = true;
    if (job.stopTimer) clearTimeout(job.stopTimer);
    job.stopTimer = null;
    job.exitCode = exitCode;
    job.signal = signal;
    job.endedAt = this.now().toISOString();
    let exited = true;
    if (isFaceTrainingCommand(job.commandId)) {
      // The last save often occurs between the final periodic poll and exit.
      // This is observational only; safe stop still requires the close receipt.
      const last = await readJson(path.join(job.directory, "trainer-heartbeat.json")).catch(() => null);
      if (job.runner?.state) {
        rememberProcessIds(job, last?.pid, job.runner.state.launcherPid, job.runner.state.trainerPid);
        exited = await this.trainerExitConfirmed(job);
      }
      if (last && !conflictsWithTrainerPid(job.runner?.state, last)
          && (!job.pid || last.pid === job.pid) && Number.isFinite(Date.parse(last.at))) {
        job.health = { ...job.health, ...trainerProgress(last), heartbeatAt: last.at,
          phase: last.phase ?? job.health?.phase, iteration: Number.isSafeInteger(last.iteration)
            ? last.iteration : job.health?.iteration };
      }
    }
    if (isFaceTrainingCommand(job.commandId) && job.stopReason === "safe-stop") {
      let acknowledgement;
      try { acknowledgement = await readJson(job.controlAckFile); } catch {}
      const saved = exited && exitCode === 0 && !signal && !job.error
        && (!job.runner?.state || job.runner.state.status === "exited")
        && acknowledgement?.operation === "close"
        && acknowledgement.status === "completed" && !acknowledgement.error
        && typeof job.stopRequestedAt === "string" && job.stopRequestedAt.length > 0
        && acknowledgement.requestedAt === job.stopRequestedAt
        && matchesCheckpoint(job, acknowledgement.checkpoint);
      if (!saved) {
        job.stopReason = "safe-stop-unconfirmed";
        this.record(job, "job.warning", { message: "训练已结束，但没有收到保存完成确认" });
      }
    }
    if (exited && exitCode === 0 && !job.error && !job.stopReason) {
      const definition = getCommandDefinition(job.commandId);
      try {
        const artifact = await definition?.postflight?.({ parameters: job.parameters, launchMode: job.launchMode,
          jobId: job.id, evaluation: job.evaluation, trainingEvaluationManager: this.trainingEvaluationManager });
        if (job.commandId === "evaluate.tae") {
          job.evaluation.manifestId = job.parameters.manifestId = artifact.manifestId;
          job.latestEvaluationSnapshotId = artifact.snapshotId;
          this.record(job, "job.artifact", { kind: "training-evaluation", ...artifact });
        }
      } catch (error) {
        job.error = error instanceof Error ? error.message : String(error);
        this.record(job, "terminal.output", {
          data: `\r\n\u001b[38;2;255;122;122m[WEB]\u001b[0m 产物校验失败：${job.error}\r\n`,
        });
        this.record(job, "job.error", {
          message: job.error,
          code: error?.code ?? "POSTFLIGHT_FAILED",
          details: error?.details,
        });
      }
    }
    if (!exited || job.cancelledBeforeSpawn) {
      this.markTrainerOrphaned(job, exited);
    } else {
      job.state = job.stopReason ? "cancelled" : exitCode === 0 && !job.error ? "succeeded" : "failed";
    }
    try { await recordExport(job); }
    catch (error) {
      this.record(job, "terminal.output", { data: `\r\n[WEB] 导出记录保存失败：${error.message}\r\n` });
    }
    if (job.previewTimer) clearInterval(job.previewTimer);
    job.previewTimer = null;
    if (job.healthTimer) clearInterval(job.healthTimer);
    job.healthTimer = null;
    job.runner?.dispose?.();
    job.runner = null;
    if (!job.exitUnconfirmed) this.releaseLocks(job);
    this.record(job, "job.finished", {
      state: job.state,
      exitCode,
      signal,
      stopReason: job.stopReason,
    });
    await Promise.all([
      job.writeChain,
      this.persist(job, { force: true }),
    ]);
  }

  async sendInput(jobId, input) {
    const job = this.getInternal(jobId);
    if (isFaceTrainingCommand(job.commandId) || !job.runner || !ACTIVE_STATES.has(job.state)) {
      throw new JobError("任务当前不接受输入", "JOB_NOT_INTERACTIVE", 409);
    }
    if (typeof input !== "string" || input.length === 0 || input.length > MAX_INPUT_LENGTH) {
      throw new JobError("终端输入长度不合法", "INVALID_TERMINAL_INPUT", 400);
    }
    job.runner.write(input);
    job.latestPrompt = null;
    if (job.state === "waiting_input") {
      job.state = "running";
      this.record(job, "job.state", { state: "running" });
    }
    this.record(job, "terminal.input", { length: input.length });
    await this.persist(job, { force: true });
    return publicJob(job);
  }

  resize(jobId, cols, rows) {
    const job = this.getInternal(jobId);
    if (!job.runner) return false;
    const safeCols = Math.min(Math.max(Number.parseInt(cols, 10) || 120, 40), 300);
    const safeRows = Math.min(Math.max(Number.parseInt(rows, 10) || 30, 12), 100);
    return job.runner.resize(safeCols, safeRows) !== false;
  }

  async control(jobId, operation) {
    const job = this.getInternal(jobId);
    if (!ALLOWED_CONTROL_OPERATIONS.has(operation)) {
      throw new JobError("不支持的控制操作", "CONTROL_NOT_ALLOWED", 400);
    }
    if (!job.runner || !ACTIVE_STATES.has(job.state)) {
      throw new JobError("任务已经结束，不能继续控制", "JOB_NOT_RUNNING", 409);
    }
    if (operation === "force-kill") {
      job.stopReason = "force-kill";
      job.state = "stopping";
      if (job.stopTimer) clearTimeout(job.stopTimer);
      job.stopTimer = null;
      this.record(job, "job.state", { state: "stopping", operation });
      await this.persist(job, { force: true });
      await job.runner.kill();
      return publicJob(job);
    }
    if (!job.controls.includes(operation)) {
      throw new JobError("该任务不支持此控制操作", "CONTROL_NOT_SUPPORTED", 409);
    }

    if (operation === "close" && job.state === "waiting_input") {
      job.stopReason = "safe-stop-before-start";
      job.state = "stopping";
      this.record(job, "job.state", {
        state: "stopping",
        operation,
        stopReason: job.stopReason,
      });
      this.record(job, "terminal.output", {
        data: "\r\n\u001b[38;2;240;199;91m[WEB]\u001b[0m 训练尚未开始，已结束当前模型创建问答；此阶段没有需要保存的模型。\r\n",
      });
      await job.runner.kill();
      await this.persist(job, { force: true });
      return publicJob(job);
    }

    if (operation === "close" && job.state === "stopping" && job.stopReason === "safe-stop") {
      await appendFile(job.controlFile, `${JSON.stringify({
        operation: "close", requestedAt: job.stopRequestedAt,
      })}\n`, "utf8");
      if (!job.stopTimer) this.armSafeStopTimeout(job);
      return publicJob(job);
    }

    const requestedAt = this.now().toISOString();
    if (operation === "close") {
      job.stopReason = "safe-stop";
      job.stopRequestedAt = requestedAt;
      job.state = "stopping";
      this.record(job, "job.state", {
        state: "stopping", operation, stopReason: job.stopReason,
      });
      await this.persist(job, { force: true });
    }
    await appendFile(
      job.controlFile,
      `${JSON.stringify({ operation, requestedAt })}\n`,
      "utf8",
    );
    if (operation === "close") {
      this.armSafeStopTimeout(job);
    }
    this.record(job, "job.control", { operation });
    await this.persist(job, { force: true });
    return publicJob(job);
  }

  async eventsAfter(jobId, after = 0) {
    const job = this.getInternal(jobId);
    if (after >= job.sequence) return [];
    const pendingWrites = job.writeChain;
    await pendingWrites;
    let entries;
    try {
      entries = await readdir(job.directory, { withFileTypes: true });
    } catch {
      return [];
    }
    const files = entries
      .filter((entry) => entry.isFile())
      .map((entry) => {
        if (entry.name === "events.ndjson") return { order: Number.MAX_SAFE_INTEGER, name: entry.name };
        const match = entry.name.match(EVENT_SEGMENT_PATTERN);
        return match ? { order: Number(match[1]), name: entry.name } : null;
      })
      .filter(Boolean)
      .sort((left, right) => left.order - right.order);
    const collected = [];
    for (let index = files.length - 1; index >= 0; index -= 1) {
      let text;
      try {
        text = await readUtf8Tail(path.join(job.directory, files[index].name), this.eventReadBytes);
      } catch {
        continue;
      }
      const events = text
        .split(/\r?\n/)
        .filter(Boolean)
        .map((line) => {
          try {
            return JSON.parse(line);
          } catch {
            return null;
          }
        })
        .filter((event) => event && Number.isInteger(event.sequence));
      const newer = events.filter((event) => event.sequence > after);
      collected.unshift(...newer);
      if (
        collected.length >= this.eventReadLimit
        || events.some((event) => event.sequence <= after)
      ) break;
    }
    return collected.slice(-this.eventReadLimit);
  }

  async waitForWrites(jobId) {
    const job = this.getInternal(jobId);
    await this.flushJob(job);
  }

  activeJobs() {
    return [...this.jobs.values()]
      .filter((job) => ACTIVE_STATES.has(job.state) || job.exitUnconfirmed)
      .map(publicJob);
  }

  async flushAll() {
    await Promise.all([...this.jobs.values()].map((job) => this.flushJob(job)));
  }

  async archiveCompleted() {
    await this.refreshTrainerExits();
    const completed = [...this.jobs.values()].filter((job) => TERMINAL_STATES.has(job.state) && !job.exitUnconfirmed);
    if (!completed.length) return { archived: 0, path: null };
    const archiveDirectory = path.join(
      PATHS.archiveRoot,
      "jobs",
      new Date().toISOString().replace(/\D/g, "").slice(0, 14),
    );
    await mkdir(archiveDirectory, { recursive: true });
    let archived = 0;
    for (const job of completed) {
      await this.flushJob(job);
      await rename(job.directory, path.join(archiveDirectory, job.id));
      this.jobs.delete(job.id);
      archived += 1;
    }
    return { archived, path: archiveDirectory };
  }

  async checkAccess(definition, parameters, preflight) {
    const locks = definition.locks.filter(lock => !(parameters.dryRun === true
      && /^workspace:data_(src|dst)_aligned$/.test(lock)));
    let paths;
    try {
      paths = await workspaceAccess(definition, parameters, preflight);
    } catch {
      throw new JobError("任务素材路径无法解析，请检查当前项目内的输入目录", "PARAMETER_INVALID", 400);
    }
    this.assertAvailable(locks, paths);
    return { locks, paths };
  }

  assertAvailable(requestedLocks, paths) {
    const conflicts = requestedLocks
      .map((lock) => ({ lock, owner: this.locks.get(lock) }))
      .filter(({ owner }) => owner);
    for (const [owner, reserved] of this.pathReservations) {
      const overlap = conflictingAccess(paths, reserved);
      if (overlap) conflicts.push({ lock: `workspace:${overlap.path}`, owner, mode: overlap.mode });
    }
    if (conflicts.length) {
      throw new JobError(
        `资源正在被任务 ${conflicts[0].owner} 使用`,
        "RESOURCE_LOCKED",
        409,
        { conflicts },
      );
    }
  }

  acquireLocks(jobId, requestedLocks, paths = []) {
    // Check and reserve synchronously, including when two preflights finish
    // together. A failed admission must not leave a partial reservation.
    this.assertAvailable(requestedLocks, paths);
    for (const lock of requestedLocks) this.locks.set(lock, jobId);
    if (paths.length) this.pathReservations.set(jobId, paths);
  }

  releaseLocks(job) {
    this.pathReservations.delete(job.id);
    for (const lock of job.locks) {
      if (this.locks.get(lock) === job.id) this.locks.delete(lock);
    }
  }

  armSafeStopTimeout(job) {
    if (job.stopTimer) clearTimeout(job.stopTimer);
    const requestedAt = Date.parse(job.stopRequestedAt ?? "");
    const elapsed = Number.isFinite(requestedAt) ? Date.now() - requestedAt : 0;
    const grace = isFaceTrainingCommand(job.commandId) ? ME_SAFE_STOP_GRACE_MS : SAFE_STOP_GRACE_MS;
    const remaining = Math.max(0, grace - elapsed);
    job.stopTimer = setTimeout(() => {
      if (!job.runner || TERMINAL_STATES.has(job.state)) return;
      job.stopReason = "safe-stop-timeout";
      this.record(job, "terminal.output", {
        data: `\r\n\u001b[38;2;240;199;91m[WEB]\u001b[0m Trainer 在 ${Math.round(grace / 1000)} 秒内未响应安全停止，已请求结束进程；本次停止不能视为已验证保存。\r\n`,
      });
      void Promise.resolve(job.runner.kill()).catch((error) => this.emit("warning", {
        message: "无法强制结束 ME Trainer", error, jobId: job.id,
      }));
      void this.persist(job, { force: true }).catch(() => {});
    }, remaining);
    job.stopTimer.unref?.();
  }

  updateMeRunnerState(job, state) {
    if (!state || TERMINAL_STATES.has(job.state)) return;
    const actualPid = state.trainerPid ?? state.launcherPid;
    let changed = false;
    if (validPid(actualPid) && actualPid !== job.pid) {
      rememberProcessIds(job);
      job.pid = actualPid;
      this.record(job, "job.pid", {
        pid: actualPid,
        source: state.trainerPidSource === "heartbeat" ? "trainer-heartbeat" : "launcher",
      });
      changed = true;
    }
    if (job.state === "starting" && state.status === "running") {
      job.state = "running";
      job.startedAt ??= state.startedAt ?? this.now().toISOString();
      this.record(job, "job.state", { state: "running", pid: job.pid });
      changed = true;
    }
    if (changed) void this.persist(job, { force: true }).catch(() => {});
  }

  startMeHealthWatcher(job) {
    if (job.healthTimer) clearInterval(job.healthTimer);
    const check = async () => {
      if (job.finishing || TERMINAL_STATES.has(job.state)) return;
      const nowMs = this.now().getTime();
      let heartbeat = null;
      try { heartbeat = await readJson(path.join(job.directory, "trainer-heartbeat.json")); }
      catch (error) {
        if (error.code !== "ENOENT") this.emit("warning", {
          message: "无法读取 ME 训练心跳", error, jobId: job.id,
        });
      }
      if (job.finishing || TERMINAL_STATES.has(job.state)) return;
      const supervisor = job.runner?.state;
      const pidMismatch = conflictsWithTrainerPid(supervisor, heartbeat);
      if (pidMismatch) heartbeat = null;
      const heartbeatAt = typeof heartbeat?.at === "string" ? heartbeat.at : null;
      const progressAt = typeof heartbeat?.progressAt === "string" ? heartbeat.progressAt : null;
      const heartbeatAge = heartbeatAt ? nowMs - Date.parse(heartbeatAt) : Infinity;
      const supervisorAge = supervisor?.updatedAt ? nowMs - Date.parse(supervisor.updatedAt) : Infinity;
      const phase = typeof heartbeat?.phase === "string" ? heartbeat.phase : null;
      const iteration = Number.isInteger(heartbeat?.iteration) ? heartbeat.iteration : null;
      const previous = job.health;
      const phaseSince = typeof heartbeat?.phaseAt === "string" && Number.isFinite(Date.parse(heartbeat.phaseAt))
        ? heartbeat.phaseAt
        : previous?.phase === phase && previous.phaseSince
          ? previous.phaseSince : this.now().toISOString();
      const phaseAge = nowMs - Date.parse(phaseSince);
      const progressStart = Math.max(Date.parse(progressAt ?? "") || 0, Date.parse(phaseSince) || 0);
      const progressAge = progressStart ? nowMs - progressStart : Infinity;
      const supervisorFresh = supervisor && Number.isFinite(supervisorAge)
        && supervisorAge <= ME_HEARTBEAT_STALE_MS;
      const trainingPhase = /^(training|train|step|train_step|running)$/i.test(phase ?? "");
      const allowedProgressAge = Math.max(ME_PROGRESS_STALE_MS,
        (job.latestMetric?.iterationTimeMs ?? 0) * 8);
      let state = "healthy";
      let reason = null;
      if (!Number.isFinite(heartbeatAge)) {
        state = "unknown";
        reason = pidMismatch ? "训练心跳与监督进程的 PID 不一致" : "等待训练进程报告心跳";
      } else if (heartbeatAge > ME_HEARTBEAT_STALE_MS) {
        state = "hung";
        reason = "训练心跳超过 30 秒未更新";
      } else if (trainingPhase && Number.isFinite(progressAge) && progressAge > allowedProgressAge) {
        state = "hung";
        reason = "训练迭代超过预期时间未推进";
      } else if (!trainingPhase && Number.isFinite(phaseAge) && phaseAge > ME_BUSY_STALE_MS) {
        state = "hung";
        reason = `${phase || "准备"}阶段超过 10 分钟未完成`;
      } else if (!supervisorFresh) {
        state = "unknown";
        reason = "训练监督进程的状态未更新";
      } else if (!trainingPhase) {
        state = "busy";
        reason = phase ? `正在${phase}` : "正在准备训练";
      }
      let pidChanged = false;
      if (validPid(heartbeat?.pid)
        && Number.isFinite(heartbeatAge) && heartbeatAge <= ME_HEARTBEAT_STALE_MS
        && job.pid !== heartbeat.pid) {
        rememberProcessIds(job);
        job.pid = heartbeat.pid;
        pidChanged = true;
        this.record(job, "job.pid", { pid: job.pid, source: "trainer-heartbeat" });
      }
      job.health = { state, heartbeatAt, progressAt, phase, phaseSince, iteration, reason,
        ...trainerProgress(heartbeat) };
      if (previous?.state !== state && state === "hung") {
        this.record(job, "job.warning", { message: reason });
      }
      if (pidChanged || JSON.stringify(previous) !== JSON.stringify(job.health)) {
        this.record(job, "job.health", job.health);
        await this.persist(job);
      }
    };
    let pending = false;
    const poll = () => {
      if (pending) return;
      pending = true;
      void check().catch((error) => this.emit("warning", {
        message: "无法检查 ME 训练心跳", error, jobId: job.id,
      })).finally(() => { pending = false; });
    };
    job.healthTimer = setInterval(poll, 1000);
    job.healthTimer.unref?.();
    poll();
  }

  startPreviewWatcher(job) {
    let previousMtime = 0;
    job.previewTimer = setInterval(async () => {
      if (job.artifactPollPending) return;
      job.artifactPollPending = true;
      let changed = false;
      try {
        const fileStat = await stat(job.previewFile);
        if (fileStat.mtimeMs > previousMtime) {
          previousMtime = fileStat.mtimeMs;
          job.previewVersion = Math.round(fileStat.mtimeMs);
          this.record(job, "job.artifact", {
            kind: "preview",
            version: job.previewVersion,
          });
          changed = true;
        }
      } catch {
        // Preview is optional until the first Trainer "show" message arrives.
      }
      if (job.evaluation?.enabled) {
        try {
          const result = await this.trainingEvaluationManager.listSnapshots(
            job.evaluation.modelKey,
          );
          for (const snapshot of [...result.snapshots].reverse()) {
            if (job.evaluationSnapshotIds.has(snapshot.snapshotId)) continue;
            job.evaluationSnapshotIds.add(snapshot.snapshotId);
            job.latestEvaluationSnapshotId = snapshot.snapshotId;
            this.record(job, "job.artifact", {
              kind: "training-evaluation",
              ...snapshot,
            });
            changed = true;
          }
        } catch (error) {
          this.emit("warning", { message: "无法读取训练姿态评测快照", error });
        }
      }
      try {
        if (changed) await this.persist(job);
      } catch (error) {
        this.emit("warning", { message: "无法保存训练产物状态", error });
      } finally {
        job.artifactPollPending = false;
      }
    }, 1500);
    job.previewTimer.unref?.();
  }

  async retry(jobId, options = {}) {
    const previous = this.getInternal(jobId);
    if (ACTIVE_STATES.has(previous.state)) {
      throw new JobError("运行中的任务不能重试", "JOB_STILL_RUNNING", 409);
    }
    return this.start(previous.commandId, {
      launchMode: previous.launchMode,
      parameters: previous.parameters,
      cols: options.cols,
      rows: options.rows,
    });
  }

  record(job, type, payload) {
    const event = {
      jobId: job.id,
      sequence: ++job.sequence,
      timestamp: this.now().toISOString(),
      type,
      payload,
    };
    job.events.push(event);
    if (job.events.length > MAX_EVENTS_IN_MEMORY) {
      job.events.splice(0, job.events.length - MAX_EVENTS_IN_MEMORY);
    }
    const line = `${JSON.stringify(event)}\n`;
    const lineBytes = Buffer.byteLength(line);
    job.writeChain = job.writeChain
      .then(async () => {
        if (
          (job.currentEventBytes ?? 0) > 0
          && (job.currentEventBytes ?? 0) + lineBytes > this.eventSegmentBytes
        ) {
          job.eventSegmentIndex = (job.eventSegmentIndex ?? 0) + 1;
          await rename(job.eventsFile, eventSegmentPath(job, job.eventSegmentIndex));
          job.currentEventBytes = 0;
        }
        await appendFile(job.eventsFile, line, "utf8");
        job.currentEventBytes = (job.currentEventBytes ?? 0) + lineBytes;
      })
      .catch((error) => {
        job.eventWriteFailed = true;
        this.emit("warning", { message: "任务日志写入失败", error, jobId: job.id });
      });
    this.emit("event", event);
    return event;
  }

  enqueueMetadataWrite(job) {
    const operation = job.metadataWriteChain.then(
      () => this.metadataWriter(job.metadataFile, metadataFromJob(job)),
    );
    job.metadataWriteChain = operation.catch((error) => {
      this.emit("warning", { message: "任务元数据写入失败", error, jobId: job.id });
    });
    return operation;
  }

  async persist(job, { force = false } = {}) {
    if (force) {
      if (job.metadataTimer) clearTimeout(job.metadataTimer);
      job.metadataTimer = null;
      const scheduledResolve = job.metadataScheduledResolve;
      const scheduledReject = job.metadataScheduledReject;
      job.metadataScheduledPromise = null;
      job.metadataScheduledResolve = null;
      job.metadataScheduledReject = null;
      const operation = this.enqueueMetadataWrite(job);
      if (scheduledResolve) operation.then(scheduledResolve, scheduledReject);
      return operation;
    }
    if (job.metadataScheduledPromise) return job.metadataScheduledPromise;
    job.metadataScheduledPromise = new Promise((resolve, reject) => {
      job.metadataScheduledResolve = resolve;
      job.metadataScheduledReject = reject;
    });
    const scheduled = job.metadataScheduledPromise;
    job.metadataTimer = setTimeout(() => {
      const resolve = job.metadataScheduledResolve;
      const reject = job.metadataScheduledReject;
      job.metadataTimer = null;
      job.metadataScheduledPromise = null;
      job.metadataScheduledResolve = null;
      job.metadataScheduledReject = null;
      this.enqueueMetadataWrite(job).then(resolve, reject);
    }, this.metadataFlushMs);
    return scheduled;
  }

  async flushJob(job) {
    const metadataWrite = this.persist(job, { force: true });
    const eventWrites = job.writeChain;
    await Promise.all([eventWrites, metadataWrite, job.metadataWriteChain]);
  }
}
