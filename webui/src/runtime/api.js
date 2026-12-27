import { activeOperationStates as ACTIVE_OPERATION_STATES, isOperationRecord } from "../../shared/task-states.mjs";
import { withRequestDeadline } from "./request-deadline.js";

// Never replace the scope of a live document. Polling a restarted service
// must not silently give a stale dialog permission to write to that service.
let pageScope;
function scopeHeaders() {
  return pageScope ? { "X-DFL-Project":pageScope.projectId, "X-DFL-Instance":pageScope.instanceId } : {};
}
async function health({ checkSwitch = false, ...options } = {}) {
  const data = await request("/api/health",options);
  if (!checkSwitch && !options.signal?.aborted) {
    if (pageScope && (pageScope.instanceId !== data.instanceId || pageScope.projectId !== data.project?.id))
      throw Object.assign(new Error("项目或服务已变化，请保留草稿并刷新页面核对"), { code:"PROJECT_CHANGED" });
    if (data.instanceId && data.project?.id) pageScope ??= { projectId:data.project.id, instanceId:data.instanceId };
  }
  return data;
}

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(path, {
      credentials: "same-origin",
      ...options,
      headers: {
        ...(options.body ? { "Content-Type": "application/json" } : {}),
        ...options.headers,
        ...(path === "/api/health" ? {} : scopeHeaders()),
      },
    });
  } catch (cause) {
    if (cause?.name === "AbortError") throw cause;
    const error = new Error("无法连接本地服务，请确认服务在线后重试");
    error.code = "RUNTIME_UNREACHABLE";
    error.retryable = true;
    error.cause = cause;
    throw error;
  }
  const payload = await response.json().catch(() => ({
    ok: false,
    error: { message: `本地服务返回了无法解析的响应（HTTP ${response.status}）` },
  }));
  if (!response.ok || payload.ok === false) {
    const error = new Error(payload.error?.message ?? `请求失败（HTTP ${response.status}）`);
    error.code = payload.error?.code ?? "REQUEST_FAILED";
    error.details = payload.error?.details;
    error.status = response.status;
    error.retryable = response.status === 408
      || response.status === 425
      || response.status === 429
      || response.status >= 500;
    throw error;
  }
  return payload.data;
}

function checkedOperation(record, expectedId) {
  if (!isOperationRecord(record) || (expectedId !== undefined && record.id !== expectedId)) {
    throw Object.assign(new Error("后台操作编号或状态不匹配，请重新检查进度"), { code: "INVALID_OPERATION" });
  }
  return record;
}

function abortError() {
  if (typeof DOMException === "function") {
    return new DOMException("后台操作轮询已取消", "AbortError");
  }
  const error = new Error("后台操作轮询已取消");
  error.name = "AbortError";
  error.code = "ABORT_ERR";
  return error;
}

function throwIfAborted(signal) {
  if (signal?.aborted) throw signal.reason?.name === "AbortError" ? signal.reason : abortError();
}

function wait(milliseconds, { signal } = {}) {
  throwIfAborted(signal);
  return new Promise((resolve, reject) => {
    const finish = () => {
      signal?.removeEventListener("abort", cancel);
      resolve();
    };
    const cancel = () => {
      globalThis.clearTimeout(timer);
      signal?.removeEventListener("abort", cancel);
      reject(signal.reason?.name === "AbortError" ? signal.reason : abortError());
    };
    const timer = globalThis.setTimeout(finish, milliseconds);
    signal?.addEventListener("abort", cancel, { once: true });
  });
}

function boundedInterval(value, fallback, { minimum = 100, maximum = 30_000 } = {}) {
  const parsed = Number(value);
  return Math.max(minimum, Math.min(maximum, Number.isFinite(parsed) ? parsed : fallback));
}

// Briefly check for confirmed exit after cancellation. A slow shutdown or
// connection failure must fall back to the usual interval and retry policy.
function cancellationDelay(polls, normalDelay) {
  // Include the common half-second Windows launcher shutdown, then back off.
  return polls > 0 && polls <= 8 ? Math.min(normalDelay, 100) : normalDelay;
}

function notifyProgress(callback, operation, previousFingerprint) {
  const fingerprint = JSON.stringify(operation);
  if (fingerprint === previousFingerprint) return previousFingerprint;
  try {
    callback?.(operation);
  } catch {
    // Progress presentation must not abandon a server-side operation.
  }
  return fingerprint;
}

function operationError(operation) {
  const error = new Error(
    operation?.error?.message
      ?? (operation?.status === "cancelled" ? "操作已取消" : "后台操作未完成"),
  );
  error.code = operation?.error?.code
    ?? (operation?.status === "cancelled" ? "OPERATION_CANCELLED" : "OPERATION_INCOMPLETE");
  error.operation = operation;
  return error;
}

function observationLost(error, operation) {
  return Object.assign(new Error("操作结果尚未确认，请检查后台进度后再重试。"), {
    code: "OPERATION_OBSERVATION_LOST", operation, cause: error,
  });
}

async function followOperation(operation, {
  onProgress, pollIntervalMs = 350, maxPollIntervalMs = 5_000,
  maxConsecutiveErrors = 5, signal, requestTimeoutMs = 10_000,
} = {}) {
  const baseInterval = boundedInterval(pollIntervalMs, 350, { maximum: 5_000 });
  const maximumInterval = boundedInterval(maxPollIntervalMs, 5_000, { minimum: baseInterval, maximum: 30_000 });
  const retryLimit = Math.max(0, Math.min(20, Number.isFinite(Number(maxConsecutiveErrors))
    ? Math.floor(Number(maxConsecutiveErrors)) : 5));
  let progressFingerprint = notifyProgress(onProgress, operation, null);
  let consecutiveErrors = 0;
  let cancellingPolls = 0;
  while (ACTIVE_OPERATION_STATES.has(operation.status)) {
    cancellingPolls = operation.status === "cancelling" ? cancellingPolls + 1 : 0;
    const delay = consecutiveErrors
      ? Math.min(maximumInterval, baseInterval * 2 ** Math.min(consecutiveErrors, 6))
      : cancellationDelay(cancellingPolls, baseInterval);
    await wait(delay, { signal });
    try {
      const next = await withRequestDeadline(activeSignal => request(`/api/operations/${encodeURIComponent(operation.id)}`, { signal: activeSignal }), { signal, timeoutMs: requestTimeoutMs });
      operation = checkedOperation(next, operation.id);
      consecutiveErrors = 0;
      progressFingerprint = notifyProgress(onProgress, operation, progressFingerprint);
    } catch (error) {
      throwIfAborted(signal);
      if (error?.name === "AbortError") throw error;
      consecutiveErrors += 1;
      if (!error?.retryable || consecutiveErrors > retryLimit) throw observationLost(error, operation);
    }
  }
  if (operation.status !== "succeeded") throw operationError(operation);
  return operation.result;
}

// The monitor can poll less often when idle. A submission (including an
// uncertain response) wakes it immediately with a read, never another POST.
const operationMonitors = new Set();

function wakeOperationMonitors() {
  for (const wake of operationMonitors) {
    try { wake(); } catch { /* A monitor cannot change the outcome of the submission. */ }
  }
}

function desk(route, body, { signal } = {}) {
  const response = request("/api/desk/" + route, body ? { method: "POST", body: JSON.stringify(body), signal } : { signal });
  const background = body && (route === "check" || route === "preserve" ||
    (route === "workflow" && body.action === "confirm-cleaning" && body.background === true));
  return background ? response.finally(wakeOperationMonitors) : response;
}

async function runOperation(kind, side, parameters = {}, options = {}) {
  const { signal, requestTimeoutMs = 10_000 } = options;
  throwIfAborted(signal);
  let operation;
  try {
    operation = await withRequestDeadline(activeSignal => request("/api/operations", {
      method: "POST", body: JSON.stringify({ kind, side, parameters }), signal: activeSignal,
    }), { signal, timeoutMs: requestTimeoutMs });
    checkedOperation(operation);
  } catch (error) {
    throwIfAborted(signal);
    if (error.status >= 400 && error.status < 500 && ![408, 425].includes(error.status)) throw error;
    throw Object.assign(new Error("后台操作提交结果未确认，请先检查后台进度。"), {
      code: "OPERATION_START_UNCONFIRMED", cause: error,
    });
  } finally {
    wakeOperationMonitors();
  }
  return followOperation(operation, options);
}

async function resumeOperation(id, options = {}) {
  const { signal, requestTimeoutMs = 10_000 } = options;
  throwIfAborted(signal);
  let operation;
  try {
    const query = options.waitForDelivery ? "?waitForDelivery=1" : "";
    operation = await withRequestDeadline(activeSignal =>
      request(`/api/operations/${encodeURIComponent(id)}${query}`, { signal: activeSignal }), { signal, timeoutMs: requestTimeoutMs });
    checkedOperation(operation, id);
  } catch (error) {
    throwIfAborted(signal);
    throw observationLost(error, { id });
  }
  return followOperation(operation, options);
}

function operationListFingerprint(records) {
  return JSON.stringify(records);
}

export function watchOperations({
  fetchOperations = ({ signal } = {}) => request("/api/operations", { signal }),
  onUpdate,
  onError,
  onConnectionChange,
  onSettled,
  onRecords,
  tab = globalThis.document,
  requestTimeoutMs = 10_000,
  pollIntervalMs = 750,
  maxPollIntervalMs = 8_000,
  setTimer = (callback, delay) => globalThis.setTimeout(callback, delay),
  clearTimer = (timer) => globalThis.clearTimeout(timer),
} = {}) {
  const baseInterval = boundedInterval(pollIntervalMs, 750);
  const maximumInterval = boundedInterval(maxPollIntervalMs, 8_000, {
    minimum: baseInterval,
    maximum: 60_000,
  });
  let disposed = false;
  let timer = null;
  let requestController = null;
  let consecutiveErrors = 0;
  let errorReported = false;
  let previousFingerprint = null;
  let idleRounds = 0;
  let recheck = false;
  let observed = new Map();
  let cancellingPolls = 0;
  let inFlight = null;
  let connection = null;
  const notify = (callback, ...args) => { try { callback?.(...args); } catch { /* Keep monitoring. */ } };
  const setConnection = state => {
    if (state === connection) return;
    connection = state;
    notify(onConnectionChange, state);
  };

  const refresh = () => {
    if (disposed) return Promise.resolve();
    if (inFlight) return inFlight;
    if (timer != null) { clearTimer(timer); timer = null; }
    requestController = new AbortController();
    const controller = requestController;
    const pending = (async () => {
      try {
        const records = await withRequestDeadline(signal => fetchOperations({ signal }), { signal: controller.signal, timeoutMs: requestTimeoutMs });
        if (disposed) return;
        if (!Array.isArray(records) || records.some(item => !isOperationRecord(item))
          || new Set(records.map(item => item.id)).size !== records.length) {
          const error = new Error("后台操作列表格式无效");
          error.code = "INVALID_OPERATION_LIST";
          throw error;
        }
        const activeRecords = records.filter((item) => ACTIVE_OPERATION_STATES.has(item?.status));
        notify(onRecords, records);
        const byId = new Map(records.map(item => [item.id, item]));
        for (const [id, previous] of observed) {
          const current = byId.get(id);
          if (!current || !ACTIVE_OPERATION_STATES.has(current.status)) {
            notify(onSettled, current ?? { ...previous, status: "unknown" });
          }
        }
        observed = new Map(activeRecords.map(item => [item.id, item]));
        idleRounds = observed.size ? 0 : Math.min(idleRounds + 1, 3);
        cancellingPolls = activeRecords.some(item => item.status === "cancelling") ? cancellingPolls + 1 : 0;
        const fingerprint = operationListFingerprint(activeRecords);
        if (fingerprint !== previousFingerprint) {
          previousFingerprint = fingerprint;
          try {
            onUpdate?.(activeRecords);
          } catch {
            // A presentation callback must not stop monitoring.
          }
        }
        consecutiveErrors = 0;
        errorReported = false;
        setConnection("online");
      } catch (error) {
        if (disposed || error?.name === "AbortError") return;
        consecutiveErrors += 1;
        setConnection("reconnecting");
        if (!errorReported) {
          errorReported = true;
          try {
            onError?.(error);
          } catch {
            // Error presentation is isolated from the monitor lifecycle.
          }
        }
      } finally {
        requestController = null;
        if (!disposed) {
          let delay = cancellationDelay(cancellingPolls, baseInterval);
          if (consecutiveErrors) delay = Math.min(maximumInterval, baseInterval * 2 ** Math.min(consecutiveErrors - 1, 6));
          else if (idleRounds) delay = tab?.hidden ? maximumInterval : Math.min(maximumInterval, baseInterval * 2 ** (idleRounds - 1));
          timer = setTimer(refresh, recheck ? 0 : delay);
          recheck = false;
        }
      }
    })();
    inFlight = pending;
    void pending.finally(() => { if (inFlight === pending) inFlight = null; });
    return pending;
  };

  const wake = () => {
    idleRounds = 0;
    if (inFlight) recheck = true;
    else void refresh();
  };
  const visibility = () => {
    if (!tab.hidden) wake();
    else if (timer != null && idleRounds && !consecutiveErrors) {
      clearTimer(timer);
      timer = setTimer(refresh, maximumInterval);
    }
  };
  operationMonitors.add(wake);
  tab?.addEventListener("visibilitychange", visibility);
  void refresh();
  const dispose = () => {
    disposed = true;
    tab?.removeEventListener("visibilitychange", visibility);
    operationMonitors.delete(wake);
    requestController?.abort();
    if (timer != null) clearTimer(timer);
  };
  dispose.refresh = refresh;
  return dispose;
}

function materialHeaders({requestId, expected, archiveRevision}) {
  return {"X-Material-Request":requestId, "X-Material-Version":expected,
    ...(archiveRevision && {"X-Archive-Version":archiveRevision})};
}

async function uploadVideoWithFetch(side, file, replace, headers) {
  const query = replace ? "?replace=1" : "";
  const response = await fetch(`/api/workspace/import/${side}${query}`, {
    method: "POST",
    credentials: "same-origin",
    headers: {
      "Content-Type": file.type || "application/octet-stream",
      "X-File-Name": encodeURIComponent(file.name),
      ...headers,
      ...scopeHeaders(),
    },
    body: file,
  });
  const payload = await response.json().catch(() => ({
    ok: false,
    error: { message: `视频导入返回了无法解析的响应（HTTP ${response.status}）` },
  }));
  if (!response.ok || payload.ok === false) {
    const error = new Error(payload.error?.message ?? `视频导入失败（HTTP ${response.status}）`);
    error.code = payload.error?.code ?? "IMPORT_FAILED";
    error.status = response.status;
    error.details = payload.error?.details;
    throw error;
  }
  return payload.data;
}

async function uploadVideo(side, file, { replace = false, onProgress, ...confirmation } = {}) {
  const headers = materialHeaders(confirmation);
  if (typeof XMLHttpRequest === "undefined" || typeof onProgress !== "function") {
    return uploadVideoWithFetch(side, file, replace, headers);
  }

  const query = replace ? "?replace=1" : "";
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", `/api/workspace/import/${side}${query}`);
    request.withCredentials = true;
    request.setRequestHeader("Content-Type", file.type || "application/octet-stream");
    request.setRequestHeader("X-File-Name", encodeURIComponent(file.name));
    for (const [name,value] of Object.entries(headers)) request.setRequestHeader(name,value);
    for (const [name,value] of Object.entries(scopeHeaders())) request.setRequestHeader(name,value);
    request.upload.addEventListener("progress", (event) => {
      onProgress({
        loaded: event.loaded,
        total: event.lengthComputable ? event.total : null,
        percent: event.lengthComputable && event.total > 0
          ? (event.loaded / event.total) * 100
          : null,
      });
    });
    request.addEventListener("load", () => {
      let payload;
      try {
        payload = JSON.parse(request.responseText);
      } catch {
        payload = { ok: false, error: { message: `视频导入返回了无法解析的响应（HTTP ${request.status}）` } };
      }
      if (request.status < 200 || request.status >= 300 || payload.ok === false) {
        const error = new Error(payload.error?.message ?? `视频导入失败（HTTP ${request.status}）`);
        error.code = payload.error?.code ?? "IMPORT_FAILED";
        error.status = request.status;
        error.details = payload.error?.details;
        reject(error);
        return;
      }
      onProgress({ loaded: file.size, total: file.size, percent: 100 });
      resolve(payload.data);
    });
    request.addEventListener("error", () => reject(new Error("视频上传连接中断，请检查本地服务后重试")));
    request.addEventListener("abort", () => reject(new Error("视频上传已取消")));
    request.send(file);
  });
}

// Keep only opaque request IDs across reloads. An image request and a local
// job have independent receipts, even when they belong to the same project.
function submissionSlot(prefix) {
  let outstanding = null;
  const key = () => prefix + pageScope?.projectId;
  const pending = () => {
    if (outstanding || !pageScope) return outstanding;
    try { return sessionStorage.getItem(key()); } catch { return null; }
  };
  return {
    pending,
    remember(id) {
      outstanding = id;
      if (pageScope) {
        try { sessionStorage.setItem(key(), id); } catch { /* in-memory only */ }
      }
    },
    clear(id) {
      if (pending() !== id) return;
      outstanding = null;
      try { sessionStorage.removeItem(key()); } catch { /* in-memory only */ }
    },
  };
}
const { pending: pendingSubmission, clear: clearSubmission, remember: rememberSubmission } = submissionSlot("dfl.submission.");
export const imageSubmission = submissionSlot("dfl.imageSubmission.");
function unknownSubmission(id) {
  return Object.assign(new Error("任务提交结果待核对，请按原编号查询，勿重复启动"), {
    code:"SUBMISSION_UNKNOWN", requestId:id,
  });
}
async function checkSubmission(id) {
  const row = await withRequestDeadline(signal => request("/api/job-submissions/" + encodeURIComponent(id), { signal }));
  if (!row || row.requestId !== id || row.projectId !== pageScope?.projectId ||
      ((row.status === "accepted" || row.job) && (!row.job?.id || row.job.id !== row.jobId || row.job.submissionId !== id)))
    throw unknownSubmission(id);
  return row;
}
async function submitJob(path, body) {
  const prior = pendingSubmission();
  if (prior) throw unknownSubmission(prior);
  const requestId = crypto.randomUUID();
  rememberSubmission(requestId);
  try {
    const job = await withRequestDeadline(signal => request(path, {
      method:"POST", signal, body:JSON.stringify({ ...body, requestId }),
    }), { timeoutMs:60_000 });
    if (job?.submissionId !== requestId || !job.id) throw unknownSubmission(requestId);
    clearSubmission(requestId);
    return job;
  } catch (error) {
    if (error.status >= 400 && error.status < 500 && ![408,425].includes(error.status)
      && error.code !== "SUBMISSION_UNKNOWN" && error.code !== "REQUEST_FAILED") {
      clearSubmission(requestId);
      throw error;
    }
    // A timeout or broken response is not a rejection. Only read the receipt.
    const row = await checkSubmission(requestId).catch(() => null);
    if (row?.status === "accepted" || row?.status === "rejected") {
      clearSubmission(requestId);
      if (row.job) return row.job;
      throw Object.assign(new Error(row.error.message), { code:row.error.code });
    }
    throw unknownSubmission(requestId);
  }
}

export const runtimeApi = {
  desk,
  verifyTaeWeights: (path, options = {}) => request("/api/tools/tae-weights/verify", {
    ...options, method: "POST", body: JSON.stringify({ path }),
  }),
  imageServiceSettings: (options = {}) => request("/api/image-service/settings", options),
  saveImageServiceSettings: (data, options = {}) => request("/api/image-service/settings", {
    ...options, method: "PUT", body: JSON.stringify(data),
  }),
  stageImageInput: (file, options = {}) => request(`/api/image-service/inputs?name=${encodeURIComponent(file.name)}`, {
    ...options, method: "POST", body: file, headers: { "Content-Type": "application/octet-stream", ...options.headers },
  }),
  stageAlignedImageInput: (side, name, options = {}) => request("/api/image-service/inputs/aligned", {
    ...options, method: "POST", body: JSON.stringify({ side, name }),
  }),
  imageServiceTasks: (options = {}) => request("/api/image-service/tasks", options),
  imageServiceTask: (id, options = {}) => request(`/api/image-service/tasks/${encodeURIComponent(id)}`, options),
  createImageServiceTask: (body, options = {}) => request("/api/image-service/tasks", {
    ...options, method: "POST", body: JSON.stringify(body),
  }),
  checkImageServiceTask: (id, options = {}) => request(`/api/image-service/tasks/${encodeURIComponent(id)}/check`, {
    ...options, method: "POST",
  }),
  imageInputUrl: id => `/api/image-service/inputs/${encodeURIComponent(id)}`,
  imageResultUrl: (id, index, { download = false } = {}) => `/api/image-service/tasks/${encodeURIComponent(id)}/results/${index}${download ? "?download=1" : ""}`,
  health,
  telemetry: (options = {}) => request("/api/telemetry", options),
  commands: (options = {}) => request("/api/commands", options),
  workspace: () => request("/api/workspace"),
  modelBackups: (name, { family, ...options } = {}) => request(
    `/api/models/${encodeURIComponent(name)}/backups` + (family ? "?family=" + encodeURIComponent(family) : ""), options),
  recoverModelSave: (name, journal) => request(
    `/api/models/${encodeURIComponent(name)}/recover-save`,
    { method: "POST", body: JSON.stringify({ journal }) },
  ),
  retainEvaluation: (name, snapshotId) => request(
    `/api/models/${encodeURIComponent(name)}/backups/retain-evaluation`,
    { method: "POST", body: JSON.stringify({ snapshotId }) },
  ),
  restoreModelBackup: (name, backupId, { family, ...options } = {}) => request(
    `/api/models/${encodeURIComponent(name)}/backups/restore`,
    { ...options, method: "POST", body: JSON.stringify({ backupId, family }) },
  ),
  revealWorkspace: () => request("/api/workspace/reveal", { method: "POST" }),
  previewRole: (side,targetSide) => request(`/api/tools/assets/${side}/roles/preview`,{method:"POST",body:JSON.stringify({targetSide})}),
  assignRole: (side, data) => request(`/api/tools/assets/${side}/roles/assign`,{method:"POST",body:JSON.stringify(data)}),
  roleAssignments: () => request("/api/roles/assignments"),
  reviewProgress: (scope,change) => withRequestDeadline(signal => request("/api/review-progress",
    {method:"POST",signal,body:JSON.stringify({scope,change})}),{timeoutMs:30_000}),
  previewRoleRestore: token => request(`/api/roles/assignments/${encodeURIComponent(token)}/restore`),
  restoreRoleAssignment: (token,restoreRevision) => request(`/api/roles/assignments/${encodeURIComponent(token)}/restore`,
    {method:"POST",body:JSON.stringify({restoreRevision})}),
  storage: (requiredBytes = 0) => request(
    `/api/system/storage?requiredBytes=${encodeURIComponent(requiredBytes)}`,
  ),
  diagnostics: () => request("/api/system/diagnostics"),
  checkToolchain: () => withRequestDeadline(signal => request("/api/system/toolchain", {
    method: "POST", body: "{}", signal,
  }), { timeoutMs: 30000 }),
  release: (options = {}) => request("/api/system/release", options),
  prepareFeedback: ({ failureStep = "unknown" } = {}, options = {}) => request("/api/system/feedback", {
    ...options, method: "POST", body: JSON.stringify({ failureStep }),
  }),
  saveImageResultCopy: (id, index, { name } = {}, options = {}) => request(`/api/image-service/tasks/${encodeURIComponent(id)}/results/${index}/save-as`, {
    ...options, method: "POST", body: JSON.stringify({ name }),
  }),
  imageExportUrl: id => `/api/image-service/exports/${encodeURIComponent(id)}`,
  operations: (options = {}) => request("/api/operations", options),
  operation: (id, options = {}) => request(`/api/operations/${encodeURIComponent(id)}`, options),
  startOperation: (kind, side, parameters = {}, options = {}) => request("/api/operations", {
    ...options,
    method: "POST",
    body: JSON.stringify({ kind, side, parameters }),
  }),
  runOperation,
  restorationInputs: (side, { offset = 0, limit = 500 } = {}) => request(`/api/restoration/inputs?side=${encodeURIComponent(side)}&offset=${offset}&limit=${limit}`),
  restorationTasks: () => request("/api/restoration/tasks"),
  createRestoration: payload => request("/api/restoration/tasks", { method: "POST", body: JSON.stringify(payload) }),
  restorationTask: taskId => request(`/api/restoration/tasks/${encodeURIComponent(taskId)}`),
  cancelRestoration: taskId => request(`/api/restoration/tasks/${encodeURIComponent(taskId)}/cancel`, { method: "POST" }),
  maskAssistDrafts: side => request(`/api/mask-assist/${encodeURIComponent(side)}/drafts`),
  maskAssistDraft: (side, id) => request(`/api/mask-assist/${encodeURIComponent(side)}/drafts/${encodeURIComponent(id)}`),
  createMaskAssist: (side, names, options = {}) => runOperation("mask-assist", side, { names }, options),
  publishMaskAssist: (side, draftId, options = {}) => runOperation("mask-publish", side, { draftId, reviewed: true }, options),
  bestFacesetPlans: side => request(`/api/best-facesets/${encodeURIComponent(side)}/plans`),
  mergePreview: id => request(`/api/tools/merge-preview/${encodeURIComponent(id)}`),
  bestFacesetStatus: () => request("/api/best-facesets/status"),
  bestFacesetDraft: (side, { projectKey } = {}) => request(`/api/best-facesets/${encodeURIComponent(side)}/draft${projectKey ? `?projectKey=${encodeURIComponent(projectKey)}` : ""}`),
  saveBestFacesetDraft: (side, payload) => request(`/api/best-facesets/${encodeURIComponent(side)}/draft`, { method: "POST", body: JSON.stringify(payload) }),
  trainingInputs: ({ projectKey, ...options } = {}) => request(`/api/training-inputs${projectKey ? `?projectKey=${encodeURIComponent(projectKey)}` : ""}`, options),
  saveTrainingInput: payload => request("/api/training-inputs", { method: "POST", body: JSON.stringify(payload) }),
  bestFacesetPlan: (side, id, { offset = 0, limit = 120, status } = {}) => request(`/api/best-facesets/${encodeURIComponent(side)}/plans/${encodeURIComponent(id)}?offset=${offset}&limit=${limit}${status ? `&status=${encodeURIComponent(status)}` : ""}`),
  createBestFaceset: (side, parameters, options = {}) => runOperation("best-faceset-init", side, parameters, options),
  analyzeBestFaceset: (side, planId, parameters, options = {}) => runOperation("best-faceset-analyze", side, { ...parameters, planId }, options),
  selectBestFaceset: (side, planId, identityReferences, options = {}) => runOperation("best-faceset-select", side, { planId, identityReferences }, options),
  publishBestFaceset: (side, planId, dryRun, options = {}) => runOperation("best-faceset-publish", side,
    { planId, dryRun, expectedReferences: options.expectedReferences, expectedRevision: options.expectedRevision }, options),
  recoverBestFaceset: (side, planId, dryRun, options = {}) => runOperation("best-faceset-recover", side, { planId, dryRun }, options),
  watchOperations,
  resumeOperation,
  cancelOperation: (id, options = {}) => request(`/api/operations/${encodeURIComponent(id)}/cancel`, {
    ...options,
    method: "POST",
  }),
  materialArchives: (side, options = {}) => request(
    `/api/workspace/material-archives/${encodeURIComponent(side)}`,
    options,
  ),
  materialReceipt: id => request("/api/workspace/material-receipts/" + encodeURIComponent(id)),
  restoreMaterialArchive: (side, token, confirmation) => request(
    `/api/workspace/material-archives/${encodeURIComponent(side)}/${encodeURIComponent(token)}/restore`,
    { headers:materialHeaders(confirmation), method:"POST" },
  ),
  projects: (options = {}) => request("/api/projects", options),
  createProject: (payload, options = {}) => request("/api/projects", {
    ...options,
    method: "POST",
    body: JSON.stringify(payload),
  }),
  associateProject: (payload, options = {}) => request("/api/projects/associate", {
    ...options, method: "POST", body: JSON.stringify(payload),
  }),
  repairProject: (id, payload, options = {}) => request(`/api/projects/${encodeURIComponent(id)}/repair`, {
    ...options, method: "POST", body: JSON.stringify(payload),
  }),
  activateProject: (id, options = {}) => request(`/api/projects/${encodeURIComponent(id)}/activate`, {
    ...options,
    method: "POST",
  }),
  alignedAssets: (side, { offset = 0, limit = 60, first, generation, locate, warm, signal } = {}) => {
    const query = new URLSearchParams({offset, limit});
    if (locate) query.set("locate", locate);
    if (first) query.set("first", "1");
    if (warm) query.set("warm", "1");
    if (generation) query.set("generation", generation);
    return request("/api/assets/" + side + "/aligned?" + query, {signal});
  },
  alignedPoseAtlas: (side, options = {}) => runOperation("pose-atlas", side, {}, options),
  trainingEvaluationManifests: (modelKey) => request(
    `/api/training-evaluations/${encodeURIComponent(modelKey)}/manifests`,
  ),
  trainingEvaluationSnapshots: (modelKey) => request(
    `/api/training-evaluations/${encodeURIComponent(modelKey)}/snapshots`,
  ),
  trainingEvaluationSnapshot: (modelKey, snapshotId) => request(
    `/api/training-evaluations/${encodeURIComponent(modelKey)}`
      + `/snapshots/${encodeURIComponent(snapshotId)}`,
  ),
  alignedAudit: (side, {
    refresh = false, offset = 0, limit = 120, ...operationOptions
  } = {}) => runOperation(
    "asset-audit",
    side,
    { refresh, offset, limit },
    operationOptions,
  ),
  alignedRoles: (side, { threshold = 0.5, offset = 0, ...options } = {}) => runOperation("roles", side, { threshold, offset }, options),
  retainAlignedRoles: (side, names, fingerprint, ticket) => request(`/api/tools/assets/${side}/roles/retain`, {
    method: "POST", body: JSON.stringify({ names, fingerprint, ticket }),
  }),
  alignedSimilarity: (side, {
    refresh = false, threshold = 0.86, limit = 500, offset = 0, compareOffset = null, ...operationOptions
  } = {}) => runOperation(
    "similarity",
    side,
    { refresh, threshold, limit, offset, compareOffset },
    operationOptions,
  ),
  alignedPack: (side, { refresh = false, ...operationOptions } = {}) => runOperation(
    "pack",
    side,
    { refresh },
    operationOptions,
  ),
  extractionCoverage: (side, {
    refresh = false, offset = 0, limit = 120, ...operationOptions
  } = {}) => runOperation(
    "coverage",
    side,
    { refresh, offset, limit },
    operationOptions,
  ),
  mergeReview: ({ offset = 0, limit = 120 } = {}) => request(
    `/api/tools/merge-review?browse=1&offset=${offset}&limit=${limit}`,
  ),
  exportPreflight: () => request("/api/tools/export-preflight"),
  alignedAnnotation: (side, name, { signal } = {}) => request(
    `/api/assets/${side}/aligned/${encodeURIComponent(name)}/annotation`, { signal },
  ),
  saveAlignedAnnotation: async (side, name, polygons, revision) => {
    const url = `/api/assets/${side}/aligned/${encodeURIComponent(name)}/annotation`;
    const requestId = crypto.randomUUID();
    try {
      return await withRequestDeadline(signal => request(url, {
        method: "PUT", signal, body: JSON.stringify({ polygons, revision, requestId }),
      }), { timeoutMs: 60_000 });
    } catch (error) {
      if (error.status >= 400 && error.status < 500) throw error;
      // Only read the matching receipt. A dropped response must never replay a write.
      try {
        return await withRequestDeadline(signal => request(url + "?receipt=" + requestId, { signal }),
          { timeoutMs: 10_000 });
      } catch {
        throw new Error("无法确认标注保存结果，请先核对原图。草稿已保留，不会自动重发。");
      }
    }
  },
  previewAlignedRepair: (side, name, landmarks, revision, sourceRevision) => request(
    `/api/assets/${side}/aligned/${encodeURIComponent(name)}/alignment-preview`,
    { method: "POST", body: JSON.stringify({ landmarks, revision, sourceRevision }) },
  ),
  applyAlignedRepair: (side, name, landmarks, { revision, sourceRevision }) => request(
    `/api/assets/${side}/aligned/${encodeURIComponent(name)}/alignment-apply`,
    { method: "POST", body: JSON.stringify({ landmarks, revision, sourceRevision }) },
  ),
  alignedRepairBackups: (side) => request(`/api/assets/${side}/alignment-backups`),
  pendingReview: () => withRequestDeadline(signal => request("/api/pending-review", { signal }), { timeoutMs:30_000 }),
  resolveEdit: ({ side, id, status, kind, reviewId }) => withRequestDeadline(signal => request("/api/edit-recovery", {
    method:"POST", signal, body:JSON.stringify({ side, id, status, ...(["restore","quarantine"].includes(kind) && {kind,reviewId}), confirm:true }),
  }), { timeoutMs:30_000 }),
  mediaRecovery: projectId => request(`/api/media-recovery?projectId=${encodeURIComponent(projectId)}`),
  previewMediaRecovery: body => request("/api/media-recovery/preview", { method:"POST", body:JSON.stringify(body) }),
  restoreMediaRecovery: body => request("/api/media-recovery/restore", { method:"POST", body:JSON.stringify(body) }),
  previewRepairRestore: (side, token, name, undo = false) => request(
    `/api/assets/${side}/alignment-backups/${encodeURIComponent(token)}/${encodeURIComponent(name)}/restore?undo=${undo ? 1 : 0}`,
  ),
  restoreAlignedRepair: (side, token, name, reviewed) => request(
    `/api/assets/${side}/alignment-backups/${encodeURIComponent(token)}/${encodeURIComponent(name)}/restore`,
    { method: "POST", body: JSON.stringify(reviewed) },
  ),
  quarantineAligned: (side, name, { signal, revision } = {}) => request(
    `/api/assets/${side}/aligned/${encodeURIComponent(name)}/quarantine`,
    { method: "POST", signal, body: JSON.stringify({ revision }) },
  ),
  quarantineAlignedBatch: (side, names, review, { signal, requestTimeoutMs = 30_000 } = {}) => withRequestDeadline(activeSignal => request(
    `/api/assets/${side}/aligned/quarantine-batch`,
    { method: "POST", body: JSON.stringify({ names, ...(review ? { review } : {}) }), signal: activeSignal },
  ), { signal, timeoutMs: requestTimeoutMs }),
  similarityReviewState: (side, { signal, requestTimeoutMs = 10_000 } = {}) => withRequestDeadline(activeSignal => request(
    `/api/assets/${side}/similarity-review-state`, { signal: activeSignal },
  ), { signal, timeoutMs: requestTimeoutMs }),
  alignedQuarantine: (side, { offset = 0, limit = 60, signal } = {}) => request(
    `/api/assets/${side}/quarantine?offset=${offset}&limit=${limit}`, {signal},
  ),
  quarantinedAnnotation: (side, token, name, { signal } = {}) => request(
    `/api/assets/${side}/quarantine/${encodeURIComponent(token)}`
      + `/${encodeURIComponent(name)}/annotation`, { signal },
  ),
  previewAlignedRestore: (side, token, name, { signal, revision } = {}) => request(
    `/api/assets/${side}/quarantine/${encodeURIComponent(token)}/${encodeURIComponent(name)}/restore?revision=${encodeURIComponent(revision)}`,
    { signal },
  ),
  restoreAligned: (side, token, name, { signal, revision, previewRevision, confirmImport } = {}) => request(
    `/api/assets/${side}/quarantine/${encodeURIComponent(token)}/${encodeURIComponent(name)}/restore`,
    { method: "POST", signal, body:JSON.stringify({revision,previewRevision,confirmImport}) },
  ),
  importVideo: uploadVideo,
  videoTimeline: (side) => request(`/api/tools/video/${side}/timeline`),
  detectVideoScenes: (side, parameters, options = {}) => runOperation(
    "detect-scenes",
    side,
    typeof parameters === "number" ? { threshold: parameters } : parameters,
    options,
  ),
  checkVideoRecovery: ({group,side,id}) => request(`/api/video-recovery/${group}/${side}/${encodeURIComponent(id)}`),
  resolveVideoRecovery: ({group,side,id},action) => request(`/api/video-recovery/${group}/${side}/${encodeURIComponent(id)}`,
    {method:"POST",body:JSON.stringify({action})}),
  frameReceipt: (side,id) => request(`/api/video-recovery/frames/${side}/${encodeURIComponent(id)}?receipt=1`),
  saveVideoSegments: (side, segments, {sourceSha256,segmentVersion}) => request(`/api/tools/video/${side}/segments`, {
    method: "PUT",
    body: JSON.stringify({ segments,sourceSha256,segmentVersion }),
  }),
  extractVideoSegments: (side, segments, fps, {sourceSha256,segmentVersion},requestId) => request(
    `/api/tools/video/${side}/extract-segments`,
    { method: "POST", body: JSON.stringify({ segments, fps, sourceSha256,segmentVersion,requestId }) },
  ),
  frameArchives: (side) => request(`/api/tools/video/${side}/frame-archives`),
  restoreFrameArchive: (side, token, requestId) => request(
    `/api/tools/video/${side}/frame-archives/${encodeURIComponent(token)}/restore`,
    { method: "POST", body:JSON.stringify({requestId}) },
  ),
  previewJobArchive: () => request("/api/jobs/archive-completed"),
  archiveCompletedJobs: ({jobIds,version}) => request("/api/jobs/archive-completed", {
    method:"POST", body:JSON.stringify({jobIds,version}),
  }),
  preflight: (commandId, options = {}) => request(
    `/api/commands/${encodeURIComponent(commandId)}/preflight`,
    {
      method: "POST",
      body: JSON.stringify(options),
    },
  ),
  jobs: async (options = {}) => {
    const page = await request("/api/jobs", options);
    if (page?.pathTemplate) {
      const { directoryPrefix, eventsSuffix, previewSuffix } = page.pathTemplate;
      for (const job of page.jobs) {
        if (job.paths !== null) continue;
        const jobDirectory = directoryPrefix + job.id;
        job.paths = { jobDirectory, events: jobDirectory + eventsSuffix, preview: jobDirectory + previewSuffix };
      }
    }
    return page;
  },
  events: (jobId, after = 0, options = {}) => request(`/api/jobs/${encodeURIComponent(jobId)}/events?after=${after}`, options),
  pendingSubmission, clearSubmission, checkSubmission,
  start: (commandId, options = {}) => submitJob("/api/jobs", { commandId, ...options }),
  input: (jobId, input, { promptId, requestId, answer } = {}) => request(`/api/jobs/${encodeURIComponent(jobId)}/input`, {
    method: "POST",
    body: JSON.stringify({ input, promptId, requestId, answer }),
  }),
  control: (jobId, operation, stopRetryId) => request(`/api/jobs/${encodeURIComponent(jobId)}/control`, {
    method: "POST",
    body: JSON.stringify({ operation, stopRetryId }),
  }),
  retry: jobId => submitJob(`/api/jobs/${encodeURIComponent(jobId)}/retry`, {}),
};

export function runtimeWebSocketUrl(jobId, after = 0) {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const query = new URLSearchParams({ jobId, after: String(after), ...pageScope });
  return `${protocol}//${window.location.host}/ws?${query}`;
}
