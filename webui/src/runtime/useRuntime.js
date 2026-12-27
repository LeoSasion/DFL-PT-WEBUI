import { inputChannel } from "./terminal-input.js";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createTerminalEventStore } from "./terminal-event-store.js";
import { runtimeApi, runtimeWebSocketUrl } from "./api.js";
import { withRequestDeadline } from "./request-deadline.js";
import { activeJobStates } from "../domain/job-presentation.js";

const JOB_VIEW_EVENTS = new Set(["job.state", "job.metric", "job.progress", "terminal.prompt", "job.artifact", "job.finished"]);

export function mergeJobs(current, incoming) {
  const byId = new Map(current.map((job) => [job.id, job]));
  for (const job of incoming) {
    const existing = byId.get(job.id);
    if (
      existing
      && Number.isFinite(existing.sequence)
      && Number.isFinite(job.sequence)
      && existing.sequence > job.sequence
    ) continue;
    byId.set(job.id, { ...existing, ...job });
  }
  const merged = [...byId.values()].sort((a, b) => b.createdAt.localeCompare(a.createdAt));
  return JSON.stringify(merged) === JSON.stringify(current) ? current : merged;
}

function preserveEqualSnapshot(current, incoming) {
  return JSON.stringify(current) === JSON.stringify(incoming) ? current : incoming;
}

// A list response is authoritative for jobs known when the request began. Keep
// only newly created jobs that arrived during the request, and preserve newer
// websocket sequences for jobs that are still present in the server snapshot.
export function reconcileJobs(current, incoming, knownIds = new Set(current.map(job => job.id))) {
  const incomingIds = new Set(incoming.map(job => job.id));
  return mergeJobs(current.filter(job => incomingIds.has(job.id) || !knownIds.has(job.id)), incoming);
}

export function selectAvailableJob(jobs, selectedId) {
  return jobs.some(job => job.id === selectedId) ? selectedId
    : jobs.find(job => activeJobStates.has(job.state))?.id
      ?? jobs[0]?.id ?? null;
}

export function applyEventToJob(job, event) {
  if (job.id !== event.jobId || !event.payload || typeof event.payload !== "object") return job;
  if (
    Number.isFinite(job.sequence)
    && Number.isFinite(event.sequence)
    && event.sequence <= job.sequence
  ) return job;
  if (event.type === "job.state") return { ...job, ...event.payload, sequence: event.sequence };
  if (event.type === "job.metric") {
    return { ...job, latestMetric: event.payload, sequence: event.sequence };
  }
  if (event.type === "job.progress") {
    return { ...job, latestProgress: event.payload, sequence: event.sequence };
  }
  if (event.type === "terminal.prompt") {
    return { ...job, state: job.state === "running" ? "waiting_input" : job.state,
      latestPrompt: event.payload.prompt, promptInfo: event.payload.promptInfo ?? null, sequence: event.sequence };
  }
  if (event.type === "job.artifact") {
    if (event.payload.kind === "training-evaluation") {
      return {
        ...job,
        latestEvaluationSnapshotId: event.payload.snapshotId,
        sequence: event.sequence,
      };
    }
    return { ...job, previewVersion: event.payload.version, sequence: event.sequence };
  }
  if (event.type === "job.finished") {
    return {
      ...job,
      ...event.payload,
      endedAt: event.timestamp,
      latestPrompt: null, promptInfo: null, inputAllowed: false,
      sequence: event.sequence,
    };
  }
  return job;
}

function equalJobView(current, incoming) {
  // Both event payloads and partial snapshots overlay the existing row.
  // Compare only supplied fields. A terminal update must not stringify a
  // large, unchanged parameter or evaluation object.
  for (const key of Object.keys(incoming)) {
    if (key === "sequence" || current[key] === incoming[key]) continue;
    if (!current[key] || !incoming[key] || typeof current[key] !== "object" ||
        typeof incoming[key] !== "object" ||
        JSON.stringify(current[key]) !== JSON.stringify(incoming[key])) return false;
  }
  return true;
}

// Snapshot ordering and visible job data have different lifetimes. Retain the
// accepted snapshot watermark even when only its sequence changed, while giving
// React the same job/array references until an actual displayed field changes.
export function createJobViewStore() {
  let jobs = [];
  // Only sequence-only updates need a separate watermark. Immutable history
  // already carries its sequence and needs just one index entry per job.
  const versions = new Map();
  const positions = new Map();
  const sequenceOf = id => versions.get(id) ?? jobs[positions.get(id)]?.sequence ?? 0;
  return {
    reset() { jobs = []; versions.clear(); positions.clear(); },
    has(id) { return positions.has(id); },
    sequence: sequenceOf,
    merge(incoming, knownIds) {
      // An authoritative response can remove only jobs known at request
      // time. Track that smaller set, not every id in the expanded history.
      const missing = knownIds && new Set(knownIds);
      let updated = jobs, reorder = false;
      for (const row of incoming) {
        missing?.delete(row.id);
        const index = positions.get(row.id);
        const current = updated[index];
        const sequence = versions.get(row.id) ?? current?.sequence;
        if (Number.isFinite(sequence) && Number.isFinite(row.sequence) && sequence > row.sequence) continue;
        if (current && equalJobView(current, row)) {
          if (Number.isFinite(row.sequence) && row.sequence !== current.sequence) versions.set(row.id, row.sequence);
          continue;
        }
        versions.delete(row.id);
        if (updated === jobs) updated = jobs.slice();
        if (current) {
          const value = { ...current, sequence, ...row };
          if (!Number.isFinite(value.sequence) && Number.isFinite(sequence)) value.sequence = sequence;
          updated[index] = value;
          if (value.createdAt !== current.createdAt) reorder = true;
        } else {
          // Parsed rows are immutable and already ordered in normal HTTP
          // snapshots. Only out-of-order inserts require a sort.
          if (!reorder && updated.length && row.createdAt.localeCompare(updated.at(-1).createdAt) > 0) reorder = true;
          positions.set(row.id, updated.length);
          updated.push(row);
        }
      }
      if (missing?.size) {
        updated = updated.filter(job => !missing.has(job.id));
        for (const id of missing) {
          positions.delete(id);
          versions.delete(id);
        }
      }
      if (reorder) updated.sort((a,b) => b.createdAt.localeCompare(a.createdAt));
      if (reorder || missing?.size) updated.forEach((row,i) => positions.set(row.id,i));
      return jobs = updated;
    },
    apply(event) {
      const index = positions.get(event.jobId);
      if (index === undefined) return jobs;
      const current = jobs[index];
      if (!JOB_VIEW_EVENTS.has(event.type)) {
        // Keep the original full-stream ordering guard without publishing a
        // sequence-only React update. HTTP snapshots still cannot go backward.
        if (Number.isFinite(event.sequence) && event.sequence > sequenceOf(current.id)) versions.set(current.id, event.sequence);
        return jobs;
      }
      const baseline = versions.has(current.id) ? { ...current, sequence: versions.get(current.id) } : current;
      const next = applyEventToJob(baseline, event);
      if (next === baseline) return jobs;
      if (equalJobView(current, next)) {
        if (Number.isFinite(next.sequence)) versions.set(current.id, next.sequence);
        return jobs;
      }
      if (!Number.isFinite(next.sequence)) next.sequence = baseline.sequence;
      versions.delete(current.id);
      jobs = jobs.slice();
      jobs[index] = next;
      return jobs;
    },
  };
}

export function useRuntime() {
  const [serviceState, setServiceState] = useState("loading");
  const [health, setHealth] = useState(null);
  const [commands, setCommands] = useState([]);
  const [telemetry, setTelemetry] = useState(null);
  const [{ jobs, workspaceRevision }, setJobSnapshot] = useState({ jobs: [], workspaceRevision: 0 });
  const [jobTotal, setJobTotal] = useState(0);
  const fullHistoryScope = useRef(null);
  const historyVersion = useRef(null);
  const [selectedJobId, setSelectedJobId] = useState(null);
  const terminalStoreRef = useRef(null);
  if (!terminalStoreRef.current) terminalStoreRef.current = createTerminalEventStore();
  const [socketState, setSocketState] = useState("disconnected");
  const [lastError, setLastError] = useState(null);
  const socketRef = useRef(null);
  const sizeRef = useRef(null);
  const selectedJobRef = useRef(selectedJobId);
  selectedJobRef.current = selectedJobId;
  const jobsRef = useRef(jobs);
  const jobViewsRef = useRef(null);
  if (!jobViewsRef.current) jobViewsRef.current = createJobViewStore();
  const refreshPending = useRef(null);
  // Command schemas are fixed for one running server. Keep no catalog across
  // an instance or project change and never cache an aborted refresh.
  const catalogScope = useRef(null);
  const scopeRef = useRef(null);
  const lifecycleRef = useRef(null);
  const scopeControllerRef = useRef(null);
  const runtimeScope = health?.runtime?.current?.workspace ?? health?.project?.id;
  const publishJobs = useCallback(next => {
    if (next === jobsRef.current) return;
    jobsRef.current = next;
    setJobSnapshot(previous => {
      // Keep the inventory invalidation rules without building a multi-MB
      // string from the entire history on every metric or progress tick.
      const changed = previous.jobs.length !== next.length || next.some((job, i) => {
        const old = previous.jobs[i];
        return job !== old && (job.id !== old.id || job.state !== old.state ||
          (job.endedAt ?? "") !== (old.endedAt ?? "") || Boolean(job.exitUnconfirmed) !== Boolean(old.exitUnconfirmed));
      });
      return { jobs: next, workspaceRevision: previous.workspaceRevision + Number(changed) };
    });
  }, []);
  const mergeJobViews = useCallback((incoming, knownIds) => {
    publishJobs(jobViewsRef.current.merge(incoming, knownIds));
  }, [publishJobs]);

  useEffect(() => {
    const lifecycle = new AbortController();
    lifecycleRef.current = lifecycle;
    scopeControllerRef.current = new AbortController();
    return () => {
      lifecycle.abort();
      scopeControllerRef.current?.abort();
      refreshPending.current = null;
      terminalStoreRef.current.reset();
    };
  }, []);

  const refresh = useCallback(({ quiet = false } = {}) => {
    const lifecycle = lifecycleRef.current;
    if (!lifecycle || lifecycle.signal.aborted) return Promise.resolve([]);
    if (refreshPending.current) return refreshPending.current;
    // Job views are immutable. Materialize the ID set only if the response
    // is authoritative, preserving jobs received during this request.
    const atRequest = jobsRef.current;
    if (!quiet) setServiceState("loading");
    const pending = (async () => { try {
      // Keep state commits outside the bounded action: an abort-ignoring
      // transport may resolve after the deadline or a later mount.
      const { nextHealth, nextCommands, nextJobs } = await withRequestDeadline(async signal => {
        const nextHealth = await runtimeApi.health({ signal });
        if (signal.aborted) throw signal.reason;
        const reuseCatalog = nextHealth.instanceId && catalogScope.current?.instance===nextHealth.instanceId
          && catalogScope.current.project===nextHealth.project?.id;
        const [nextCommands, nextJobs] = await Promise.all([
          reuseCatalog ? null : runtimeApi.commands({ signal }),
          runtimeApi.jobs({ signal, headers: fullHistoryScope.current ===
            (nextHealth.runtime?.current?.workspace ?? nextHealth.project?.id) ? {
              "X-DFL-Job-Window":"all",
              "X-DFL-Job-Paths":"template-v1",
              ...(historyVersion.current && {"X-DFL-History-Version":historyVersion.current}),
            } : {
              "X-DFL-Job-Window":"recent",
              ...(selectedJobRef.current && {"X-DFL-Selected-Job":selectedJobRef.current}),
            } }),
        ]);
        return { nextHealth, nextCommands, nextJobs };
      }, { signal: lifecycle.signal });
      if (lifecycle.signal.aborted || lifecycleRef.current !== lifecycle) return [];
      const nextScope = nextHealth.runtime?.current?.workspace ?? nextHealth.project?.id;
      const scopeChanged = scopeRef.current !== null && scopeRef.current !== nextScope;
      scopeRef.current = nextScope;
      if (scopeChanged) {
        // Invalidate observers immediately, before React runs their cleanups.
        scopeControllerRef.current?.abort();
        scopeControllerRef.current = new AbortController();
        jobViewsRef.current.reset();
        terminalStoreRef.current.reset();
        setSelectedJobId(null);
        setTelemetry(null);
      }
      setHealth((current) => preserveEqualSnapshot(current, nextHealth));
      if (nextCommands !== null) {
        catalogScope.current={instance:nextHealth.instanceId,project:nextHealth.project?.id};
        setCommands((current) => preserveEqualSnapshot(current, nextCommands));
      }
      const rows = Array.isArray(nextJobs) ? nextJobs : nextJobs.jobs;
      setJobTotal(Array.isArray(nextJobs) ? rows.length : nextJobs.total);
      historyVersion.current = nextJobs.version ?? null;
      // A retained page omits only immutable history bound to this exact server.
      if (!nextJobs.retained || rows.length) mergeJobViews(rows, nextJobs.retained ? undefined : atRequest.map(job => job.id));
      setServiceState("online");
      setLastError(null);
      return nextJobs.retained ? jobsRef.current : rows;
    } catch (error) {
      if (lifecycle.signal.aborted || lifecycleRef.current !== lifecycle) return [];
      setServiceState("offline");
      setSocketState("disconnected");
      setLastError(error);
      return [];
    } })();
    refreshPending.current = pending;
    void pending.finally(() => { if (refreshPending.current === pending) refreshPending.current = null; });
    return pending;
  }, [mergeJobViews]);

  useEffect(() => {
    setSelectedJobId(current => selectAvailableJob(jobs, current));
    const ids = jobViewsRef.current;
    terminalStoreRef.current.prune(ids);
  }, [jobs]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  useEffect(() => {
    const delay = serviceState === "online" ? 5000 : 2000;
    const interval = window.setInterval(() => void refresh({ quiet: true }), delay);
    return () => window.clearInterval(interval);
  }, [refresh, serviceState]);

  useEffect(() => {
    if (serviceState !== "online") {
      setTelemetry(null);
      return undefined;
    }
    let cancelled = false;
    const controller = new AbortController();
    const scopeSignal = scopeControllerRef.current.signal;
    const abort = () => controller.abort();
    scopeSignal.addEventListener("abort", abort, { once: true });
    const tab = globalThis.document;
    let timer;
    let sampling = false;
    const sample = async () => {
      if (tab?.hidden || sampling || cancelled || controller.signal.aborted) return;
      sampling = true;
      try {
        const next = await withRequestDeadline(signal => runtimeApi.telemetry({ signal }), { signal: controller.signal });
        if (!cancelled && !controller.signal.aborted) setTelemetry(current => preserveEqualSnapshot(current, next));
      } catch {
        if (!cancelled && !controller.signal.aborted) setTelemetry({ available: false, gpus: [], error: "GPU 遥测暂时不可用" });
      } finally {
        // Schedule after completion so slow samples cannot overlap or arrive
        // out of order. The deadline also releases an unresponsive sample.
        sampling = false;
        if (!cancelled && !controller.signal.aborted && !tab?.hidden) timer = window.setTimeout(sample, 3000);
      }
    };
    // GPU readings are presentation only. Keep job polling and terminal
    // connections live, and take a fresh sample as soon as the tab returns.
    const visibility = () => {
      window.clearTimeout(timer);
      if (!tab.hidden) void sample();
    };
    tab?.addEventListener("visibilitychange", visibility);
    void sample();
    return () => {
      tab?.removeEventListener("visibilitychange", visibility);
      cancelled = true;
      controller.abort();
      scopeSignal.removeEventListener("abort", abort);
      window.clearTimeout(timer);
    };
  }, [serviceState, runtimeScope]);

  const applyEvent = useCallback((event) => {
    if (!event?.jobId || !jobViewsRef.current.has(event.jobId)) return;
    terminalStoreRef.current.append(event.jobId, [event]);
    publishJobs(jobViewsRef.current.apply(event));
  }, [publishJobs]);

  useEffect(() => {
    if (serviceState !== "online" || !selectedJobId) {
      socketRef.current?.socket.close();
      socketRef.current = null;
      setSocketState("disconnected");
      return undefined;
    }

    let cancelled = false;
    const controller = new AbortController();
    const scopeSignal = scopeControllerRef.current.signal;
    const abort = () => controller.abort();
    scopeSignal.addEventListener("abort", abort, { once: true });
    let reconnectTimer;
    let retry = 0;
    let activeSocket, channel;
    const isCurrent = () => !cancelled && !controller.signal.aborted;

    const connect = async () => {
      if (!isCurrent()) return;
      setSocketState(retry ? "reconnecting" : "connecting");
      // The cursor belongs to the cached log, not the latest job status.
      // Reopen an evicted tab from the server's tail, never after a stale cursor.
      let after = terminalStoreRef.current.cursor(selectedJobId);
      try {
        const backlog = await withRequestDeadline(signal => runtimeApi.events(selectedJobId, after, { signal }), { signal: controller.signal });
        if (!isCurrent()) return;
        terminalStoreRef.current.append(selectedJobId, backlog);
        after = terminalStoreRef.current.cursor(selectedJobId);
      } catch (error) {
        if (!isCurrent()) return;
        setLastError(error);
        if ([404, 410].includes(error?.status)) {
          setSocketState("disconnected");
          void refresh({ quiet: true });
          return;
        }
      }

      if (!isCurrent()) return;
      const socket = new WebSocket(runtimeWebSocketUrl(selectedJobId, after));
      activeSocket = socket;
      channel = inputChannel(socket, window);
      const session = { socket, jobId: selectedJobId, channel, ready:false };
      socketRef.current = session;
      socket.addEventListener("open", () => {
        if (!isCurrent() || activeSocket !== socket) return;
        const size = sizeRef.current;
        if (size?.jobId === selectedJobId && size.scope === runtimeScope)
          socket.send(JSON.stringify({ type: "terminal.resize", cols: size.cols, rows: size.rows }));
      });
      socket.addEventListener("message", (message) => {
        if (!isCurrent() || activeSocket !== socket) return;
        try {
          const data = JSON.parse(message.data);
          if (data.type === "snapshot" || data.type === "terminal.ready") {
            if (data.payload.id !== selectedJobId || !jobViewsRef.current.has(selectedJobId)) return;
            mergeJobViews([data.payload]);
            if (data.type === "terminal.ready") {
              session.ready = true;
              retry = 0;
              setSocketState("connected");
            }
          } else {
            if (data.jobId !== selectedJobId) return;
            if (channel.receive(data)) return;
            // History provides display output only. The ready snapshot is
            // authoritative even when on-disk metadata is incomplete.
            if (session.ready) applyEvent(data);
            else terminalStoreRef.current.append(selectedJobId, [data]);
          }
        } catch (error) {
          setLastError(error instanceof SyntaxError ? new Error("终端收到无效消息") : error);
        }
      });
      socket.addEventListener("close", () => {
        if (!isCurrent() || activeSocket !== socket) return;
        channel.close();
        activeSocket = null;
        if (socketRef.current?.socket === socket) socketRef.current = null;
        setSocketState("reconnecting");
        const delay = Math.min(800 * (2 ** retry), 5000);
        retry += 1;
        reconnectTimer = window.setTimeout(connect, delay);
      });
      socket.addEventListener("error", () => socket.close());
    };

    void connect();
    return () => {
      cancelled = true;
      controller.abort();
      scopeSignal.removeEventListener("abort", abort);
      window.clearTimeout(reconnectTimer);
      channel?.close();
      activeSocket?.close();
      if (socketRef.current?.socket === activeSocket) socketRef.current = null;
    };
  }, [applyEvent, mergeJobViews, selectedJobId, serviceState, refresh, runtimeScope]);

  // A write may have completed in the previous project. Never replay it,
  // merge its receipt into this project's list, or steal its terminal focus.
  const runJobAction = useCallback(async (action, select) => {
    const scope = scopeControllerRef.current;
    if (!scope || scope.signal.aborted || runtimeScope !== scopeRef.current) {
      throw new Error("项目已切换，请重新选择任务");
    }
    const job = await action();
    if (scope.signal.aborted) throw new Error("项目已切换，请在原项目核对任务结果");
    if (select || jobViewsRef.current.has(job.id)) mergeJobViews([job]);
    if (select) setSelectedJobId(job.id);
    return job;
  }, [mergeJobViews, runtimeScope]);

  const startJob = useCallback((commandId, options = {}) =>
    runJobAction(() => runtimeApi.start(commandId, options), true), [runJobAction]);

  const sendInput = useCallback(async (input, options) => {
    if (!selectedJobId) throw new Error("尚未选择任务");
    if (runtimeScope !== scopeRef.current || selectedJobId !== selectedJobRef.current
      || scopeControllerRef.current?.signal.aborted) throw new Error("终端已切换，请重新核对当前任务");
    const { socket, jobId, channel, ready } = socketRef.current ?? {};
    if (!ready || jobId !== selectedJobId || socket?.readyState !== WebSocket.OPEN)
      throw new Error("终端正在恢复连接，请核对最新问题后再发送");
    return channel.send(input, options);
  }, [selectedJobId, runtimeScope]);

  const resize = useCallback((cols, rows) => {
    if (!selectedJobId || selectedJobId !== selectedJobRef.current || runtimeScope !== scopeRef.current) return;
    sizeRef.current = { jobId: selectedJobId, scope: runtimeScope, cols, rows };
    const { socket, jobId } = socketRef.current ?? {};
    if (runtimeScope === scopeRef.current && selectedJobId === selectedJobRef.current
      && jobId === selectedJobId && socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: "terminal.resize", cols, rows }));
    }
  }, [selectedJobId, runtimeScope]);

  const control = useCallback(async (operation, jobId = selectedJobId, stopRetryId) => {
    if (!jobId) throw new Error("尚未选择任务");
    return runJobAction(() => runtimeApi.control(jobId, operation, stopRetryId), false);
  }, [runJobAction, selectedJobId]);

  const retryJob = useCallback(async (jobId) => {
    if (!jobId) throw new Error("尚未选择任务");
    return runJobAction(() => runtimeApi.retry(jobId), true);
  }, [runJobAction]);

  const selectedJob = useMemo(
    () => jobs.find((job) => job.id === selectedJobId) ?? null,
    [jobs, selectedJobId],
  );
  return {
    serviceState,
    health,
    commands,
    telemetry,
    jobs,
    workspaceRevision,
    jobTotal,
    loadHistory:async () => {
      const scope = scopeRef.current;
      if (refreshPending.current) await refreshPending.current;
      if (!scope || scope !== scopeRef.current) return;
      fullHistoryScope.current = scope;
      await refresh({quiet:true});
    },
    selectedJob,
    selectedJobId,
    terminalStore: terminalStoreRef.current,
    // Compatibility reads do not subscribe the application root to terminal data.
    get selectedJobSequence() { return Math.max(jobViewsRef.current.sequence(selectedJobId), terminalStoreRef.current.getSnapshot(selectedJobId).sequence); },
    get selectedEvents() { return terminalStoreRef.current.getSnapshot(selectedJobId).events; },
    socketState,
    lastError,
    refresh,
    preflight: runtimeApi.preflight,
    selectJob: setSelectedJobId,
    startJob,
    sendInput,
    resize,
    control,
    retryJob,
  };
}
