import { activeOperationStates as ACTIVE_STATES, terminalOperationStates as TERMINAL_STATES, isOperationRecord } from "../shared/task-states.mjs";
import { randomBytes } from "node:crypto";
import {
  lstat,
  mkdir,
  readFile,
  readdir,
  realpath,
  rename,
  unlink,
  writeFile,
} from "node:fs/promises";
import path from "node:path";
import { PATHS, assertWithin } from "./paths.mjs";

const MAX_RECORDS = 100;

// A helper may emit hundreds of progress messages during one disk write.
// Retain the newest fields, with at most one writer and one pending update.
export function progressWriter(report) {
  let pending, writing, failure;
  async function drain() {
    try {
      while (pending) {
        const update = pending;
        pending = null;
        await report(update);
      }
    } catch (error) { failure = error; }
    finally { writing = null; }
  }
  return {
    push(update) {
      if (failure) return;
      pending = { ...pending, ...update };
      if (!writing) writing = Promise.resolve().then(drain);
    },
    async flush() {
      while (writing) await writing;
      if (failure) throw failure;
    },
  };
}

function operationId() {
  return `op-${Date.now().toString(36)}-${randomBytes(5).toString("hex")}`;
}

function publicOperation(operation, { includeResult = true } = {}) {
  const {
    controller: _controller,
    promise: _promise,
    settled: _settled,
    result: operationResult,
    ...result
  } = operation;
  return includeResult ? { ...result, result: operationResult } : { ...result };
}

function clampPercent(value) {
  if (!Number.isFinite(value)) return null;
  return Math.max(0, Math.min(100, value));
}

function normalizeProgress(update = {}, operation) {
  const hasCurrent = Object.hasOwn(update, "current");
  const hasTotal = Object.hasOwn(update, "total");
  const hasPercent = Object.hasOwn(update, "percent");
  const parsedCurrent = update.current == null ? null : Number(update.current);
  const parsedTotal = update.total == null ? null : Number(update.total);
  const parsedPercent = update.percent == null ? null : Number(update.percent);
  const current = hasCurrent
    ? Number.isFinite(parsedCurrent) ? Math.max(0, parsedCurrent) : null
    : operation.current;
  const total = hasTotal
    ? Number.isFinite(parsedTotal) && parsedTotal > 0 ? parsedTotal : null
    : operation.total;
  const percent = hasPercent
    ? clampPercent(Number.isFinite(parsedPercent) ? parsedPercent : null)
    : (hasCurrent || hasTotal) && current != null && total != null
      ? clampPercent((current / total) * 100)
      : operation.percent;
  const elapsedSeconds = Math.max(0, (Date.now() - new Date(operation.startedAt ?? operation.createdAt).getTime()) / 1000);
  const hasEta = Object.hasOwn(update, "etaSeconds");
  const parsedEta = update.etaSeconds == null ? null : Number(update.etaSeconds);
  const etaSeconds = hasEta
    ? Number.isFinite(parsedEta) ? Math.max(0, parsedEta) : null
    : hasCurrent || hasTotal || hasPercent
      ? percent != null && percent > 0 && percent < 100
        ? Math.round(elapsedSeconds * ((100 - percent) / percent))
        : null
      : operation.etaSeconds;
  return {
    stage: typeof update.stage === "string" ? update.stage.slice(0, 120) : operation.stage,
    detail: typeof update.detail === "string" ? update.detail.slice(0, 300) : operation.detail,
    current,
    total,
    percent,
    etaSeconds,
  };
}

export class OperationManager {
  constructor({
    root = path.join(PATHS.runtimeRoot, "operations"),
    onUpdate = () => {},
    concurrency = 2,
  } = {}) {
    if (!Number.isSafeInteger(concurrency) || concurrency < 1) throw new RangeError("Invalid operation concurrency");
    this.concurrency = concurrency;
    this.running = 0;
    this.queue = [];
    this.root = root;
    this.boundary = path.resolve(root).startsWith(`${path.resolve(PATHS.runtimeRoot)}${path.sep}`)
      ? PATHS.runtimeRoot
      : root;
    this.onUpdate = onUpdate;
    this.operations = new Map();
    this.persistChains = new Map();
    this.deliveryWaits = new WeakMap();
  }

  recordPath(id) {
    return assertWithin(this.root, path.join(this.root, `${id}.json`), "操作记录");
  }

  async ensureRoot() {
    await mkdir(this.root, { recursive: true });
    const info = await lstat(this.root);
    if (!info.isDirectory() || info.isSymbolicLink()) {
      throw new Error("后台操作目录不安全");
    }
    const [boundaryRealPath, rootRealPath] = await Promise.all([
      realpath(this.boundary),
      realpath(this.root),
    ]);
    assertWithin(boundaryRealPath, rootRealPath, "后台操作目录");
  }

  async persist(operation) {
    const snapshot = publicOperation(operation);
    const previous = this.persistChains.get(operation.id) ?? Promise.resolve();
    const queued = previous.catch(() => {}).then(async () => {
      await this.ensureRoot();
      const target = this.recordPath(operation.id);
      const temporary = `${target}.${process.pid}.${Date.now()}.${randomBytes(4).toString("hex")}.tmp`;
      try {
        await writeFile(temporary, `${JSON.stringify(snapshot, null, 2)}\n`, "utf8");
        await rename(temporary, target);
      } finally {
        await unlink(temporary).catch(() => {});
      }
    });
    this.persistChains.set(operation.id, queued);
    try {
      await queued;
    } finally {
      if (this.persistChains.get(operation.id) === queued) {
        this.persistChains.delete(operation.id);
      }
    }
  }

  async initialize() {
    await this.ensureRoot();
    const entries = await readdir(this.root, { withFileTypes: true });
    const records = [];
    for (const entry of entries) {
      if (!entry.isFile() || !/^op-[a-z0-9-]+\.json$/i.test(entry.name)) continue;
      try {
        const record = JSON.parse(await readFile(path.join(this.root, entry.name), "utf8"));
        if (!isOperationRecord(record) || entry.name !== `${record.id}.json`) continue;
        if (ACTIVE_STATES.has(record.status)) {
          record.status = "interrupted";
          record.stage = "服务已重启，请重新确认结果";
          record.etaSeconds = null;
          record.finishedAt = new Date().toISOString();
          record.error = { code: "OPERATION_INTERRUPTED", message: "本地服务重启，操作结果需要重新确认" };
        }
        records.push(record);
        if (records.length > MAX_RECORDS) {
          records.sort((a,b) => String(a.createdAt).localeCompare(String(b.createdAt)));
          const oldest = records.shift();
          await unlink(this.recordPath(oldest.id)).catch(() => {});
        }
      } catch {
        // A corrupt diagnostic record must not prevent the local runtime from starting.
      }
    }
    const retained = records.sort((a,b) => String(a.createdAt).localeCompare(String(b.createdAt)));
    retained.forEach((record) => this.operations.set(record.id, record));
    await Promise.all(retained.filter((record) => record.status === "interrupted").map((record) => this.persist(record)));
  }

  list() {
    return [...this.operations.values()]
      .sort((left, right) => String(left.createdAt).localeCompare(String(right.createdAt)))
      .map((operation) => publicOperation(operation, { includeResult: false }));
  }

  get(id) {
    const operation = this.operations.get(id);
    return operation ? publicOperation(operation) : null;
  }

  async lookup(id, { waitForDelivery = false } = {}) {
    const operation = this.operations.get(id);
    if (waitForDelivery && operation?.kind === "delivery-preserve" && operation.promise &&
        ["running","queued"].includes(operation.status)) {
      // Only the first read waits briefly for the durable receipt. Tabs share
      // that one window. A long copy reverts to ordinary progress polling.
      if (!this.deliveryWaits.has(operation)) {
        let timer;
        const limit = new Promise(resolve => { timer = setTimeout(resolve, 750); });
        this.deliveryWaits.set(operation, Promise.race([operation.promise, limit]).finally(() => clearTimeout(timer)));
      }
      await this.deliveryWaits.get(operation);
    }
    const current = this.get(id);
    if (current || !/^op-[a-z0-9-]+$/i.test(id)) return current;
    try {
      const row = JSON.parse(await readFile(this.recordPath(id), "utf8"));
      return row.id === id && TERMINAL_STATES.has(row.status) ? publicOperation(row) : null;
    } catch (error) { if (error.code === "ENOENT") return null; throw error; }
  }

  dispatch() {
    while (this.running < this.concurrency && this.queue[0]?.ready) {
      const ticket = this.queue.shift();
      this.running++;
      ticket.resolve(true);
    }
  }

  async start(kind, runner, { label = kind, cancellable = true, detail = null, resultTarget = null } = {}) {
    if (typeof runner !== "function") throw new TypeError("operation runner must be a function");
    if (this.queue.length >= 32) throw Object.assign(new Error("后台队列已满，请稍后重试"),
      { code: "OPERATION_QUEUE_FULL", status: 429 });
    const id = operationId();
    const controller = new AbortController();
    const operation = {
      id,
      kind: String(kind).slice(0, 96),
      label: String(label).slice(0, 160),
      detail,
      resultTarget,
      stage: "等待开始",
      status: "queued",
      cancellable: Boolean(cancellable),
      createdAt: new Date().toISOString(),
      startedAt: null,
      finishedAt: null,
      current: null,
      total: null,
      percent: null,
      etaSeconds: null,
      result: null,
      error: null,
      controller,
      promise: null,
    };
    this.operations.set(id, operation);
    const ticket = Promise.withResolvers();
    this.queue.push(ticket);
    const withdraw = () => {
      const index = this.queue.indexOf(ticket);
      if (index < 0) return;
      this.queue.splice(index, 1);
      ticket.resolve(false);
      this.dispatch();
    };
    controller.signal.addEventListener("abort", withdraw, { once: true });
    const admission = this.persist(operation);
    operation.promise = admission.then(async () => {
      ticket.ready = true;
      this.dispatch();
      const acquired = await ticket.promise;
      controller.signal.removeEventListener("abort", withdraw);
      try {
        return await this.execute(operation, runner);
      } catch (error) {
        operation.status = "interrupted";
        operation.finishedAt = new Date().toISOString();
        operation.etaSeconds = null;
        operation.error = { code: "OPERATION_RECORD_FAILED", message: "操作记录保存失败，请核对工作区结果" };
        this.onUpdate(publicOperation(operation));
        return publicOperation(operation);
      } finally {
        // Trim only durable terminal history. A running job must remain addressable.
        operation.settled = true;
        const finished = [...this.operations.values()].filter(row => TERMINAL_STATES.has(row.status)
          && (!row.promise || row.settled));
        for (const row of finished.slice(0, -MAX_RECORDS)) this.operations.delete(row.id);
        if (acquired) this.running--;
        this.dispatch();
      }
    }, () => {
      withdraw();
      this.operations.delete(id);
    });
    await admission;
    this.onUpdate(publicOperation(operation));
    return publicOperation(operation);
  }

  async execute(operation, runner) {
    const { controller, id } = operation;

    const report = async (update) => {
      if (operation.status !== "running") return;
      Object.assign(operation, normalizeProgress(update, operation));
      await this.persist(operation);
      this.onUpdate(publicOperation(operation));
    };

    if (controller.signal.aborted) {
      operation.status = "cancelled";
      operation.finishedAt = new Date().toISOString();
      operation.stage = "已取消";
      operation.etaSeconds = 0;
      await this.persist(operation);
      this.onUpdate(publicOperation(operation));
      return publicOperation(operation);
    }
    operation.status = "running";
    operation.startedAt = new Date().toISOString();
    operation.stage = "正在处理";
    await this.persist(operation);
    this.onUpdate(publicOperation(operation));
    try {
      if (controller.signal.aborted) {
        throw new DOMException("cancelled", "AbortError");
      }
      // A final atomic rename cannot be rolled back by aborting the runner.
      // Test for cancellation and close admission to cancel in one JS turn.
      const beginCommit = () => {
        controller.signal.throwIfAborted();
        operation.cancellable = false;
      };
      const result = await runner({ signal: controller.signal, report, operationId: id, beginCommit });
      if (controller.signal.aborted) {
        operation.status = "cancelled";
        operation.error = null;
      } else {
        operation.status = "succeeded";
        operation.percent = 100;
        operation.result = result ?? null;
      }
    } catch (error) {
      if (["MASK_STOP_UNCONFIRMED", "HELPER_STOP_UNCONFIRMED", "RESTORATION_STOP_UNCONFIRMED"].includes(error?.code)) {
        operation.status = "failed";
        operation.error = { code: error.code, message: error.message };
      } else if (controller.signal.aborted || error?.name === "AbortError") {
        operation.status = "cancelled";
        operation.error = null;
      } else {
        operation.status = "failed";
        operation.error = {
          code: error?.code ?? "OPERATION_FAILED",
          message: error instanceof Error ? error.message : "操作失败",
        };
      }
    } finally {
      operation.finishedAt = new Date().toISOString();
      operation.etaSeconds = 0;
      await this.persist(operation);
      this.onUpdate(publicOperation(operation));
    }
    return publicOperation(operation);
  }

  async cancel(id) {
    const operation = this.operations.get(id);
    if (!operation) return null;
    if (!operation.cancellable || operation.status === "cancelling" || TERMINAL_STATES.has(operation.status)) return publicOperation(operation);
    operation.status = "cancelling";
    operation.stage = "正在取消";
    operation.controller?.abort();
    await this.persist(operation);
    this.onUpdate(publicOperation(operation));
    return publicOperation(operation);
  }

  async wait(id) {
    const operation = this.operations.get(id);
    if (!operation) return null;
    if (operation.promise) await operation.promise;
    return publicOperation(operation);
  }
}
