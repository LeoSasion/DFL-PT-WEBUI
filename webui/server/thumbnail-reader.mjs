import path from "node:path";
import { PATHS } from "./paths.mjs";
import { buildDflEnvironment } from "./environment.mjs";
import { HelperProcessError, runHelperProcess } from "./helper-process.mjs";

// One read-only interpreter per server. The existing page queue still limits
// concurrency. Brief overlaps can share it without starting a second process.
export class ThumbnailReader {
  constructor({ run = runHelperProcess, idleMs = 90_000 } = {}) {
    this.run = run;
    this.idleMs = idleMs;
  }

  warm() {
    if (this.worker || this.closed) return;
    const worker = { chunks: [] };
    this.worker = worker;
    const finish = error => {
      clearTimeout(worker.idle);
      if (this.worker === worker) this.worker = null;
      if (error) worker.pending?.reject(error);
      else worker.pending?.resolve(null); // Unexpected exit, retry once via CLI.
    };
    worker.done = this.run(PATHS.python, [path.join(PATHS.webuiRoot, "python", "dfl_asset_tool.py"), "thumbnail-pages"], {
      // The preview reader parallelizes JPEGs, not matrix algebra. Do not
      // initialize a BLAS worker pool for every new reader.
      cwd: PATHS.dflRoot, env: buildDflEnvironment("current", { OPENBLAS_NUM_THREADS: "1" }), label: "缩略图读取",
      onSession: session => { worker.session = session; },
      onStdout: chunk => {
        const newline = chunk.indexOf(10);
        if (!worker.pending || (newline >= 0 && newline !== chunk.length - 1)) {
          throw new HelperProcessError("缩略图响应异常", "DFL_METADATA_INVALID", 500);
        }
        worker.chunks.push(chunk);
        if (newline < 0) return;
        let response;
        try { response = JSON.parse(Buffer.concat(worker.chunks).toString("utf8")); }
        catch { throw new HelperProcessError("缩略图响应无效", "DFL_METADATA_INVALID", 500); }
        worker.chunks = [];
        if (Object.hasOwn(response, "error")) {
          worker.pending.reject(new HelperProcessError(response.error, "DFL_METADATA_FAILED", 422));
        } else if (worker.pending.editSnapshot ? Object.hasOwn(response.data ?? {}, "snapshot")
          : worker.pending.compose ? response.data?.requiresFile || typeof response.data?.jpeg === "string"
          : worker.pending.inspect
          ? response.data?.name === worker.pending.inspect && Array.isArray(response.data?.polygons)
          : Array.isArray(response.data?.items)) worker.pending.resolve(response.data);
        else throw new HelperProcessError("缩略图响应无效", "DFL_METADATA_INVALID", 500);
        worker.pending = null;
        this.retireWhenIdle(worker);
      },
    }).then(() => finish(), finish);
    this.retireWhenIdle(worker);
  }

  retireWhenIdle(worker) {
    worker.idle = setTimeout(() => {
      if (this.worker === worker) this.worker = null;
      worker.session?.end();
    }, this.idleMs);
    worker.idle.unref();
  }

  async read(page, { waitMs = 0 } = {}) {
    if (this.closed) throw new HelperProcessError("缩略图服务已停止", "OPERATION_CANCELLED", 499);
    this.warm();
    const worker = this.worker;
    if (worker?.pending && waitMs > 0) {
      // Only callers admitted by the bounded preview queue opt in. A slow
      // interpreter must not indefinitely hold the second read slot.
      let timeout;
      try {
        await Promise.race([worker.pending.promise.catch(error => {
          // A bad image is local to that request. A reader/process failure
          // (especially unconfirmed shutdown) also applies to waiters.
          if (error.code !== "DFL_METADATA_FAILED") throw error;
        }),
          new Promise(resolve => { timeout = setTimeout(resolve, waitMs); })]);
      } finally { clearTimeout(timeout); }
      if (this.closed) throw new HelperProcessError("缩略图服务已停止", "OPERATION_CANCELLED", 499);
    }
    if (!worker?.session || worker !== this.worker || worker.pending) return null;
    clearTimeout(worker.idle);
    const pending = Promise.withResolvers();
    worker.pending = { ...pending, inspect: page.inspect, compose: !!page.compose, editSnapshot: page.editSnapshot || page.roleInventory };
    try { worker.session.send(page); }
    catch (error) {
      worker.pending = null;
      this.retireWhenIdle(worker);
      pending.reject(error);
    }
    return pending.promise;
  }

  async close() {
    this.closed = true;
    const worker = this.worker;
    if (!worker || worker.pending) return; // closeHelperProcesses handles busy readers.
    clearTimeout(worker.idle);
    worker.session?.end();
    // Bound graceful exit. The server will then enforce process-tree shutdown.
    let timer;
    await Promise.race([worker.done, new Promise(resolve => { timer = setTimeout(resolve, 500); })]);
    clearTimeout(timer);
  }
}
