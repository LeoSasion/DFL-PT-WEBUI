import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { runtimeApi, watchOperations } from "../src/runtime/api.js";

function jsonResponse(data, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    async json() {
      return status >= 200 && status < 300
        ? { ok: true, data }
        : { ok: false, error: data };
    },
  };
}

function settle() {
  return new Promise((resolve) => setImmediate(resolve));
}

function createScheduler() {
  const scheduled = [];
  return {
    scheduled,
    setTimer(callback, delay) {
      const timer = { callback, delay, cancelled: false };
      scheduled.push(timer);
      return timer;
    },
    clearTimer(timer) {
      timer.cancelled = true;
    },
    async runNext() {
      let timer = scheduled.shift();
      while (timer?.cancelled) timer = scheduled.shift();
      if (!timer) return false;
      await timer.callback();
      return true;
    },
  };
}

test("runOperation is Node-safe, deduplicates progress, and retries transient polling failures", async (t) => {
  const originalFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  let pollCount = 0;
  const requests = [];
  globalThis.fetch = async (pathname, options = {}) => {
    requests.push({ pathname, options });
    if (pathname === "/api/operations" && options.method === "POST") {
      return jsonResponse({ id: "op-client", status: "queued", current: null, total: null });
    }
    pollCount += 1;
    if (pollCount === 1) {
      return jsonResponse({ id: "op-client", status: "queued", current: null, total: null });
    }
    if (pollCount === 2) throw new TypeError("temporary connection loss");
    if (pollCount === 3) {
      return jsonResponse({ id: "op-client", status: "running", current: 1, total: 2 });
    }
    return jsonResponse({
      id: "op-client",
      status: "succeeded",
      current: 2,
      total: 2,
      result: { analyzed: 2 },
    });
  };

  const progress = [];
  const result = await runtimeApi.runOperation("asset-audit", "src", {}, {
    pollIntervalMs: 1,
    maxPollIntervalMs: 1,
    onProgress(operation) {
      progress.push(operation.status);
      if (operation.status === "queued") throw new Error("presentation failed");
    },
  });

  assert.deepEqual(result, { analyzed: 2 });
  assert.deepEqual(progress, ["queued", "running", "succeeded"]);
  assert.equal(pollCount, 4);
  assert.equal(requests.every(({ options }) => options.signal === undefined || options.signal instanceof AbortSignal), true);
});

test("aborting runOperation stops local polling without issuing a cancel request", async (t) => {
  const originalFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  const controller = new AbortController();
  const requests = [];
  globalThis.fetch = async (pathname, options = {}) => {
    requests.push({ pathname, options });
    return jsonResponse({ id: "op-abort", status: "queued" });
  };

  await assert.rejects(
    runtimeApi.runOperation("pose-atlas", "dst", {}, {
      signal: controller.signal,
      onProgress: () => controller.abort(),
    }),
    (error) => error?.name === "AbortError",
  );
  assert.deepEqual(requests.map(({ pathname }) => pathname), ["/api/operations"]);
});

test("a confirmed cancellation is followed promptly without resending a write or polling fast forever", async t => {
  const delays = [];
  const timer = globalThis.setTimeout;
  t.mock.method(globalThis, "setTimeout", (callback, delay, ...args) => {
    if (delay < 10000) {
      delays.push(delay);
      return timer(callback, 0, ...args);
    }
    return timer(callback, delay, ...args);
  });
  let reads = 0;
  t.mock.method(globalThis, "fetch", async (url, options) => {
    assert.equal(url, "/api/operations/op-stopping");
    assert.equal(options.method ?? "GET", "GET");
    if (++reads === 2) return jsonResponse({message:"offline"}, 503);
    return jsonResponse({id:"op-stopping",status:reads <= 10 ? "cancelling" : "cancelled"});
  });
  await assert.rejects(runtimeApi.resumeOperation("op-stopping"), {code:"OPERATION_CANCELLED"});
  assert.deepEqual(delays, [100,700,...Array(6).fill(100),350,350]);
  assert.equal(reads,11);
});

test("the background monitor only speeds up while awaiting a confirmed stop", async () => {
  const scheduler = createScheduler();
  let status = "cancelling";
  const updates = [];
  const dispose = watchOperations({
    ...scheduler,
    fetchOperations:async () => [{id:"op-stopping",status}],
    onUpdate:rows => updates.push(rows),
  });
  await settle();
  for (const delay of [...Array(8).fill(100),750]) {
    assert.equal(scheduler.scheduled[0].delay,delay);
    await scheduler.runNext();
  }
  status = "cancelled";
  await scheduler.runNext();
  assert.equal(scheduler.scheduled[0].delay,750);
  assert.deepEqual(updates,[[{id:"op-stopping",status:"cancelling"}],[]]);
  status = "cancelling";
  await scheduler.runNext();
  assert.equal(scheduler.scheduled[0].delay,100);
  dispose();
  assert.equal(await scheduler.runNext(),false);
});

test("idle observations back off, wake for local starts or focus, and keep watching active work", async t => {
  const tab = new EventTarget();
  const scheduler = createScheduler();
  const nextDelay = () => scheduler.scheduled.find(timer => !timer.cancelled)?.delay;
  let reads = 0, posts = 0, records = [];
  const dispose = watchOperations({ ...scheduler, tab, fetchOperations: async () => { reads++; return records; } });
  t.after(dispose);
  await settle();
  for (const delay of [750, 1500, 3000, 3000]) {
    assert.equal(nextDelay(), delay);
    await scheduler.runNext();
  }
  tab.hidden = true;
  tab.dispatchEvent(new Event("visibilitychange"));
  assert.equal(nextDelay(), 8000);
  tab.hidden = false;
  tab.dispatchEvent(new Event("visibilitychange"));
  await settle();
  assert.equal(reads, 6);
  assert.equal(nextDelay(), 750);
  t.mock.method(globalThis, "fetch", async (path, init) => {
    assert.equal(path, "/api/operations");
    assert.equal(init.method, "POST");
    posts++;
    return jsonResponse({id:"op-local", status:"succeeded", result:"ok"});
  });
  records = [{id:"op-active", status:"running"}];
  assert.equal(await runtimeApi.alignedPoseAtlas("src"), "ok");
  await settle();
  assert.equal(posts, 1);
  assert.equal(reads, 7);
  tab.hidden = true;
  tab.dispatchEvent(new Event("visibilitychange"));
  assert.equal(nextDelay(), 750);
  records = [{id:"op-active", status:"cancelling"}];
  await scheduler.runNext();
  assert.equal(nextDelay(), 100);
  dispose();
  tab.hidden = false;
  tab.dispatchEvent(new Event("visibilitychange"));
  assert.equal(reads, 8);
  assert.equal(await scheduler.runNext(), false);
});

test("desk background operations wake the same monitor, including a lost response, without replay", async t => {
  const scheduler = createScheduler();
  const requests = [];
  let reads = 0;
  const dispose = watchOperations({ ...scheduler, fetchOperations: async () => { reads++; return []; } });
  t.after(dispose);
  t.mock.method(globalThis, "fetch", async (url, init) => {
    requests.push(url);
    if (url === "/api/desk/preserve") throw new TypeError("lost receipt");
    return jsonResponse({ id:"op-desk", status:"running" });
  });
  await settle();
  await runtimeApi.desk("versions");
  await runtimeApi.desk("workflow", { action:"save" });
  await settle();
  assert.equal(reads, 1);
  await runtimeApi.desk("check", { requestId:"check" });
  await settle();
  assert.equal(reads, 2);
  await assert.rejects(runtimeApi.desk("preserve", { requestId:"copy" }));
  await settle();
  assert.equal(reads, 3);
  await runtimeApi.desk("workflow", { action:"confirm-cleaning", background:true });
  await settle();
  assert.equal(reads, 4);
  assert.deepEqual(requests, ["versions", "workflow", "check", "preserve", "workflow"].map(name => "/api/desk/"+name));
});

test("a pending list coalesces visibility and ambiguous submission wakes without replaying a write", async t => {
  const scheduler = createScheduler();
  const tab = new EventTarget();
  const first = Promise.withResolvers();
  let reads = 0, posts = 0;
  const dispose = watchOperations({ ...scheduler, tab, fetchOperations: () => ++reads === 1 ? first.promise : [] });
  t.after(dispose);
  t.mock.method(globalThis, "fetch", async (path, init) => {
    assert.equal(path, "/api/operations");
    assert.equal(init.method, "POST");
    posts++;
    throw new TypeError("response lost");
  });
  await assert.rejects(runtimeApi.alignedPoseAtlas("src"), {code:"OPERATION_START_UNCONFIRMED"});
  tab.dispatchEvent(new Event("visibilitychange"));
  assert.equal(reads, 1);
  first.resolve([]);
  await settle();
  assert.deepEqual(scheduler.scheduled.map(timer => timer.delay), [0]);
  await scheduler.runNext();
  assert.equal(reads, 2);
  assert.equal(posts, 1);
  assert.equal(scheduler.scheduled.length, 1);
});

test("watchOperations backs off, reports an outage once, and suppresses unchanged snapshots", async () => {
  const scheduler = createScheduler();
  const active = [{ id: "op-watch", status: "running", current: 1, total: 2 }];
  const results = [
    new Error("offline"),
    new Error("offline"),
    active,
    active.map((operation) => ({ ...operation })),
    [],
    new Error("offline again"),
  ];
  const updates = [];
  const errors = [];
  let fetchCount = 0;
  const dispose = watchOperations({
    fetchOperations: async () => {
      const result = results[fetchCount];
      fetchCount += 1;
      if (result instanceof Error) throw result;
      return result;
    },
    onUpdate: (records) => updates.push(records),
    onError: (error) => {
      errors.push(error.message);
      if (errors.length === 1) throw new Error("toast failed");
    },
    pollIntervalMs: 100,
    maxPollIntervalMs: 800,
    setTimer: scheduler.setTimer,
    clearTimer: scheduler.clearTimer,
  });

  await settle();
  assert.deepEqual(errors, ["offline"]);
  assert.equal(scheduler.scheduled.at(-1).delay, 100);

  await scheduler.runNext();
  assert.deepEqual(errors, ["offline"]);
  assert.equal(scheduler.scheduled.at(-1).delay, 200);

  await scheduler.runNext();
  assert.equal(updates.length, 1);
  assert.equal(scheduler.scheduled.at(-1).delay, 100);

  await scheduler.runNext();
  assert.equal(updates.length, 1);

  await scheduler.runNext();
  assert.deepEqual(updates.at(-1), []);
  assert.equal(updates.length, 2);

  await scheduler.runNext();
  assert.deepEqual(errors, ["offline", "offline again"]);
  dispose();
  const fetchesBeforeDispose = fetchCount;
  assert.equal(await scheduler.runNext(), false);
  assert.equal(fetchCount, fetchesBeforeDispose);
});

test("BackgroundOperations delegates polling and only offers cancel for cancellable work", async () => {
  const source = await readFile(
    new URL("../src/components/BackgroundOperations.jsx", import.meta.url),
    "utf8",
  );
  assert.match(source, /runtimeApi\.watchOperations\(/);
  assert.match(source, /operation\.cancellable\s*&&\s*\["queued",\s*"running"\]/);
  assert.doesNotMatch(source, /window\.(?:setTimeout|clearTimeout)/);
});

test("operation-backed pages keep context loaders inline so each operation owns one HUD card", async () => {
  const [toolPanels, advancedPanels, toolLab, background] = await Promise.all([
    readFile(new URL("../src/components/ToolWorkbenchPanels.jsx", import.meta.url), "utf8"),
    readFile(new URL("../src/components/AdvancedWorkbenchPanels.jsx", import.meta.url), "utf8"),
    readFile(new URL("../src/components/ToolLabView.jsx", import.meta.url), "utf8"),
    readFile(new URL("../src/components/BackgroundOperations.jsx", import.meta.url), "utf8"),
  ]);
  assert.match(toolPanels, /function LoadingState[\s\S]*?<LoadingProgress inline className="in-panel"/);
  assert.match(advancedPanels, /function PanelState[\s\S]*?<LoadingProgress inline className="in-panel"/);
  assert.match(advancedPanels, /inline=\{busy === "detect"\}/);
  assert.equal((toolLab.match(/<LoadingProgress\s+inline/g) ?? []).length, 2);
  assert.match(background, /operationKey=\{operation\.id\}/);
  assert.doesNotMatch(background, /<LoadingProgress\s+inline/);
});
