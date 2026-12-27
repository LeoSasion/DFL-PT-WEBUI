// Real production UI with a private server. Test only reading completed jobs and synthetic assets.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import { chromium } from "playwright";
import { PATHS } from "../server/paths.mjs";
import { RuntimeServer } from "../server/app-server.mjs";
import { seed, id, count } from "./history-fixture.mjs";

const before = process.env.DFL_RECOVERY_BEFORE === "1";
const src = path.join(PATHS.workspaceRoot, "data_src", "aligned");
const file = i => String(i).padStart(6, "0") + "_0.jpg";
const round = n => +n.toFixed(2);
const metrics = {};
const rows = [];
const errors = [];
const calls = [];
const runtime = new RuntimeServer();
runtime.jobManager.start = () => { errors.push("Unexpected job"); throw new Error("No job submissions"); };
let browser, page;
try {
  await seed();
  const templates = await Promise.all([0, 1, 2].map(i => fs.readFile(path.join(src, file(i)))));
  let cursor = 3;
  await Promise.all(Array.from({length:12}, async () => {
    while (cursor < count) {
      const i = cursor++, bytes = Buffer.from(templates[i % 3]);
      const at = bytes.indexOf(file(i % 3).slice(0, 6) + ".png");
      assert.ok(at > 0);
      bytes.write(file(i).slice(0, 6), at);
      await fs.writeFile(path.join(src, file(i)), bytes, {flag:"wx"});
    }
  }));
  const {port} = await runtime.start({port:0});
  let fallbacks = 0;
  const reads = [];
  const read = runtime.thumbnailReader.read.bind(runtime.thumbnailReader);
  runtime.thumbnailReader.read = async (value, options) => {
    const tick = performance.now();
    const entry = {side:value.side, offset:value.offset, limit:value.limit, inspect:value.inspect};
    reads.push(entry);
    try {
      const result = await read(value, options);
      if (!result) { fallbacks++; entry.fallback = true; }
      return result;
    } finally { entry.ms = round(performance.now() - tick); }
  };
  const origin = "http://127.0.0.1:" + port;
  for (const channel of ["chrome", "msedge", undefined]) {
    try {
      browser = await chromium.launch({channel, headless:true, args:["--enable-precise-memory-info"]});
      break;
    } catch (error) { if (!channel) throw error; }
  }
  page = await browser.newPage({viewport:{width:1366, height:768}});
  page.setDefaultTimeout(20000);
  page.on("pageerror", e => errors.push(e.message));
  page.on("request", req => {
    const url = new URL(req.url());
    if (url.protocol !== "http:" && url.protocol !== "https:") return;
    if (url.origin !== origin || url.pathname === "/api/jobs" && req.method() === "POST") errors.push(url.pathname);
    if (url.pathname.startsWith("/api/")) calls.push(url.pathname + url.search);
  });
  const cdp = await page.context().newCDPSession(page);
  await cdp.send("Performance.enable");
  const button = (scope, name) => scope.getByRole("button", {name, exact:true});
  const shot = async name => {
    if (!process.env.DFL_SCREENSHOTS) return;
    await page.evaluate(() => Promise.all(document.getAnimations().filter(a => a.animationName === "dialog-arrive").map(a => a.finished.catch(() => {}))));
    await page.screenshot({
      path:path.join(process.env.DFL_SCREENSHOTS, (before ? "old-" : "new-") + name + ".png"),
    });
  };
  await page.addInitScript(() => {
    window.stalls = [];
    new PerformanceObserver(list => {
      for (const entry of list.getEntries()) window.stalls.push(Math.round(entry.duration));
    }).observe({type:"longtask"});
  });
  const settle = () => page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done()))));
  const snapshot = async () => Object.fromEntries((await cdp.send("Performance.getMetrics")).metrics.map(m => [m.name, m.value]));
  const heap = async label => {
    await cdp.send("HeapProfiler.collectGarbage");
    const {JSHeapUsedSize, Nodes} = await snapshot();
    metrics[label + ".heapMiB"] = round(JSHeapUsedSize / 1048576);
    metrics[label + ".nodes"] = Nodes;
  };
  const measure = async (name, action) => {
    const start = await snapshot();
    const first = calls.length;
    const previousFallbacks = fallbacks;
    const initialRead = reads.length;
    await page.evaluate(() => { window.stalls.length = 0; performance.clearResourceTimings(); });
    const at = performance.now();
    const mark = key => { metrics[name + "." + key] = round(performance.now() - at); };
    await action(mark);
    await settle();
    mark("ms");
    const end = await snapshot();
    const section = calls.slice(first);
    for (const field of ["ScriptDuration", "TaskDuration", "LayoutDuration", "RecalcStyleDuration"])
      metrics[name + "." + field] = round(1000 * (end[field] - start[field]));
    metrics[name + ".annotations"] = section.filter(p => p.endsWith("/annotation")).length;
    metrics[name + ".pages"] = section.filter(p => p.includes("/aligned?")).length;
    metrics[name + ".quarantine"] = section.filter(p => p.includes("/quarantine?")).length;
    const stalls = await page.evaluate(() => window.stalls.slice());
    metrics[name + ".stalls"] = stalls.length;
    metrics[name + ".fallbacks"] = fallbacks - previousFallbacks;
    const resources = await page.evaluate(() => performance.getEntriesByType("resource")
      .filter(e => e.name.includes("/aligned?"))
      .map(e => ({url:e.name.split("/api/").at(-1), bytes:e.encodedBodySize, ms:Math.round(e.duration)})));
    const reader = reads.slice(initialRead);
    metrics[name + ".pageBytes"] = resources.reduce((sum, row) => sum + row.bytes, 0);
    metrics[name + ".readerMs"] = round(reader.filter(row => row.limit && row.ms).reduce((sum, row) => sum + row.ms, 0));
    rows.push({name, calls:section, stalls, reader, resources});
    console.log(name, metrics[name + ".ms"], metrics[name + ".TaskDuration"], stalls, section.length);
  };
  await page.goto(origin + "/?lang=zh");
  await page.getByText("本地服务在线", {exact:true}).first().waitFor();
  const queue = page.getByRole("dialog", {name:"任务队列与恢复"});
  const search = queue.getByLabel("搜索任务记录");
  const status = range => page.waitForFunction(value =>
    !document.querySelector(".queue-results[aria-busy=true]") &&
    document.querySelector(".task-queue footer [role=status]")?.textContent.trim() === value, range);
  await page.locator(".queue-trigger b").filter({hasText:String(count)}).waitFor();
  await settle();
  const queueStart = performance.now();
  await button(page, "任务队列").evaluate(el => el.click());
  await page.waitForFunction(() => document.activeElement?.matches(".queue-filters input"));
  metrics.queueFocusedMs = round(performance.now() - queueStart);
  await page.evaluate(() => Promise.all(document.getAnimations().filter(a => a.animationName === "dialog-arrive").map(a => a.finished)));
  metrics.queueStableMs = round(performance.now() - queueStart);
  await queue.getByRole("button", {name:/载入全部历史/}).click();
  await status("1–10 / " + count);
  await shot("history");
  await search.focus();
  await measure("firstSearch", async () => {
    await page.keyboard.type("s");
    await status("1–10 / " + count);
  });
  const query = id(0);
  await measure("historyTyping", async () => {
    for (let i = 0; i < 2; i++) {
      await search.fill("");
      await page.keyboard.type(query);
      await status("1–1 / 1");
      assert.ok((await queue.locator(".queue-results article").innerText()).includes(query));
    }
    await search.fill("");
    await status("1–10 / " + count);
  });
  const nextBatch = async from => {
    for (let i = from + 1; i <= from + 12; i++) {
      await button(queue, "下一页").evaluate(el => el.click());
      await status((10 * i + 1) + "–" + (10 * i + 10) + " / " + count);
    }
  };
  await measure("historyPages", () => nextBatch(0));
  // Keep the first 12 clicks comparable with previous runs. Track the next
  // ten groups separately to expose stalls and sustained paging costs.
  const batches = [];
  await measure("historyRun", async () => {
    for (let i = 1; i <= 10; i++) {
      const at = performance.now();
      await nextBatch(i * 12);
      await settle();
      batches.push(round(performance.now() - at));
    }
  });
  rows.at(-1).batchesMs = batches;
  const sorted = batches.slice().sort((a,b) => a-b);
  metrics["historyRun.typicalBatchMs"] = round((sorted[4] + sorted[5]) / 2);
  metrics["historyRun.slowestBatchMs"] = sorted.at(-1);
  await button(queue, "关闭").click();
  await measure("historyReopen", async () => {
    for (let i = 0; i < 3; i++) {
      await button(page, "任务队列").evaluate(el => el.click());
      await search.fill(query);
      await status("1–1 / 1");
      await button(queue, "关闭").evaluate(el => el.click());
    }
  });
  await heap("history");
  await shot("desk");

  const nav = side => page.locator(".sidebar button").filter({hasText:side + " 数据"}).first();
  const gridReady = length => page.waitForFunction(n => document.querySelectorAll(".asset-thumbnail").length === n, length);
  const detailReady = i => page.waitForFunction(name => {
    const active = document.querySelector(".asset-thumbnail.is-active span");
    const preview = document.querySelector(".asset-preview-canvas");
    return active?.textContent === name && preview?.getAttribute("aria-label").includes(name)
      && preview.viewBox.baseVal.width > 1 && !document.querySelector(".asset-inspector-progress");
  }, file(i));
  const focus = i => page.waitForFunction(name =>
    document.querySelector(".asset-thumbnail.is-active:focus span")?.textContent === name, file(i));
  await measure("gallery", async mark => {
    const initial = page.waitForRequest(r => r.url().includes("/src/aligned?offset=0"));
    await nav("SRC").evaluate(el => el.click());
    await initial;
    mark("toFirstRequestMs");
    await page.waitForFunction(() => document.querySelector(".asset-thumbnail img")?.naturalWidth > 0);
    mark("firstMs");
    await gridReady(200);
    await detailReady(0);
  });
  await shot("gallery");
  await page.locator(".asset-thumbnail").first().focus();
  await measure("keys", async mark => {
    for (let i = 1; i <= 60; i++) await page.keyboard.press("ArrowRight");
    await focus(60);
    mark("focusedMs");
    await detailReady(60);
  });
  await shot("focus");
  await measure("pageDown", async mark => {
    for (let i = 1; i <= 5; i++) {
      await page.keyboard.press("PageDown");
      await focus(i * 200 + 60);
    }
    mark("focusedMs");
    await detailReady(1060);
  });
  // A previously used recovery shelf must not block unrelated workspace pages.
  const recovery = path.join(PATHS.runtimeRoot, "quarantine", "src", "20261227000000-1234567890");
  await fs.mkdir(recovery, {recursive:true});
  await fs.writeFile(path.join(recovery, file(0)), templates[0], {flag:"wx"});
  await page.locator(".dataset-header-actions .button").click();
  await page.waitForFunction(() => document.querySelector(".dataset-mode-count")?.textContent === "1");
  await detailReady(1060);
  await page.locator(".asset-thumbnail.is-active").focus();
  await measure("withRecovery", async mark => {
    for (let i = 1; i <= 4; i++) {
      await page.keyboard.press("PageDown");
      await focus(1060 + i * 200);
    }
    mark("focusedMs");
    await detailReady(1860);
  });
  await button(page, "切换到恢复区").click();
  await gridReady(1);
  await detailReady(0);
  await button(page, "切换到工作区").click();
  await gridReady(200);
  await detailReady(1860);
  await page.locator(".asset-thumbnail.is-active").focus();
  // Separate the key-to-focus interval from the time spent reviewing each page.
  // These offsets have not previously been opened. Give both builds 550ms to prefetch.
  await measure("paced", async () => {
    const turns = [];
    for (let i = 1; i <= 4; i++) {
      await page.waitForTimeout(550);
      const started = performance.now();
      await page.keyboard.press("PageDown");
      await focus(1860 + i * 200);
      turns.push(round(performance.now() - started));
      await detailReady(1860 + i * 200);
    }
    metrics["paced.focusedMs"] = round(turns.reduce((sum, ms) => sum + ms, 0));
  });
  await measure("switch", async () => {
    for (let i = 0; i < 3; i++) {
      await nav("DST").evaluate(el => el.click());
      await gridReady(3);
      await detailReady(0);
      await nav("SRC").evaluate(el => el.click());
      await gridReady(200);
      await detailReady(0);
    }
  });
  await heap("gallery");

  // Exercise the normal list endpoint at its retention limit with no workers
  // and no runnable jobs. Keep the real page, network, server and timers.
  for (let i = 0; i < 100; i++) {
    const stamp = new Date(1700000000000 + i).toISOString();
    const key = "op-fluid-" + i;
    runtime.operationManager.operations.set(key, {id:key, kind:"similarity", label:"相似人脸复核",
      status:"succeeded", stage:"已完成", cancellable:false, createdAt:stamp, startedAt:stamp,
      finishedAt:stamp, current:100, total:100, percent:100, resultTarget:{side:"src"}});
  }
  const simulateHidden = hidden => page.evaluate(flag => {
    // Headless Chromium reports both tabs visible even with another tab focused.
    Object.defineProperty(document, "hidden", {configurable:true,value:flag});
    Object.defineProperty(document, "visibilityState", {configurable:true,value:flag ? "hidden" : "visible"});
    document.dispatchEvent(new Event("visibilitychange"));
  }, hidden);
  await page.locator(".background-results-inline").waitFor();
  const idle = async name => {
    await page.evaluate(() => performance.clearResourceTimings());
    await measure(name, () => page.waitForTimeout(6500));
    const {calls} = rows.at(-1);
    for (const endpoint of ["operations", "telemetry", "health", "jobs"])
      metrics[name + "." + endpoint] = calls.filter(p => p.split("?")[0] === "/api/" + endpoint).length;
    metrics[name + ".operationBytes"] = await page.evaluate(() => performance.getEntriesByType("resource")
      .filter(e => new URL(e.name).pathname === "/api/operations").reduce((total,e) => total + e.encodedBodySize,0));
    assert.ok(metrics[name + ".health"] && metrics[name + ".jobs"]);
  };
  await idle("idle");
  await simulateHidden(true);
  await idle("hidden");
  const samples = ["/api/telemetry","/api/operations"].map(endpoint =>
    page.waitForRequest(r => new URL(r.url()).pathname === endpoint));
  const visibleAt = performance.now();
  await simulateHidden(false);
  await Promise.all(samples);
  metrics.returnToTabMs = round(performance.now() - visibleAt);
  if (process.env.DFL_SCREENSHOTS) {
    await page.setViewportSize({width:1440,height:980});
    await settle();
    await shot("large");
    await page.setViewportSize({width:390,height:844});
    await settle();
    await shot("narrow");
    await button(page, "任务队列").click();
    await queue.waitFor();
    await shot("queue-phone");
    await page.setViewportSize({width:320,height:640});
    await settle();
    await shot("queue-mini");
    await button(queue, "关闭").click();
    await page.setViewportSize({width:1366,height:768});
    await page.locator(".language-switch button").filter({hasText:"EN"}).click();
    await page.locator("html[lang^='en']").waitFor();
    await settle();
    await shot("en");
    await page.setViewportSize({width:320,height:640});
    await settle();
    await shot("en-mini");
    await page.locator(".queue-trigger").click();
    await page.locator(".queue-dialog").waitFor();
    await shot("queue-en-mini");
    await page.setViewportSize({width:1366,height:768});
  }
  assert.deepEqual(errors, []);
  const report = {before, browser:browser.version(), count, metrics, rows};
  await fs.writeFile(process.env.DFL_RECOVERY_OUTPUT, JSON.stringify(report, null, 2));
  console.log("PASS", before, metrics["gallery.heapMiB"]);
} catch (error) {
  console.error("Failed", errors, calls.slice(-5), (await page?.locator("body").innerText({timeout:1500}).catch(() => ""))?.slice(-950));
  throw error;
} finally {
  await browser?.close();
  await runtime.stop();
}
