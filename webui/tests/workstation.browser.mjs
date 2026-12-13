import assert from "node:assert/strict";
import { mkdir, mkdtemp } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";
import { chromium } from "playwright";
import { createServer } from "vite";
import react from "@vitejs/plugin-react";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

// Extend only the existing synthetic fixture. No application or trainer service
// is started, and no request may escape the local static server.
const workstation = `
const baseHealth = runtimeApi.health;
const baseWorkspace = runtimeApi.workspace;
const createdAt = "2026-10-24T00:00:00Z";
const active = { ...jobs[0], category: "training", commandId: "train.tae", label: "TAEQI2.1",
  parameters: { forceModelName: "fixture-tae" }, health: { state: "healthy", iteration: 100,
    savedAt: createdAt, savedIteration: 90, backupIteration: 80 } };
const models = ["ME", "TAE"].map(type => ({ type, name: "fixture-" + type.toLowerCase(),
  ready: true, fileCount: 3, bytes: 2048, modifiedAt: createdAt }));
jobs = [active];
const station = window.__station = {
  disconnected: false, backups: [], models,
  stop(reason) {
    jobs = [{ ...active, state: "cancelled", stopReason: reason, controls: [],
      endedAt: "2026-10-24T00:01:00Z", sequence: jobs[0].sequence + 1 }];
  },
  recovery() {
    jobs = [];
    station.models = [{ ...models[1], ready: false, restorePending: true }];
  },
};
Object.assign(runtimeApi, {
  health: async () => {
    if (station.disconnected) throw new Error("Fixture service offline");
    return baseHealth();
  },
  workspace: async () => ({ ...await baseWorkspace(), models: structuredClone(station.models),
    readiness: { me: station.models.some(m => m.type === "ME" && m.ready),
      tae: station.models.some(m => m.type === "TAE" && m.ready) }, outputs: [], exportHistory: [] }),
  materialArchives: async () => [],
  modelBackups: async (name, options) => {
    station.backups.push([name, options.family]);
    return { backups: [{ id: "automatic-80", kind: "automatic", iteration: 80, createdAt }] };
  },
});
`;

async function launchBrowser() {
  for (const channel of [undefined, "msedge", "chrome"]) {
    try { return await chromium.launch({ headless: true, channel }); } catch { /* Only installed browsers. */ }
  }
  throw new Error("An installed Chromium browser is required for the workstation checks");
}

test("workstation retains the chosen model, save evidence and recovery flow on narrow screens", { timeout: 120_000 }, async t => {
  const evidence = process.env.DFL_WORKSTATION_QA_ROOT || await mkdtemp(path.join(os.tmpdir(), "dfl-workstation-"));
  await mkdir(evidence, { recursive: true });
  const server = await createServer({
    root, configFile: false, cacheDir: path.join(evidence, "vite-cache"),
    server: { host: "127.0.0.1", port: 0, hmr: false },
    optimizeDeps: { include: ["react", "react-dom/client", "@tabler/icons-react", "recharts", "@xterm/xterm", "@xterm/addon-fit"] },
    plugins: [{
      name: "isolated-workstation", enforce: "pre",
      transform(source, id) {
        if (!id.replaceAll("\\", "/").endsWith("/src/__tests__/training-render-fixture.jsx")) return;
        return source.replace("const { App } = await", workstation + "\nconst { App } = await");
      },
      configureServer(instance) {
        instance.middlewares.use(async (request, response, next) => {
          if (request.url?.split("?")[0] !== "/__workstation") return next();
          const html = await instance.transformIndexHtml(request.url, '<!doctype html><html><head><meta charset="utf-8"><title>DFL-PT-WEBUI workstation QA</title></head><body><div id="root"></div><script type="module" src="/src/__tests__/training-render-fixture.jsx"></script></body></html>');
          response.setHeader("Content-Type", "text/html; charset=utf-8");
          response.end(html);
        });
      },
    }, react()],
  });
  t.after(() => server.close());
  await server.listen();
  const origin = `http://127.0.0.1:${server.httpServer.address().port}`;
  const browser = await launchBrowser();
  t.after(() => browser.close());
  console.log({ evidence, origin });
  for (const [lang, width, height, scale] of [["zh", 1024, 720, 1], ["en", 819, 576, 1.25]]) {
    const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: scale, locale: lang === "zh" ? "zh-CN" : "en-US" });
    const issues = [];
    page.on("pageerror", error => issues.push(error.message));
    page.on("console", message => { if (["error", "warning"].includes(message.type())) issues.push(message.text()); });
    await page.route("**/*", route => {
      const url = new URL(route.request().url());
      if (url.origin === origin && !url.pathname.startsWith("/api/")) return route.continue();
      issues.push(url.href);
      return route.abort();
    });
    const screenshot = name => page.screenshot({ path: path.join(evidence, lang + "-" + name + ".png") });
    page.setDefaultTimeout(9000);
    await page.goto(origin + "/__workstation?lang=" + lang);
    assert.equal(await page.title(), "DFL-PT-WEBUI workstation QA");
    assert.equal(new URL(page.url()).pathname, "/__workstation");
    const zh = lang === "zh";
    const status = page.locator(".status-panel");
    await status.getByText(zh ? "待保存步数" : "Unsaved steps", { exact: true }).waitFor();
    await page.locator(".recharts-surface").first().waitFor();
    assert.match(await status.innerText(), zh ? /已保存步数\s*90/ : /Saved step\s*90/);
    assert.match(await status.innerText(), zh ? /待保存步数\s*10/ : /Unsaved steps\s*10/);
    const layout = async () => {
      const overflow = await page.evaluate(() => {
        const problems = [];
        if (document.documentElement.scrollWidth > innerWidth + 1) problems.push("page");
        const targets = [".project-header", ".training-actions", ".training-actions button", ".workflow-save-status",
          ".training-panel", ".status-panel", ".runtime-console-header", ".first-use-actions", ".workspace-manager"];
        for (const node of document.querySelectorAll(targets.join(","))) {
          if (node.scrollWidth > node.clientWidth + 1) problems.push(node.className);
        }
        const training = document.querySelector(".training-panel")?.getBoundingClientRect();
        const metrics = document.querySelector(".status-panel")?.getBoundingClientRect();
        if (training && metrics && training.bottom > metrics.top + 1) problems.push("training / metrics overlap");
        return problems;
      });
      assert.deepEqual(overflow, [], lang + " " + width + "x" + height);
    };
    await layout();
    await screenshot("overview");
    const buttons = page.locator(".training-actions button");
    assert.equal(await buttons.count(), 4);
    await buttons.first().focus();
    await page.keyboard.press("Tab");
    assert.equal(await buttons.nth(1).evaluate(el => el === document.activeElement), true);
    await page.keyboard.press("Shift+Tab");
    await page.keyboard.press("Enter");
    await page.waitForFunction(() => window.__trainingFixture.controls.length === 1);
    assert.deepEqual(await page.evaluate(() => window.__trainingFixture.controls[0]), { id: "training-a", operation: "save" });
    await page.evaluate(() => { window.__station.disconnected = true; });
    const offline = page.locator(".environment-badge.is-offline");
    await offline.waitFor();
    assert.match(await offline.innerText(), zh ? /上次同步/ : /last sync/);
    await layout();
    await page.evaluate(() => window.scrollTo(0, 0));
    await screenshot("offline");
    assert.deepEqual(await buttons.evaluateAll(nodes => nodes.map(n => n.disabled)), [true, true, true, true]);
    await page.locator(".console-title-button").press("Enter");
    assert.equal(await page.locator(".terminal-prompt-row input").isDisabled(), true);
    assert.equal(await page.locator(".terminal-control-row button:enabled").count(), 0);
    await page.locator(".console-title-button").press("Enter");
    await page.evaluate(() => { window.__station.stop("safe-stop-unconfirmed"); window.__station.disconnected = false; });
    await page.locator(".workflow-save-status.is-unconfirmed").waitFor();
    assert.match(await page.locator(".training-heading").innerText(), zh ? /保存未确认/ : /unconfirmed/);
    assert.equal(await page.evaluate(() => window.__trainingFixture.controls.length), 1);
    await page.locator(".workflow-save-status").scrollIntoViewIfNeeded();
    await screenshot("unconfirmed");
    const nav = name => page.locator(".sidebar .nav-item").and(page.getByRole("button", { name, exact: true }));
    const train = nav(zh ? "模型训练" : "Training");
    const overview = nav(zh ? "训练总览" : "Training overview");
    const workspace = nav(zh ? "素材管理" : "Media management");
    await page.evaluate(() => window.__station.stop("safe-stop"));
    await page.locator(".workflow-save-status.is-confirmed").waitFor();
    assert.match(await page.locator(".training-heading").innerText(), zh ? /已安全停止/ : /Stopped safely/);
    await train.press("Enter");
    const me = page.locator(".model-summary-row").filter({ hasText: "fixture-me" }).getByRole("button");
    await me.press("Enter");
    await page.locator(".model-summary-row").filter({ hasText: "fixture-me" }).locator('[aria-pressed="true"]').waitFor();
    await screenshot("selection");
    await overview.press("Enter");
    const selectedMe = page.locator(".training-resume-bar").filter({ hasText: "fixture-me" });
    await selectedMe.waitFor();
    await page.evaluate(() => { window.__station.disconnected = true; });
    await offline.waitFor();
    assert.equal(await selectedMe.isVisible(), true);
    await page.evaluate(() => { window.__station.models.reverse(); window.__station.disconnected = false; });
    await offline.waitFor({ state: "detached" });
    await train.press("Enter");
    await page.locator(".model-summary-row").filter({ hasText: "fixture-me" }).locator('[aria-pressed="true"]').waitFor();
    await page.locator(".model-summary-row").filter({ hasText: "fixture-tae" }).getByRole("button").press("Enter");
    await overview.press("Enter");
    await page.locator(".training-resume-bar").filter({ hasText: "fixture-tae" }).waitFor();
    await page.evaluate(() => { window.__station.models.reverse(); window.__station.recovery(); });
    await page.locator(".training-resume-bar").filter({ hasText: lang === "zh" ? "恢复" : /restor|recover/i }).waitFor();
    await workspace.press("Enter");
    await page.locator(".workspace-model").filter({ hasText: "fixture-tae" }).waitFor();
    const next = page.locator(".first-use-actions button.primary");
    assert.match(await next.innerText(), zh ? /查看模型恢复点/ : /View model restore points/);
    await layout();
    await screenshot("recovery");
    await next.press("Enter");
    await page.getByRole("dialog").locator("article").waitFor();
    assert.match(await page.getByRole("dialog").innerText(), /fixture-tae[\s\S]+80/);
    const timestamp = page.getByRole("dialog").locator(".model-backup-time time");
    assert.equal(await timestamp.evaluate(el => el.scrollWidth <= el.clientWidth && el.scrollHeight <= el.clientHeight), true);
    await screenshot("backups");
    await page.keyboard.press("Escape");
    await page.getByRole("dialog").waitFor({ state: "hidden" });
    await page.waitForFunction(() => document.querySelector(".first-use-actions button.primary") === document.activeElement);
    assert.deepEqual(await page.evaluate(() => window.__station.backups), [["fixture-tae", "TAE"]]);
    assert.equal(await page.locator("vite-error-overlay, .app-error-boundary").count(), 0);
    assert.deepEqual(issues, []);
    console.log({ lang, width, height, scale, issues });
    await page.close();
  }
});
