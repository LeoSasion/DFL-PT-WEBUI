import assert from "node:assert/strict";
import { readdir, realpath } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const origin = process.env.DFL_WEBUI_ORIGIN ?? "http://127.0.0.1:4173";
const browserChannel = process.env.DFL_E2E_BROWSER_CHANNEL;
const mutating = process.env.DFL_E2E_MUTATING === "1";
const modelName = process.env.DFL_E2E_MODEL_NAME;
const device = process.env.DFL_E2E_DEVICE ?? "cpu";
const targetIterations = 1100;
const appUrl = new URL(origin);
appUrl.searchParams.set("lang", "zh");

async function launch() {
  if (browserChannel) {
    return chromium.launch({ headless: true, channel: browserChannel });
  }

  try {
    return await chromium.launch({ headless: true });
  } catch (error) {
    if (!String(error?.message).includes("Executable doesn't exist")) throw error;
  }

  for (const channel of ["chrome", "msedge"]) {
    try {
      return await chromium.launch({ headless: true, channel });
    } catch {
      // Continue to the next installed system browser.
    }
  }

  throw new Error(
    "未找到 Playwright Chromium、Chrome 或 Edge；请运行 pnpm exec playwright install chromium",
  );
}

const nav = (page, name) => page.locator(".sidebar").getByRole("button", { name, exact: true });
const newTask = page => page.locator(".project-header").getByRole("button", { name: "新建任务", exact: true });
const service = (page, text) => page.locator(".project-header .environment-badge").getByText(text, { exact: true });

// Mutating E2E must run from the copy made in the run-isolated.mjs layout.
// A flag alone must never turn the normal workstation into a training fixture.
async function isolatedWorkspace() {
  const root = process.env.DFLSN_ISOLATED_TEST_ROOT;
  assert.ok(root && path.isAbsolute(root), "训练烟测需要独立的 DFLSN_ISOLATED_TEST_ROOT");
  assert.ok(process.env.DFL_WEBUI_ORIGIN && appUrl.protocol === "http:"
    && ["localhost", "127.0.0.1", "[::1]"].includes(appUrl.hostname), "请指定隔离的本机服务");
  assert.match(modelName ?? "", /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/, "请显式指定全新的 DFL_E2E_MODEL_NAME");
  assert.match(device, /^(cpu|[0-9]+)$/, "训练烟测仅支持 CPU 或单张 GPU");
  const repo = path.join(await realpath(root), "repo");
  assert.equal(await realpath(fileURLToPath(new URL("../../", import.meta.url))), repo);
  return path.join(repo, "workspace");
}

async function assertFreshModel(request, workspace) {
  const response = await request.get(new URL("/api/health", appUrl).href, { maxRedirects: 0 });
  assert.equal(response.status(), 200);
  const { ok, data } = await response.json();
  assert.equal(ok, true);
  assert.equal(data.runtime.current.workspace, workspace, "服务未指向独立测试工作区");
  // The UI only lists complete checkpoints. Reject incomplete folders and links too.
  const directory = path.join(workspace, "model");
  assert.equal(await realpath(workspace), workspace);
  assert.equal(await realpath(directory), directory);
  const collision = (await readdir(directory)).some(name => name.toLowerCase() === modelName.toLowerCase());
  assert.equal(collision, false, "已有同名文件或模型，禁止续训");
}

function isSmokeConfig(parameters) {
  return parameters?.forceModelName === modelName && parameters.silentStart === false
    && !parameters.initializeFrom && !parameters.pretrain && !parameters.debugSamples
    && Number(parameters.resolution) === 64 && Number(parameters.batchSize) === 1
    && parameters.stopAtTarget === true && Number(parameters.targetIterations) === targetIterations
    && (device === "cpu" ? parameters.cpuOnly === true
      : parameters.cpuOnly === false && parameters.gpuIndexes === device);
}

function assertSmokeJob(job, workspace) {
  assert.match(job.id, /^[a-z0-9][a-z0-9-]{5,63}$/i);
  assert.equal(job.commandId, "train.me");
  assert.equal(job.launchMode, "guided");
  assert.ok(isSmokeConfig(job.parameters));
  assert.equal(job.paths.jobDirectory, path.join(workspace, ".webui", "jobs", job.id));
}

// A failed preview/UI assertion must not leave a detached trainer running.
// Only close the exact job just created here, never the currently selected one.
async function closeIfActive(request, workspace, jobId) {
  const url = new URL(`/api/jobs/${jobId}`, appUrl).href;
  const deadline = Date.now() + 90000;
  let requested = false;
  while (Date.now() < deadline) {
    const response = await request.get(url, { maxRedirects: 0, timeout: 5000 });
    assert.equal(response.status(), 200);
    const { data: job } = await response.json();
    assert.equal(job.id, jobId);
    assertSmokeJob(job, workspace);
    if (["succeeded", "failed", "cancelled"].includes(job.state)) {
      assert.ok(!job.exitUnconfirmed, "未确认训练进程退出");
      return;
    }
    assert.notEqual(job.state, "orphaned", "训练任务已失联，请检查隔离进程");
    if (!requested && ["running", "waiting_input"].includes(job.state)) {
      const stop = await request.post(`${url}/control`, {
        data: { operation: "close" }, maxRedirects: 0,
      });
      assert.ok(stop.ok() || (await stop.json()).error?.code === "JOB_NOT_RUNNING");
      requested = stop.ok();
    }
    await new Promise(resolve => setTimeout(resolve, 500));
  }
  assert.fail(`未在时限内确认隔离任务 ${jobId} 已退出`);
}

async function openApp(browser, workspace = null) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  if (workspace) await assertFreshModel(context.request, workspace);
  await context.route(url => url.pathname === "/api/jobs" || url.pathname === "/api/commands/train.me/preflight", async route => {
    const request = route.request();
    if (request.method() === "GET") return route.continue();
    const url = new URL(request.url());
    if (!workspace || url.origin !== appUrl.origin || request.method() !== "POST") return route.abort();
    const { commandId, launchMode, parameters } = request.postDataJSON();
    if ((url.pathname === "/api/jobs" && commandId !== "train.me")
        || launchMode !== "guided" || !isSmokeConfig(parameters)) return route.abort();
    await assertFreshModel(context.request, workspace);
    return route.continue();
  });
  await context.route("**/api/assets/*/aligned/*/annotation", route =>
    route.request().method() === "GET" ? route.continue() : route.abort());
  const page = await context.newPage();
  await page.goto(appUrl.href, { waitUntil: "domcontentloaded" });
  await service(page, "本地服务在线").waitFor({ timeout: 15000 });
  return { context, page };
}

async function checkTelemetry(page) {
  // Observe the application's own sample, including hosts without nvidia-smi.
  const response = await page.waitForResponse("**/api/telemetry", { timeout: 20000 });
  assert.equal(response.status(), 200);
  const { ok, data } = await response.json();
  assert.equal(ok, true);
  assert.ok(Number.isFinite(Date.parse(data.sampledAt)));
  assert.ok(Array.isArray(data.gpus));
  assert.equal(data.available, data.gpus.length > 0);
  const summary = page.locator(".project-header .gpu-summary");
  if (data.available) {
    const gpu = data.gpus[0];
    assert.ok(Number.isInteger(gpu.index) && gpu.name.trim());
    assert.equal(data.error, null);
    await summary.getByText(`GPU ${gpu.index}`, { exact: true }).waitFor();
    const memory = [gpu.memoryUsedMiB, gpu.memoryTotalMiB].map(mib => (mib / 1024).toFixed(1));
    await summary.getByText(gpu.name, { exact: true }).waitFor();
    await summary.getByText(`${memory.join(" / ")} GB`, { exact: true }).waitFor();
    assert.equal(await summary.locator("strong").getAttribute("title"), gpu.name);
  } else {
    assert.ok([null, "未找到 nvidia-smi", "GPU 遥测暂时不可用"].includes(data.error));
    await summary.getByText("运行时", { exact: true }).waitFor();
    await summary.getByText("GPU 未检测", { exact: true }).waitFor();
  }
}

async function openWizard(page, command) {
  await newTask(page).click();
  const wizard = page.getByRole("dialog", { name: "新建任务", exact: true });
  await wizard.getByRole("combobox", { name: "任务类型" }).selectOption(command);
  await wizard.getByRole("button", { name: "下一步", exact: true }).click();
  return wizard;
}

async function preflight(page, wizard, command) {
  const [response] = await Promise.all([
    page.waitForResponse(`**/api/commands/${command}/preflight`),
    wizard.getByRole("button", { name: "下一步", exact: true }).click(),
  ]);
  const payload = await response.json();
  assert.equal(response.status(), 200, payload.error?.message);
  assert.equal(payload.ok, true);
  assert.equal(payload.data.commandId, command);
  await wizard.getByText("前置检查通过", { exact: true }).waitFor();
  assert.equal(await wizard.getByRole("button", { name: "启动任务", exact: true }).isEnabled(), true);
  return payload.data.parameters;
}

test("DFL-PT-WEBUI browser E2E", { timeout: 240000 }, async (suite) => {
  const workspace = mutating ? await isolatedWorkspace() : null;
  const browser = await launch();
  suite.after(() => browser.close());

  await suite.test("首次默认中文，选择英文才加载词典，切换保留工作台", async () => {
    const context = await browser.newContext({viewport:{width:1440, height:900}});
    try {
      const page = await context.newPage();
      const catalogs = [];
      page.on("request", request => {
        if (new URL(request.url()).pathname.includes("english-catalog")) catalogs.push(request.url());
      });
      await page.goto(origin);
      await service(page, "本地服务在线").waitFor();
      assert.equal(await page.title(), "DFL-PT-WEBUI 管理台");
      assert.equal(catalogs.length, 0);
      await nav(page, "素材管理").click();
      await page.locator(".workspace-manager").waitFor();
      const desk = page.locator(".project-desk");
      await desk.getByRole("button", {name:"项目流程", exact:true}).click();
      const draft = "切换语言时保留的草稿";
      await desk.getByLabel("模板名称", {exact:true}).fill(draft);
      const languages = page.locator(".language-switch");
      await languages.getByRole("button", {name:"EN", exact:true}).click();
      await service(page, "Local service online").waitFor();
      assert.equal(await page.title(), "DFL-PT-WEBUI Console");
      assert.equal(catalogs.length, 1);
      assert.equal(await desk.getByLabel("Template name", {exact:true}).inputValue(), draft);
      await page.goto(origin);
      await service(page, "Local service online").waitFor();
      await page.goto(appUrl.href);
      await service(page, "本地服务在线").waitFor();
      assert.equal(await page.locator("html").getAttribute("lang"), "zh-CN");
    } finally { await context.close(); }
  });

  await suite.test("刷新、参数向导、工作区与遥测", async () => {
    const { context, page } = await openApp(browser);
    try {
      await page.reload({ waitUntil: "domcontentloaded" });
      await service(page, "本地服务在线").waitFor();
      assert.equal(await page.title(), "DFL-PT-WEBUI 管理台");
      await checkTelemetry(page);

      const wizard = await openWizard(page, "src.extract_faces");
      // Exercise the bundled compatibility path without optional vision assets.
      await wizard.getByRole("combobox", { name: /^检测器/ }).selectOption("s3fd");
      await wizard.getByRole("combobox", { name: /^关键点方案/ }).selectOption("fan");
      await wizard.getByRole("combobox", { name: "人脸图片尺寸" }).selectOption("128");
      const parameters = await preflight(page, wizard, "src.extract_faces");
      assert.equal(parameters.detector, "s3fd");
      assert.equal(parameters.landmarkModel, "fan");
      assert.equal(Number(parameters.imageSize), 128);
      await wizard.getByRole("button", { name: "关闭", exact: true }).click();

      await nav(page, "素材管理").click();
      const workspace = page.locator(".workspace-manager");
      for (const name of ["工作区管理", "SRC 源视频", "DST 目标视频"]) {
        await workspace.getByRole("heading", { name, exact: true }).waitFor();
      }
    } finally {
      await context.close();
    }
  });

  await suite.test("折行后的质量诊断按钮与窄窗口审计列表仍可点击", {
    skip: !process.env.DFLSN_ISOLATED_TEST_ROOT,
  }, async () => {
    const { context, page } = await openApp(browser);
    try {
      for (const [lang, width, height, overview, diagnostics] of [
        ["zh", 1280, 720, "训练总览", "质量诊断"],
        ["en", 1440, 900, "Training overview", "Quality Diagnostics"],
      ]) {
        await page.setViewportSize({ width, height });
        await page.goto(origin + "/?lang=" + lang);
        await nav(page, overview).click();
        const heading = page.locator(".training-heading");
        const button = heading.getByRole("button", { name: diagnostics, exact: true });
        await button.scrollIntoViewIfNeeded();
        const box = await button.boundingBox();
        await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
        await nav(page, diagnostics).and(page.locator('[aria-current="page"]')).waitFor();
      }
      await page.goto(appUrl.href);
      const wizard = await openWizard(page, "merge.tae");
      await wizard.getByText(/当前项目没有可用的 TAEQI2.1 模型/).waitFor();
      assert.ok(await wizard.getByRole("button", { name: "下一步" }).isDisabled());
      await page.keyboard.press("Escape");
      await nav(page, "工具").click();
      const audit = page.locator(".dataset-audit-main");
      const search = audit.getByRole("textbox", { name: "搜索审计样本" });
      for (const width of [1024, 1120, 1121]) {
        await page.setViewportSize({ width, height: 768 });
        await search.click();
        assert.ok(await search.evaluate(input => document.activeElement === input));
        const sample = audit.locator(".audit-sample button").nth(1);
        await sample.click();
        assert.equal(await sample.getAttribute("aria-pressed"), "true");
        assert.ok(await audit.locator(".audit-face-grid").evaluate(grid =>
          grid.clientHeight >= grid.querySelector("button").offsetHeight));
      }
    } finally { await context.close(); }
  });

  await suite.test("窄屏 XSeg 的侧别、保存和菜单始终在面板内", {
    skip: !process.env.DFLSN_ISOLATED_TEST_ROOT,
  }, async () => {
    const { context, page } = await openApp(browser);
    try {
      for (const lang of ["zh", "en"]) {
        await page.setViewportSize({ width: 1280, height: 720 });
        await page.goto(origin + "/?lang=" + lang);
        await nav(page, lang === "zh" ? "XSeg 遮罩" : "XSeg Masks").click();
        const editor = page.locator(".annotation-editor");
        const help = editor.locator(".annotation-help-popover summary");
        const more = editor.locator(".annotation-more-actions summary");
        const target = page.locator('.dataset-header .side-switch [aria-pressed="true"]');
        await editor.waitFor();
        for (const width of [320, 390]) {
          await page.setViewportSize({ width, height: 700 });
          await help.click();
          await editor.locator(".annotation-help-popover[open] > div").waitFor();
          assert.equal(await editor.locator(".annotation-save-button small").innerText(), await target.innerText());
          assert.ok(await editor.evaluate(el => {
            const box = el.getBoundingClientRect();
            const controls = el.querySelectorAll(".annotation-toolbar button, .annotation-help-popover > div, .annotation-actions > button");
            return [...controls].every(control => {
              const r = control.getBoundingClientRect();
              return r.left >= box.left && r.right <= box.right && r.height >= 44;
            });
          }));
          await more.click();
          await editor.locator(".annotation-more-actions[open]").waitFor();
          assert.equal(await editor.locator(".annotation-help-popover[open]").count(), 0);
          await more.press("Escape");
          assert.equal(await editor.locator("details[open]").count(), 0);
          assert.ok(await more.evaluate(el => el === document.activeElement));
        }
      }
    } finally { await context.close(); }
  });

  await suite.test("英文版审计筛选、复核视图与覆盖清单使用本地化文本", {
    skip: !process.env.DFLSN_ISOLATED_TEST_ROOT,
  }, async () => {
    const { context, page } = await openApp(browser);
    try {
      await page.goto(origin + "/?lang=en");
      await nav(page, "Tools").click();
      const issues = page.getByRole("combobox", { name: "Filter by issue" });
      await issues.waitFor();
      assert.doesNotMatch(await issues.innerText(), /\p{Script=Han}/u);
      const tabs = page.locator(".tool-lab-tabs");
      await tabs.getByRole("button", { name: "Merge review" }).click();
      for (const name of ["Split view", "Mask overlay", "Three views"]) {
        const mode = page.getByRole("button", { name, exact: true });
        await mode.click();
        assert.equal(await mode.getAttribute("aria-pressed"), "true");
        if (name !== "Three views") await page.getByRole("slider", { name: "Comparison ratio" }).waitFor();
      }
      await page.getByRole("spinbutton", { name: "Frame number", exact: true }).waitFor();
      await tabs.getByRole("button", { name: "Coverage manifest" }).click();
      const panel = page.locator(".migration-layout");
      await panel.waitFor();
      for (const entry of await panel.locator(".migration-table > button").all()) {
        await entry.click();
        assert.equal(await panel.locator(".migration-detail h3").innerText(), await entry.locator("strong").innerText());
        assert.doesNotMatch(await panel.innerText(), /\p{Script=Han}/u);
      }
      await page.setViewportSize({ width: 390, height: 844 });
      await page.locator(".tool-picker").selectOption("extract");
      const results = page.locator(".background-results-inline");
      await results.getByText(/extraction coverage check/i).first().waitFor({ timeout: 15000 });
      for (const width of [390, 320]) {
        await page.setViewportSize({ width, height: 844 });
        assert.ok(await results.evaluate(el => el.getBoundingClientRect().right <= innerWidth
          && document.documentElement.scrollWidth <= innerWidth));
      }
    } finally { await context.close(); }
  });

  await suite.test("跨窗口排队检查，关闭的向导不会补发请求", async () => {
    const { context, page } = await openApp(browser);
    const gate = Promise.withResolvers();
    const checks = [];
    try {
      const other = await context.newPage();
      await other.goto(appUrl.href);
      await service(other, "本地服务在线").waitFor();
      await context.route("**/api/commands/*/preflight", async route => {
        const commandId = new URL(route.request().url()).pathname.split("/")[3];
        checks.push(commandId);
        if (checks.length === 1) await gate.promise;
        await route.fulfill({ json: { ok: true, data: { commandId } } });
      });
      const begin = async (target, command) => {
        const wizard = await openWizard(target, command);
        await wizard.getByRole("button", { name: "下一步", exact: true }).click();
        return wizard;
      };
      const started = page.waitForRequest("**/api/commands/src.sort_faces/preflight");
      await begin(page, "src.sort_faces");
      await started;
      await page.keyboard.press("Escape");
      const waiting = "上一项检查结束后会自动检查当前任务。";
      await (await begin(other, "dst.sort_faces")).getByText(waiting).waitFor();
      await other.keyboard.press("Escape");
      const latest = await begin(page, "src.recover_names");
      await latest.getByText(waiting).waitFor();
      gate.resolve();
      await latest.getByText("前置检查通过", { exact: true }).waitFor();
      assert.deepEqual(checks, ["src.sort_faces", "src.recover_names"]);
    } finally {
      gate.resolve();
      await context.close();
    }
  });

  await suite.test("刷新后按原编号核对图像请求，不重发也不保存素材内容", {
    skip: !process.env.DFLSN_ISOLATED_TEST_ROOT,
  }, async () => {
    const { context, page } = await openApp(browser);
    const attempts = [];
    const history = [];
    try {
      // Intercept every image service endpoint, including confirmation.
      await page.route("**/api/image-service/**", route => {
        const request = route.request();
        const pathname = new URL(request.url()).pathname;
        if (pathname === "/api/image-service/settings") {
          return route.fulfill({ json: { ok: true, data: { hasKey: true, model: "fixture" } } });
        }
        if (pathname !== "/api/image-service/tasks") return route.abort();
        if (request.method() === "POST") {
          attempts.push(request.postDataJSON().requestId);
          return route.abort();
        }
        return route.fulfill({ json: { ok: true, data: history } });
      });
      const openImages = async () => {
        await nav(page, "工具").click();
        await page.locator(".tool-lab-tabs").getByRole("button", { name: "图像工具", exact: true }).click();
        await page.getByRole("button", { name: "文生图", exact: true }).click();
      };
      await openImages();
      const submit = page.getByRole("button", { name: "核对素材并生成" });
      await submit.click();
      await page.getByRole("button", { name: "确认并生成" }).click();
      const check = page.getByRole("button", { name: "只检查提交结果" });
      await check.waitFor();
      assert.equal(attempts.length, 1);
      const stored = () => page.evaluate(() => Object.entries(sessionStorage)
        .filter(([key]) => key.startsWith("dfl.imageSubmission.")).map(([, value]) => value));
      assert.deepEqual(await stored(), attempts);
      await page.reload();
      await openImages();
      await check.waitFor();
      assert.ok(await submit.isDisabled());
      const task = { id: "test-receipt", mode: "generate", status: "completed", inputs: [], results: [],
        imageUrls: [], requestId: attempts[0], createdAt: new Date().toISOString() };
      history.push(task);
      await check.click();
      await check.waitFor({ state: "hidden" });
      assert.ok(await submit.isEnabled());
      assert.deepEqual(await stored(), []);
      assert.equal(attempts.length, 1);
    } finally { await context.close(); }
  });

  await suite.test("工具搜索、窄屏筛选与任务确认边界", async () => {
    const { context, page } = await openApp(browser);
    try {
      const submissions = [];
      page.on("request", request => {
        if (request.method() === "POST") submissions.push(new URL(request.url()).pathname);
      });
      const finder = page.getByRole("combobox", { name: "搜索工具和任务" });
      await page.keyboard.press("Control+k");
      await finder.fill("命令目录");
      await finder.press("Enter");
      const catalog = page.locator(".tool-command-catalog");
      await catalog.waitFor();
      await page.setViewportSize({ width: 390, height: 844 });
      assert.equal(await page.getByRole("combobox", { name: "选择工具" }).inputValue(), "commands");
      await catalog.getByRole("combobox", { name: "任务分类" }).selectOption("sort");
      await catalog.getByRole("combobox", { name: "数据集" }).selectOption("dst");
      const matches = catalog.locator(".catalog-list button");
      assert.equal(await matches.count(), 1);
      assert.match(await matches.innerText(), /DST/);
      await page.setViewportSize({ width: 1440, height: 900 });
      await matches.click();
      const wizard = page.getByRole("dialog", { name: "新建任务" });
      await wizard.getByRole("button", { name: "更换任务" }).click();
      const search = wizard.getByRole("searchbox", { name: "搜索任务" });
      await search.fill("not-a-real-task");
      const next = wizard.getByRole("button", { name: "下一步" });
      assert.equal(await next.isDisabled(), true);
      await search.fill("src.sort_faces");
      await wizard.locator(".wizard-matches button").click();
      assert.equal(await next.isEnabled(), true);
      await page.keyboard.press("Escape");
      await page.keyboard.press("Control+k");
      await finder.fill("ffprobe");
      await finder.press("Enter");
      await page.getByRole("button", { name: "检查工具链" }).waitFor();
      assert.equal(submissions.includes("/api/jobs"), false);
      assert.equal(submissions.includes("/api/system/toolchain"), false);
    } finally {
      await context.close();
    }
  });

  await suite.test("素材导入前可取消，历史任务先复核再启动", async () => {
    const { context, page } = await openApp(browser);
    try {
      const submissions = [];
      await page.route(url => url.pathname.startsWith("/api/workspace/import/") || url.pathname.startsWith("/api/jobs"), route => {
        const request = route.request();
        if (request.method() !== "GET") {
          submissions.push(request.url());
          return route.abort();
        }
        if (new URL(request.url()).pathname !== "/api/jobs") return route.fallback();
        const data = Array.from({ length: 26 }, (_, i) => ({
          id: "example-" + i, commandId: "dst.sort_faces", label: "排序 DST aligned", category: "sort",
          state: i === 24 ? "failed" : "succeeded", error: i === 24 ? "样本读取失败" : null,
          createdAt: "2026-12-13T00:00:00Z", endedAt: "2026-12-13T00:01:00Z", parameters: {}, sequence: 0, paths: {},
        }));
        return route.fulfill({ json: { ok: true, data } });
      });
      await nav(page, "素材管理").click();
      // A retained snapshot can render while the fresh inventory is in flight.
      // setInputFiles alone does not wait for the input to be enabled.
      await page.locator(".workspace-manager-header").getByRole("button", { name:"刷新", exact:true }).waitFor();
      const file = page.getByLabel("选择 SRC 视频文件").and(page.locator("input:enabled"));
      await file.setInputFiles({ name: "empty.mp4", mimeType: "video/mp4", buffer: Buffer.alloc(0) });
      await page.getByText("视频文件为空，请重新选择。").waitFor();
      await file.setInputFiles({ name: "example.mp4", mimeType: "video/mp4", buffer: Buffer.from("preview") });
      await page.locator(".material-impact").waitFor();
      await page.keyboard.press("Escape");
      await page.getByRole("button", { name: "任务队列", exact: true }).click();
      const queue = page.getByRole("dialog", { name: "任务队列与恢复" });
      await queue.getByRole("button", { name: "刷新", exact: true }).click();
      await queue.getByRole("button", { name: /需处理\s*1$/ }).click();
      await queue.getByText("样本读取失败", { exact: true }).waitFor();
      assert.equal(await queue.locator("article").count(), 1);
      await queue.getByRole("button", { name: "重新配置" }).click();
      await page.getByRole("button", { name: "更换任务" }).waitFor();
      assert.deepEqual(submissions, []);
    } finally { await context.close(); }
  });

  await suite.test("断线后轮询恢复", async () => {
    const { context, page } = await openApp(browser);
    try {
      // Keep the outage in place until the running app detects it by polling.
      const health = "**/api/health";
      const outage = route => route.fulfill({
        status: 503,
        json: { ok: false, error: { code: "E2E_DISCONNECT", message: "模拟 Runtime 重启" } },
      });
      await page.route(health, outage);
      await page.waitForResponse(r => new URL(r.url()).pathname === "/api/health" && r.status() === 503);
      await service(page, "服务离线，当前显示上次同步的任务状态。").waitFor({ timeout: 10000 });
      assert.equal(await newTask(page).isDisabled(), true);
      const [recovered] = await Promise.all([
        page.waitForResponse(r => new URL(r.url()).pathname === "/api/health" && r.ok(), { timeout: 12000 }),
        page.unroute(health, outage),
      ]);
      assert.equal((await recovered.json()).ok, true);
      await service(page, "本地服务在线").waitFor({ timeout: 12000 });
      assert.equal(await newTask(page).isEnabled(), true);
    } finally {
      await context.close();
    }
  });

  await suite.test("SRC / DST 姿态对比保留单库审查", async () => {
    const { context, page } = await openApp(browser);
    try {
      await nav(page, "工具").click();
      const tools = page.getByRole("navigation", { name: "工具实验室视图" });
      await tools.getByRole("button", { name: "姿态图谱", exact: true }).click();
      const views = page.getByRole("group", { name: "姿态图谱视图" });
      const compare = views.getByRole("button", { name: "对比", exact: true });
      await compare.waitFor({ state: "visible", timeout: 120000 });
      assert.equal(await compare.getAttribute("aria-pressed"), "true");
      await page.getByText("SRC / DST 姿态占比差", { exact: true }).waitFor();
      await page.getByText("姿态匹配", { exact: true }).waitFor();

      const src = views.getByRole("button", { name: "SRC", exact: true });
      await src.click();
      await page.getByText("SRC · 左右角 Yaw", { exact: true }).waitFor();
      assert.equal(await src.getAttribute("aria-pressed"), "true");
      const quality = page.getByRole("group", { name: "图谱指标" })
        .getByRole("button", { name: "清晰度", exact: true });
      await quality.click();
      assert.equal(await quality.getAttribute("aria-pressed"), "true");
    } finally {
      await context.close();
    }
  });

  await suite.test("重复选择当前人脸保留预览与未保存的 XSeg 标注", async (t) => {
    const { context, page } = await openApp(browser);
    try {
      await nav(page, "SRC 数据").click();
      await page.getByRole("heading", { name: "SRC 数据集", exact: true }).waitFor();
      const active = page.locator(".asset-thumbnail.is-active");
      const empty = page.getByText("尚未生成 aligned JPG。", { exact: true });
      await active.or(empty).waitFor();
      if (await empty.isVisible()) return t.skip("requires an aligned SRC image");
      const name = await active.locator("span").innerText();
      await page.locator(".asset-preview-canvas").waitFor();
      await active.click();
      await page.locator(".asset-preview-canvas").waitFor();
      assert.equal(await active.locator("span").innerText(), name);
      assert.equal(await page.locator(".asset-detail-loading").count(), 0);

      await page.getByRole("toolbar", { name: "素材操作" })
        .getByRole("button", { name: "XSeg 编辑", exact: true }).click();
      await page.getByRole("heading", { name: "XSeg Web 遮罩编辑器" }).waitFor();
      const canvas = page.getByRole("group", { name: `${name} XSeg 多边形编辑器`, exact: true });
      await canvas.waitFor();
      const draft = page.getByRole("toolbar", { name: "遮罩编辑工具" })
        .getByText("1 点待闭合", { exact: true });
      const box = await canvas.boundingBox();
      await canvas.click({ position: { x: box.width / 2, y: box.height / 2 } });
      await draft.waitFor();
      let askedToDiscard = false;
      page.on("dialog", async dialog => { askedToDiscard = true; await dialog.dismiss(); });
      await active.click();
      assert.equal(await active.locator("span").innerText(), name);
      assert.equal(await canvas.getAttribute("aria-label"), `${name} XSeg 多边形编辑器`);
      await draft.waitFor();
      assert.equal(askedToDiscard, false);
      // The draft remains in memory only; closing this context never writes JPG.
    } finally { await context.close(); }
  });

  await suite.test("ME 模型创建、实时预览与保存式停止", { skip: !mutating }, async () => {
    const { context, page } = await openApp(browser, workspace);
    let jobId;
    try {
      const wizard = await openWizard(page, "train.me");
      await wizard.getByRole("combobox", { name: "使用模型" }).selectOption("__new__");
      await wizard.getByRole("textbox", { name: "新模型名称" }).fill(modelName);
      await wizard.getByRole("combobox", { name: "模型分辨率" }).selectOption("64");
      await wizard.getByRole("spinbutton", { name: /^Batch size/ }).fill("1");
      await wizard.getByRole("spinbutton", { name: /^目标迭代/ }).fill(String(targetIterations));
      await wizard.getByRole("checkbox", { name: /^达到目标后自动保存并停止/ }).check();
      await wizard.getByRole("combobox", { name: /^运行设备/ }).selectOption(device);
      assert.equal(await wizard.getByRole("button", { name: "保留 CLI 问答", disabled: false }).count(), 0);
      const parameters = await preflight(page, wizard, "train.me");
      assert.ok(isSmokeConfig(parameters));
      await page.route("**/api/jobs/*/control", route =>
        jobId && route.request().url() === new URL(`/api/jobs/${jobId}/control`, appUrl).href
          && route.request().postDataJSON()?.operation === "close" ? route.continue() : route.abort());
      const [created] = await Promise.all([
        page.waitForResponse(r => r.request().method() === "POST" && new URL(r.url()).pathname === "/api/jobs"),
        wizard.getByRole("button", { name: "启动任务", exact: true }).click(),
      ]);
      assert.equal(created.status(), 201);
      const { data: job } = await created.json();
      assertSmokeJob(job, workspace);
      jobId = job.id;
      await wizard.waitFor({ state: "hidden" });
      await nav(page, "训练总览").click();
      const trainingPanel = page.locator(".training-panel");
      await trainingPanel.locator(".status-pill").filter({ hasText: /^\s*运行中\s*$/ }).waitFor({ timeout: 60000 });
      const preview = trainingPanel.getByRole("img", { name: "ME 最新训练预览" });
      await preview.waitFor({ timeout: 60000 });
      assert.equal(new URL(await preview.getAttribute("src"), appUrl).pathname, `/api/jobs/${jobId}/preview`);
      await trainingPanel.getByRole("button", { name: "安全停止", exact: true }).click();
      await page.getByRole("button", { name: "确认安全停止", exact: true }).click();
      await trainingPanel.locator(".status-pill").filter({ hasText: /^\s*已安全停止\s*$/ }).waitFor({ timeout: 90000 });
      const collapsedConsole = page.locator(".runtime-console.is-collapsed .console-title-button");
      if (await collapsedConsole.count()) await collapsedConsole.click();
      await page.getByRole("tab", { name: /ME.*已安全停止/ }).first().click();
      await page.getByLabel("任务终端输出").filter({ hasText: /任务结束 · cancelled · exit 0/ }).waitFor();
    } finally {
      try {
        if (jobId) await closeIfActive(context.request, workspace, jobId);
      } finally {
        await context.close();
      }
    }
  });
});
