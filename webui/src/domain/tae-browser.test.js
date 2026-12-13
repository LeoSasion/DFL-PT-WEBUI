import assert from "node:assert/strict";
import test from "node:test";
import { chromium } from "playwright";
import { listCommands } from "../../server/command-registry.mjs";
import { mkdtemp } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";
import react from "@vitejs/plugin-react";

const commands = listCommands().filter(command => ["train.me", "train.tae", "merge.tae", "merge.preview_tae", "evaluate.tae"].includes(command.id));

async function browserInstance() {
  for (const channel of [undefined, "msedge", "chrome"]) {
    try { return await chromium.launch({ headless: true, ...(channel ? { channel } : {}) }); } catch { /* Try installed fallback. */ }
  }
  throw new Error("No browser available for TAE UI smoke test");
}

test("TAE WebUI config, resume and controls use their separate model contract", { timeout: 120000 }, async t => {
  const evidence = process.env.DFL_TAE_QA_ROOT || await mkdtemp(path.join(os.tmpdir(), "dfl-tae-ui-"));
  const server = await createServer({ root: fileURLToPath(new URL("../../", import.meta.url)),
    configFile: false, cacheDir: path.join(evidence, "vite-cache"), plugins: [react()],
    server: { host: "127.0.0.1", port: 0, hmr: false },
    // The fixture's HTML is fulfilled by Playwright, outside Vite's dependency scan.
    optimizeDeps: { include: ["react", "react-dom/client", "@tabler/icons-react", "recharts"] } });
  t.after(() => server.close());
  await server.listen();
  const origin = "http://127.0.0.1:" + server.httpServer.address().port;
  const browser = await browserInstance();
  const context = await browser.newContext({ viewport: { width: 1440, height: 1000 }, locale: "zh-CN" });
  const page = await context.newPage();
  page.setDefaultTimeout(20000);
  const pageErrors = [];
  page.on("pageerror", error => pageErrors.push(error.message));
  let fixture = { commands, models: [] };
  await page.route("**/__tae_ui*", route => route.fulfill({ contentType: "text/html; charset=utf-8", body: `<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"></head><body><div id="root"></div>
    <script>window.taeFixture=${JSON.stringify(fixture).replaceAll("<", "\\u003c")}</script>
    <script type="module">import RefreshRuntime from '/@react-refresh';RefreshRuntime.injectIntoGlobalHook(window);window.$RefreshReg$=()=>{};window.$RefreshSig$=()=>type=>type;window.__vite_plugin_react_preamble_installed__=true;await import('/src/__tests__/tae-ui-fixture.jsx')</script></body></html>` }));
  try {
    await page.goto(`${origin}/__tae_ui?lang=zh`);
    const h3Fields = page.getByRole("region", { name: "TAEQI2.1 训练配置" });
    await h3Fields.waitFor();
    const resolutionInput = page.locator('select[id$="-resolution"]');
    assert.equal(await resolutionInput.inputValue(), "256");
    assert.deepEqual(await resolutionInput.locator("option").evaluateAll(options => options.map(option => option.value)), ["256", "448", "512", "640", "832"]);
    assert.equal(await page.locator('input[id$="-resolution"]').count(), 0);
    for (const size of ["448", "640", "832", "256"]) {
      await resolutionInput.selectOption(size);
      assert.equal(await resolutionInput.inputValue(), size);
    }
    const decoder = page.locator('select[id$="-decoder_mode"]');
    assert.equal(await decoder.inputValue(), 'frozen');
    for (const mode of ['tail','full','frozen']) {
      await decoder.selectOption(mode);
      assert.equal(await decoder.inputValue(), mode);
    }
    const vaeInput = page.locator('input[id$="-vae_weights"]');
    await vaeInput.fill("E:\\weights\\taeqi2_1.safetensors");
    await page.getByRole("textbox", { name: /新模型名称/ }).fill("h3-ui-contract");
    await page.screenshot({ path: path.join(evidence, "tae-configuration.png"), fullPage: true });
    await page.getByRole("button", { name: "下一步", exact: true }).click();
    await page.getByText("前置检查通过", { exact: true }).waitFor();
    const preflight = await page.evaluate(() => window.taePreflight);
    assert.equal(preflight.commandId, "train.tae");
    assert.equal(preflight.options.parameters.vae_weights, "E:\\weights\\taeqi2_1.safetensors");
    assert.equal(preflight.options.parameters.resolution, 256);
    assert.equal(preflight.options.parameters.half_resolution_probability, 0);
    assert.equal(preflight.options.parameters.inter_dims, 256);
    assert.equal(preflight.options.parameters.archi, undefined);
    assert.equal(await page.getByRole("button", { name: "启动任务", exact: true }).isEnabled(), true);

    fixture = { commands, models: [{ name: "saved-h3", type: "TAE", format: "tae-liae-pytorch", files: ["tae.pt"],
      config: { resolution: 448, batch_size: 2, random_flip: false }, vae_weights: "E:\\weights\\saved.safetensors" }] };
    await page.reload();
    await page.getByRole("region", { name: "TAEQI2.1 训练配置" }).waitFor();
    assert.equal(await resolutionInput.inputValue(), "448");
    assert.equal(await resolutionInput.isDisabled(), true);
    assert.equal(await decoder.isDisabled(), false);
    await decoder.selectOption('tail');
    assert.equal(await vaeInput.inputValue(), "E:\\weights\\saved.safetensors");
    assert.equal(await vaeInput.isDisabled(), false);
    await vaeInput.fill("E:\\moved\\saved.safetensors");
    await page.getByRole("button", { name: "下一步", exact: true }).click();
    await page.getByText("前置检查通过", { exact: true }).waitFor();
    assert.equal((await page.evaluate(() => window.taePreflight)).options.parameters.vae_weights, "E:\\moved\\saved.safetensors");
    await page.getByRole("button", { name: "上一步", exact: true }).click();
    await page.getByRole("button", { name: "更换任务", exact: true }).click();
    await page.getByRole("combobox", { name: "任务类型", exact: true }).selectOption("train.me");
    await page.getByRole("button", { name: "下一步", exact: true }).click();
    await page.getByRole("region", { name: "ME 训练配置", exact: true }).waitFor();
    assert.equal(await page.getByRole("region", { name: "TAEQI2.1 训练配置" }).count(), 0);
    assert.equal(await page.getByRole("combobox", { name: "使用模型", exact: true }).inputValue(), "__new__");

    const weights = { status: "missing", targetPath: "E:/fixture/weights.safetensors", path: "E:/fixture/weights.safetensors",
      expectedBytes: 30591264, expectedSha256: "c".repeat(64), sourceUrl: "https://example.invalid/weights" };
    const base = { name: "tiny-pretraining", type: "TAE", format: "tae-liae-pytorch", files: ["tae.pt"], ready: true,
      config: { resolution: 512, inter_dims: 384, hidden_dims: 96, face_type: "wf" }, training_mode: "pretraining", iteration: 37 };
    const initialization = { kind: "tae-pretraining", model_name: base.name, iteration: 37,
      checkpoint_sha256: "a".repeat(64), vae_sha256: weights.expectedSha256 };
    const relocated = "E:/fixture/moved.safetensors";
    let verifiedPath;
    await page.route("**/api/tools/tae-weights/verify", route => {
      verifiedPath = route.request().postDataJSON().path;
      return route.fulfill({ json: { ok: true, data: { ...weights, path: verifiedPath,
        status: verifiedPath === relocated ? "verified" : "invalid" } } });
    });
    fixture = { commands, weights, models: [base], initialization };
    await page.reload();
    const modelChoice = page.getByRole("combobox", { name: "使用模型", exact: true });
    const sourceChoice = page.getByRole("combobox", { name: "从预训练底模新建身份模型" });
    await modelChoice.selectOption("__new__");
    await sourceChoice.selectOption(base.name);
    assert.equal(await resolutionInput.inputValue(), "512");
    assert.equal(await resolutionInput.isDisabled(), true);
    assert.equal(await page.locator('input[id$="-inter_dims"]').isDisabled(), true);
    await page.getByRole("textbox", { name: /新模型名称/ }).fill("Tiny-Pretraining");
    assert.equal(await page.getByRole("button", { name: "下一步", exact: true }).isEnabled(), false);
    await page.getByRole("textbox", { name: /新模型名称/ }).fill("fresh");
    await page.getByRole("button", { name: "重新校验权重" }).click();
    await page.getByText("权重不可读、大小或摘要不匹配。").waitFor();
    await vaeInput.fill(relocated);
    await page.getByRole("button", { name: "校验权重", exact: true }).click();
    await page.getByText("权重大小和 SHA-256 已匹配").waitFor();
    assert.equal(verifiedPath, relocated);
    await vaeInput.fill("");
    assert.equal(await page.getByText("权重大小和 SHA-256 已匹配").count(), 0);
    await vaeInput.fill(relocated);
    await sourceChoice.scrollIntoViewIfNeeded();
    await page.screenshot({ path: path.join(evidence, "parent-selection.png") });
    await page.getByRole("button", { name: "下一步", exact: true }).click();
    await page.getByText(initialization.checkpoint_sha256, { exact: true }).waitFor();
    await page.screenshot({ path: path.join(evidence, "parent-confirmation.png") });
    assert.equal((await page.evaluate(() => window.taePreflight)).options.parameters.initializeSha256, "");
    await page.getByRole("button", { name: "启动任务", exact: true }).click();
    const submitted = await page.evaluate(() => window.taeSubmission.parameters);
    assert.deepEqual([submitted.initializeFrom, submitted.initializeSha256, submitted.forceModelName, submitted.inter_dims,
      submitted.silentStart, submitted.pretraining], [base.name, initialization.checkpoint_sha256, "fresh", 384, false, false]);
    await page.getByRole("button", { name: "上一步", exact: true }).click();
    await modelChoice.selectOption(base.name);
    assert.equal(await sourceChoice.count(), 0);
    await modelChoice.selectOption("__new__");
    assert.equal(await sourceChoice.inputValue(), "");
    assert.equal(await resolutionInput.isDisabled(), false);

    fixture = { commands, models: [base], initialParameters: { forceModelName: "fresh", initializeFrom: base.name } };
    await page.reload();
    await page.getByRole("button", { name: "下一步", exact: true }).click();
    await page.getByText("前置检查未通过", { exact: true }).waitFor();
    assert.equal(await page.getByRole("button", { name: "启动任务", exact: true }).isEnabled(), false);

    const modelKey = "tiny-tae";
    const model = { ...base, evaluationModelKey: modelKey };
    const manifest = { manifestId: "d".repeat(24), modelClass: "TAE", evaluationMode: "pretraining-holdout" };
    const report = { mode: manifest.evaluationMode, checkpointSha256: "e".repeat(64),
      comparisonKey: "b".repeat(64), nonComparableMetrics: [], identityIndependentHoldoutVerified: false,
      reconstruction: { src: { maskedMse: 0.018 }, dst: { maskedMse: 0.01 } }, swap: { sharpnessRatio: 0.94 },
      masks: { srcDice: 0.88, dstDice: 0.9, swapDice: 0.91 }, coverage: {
        src: { sampleCount: 5, selectedCells: 2, occupiedCells: 3 }, dst: { sampleCount: 4, selectedCells: 3, occupiedCells: 4 } } };
    const snapshot = { modelKey, manifestId: manifest.manifestId, snapshotId: "iter-00000037-12345678",
      createdAt: "2026-01-01T00:00:00Z", iteration: 37, samples: [], modelSignature: { modelClass: "TAE" },
      metricSchemaVersion: 1, evaluation: report };
    const snapshots = [snapshot];
    await page.route("**/api/training-evaluations/**", route => {
      const url = new URL(route.request().url());
      const id = url.pathname.split("/").at(-1);
      const data = id === "manifests" ? { manifests: [manifest] } : id === "snapshots" ? { snapshots }
        : snapshots.find(item => item.snapshotId === id);
      return route.fulfill({ json: { ok: true, data } });
    });
    fixture = { mode: "diagnostics", commands, models: [model] };
    await page.reload();
    await page.getByText("重建误差", { exact: true }).waitFor();
    await page.screenshot({ path: path.join(evidence, "holdout-summary.png") });
    await page.getByRole("button", { name: "生成评估快照" }).click();
    const action = await page.evaluate(() => window.opened);
    assert.equal(action.commandId, "evaluate.tae");
    assert.deepEqual(action.parameters, { manifestId: manifest.manifestId, evaluationMode: manifest.evaluationMode, forceModelName: base.name });
    snapshots.push({ ...snapshot, snapshotId: "iter-00000038-12345678", iteration: 38,
      evaluation: { ...report, nonComparableMetrics: ["reconstruction.dst.maskedMse"] } });
    await page.reload();
    await page.locator(".tae-evaluation-summary summary").click();
    await page.getByText(/以下指标缺少有效值/).waitFor();
    await page.getByText("比较条件未满足", { exact: true }).waitFor();
    await page.getByRole("button", { name: "DST 换脸" }).click();
    await page.getByText("快照可比较", { exact: true }).waitFor();
    fixture = { commands, models: [model], taskType: action.commandId, initialParameters: action.parameters, evaluation: report };
    await page.reload();
    await page.getByText(manifest.manifestId, { exact: true }).waitFor();
    assert.equal(await page.getByRole("textbox", { name: "评测 SRC 人脸集" }).count(), 0);
    await page.getByRole("button", { name: "下一步", exact: true }).click();
    await page.getByText(report.checkpointSha256, { exact: true }).waitFor();
    await page.getByRole("button", { name: "启动任务", exact: true }).click();
    assert.equal((await page.evaluate(() => window.taeSubmission.parameters)).checkpointSha256, report.checkpointSha256);

    const previewJob = { id: "tiny-preview", commandId: "merge.preview_tae", state: "completed", createdAt: snapshot.createdAt,
      parameters: { frameStart: 1, frameCount: 1, forceModelName: base.name, vae_weights: relocated } };
    fixture = { mode: "preview", models: [model], jobs: [previewJob] };
    const preview = { modelClass: "TAE", modelName: base.name, modelSha256: report.checkpointSha256, vaeSha256: weights.expectedSha256,
      checkpointIteration: 37, requestedParameters: { mode: "overlay" }, alignedPath: "data_dst/aligned", frameStart: 1, frameCount: 1, totalSourceFrames: 20 };
    await page.route("**/api/tools/merge-preview/*", route => route.fulfill({ json: { ok: true,
      data: { jobId: previewJob.id, status: "complete", preview, items: [{ name: "00001.jpg" }], completeCount: 1 } } }));
    await page.reload();
    await page.getByRole("button", { name: "配置合成小样" }).click();
    assert.equal((await page.evaluate(() => window.opened)).commandId, "merge.preview_tae");
    await page.getByRole("button", { name: "按相同参数配置全片合成" }).click();
    const full = await page.evaluate(() => window.opened);
    assert.deepEqual([full.commandId, full.parameters.previewJobId, full.parameters.vae_weights],
      ["merge.tae", previewJob.id, relocated]);
    preview.modelClass = "ME";
    await page.reload();
    await page.getByText("小样回执与所选任务的模型不匹配。").waitFor();
    assert.equal(await page.getByRole("button", { name: "按相同参数配置全片合成" }).count(), 0);
    fixture = { commands, models: [model], taskType: full.commandId, initialParameters: full.parameters };
    await page.reload();
    await page.getByRole("button", { name: "清除小样绑定，保留当前参数" }).click();
    await page.getByRole("button", { name: "下一步", exact: true }).click();
    await page.getByText("前置检查通过", { exact: true }).waitFor();
    assert.equal((await page.evaluate(() => window.taePreflight)).options.parameters.previewJobId, "");

    fixture = { mode: "controls", commands, models: [] };
    await page.reload();
    await page.getByRole("heading", { name: "训练任务 · TAEQI2.1" }).waitFor();
    assert.equal(await page.getByRole("button", { name: "保存", exact: true }).count(), 1);
    assert.equal(await page.getByRole("button", { name: "刷新预览", exact: true }).count(), 1);
    assert.equal(await page.getByRole("button", { name: "安全停止", exact: true }).count(), 1);
    assert.equal(await page.getByRole("button", { name: "备份", exact: true }).count(), 0);
    assert.equal(await page.getByRole("button", { name: "评估快照", exact: true }).count(), 0);
    assert.deepEqual(pageErrors, []);
  } catch (error) {
    console.error((await page.locator("body").innerText()).slice(0, 6000));
    console.error("browser errors", pageErrors);
    throw error;
  } finally {
    await context.close();
    await browser.close();
  }
});
