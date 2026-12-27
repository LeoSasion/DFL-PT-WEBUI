import assert from "node:assert/strict";
import { mkdtemp, readFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { listCommands } from "../server/command-registry.mjs";
import { startWorkstationFixture } from "./workstation-fixture.mjs";

const fixture = `
const ready = new URLSearchParams(location.search).has("results");
const modifiedAt = "2026-12-12T01:00:00Z";
const clip = name => ({ name, path: "demo/" + name, modifiedAt, width: 512, height: 512,
  durationSeconds: 2, bytes: 20480, extension: name.slice(-4), url: "/clips/" + name });
const model = { type: "ME", name: "fixture-model", format: "me-pytorch", ready: true,
  files: ["me.pt"], fileCount: 2, bytes: 2048, modifiedAt };
const preview = { id: "sample-1", commandId: "merge.preview_me", label: "ME", state: "succeeded",
  createdAt: modifiedAt, endedAt: modifiedAt, controls: [], sequence: 1,
  parameters: { forceModelName: model.name, frameStart: 5, frameCount: 3 } };
jobs = ready ? [preview] : [];
if (new URLSearchParams(location.search).has("queue")) {
  jobs = [
    { ...preview, id: "sample-2", createdAt: "2026-12-12T02:00:00Z" },
    preview,
    { ...preview, id: "frames", commandId: "src.extract_frames", state: "failed", error: "Missing clip",
      parameters: { outputExt: "png", fps: 24, unknown: "not displayed" } },
    { ...preview, id: "faces", commandId: "dst.sort_faces", parameters: {} },
    { ...preview, id: "copy", commandId: "src.extract_restored", parameters: { restorationTaskId: "rst-sample" } },
    { ...preview, id: "creation", commandId: "train.me", parameters: {
      forceModelName: model.name, silentStart: false, initializeFrom: "parent", resolution: 256 } },
  ];
  model.config = { resolution: 128, batch_size: 2 };
}
const media = window.__media = {
  saves: 0,
  workflowReads: 0,
  preserves: 0,
  moves: [],
  scans: [],
  recovery: [],
  workspace: {
    root: projectRoot, projectId: "render-fixture", models: ready ? [model] : [],
    materials: ready ? { src: clip("data_src.mp4"), dst: clip("data_dst.mp4") } : { dst: clip("data_dst.mp4") },
    datasets: Object.fromEntries(["srcFrames", "dstFrames", "srcFaces", "dstFaces", "merged", "mergedMask"]
      .map(key => [key, { count: ready || key === "srcFrames" ? 12 : 0 }])),
    roles: ready ? { src: { current: true, name: "A" }, dst: { current: false, name: "B" } } : {},
    readiness: { me: ready, frames: ready, faces: ready, materials: ready, merged: ready, frameIdsMatch: ready, encoded: ready },
    outputs: ready ? ["result.mp4", "result_mask.mp4", "result.nut", "result_mask.nut"].map(clip) : [],
  },
  receipt: {
    jobId: preview.id, status: "complete", completeCount: 3, outputLocation: "demo",
    preview: { modelClass: "ME", modelName: model.name, frameStart: 5, frameCount: 3, totalSourceFrames: 12 },
    items: [5, 6, 7].map(n => ({ name: n + ".png", sourceUrl: "/frames/source" + n,
      mergedUrl: "/frames/merged" + n, maskUrl: "/frames/mask" + n })),
  },
};
if (new URLSearchParams(location.search).has("publishing")) {
  media.workspace.videoDeliveryPending = { commandId: "encode.quality" };
  const uncertain = new URLSearchParams(location.search).has("uncertain");
  jobs = [{ ...preview, id: "live-export", commandId: "encode.quality", exitUnconfirmed: uncertain,
    state: uncertain ? "orphaned" : "running", endedAt: null }];
}
const alignedAssets = runtimeApi.alignedAssets;
Object.assign(runtimeApi, {
  pendingReview: async () => ({ projectId: "render-fixture", roles: [], edits: [], media: [], jobs: [],
    deliveries: [], issues: [], materials: [], frames: [] }),
  operations: async () => {
    if (media.unrelated) {
      const rows = media.unrelated;
      media.unrelated = null;
      media.checkedUnrelated = true;
      return rows;
    }
    return media.delivery ? [media.delivery] : [];
  },
  resumeOperation: async (id,{ onProgress,signal }) => {
    const row = media.delivery;
    if (row?.id !== id) throw new Error("Wrong operation");
    onProgress({ ...row });
    if (row.status === "cancelled") throw new Error("Cancelled");
    if (media.loseRead) {
      media.loseRead = false;
      throw new Error("Fixture progress unavailable");
    }
    if (row.status === "running") await new Promise((_,reject) => signal.addEventListener("abort",()=>reject(signal.reason)));
    return row.result;
  },
  cancelOperation: async id => {
    if (id !== media.delivery?.id) throw new Error("Wrong cancel");
    media.delivery.status = "cancelled";
    return { ...media.delivery };
  },
  desk: async (route, body) => {
    if (route === "workflow" && body === undefined) {
      const attempt = ++media.workflowReads;
      if (attempt === 2) throw new Error("Fixture disconnected");
      return { revision: attempt, templates: [], run: {
        name: "流程 A", status: attempt === 1 ? "running" : "interrupted",
        resumeBlocked: attempt > 1, index: 0, steps: [{ id: "src.extract_frames" }], results: [],
      } };
    }
    if (route === "versions") return media.versions ?? [];
    if (route === "preserve") {
      media.preserves++;
      if (media.acceptCopy) {
        media.delivery = { id:"op-delivery-copy",status:"running",label:"保留导出版本",kind:"delivery-preserve",
          percent:42,stage:"复制成片与遮罩",cancellable:true,resultTarget:{...body,projectKey:projectRoot} };
      }
      if (!media.acceptCopy) {
        media.firstRequestId = body.requestId;
        const other = { id:"op-other",status:"running",kind:"delivery-preserve" };
        media.unrelated = [
          { ...other,resultTarget:{ ...body,projectKey:"another-project" } },
          { ...other,resultTarget:{ ...body,projectKey:projectRoot,requestId:"unrelated" } },
        ];
        throw Object.assign(new Error("No receipt"), { retryable:true });
      }
      media.retriedRequestId = body.requestId;
      throw new Error("No receipt");
    }
    if (route === "track") {
      return new Promise(resolve => { media.finishTrack = () => resolve({
        polygons: [{ type: "include", points: [[5,5],[8,10],[8,7]] }],
      }); });
    }
    throw new Error("Unexpected desk request " + route);
  },
  trainingInputs: async () => ({ projectKey: projectRoot, sides: {
    src: { path: "data_src/aligned", valid: true }, dst: { path: "data_dst/aligned", valid: true } } }),
  bestFacesetPlans: async () => [],
  commands: async () => ${JSON.stringify(listCommands())},
  workspace: async () => {
    if (media.pauseRead) await media.pauseRead;
    if (media.readFailed) throw new Error("Fixture read failure");
    return structuredClone(media.workspace);
  },
  alignedAssets: async (side, { offset = 0, limit = 200 } = {}) => {
    media.scans.push(side);
    if (media.scanFailed) throw new Error("Fixture scan failure");
    const names = Array.from({ length: media.paged ? 201 : 1 }, (_, i) => side + "-test" + i + ".jpg")
      .filter(name => !media.recovery.some(item => item.name === name));
    const total = names.length;
    if (ready) return { side, total, offset, limit,
      items: Array.from({ length: Math.min(limit, total - offset) }, (_, index) => ({
        name: names[offset + index], revision:"a".repeat(20), imageUrl: "/frames/face", hasDflMetadata: Boolean(media.annotated),
        polygonCount: 0, pointCount: 0,
      })) };
    return alignedAssets(side);
  },
  alignedQuarantine: async side => {
    media.recoveryReads = (media.recoveryReads ?? 0) + 1;
    if (media.pauseRecovery) await media.pauseRecovery;
    const items = media.recovery.filter(item => item.side === side);
    return { side, total: items.length, items, offset: 0, limit: 200 };
  },
  quarantineAligned: async (side, name) => {
    media.moves.push([side, name]);
    media.recovery.push({ side, name, token: "token-01", imageUrl: "/frames/face" });
    if (media.lostResponse) throw new Error("No response");
  },
  previewAlignedRestore: async () => ({trusted:true,conflicts:[],storage:{ready:true,requiredBytes:1,usableBytes:2,reserveBytes:1}}),
  restoreAligned: async (side, token, name) => {
    media.moves.push([side, token, name]);
    media.recovery = media.recovery.filter(item => item.token !== token);
  },
  alignedAnnotation: async (_, name) => ({ name, width: 100, height: 100, polygons: [], revision:"a".repeat(64) }),
  saveAlignedAnnotation: async () => { media.saves++; return { polygonCount: 0 }; },
  materialArchives: async () => [],
  mergePreview: async id => {
    media.lastPreview = id;
    return structuredClone(media.receipt);
  },
});
`;

// Only local, tracked tutorial videos are served. Seeking needs the same byte
// range responses as the workstation. All other API or write attempts fail.
async function intercept(page, origin, issues) {
  const clips = new Map();
  for (const name of ["result.mp4", "result_mask.mp4"]) {
    clips.set(name, await readFile(new URL("../../docs/tutorials/me-e2e-20261212/media/" + name, import.meta.url)));
  }
  await page.route("**/*", route => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.origin === origin && request.method() === "GET") {
      const file = url.pathname;
      if (file.startsWith("/frames/") || /^\/api\/assets\/(src|dst)\/poster$/.test(file)) {
        const width = file === "/frames/mismatch" ? 150 : file.endsWith("5") ? 40 : file.endsWith("7") ? 200 : 100;
        return route.fulfill({ contentType: "image/svg+xml", body: '<svg xmlns="http://www.w3.org/2000/svg" width="' + width + '" height="100"><rect width="100%" height="100%" fill="teal"/></svg>' });
      }
      const video = /^\/api\/workspace\/materials\/(src|dst)$/.test(file) ? clips.get("result.mp4")
        : file.startsWith("/clips/") && clips.get(file.slice(7));
      if (video) {
        const range = request.headers().range?.match(/^bytes=(\d+)-(\d*)$/);
        if (!range) return route.fulfill({ contentType: "video/mp4", body: video });
        const start = Number(range[1]);
        const end = Math.min(Number(range[2] || video.length - 1), video.length - 1);
        return route.fulfill({ status: 206, contentType: "video/mp4", body: video.subarray(start, end + 1),
          headers: { "Accept-Ranges": "bytes", "Content-Range": `bytes ${start}-${end}/${video.length}` } });
      }
      if (!file.startsWith("/api/")) return route.continue();
    }
    issues.push(request.method() + " " + url.href);
    return route.abort();
  });
}

async function navigate(page, groupIndex, itemIndex) {
  await page.locator(".environment-badge svg").waitFor({ state: "attached" });
  const group = page.locator(".sidebar-group").nth(groupIndex);
  const button = group.locator(".nav-item").nth(itemIndex);
  if (!await button.isVisible()) await group.locator(".sidebar-group-title").click();
  await button.click();
}

async function checkLayout(page) {
  const problems = await page.evaluate(() => {
    const clipped = [];
    if (document.documentElement.scrollWidth > innerWidth + 1) clipped.push("page");
    for (const element of document.querySelectorAll(".project-header, .stage-copy, .dataset-command-primary, .output-picker, .merge-modes, .runtime-console-header, .material-steps button, .review-location, .queue-actions, .queue-results, .face-move-dialog")) {
      if (element.scrollWidth > element.clientWidth + 1) clipped.push(element.className);
    }
    const consoleArea = document.querySelector(".runtime-console").getBoundingClientRect();
    const queue = document.querySelector(".queue-trigger").getBoundingClientRect();
    if (queue.right > consoleArea.right || queue.bottom > consoleArea.bottom) clipped.push("queue");
    return clipped;
  });
  assert.deepEqual(problems, [], JSON.stringify(page.viewportSize()));
}

async function responsive(page) {
  const initial = page.viewportSize();
  for (const [width, height] of [[1920, 1080], [1366, 768], [1024, 720], [1020, 720], [819, 576],
    [781, 630], [780, 630], [561, 800], [390, 844], [320, 640]]) {
    await page.setViewportSize({ width, height });
    // Let matchMedia and the sidebar resize commit before measuring the new layout.
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    await checkLayout(page);
  }
  await page.setViewportSize(initial);
}

async function prepareMedia(page, origin) {
  await page.goto(origin + "/__workstation?lang=zh");
  await navigate(page, 0, 0);
  const importButton = page.locator(".material-empty");
  const choosing = page.waitForEvent("filechooser");
  await importButton.press("Enter");
  await (await choosing).setFiles({ name: "new.mp4", mimeType: "video/mp4", buffer: Buffer.from("fixture") });
  const dialog = page.locator(".workspace-action-dialog");
  await dialog.waitFor();
  assert.match(await dialog.innerText(), /SRC[\s\S]*new\.mp4/);
  await page.keyboard.press("Escape");
  await dialog.waitFor({ state: "hidden" });
  assert.equal(await importButton.evaluate(el => document.activeElement === el), true);

  const checkCommand = async (trigger, expected) => {
    await trigger.press("Enter");
    const title = page.locator(".task-wizard .wizard-section-heading strong").first();
    assert.equal(await title.innerText(), expected);
    await page.keyboard.press("Escape");
    await page.locator(".task-wizard").waitFor({ state: "hidden" });
  };
  const steps = page.locator(".material-steps");
  await checkCommand(steps.first().getByRole("button", { name: /配置切脸/ }), "提取 SRC 人脸");
  await checkCommand(steps.last().getByRole("button", { name: /配置提帧/ }), "提取 DST 视频帧");
  await page.evaluate(() => {
    const media = window.__media;
    media.scanFailed = true;
    media.pauseRecovery = new Promise(resolve => { media.finishRecovery = resolve; });
  });
  await navigate(page, 0, 1);
  await page.locator(".dataset-view [role=alert]").waitFor();
  assert.equal(await page.locator(".asset-browser-empty").count(), 0);
  assert.equal(await page.locator(".dataset-mode-count").innerText(), "—");
  // Recovery is a separate read. Only its own successful result can report zero.
  await page.evaluate(() => window.__media.finishRecovery());
  await page.locator(".dataset-mode-count").filter({ hasText: /^0$/ }).waitFor();
  assert.ok(await page.locator(".dataset-view [role=alert]").isVisible());
  await page.evaluate(() => { window.__media.scanFailed = false; });
  await page.locator(".dataset-header-actions button").click();
  await checkCommand(page.locator(".asset-browser-empty button"), "提取 SRC 人脸");
  await responsive(page);
  const tools = page.getByRole("button", { name: "SRC 全部工具" });
  await tools.press("Enter");
  const search = page.getByRole("combobox", { name: "搜索 SRC 数据集工具" });
  await search.fill("metadata_restore");
  assert.equal(await page.getByRole("option").count(), 1);
  assert.match(await page.getByRole("option").innerText(), /SRC/);
  await page.keyboard.press("Escape");
  await page.waitForFunction(() => document.activeElement?.matches(".dataset-command-primary button[aria-haspopup]"));
  await page.locator(".dataset-mode-toggle").click();
  assert.match(await page.locator(".asset-browser-empty").innerText(), /恢复区暂无/);
  assert.equal(await page.locator(".asset-browser-empty button").count(), 0);
  await navigate(page, 0, 3);
  await checkCommand(page.locator(".asset-browser-empty button"), "提取 DST 视频帧");
  await page.locator(".side-switch button").first().click();
  await page.getByRole("button", { name: "配置 SRC 切脸" }).waitFor();
}

async function reviewSamples(page, origin) {
  await page.goto(origin + "/__workstation?lang=en&results");
  await navigate(page, 2, 0);
  const zoom = page.locator(".merge-review .image-comparison-toolbar input");
  await zoom.press("ArrowRight");
  const frames = page.locator(".merge-preview-triptych .image-comparison-viewport");
  await frames.first().press("ArrowLeft");
  const transforms = await frames.locator("img").evaluateAll(images => images.map(img => img.style.transform));
  assert.equal(transforms.length, 3);
  assert.equal(new Set(transforms).size, 1);
  assert.match(transforms[0], /translate\(5%, 0%\) scale\(1\.25\)/);
  await zoom.press("End");
  const first = frames.first();
  await first.scrollIntoViewIfNeeded();
  const box = await first.boundingBox();
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 2, box.y + box.height / 2, { steps: 4 });
  await page.mouse.up();
  // The fitted image, including a portrait in a wide viewport, must stay visible.
  assert.ok(await first.evaluate(panel => {
    const image = panel.querySelector("img");
    const bounds = image.getBoundingClientRect();
    const width = Math.min(bounds.width, bounds.height * image.naturalWidth / image.naturalHeight);
    const visibleLeft = bounds.left + (bounds.width - width) / 2;
    return visibleLeft < panel.getBoundingClientRect().right;
  }), "panning a portrait must not move the entire frame out of view");
  const modes = page.locator(".merge-modes button");
  await modes.nth(1).click();
  const divider = page.locator(".merge-wipe input");
  await divider.press("ArrowRight");
  assert.equal(await divider.inputValue(), "51");
  await page.locator(".merge-preview-stepper input").press("End");
  await modes.nth(2).click();
  await divider.waitFor();
  await responsive(page);
  assert.equal(await divider.inputValue(), "51");
  assert.deepEqual(await page.locator(".merge-wipe img").evaluateAll(imgs => imgs.map(i => i.getAttribute("src"))),
    ["/frames/mask7", "/frames/merged7"]);
  assert.equal(await page.locator(".merge-preview-footer button").isEnabled(), true);
  await page.evaluate(() => {
    const receipt = window.__media.receipt;
    receipt.status = "partial";
    receipt.completeCount = 2;
    receipt.items[0].mergedUrl = "/frames/mismatch";
    receipt.items[1].mergedUrl = null;
  });
  await page.locator(".merge-preview-controls button").first().click();
  await page.locator(".merge-preview-summary").filter({ hasText: "2 / 3" }).waitFor();
  assert.equal(await page.locator(".merge-preview-stepper input").inputValue(), "1");
  assert.equal(await page.locator(".merge-preview-footer button").isDisabled(), true);
  await modes.nth(1).click();
  await page.locator(".merge-review [role=alert]").waitFor();
  assert.equal(await divider.count(), 0);
  await page.locator(".merge-preview-stepper button").last().click();
  await page.locator(".merge-review [role=status]").waitFor();
  assert.equal(await divider.count(), 0);
  const last = page.locator(".merge-workflow-page .command-row").last();
  await last.scrollIntoViewIfNeeded();
  await last.click({ trial: true });
}

async function browseFaces(page, origin) {
  await page.setViewportSize({ width: 320, height: 640 });
  await page.goto(origin + "/__workstation?lang=en&results");
  await navigate(page, 0, 0);
  const browse = page.locator(".material-steps").last().getByRole("button", { name: /Browse faces/ });
  await browse.scrollIntoViewIfNeeded();
  assert.ok(await page.evaluate(() => scrollY > 0));
  await browse.press("Enter");
  await page.locator(".asset-thumbnail").waitFor();
  await page.waitForFunction(() => document.querySelector(".dataset-header").getBoundingClientRect().top
    >= document.querySelector(".sidebar").getBoundingClientRect().bottom);
  const toggle = page.locator(".dataset-steps-toggle");
  const stages = page.locator("#workflow-stages");
  await toggle.waitFor();
  assert.equal(await toggle.getAttribute("aria-expanded"),"false");
  assert.equal(await stages.isVisible(),false);
  const tile = await page.locator(".asset-thumbnail img").boundingBox();
  assert.ok(tile.y + tile.height <= page.viewportSize().height, "First image should fit on a small phone: " + JSON.stringify(tile));
  const density = page.locator(".asset-browser-heading button");
  const columns = () => page.locator(".asset-thumbnails").evaluate(grid =>
    getComputedStyle(grid).gridTemplateColumns.split(" ").length);
  assert.equal(await columns(),3);
  for (const count of [4,3,2,1,2,3]) {
    await density.nth(count > await columns() ? 1 : 0).click();
    assert.equal(await columns(),count);
  }
  await toggle.press("Enter");
  await stages.waitFor();
  assert.ok(await page.locator(".release-version").first().isVisible());
  await toggle.press("Space");
  await stages.waitFor({state:"hidden"});
  await page.setViewportSize({width:1024,height:768});
  await stages.waitFor();
  assert.equal(await toggle.isVisible(),false);
  await page.setViewportSize({width:320,height:640});
  assert.match(await page.locator(".asset-thumbnail").innerText(), /dst-test/);
  await page.evaluate(() => { window.__media.scanFailed = true; });
  await page.locator(".dataset-header-actions button").click();
  await page.locator(".dataset-view [role=alert]").waitFor();
  assert.equal(await page.locator(".dataset-context-action").isDisabled(), true);
  assert.match(await page.locator(".asset-thumbnail").innerText(), /dst-test/);
  await page.evaluate(() => { window.__media.scanFailed = false; });
  await page.locator(".dataset-header-actions button").click();
  await page.locator(".dataset-view [role=alert]").waitFor({ state: "detached" });
  assert.equal(await page.locator(".dataset-context-action").isEnabled(), true);
}

async function reviewFaces(page, origin) {
  await page.goto(origin + "/__workstation?lang=en&results");
  await page.evaluate(() => { window.__media.paged = true; });
  await navigate(page, 0, 1);
  const active = page.locator(".asset-thumbnail.is-active");
  const jump = page.locator(".review-position input");
  await active.press("End");
  await page.locator(".asset-thumbnail.is-active:focus").filter({ hasText: "src-test200.jpg" }).waitFor();
  assert.equal(await jump.inputValue(), "201");
  await page.keyboard.press("ArrowLeft");
  await page.locator(".asset-thumbnail.is-active:focus").filter({ hasText: "src-test199.jpg" }).waitFor();
  await jump.fill("202");
  assert.ok(await page.locator(".review-position button").isDisabled());
  await jump.press("Escape");
  assert.equal(await jump.inputValue(), "200");
  await jump.fill("12");
  await jump.press("Enter");
  await active.filter({ hasText: "src-test11.jpg" }).waitFor();
  await page.locator(".asset-thumbnail.is-active:focus").waitFor();
  await page.keyboard.press("ArrowRight");
  await active.filter({ hasText: "src-test12.jpg" }).waitFor();
  await page.keyboard.press("ArrowLeft");
  await active.filter({ hasText: "src-test11.jpg" }).waitFor();
  await page.setViewportSize({ width: 320, height: 640 });
  assert.ok(await active.evaluate(tile => tile.querySelector("img").getBoundingClientRect().bottom
    <= tile.getBoundingClientRect().bottom));
  const action = page.locator(".dataset-context-action");
  const dialog = page.locator(".face-move-dialog");
  await action.click();
  await dialog.locator("img[alt='src-test11.jpg']").waitFor();
  await page.keyboard.press("Escape");
  assert.deepEqual(await page.evaluate(() => window.__media.moves), []);
  await action.click();
  await dialog.locator(".primary").click();
  await active.filter({ hasText: "src-test12.jpg" }).waitFor();
  assert.equal(await jump.inputValue(), "12");
  await page.locator(".dataset-mode-toggle").click();
  await action.click();
  assert.match(await dialog.innerText(), /token-01/);
  await dialog.locator(".primary").click();
  await page.locator(".asset-browser-empty").waitFor();
  assert.deepEqual(await page.evaluate(() => window.__media.moves),
    [["src", "src-test11.jpg"], ["src", "token-01", "src-test11.jpg"]]);
  await page.locator(".dataset-mode-toggle").click();
  await page.evaluate(() => { window.__media.lostResponse = true; });
  await action.click();
  await dialog.locator(".primary").click();
  await page.locator(".dataset-view [role=alert]").waitFor();
  assert.ok(await action.isDisabled());
  assert.equal(await page.locator(".asset-preview-actions button:enabled").count(), 0);
  // The write reached the server but the reply was lost. A page jump must
  // recheck both sides of the move before allowing another action.
  await page.evaluate(() => {
    const media = window.__media;
    media.recoveryReads = 0;
    media.pauseRecovery = new Promise(resolve => { media.finishRecovery = resolve; });
  });
  await active.press("PageDown");
  await page.waitForFunction(() => window.__media.recoveryReads || !document.querySelector(".dataset-view [role=alert]"));
  assert.equal(await page.evaluate(() => window.__media.recoveryReads), 1);
  assert.ok(await action.isDisabled());
  assert.ok(await page.locator(".dataset-view [role=alert]").isVisible());
  await page.evaluate(() => window.__media.finishRecovery());
  await page.locator(".dataset-view [role=alert]").waitFor({ state: "detached" });
  assert.equal(await page.locator(".dataset-mode-count").innerText(), "1");
  assert.equal(await page.evaluate(() => window.__media.moves.length), 3);
}

async function reviewQueueInventory(page, origin) {
  await page.goto(origin + "/__workstation?lang=en&results&queue");
  await page.locator(".environment-badge svg").waitFor({ state: "attached" });
  await page.locator(".queue-trigger").click();
  const queue = page.locator(".queue-dialog");
  const search = queue.locator("input");
  await search.fill("creation");
  const configure = queue.getByRole("button", { name: "Reconfigure" });
  await configure.and(page.locator(":enabled")).waitFor();
  await page.evaluate(() => {
    const media = window.__media;
    const fixture = window.__trainingFixture;
    const creation = fixture.jobs.find(job => job.id === "creation");
    media.pauseRead = new Promise(resolve => { media.releaseRead = resolve; });
    media.readFailed = true;
    media.workspace.models.push({ ...media.workspace.models[0], name: "later" });
    fixture.replaceJobs([{ ...creation, id: "sample-only", parameters: {
      ...creation.parameters, forceModelName: "later", debugSamples: true,
    } }, ...fixture.jobs]);
  });
  // The next job poll sees a completed task before the new inventory arrives.
  await search.fill("sample-only");
  await queue.getByText(/Checking saved models/).waitFor();
  assert.ok(await configure.isDisabled());
  await page.evaluate(() => window.__media.releaseRead());
  await queue.getByText(/Model list unavailable/).waitFor();
  assert.ok(await configure.isDisabled());
  await page.evaluate(() => {
    window.__media.pauseRead = null;
    window.__media.readFailed = false;
  });
  await queue.getByRole("button", { name: "Refresh", exact: true }).click();
  await configure.click();
  const resolution = page.locator(".task-wizard [id$='-resolution']");
  assert.equal(await resolution.inputValue(), "128");
  assert.ok(await resolution.isDisabled());
  assert.ok(await page.locator(".task-wizard [id$='-debugSamples']").isChecked());
  await page.keyboard.press("Escape");
  await page.locator(".task-wizard").waitFor({ state: "hidden" });
}

async function reviewQueue(page, origin) {
  await page.goto(origin + "/__workstation?lang=en&results&queue");
  await page.locator(".environment-badge svg").waitFor({ state: "attached" });
  const trigger = page.locator(".queue-trigger");
  await trigger.click();
  const queue = page.locator(".queue-dialog");
  const search = queue.locator("input");
  await search.fill("missing clip");
  assert.equal(await queue.locator("dd").count(), 0);
  await queue.locator(".queue-settings button").click();
  await queue.locator("dd").nth(1).waitFor();
  assert.equal(await queue.locator("dd").count(), 2);
  assert.doesNotMatch(await queue.innerText(), /not displayed/);
  await search.fill("nonsense");
  await queue.locator(".finder-empty button").click();
  assert.equal(await search.inputValue(), "");
  const restored = queue.locator("article").filter({ hasText: "data_src/aligned_restored/rst-sample" });
  await restored.waitFor();
  assert.equal(await restored.locator(".queue-review").count(), 0);
  await responsive(page);
  await search.fill("creation");
  await queue.getByRole("button", { name: "Reconfigure" }).click();
  const resolution = page.locator(".task-wizard [id$='-resolution']");
  assert.equal(await resolution.inputValue(), "128");
  assert.ok(await resolution.isDisabled());
  await page.keyboard.press("Escape");
  await page.locator(".task-wizard").waitFor({ state: "hidden" });
  await trigger.click();
  await search.fill("Completed sample-1");
  await queue.locator(".queue-review").click();
  await page.locator(".merge-review").waitFor();
  assert.equal(await page.locator(".merge-preview-controls select").inputValue(), "sample-1");
  assert.equal(await page.evaluate(() => window.__media.lastPreview), "sample-1");
  await trigger.click();
  await queue.locator("article").filter({ hasText: "dst" }).locator(".queue-review").click();
  await page.locator(".asset-thumbnail.is-active").filter({ hasText: "dst-test0.jpg" }).waitFor();
  await page.evaluate(() => { window.__media.scans = []; });
  await navigate(page, 0, 1);
  await page.locator(".asset-thumbnail.is-active").filter({ hasText: "src-test0.jpg" }).waitFor();
  assert.deepEqual(await page.evaluate(() => window.__media.scans), ["src"]);
}

async function staleAnnotations(page, origin) {
  await page.goto(origin + "/__workstation?lang=zh&results");
  await page.evaluate(() => { window.__media.annotated = true; window.__media.paged = true; });
  await navigate(page, 0, 3);
  const save = page.locator(".annotation-save-button");
  await save.waitFor();
  assert.ok(await save.isEnabled());
  const reload = page.locator(".dataset-header-actions > button");
  await page.evaluate(() => { window.__media.scanFailed = true; });
  await page.locator(".asset-browser-pager button").last().click();
  await page.locator(".dataset-view [role=alert]").waitFor();
  assert.equal(await page.locator(".asset-thumbnail.is-active").count(), 1);
  assert.equal(await page.locator(".annotation-canvas").count(), 1);
  assert.ok(await save.isDisabled());
  await page.keyboard.press("Control+s");
  assert.equal(await page.evaluate(() => window.__media.saves), 0);
  await page.evaluate(() => { window.__media.scanFailed = false; });
  await reload.click();
  await page.locator(".annotation-save-button:enabled").waitFor();
  await page.locator(".asset-browser-pager button").last().click();
  await page.locator(".asset-thumbnail.is-active").filter({ hasText: "dst-test200.jpg" }).waitFor();
  await page.locator(".annotation-save-button:enabled").waitFor();
  await page.evaluate(() => { window.__media.scanFailed = true; });
  await page.keyboard.press("ArrowLeft");
  await page.locator(".dataset-view [role=alert]").waitFor();
  assert.match(await page.locator(".asset-thumbnail.is-active").innerText(), /dst-test200/);
  assert.equal(await page.locator(".annotation-canvas").count(), 1);
  assert.ok(await save.isDisabled());
}

async function annotationScope(page, origin) {
  await page.goto(origin + "/__workstation?lang=zh&results");
  await page.evaluate(() => { window.__media.annotated = true; window.__media.paged = true; });
  await navigate(page, 0, 3);
  const save = page.locator(".annotation-save-button:enabled");
  await save.waitFor();
  await page.locator(".queue-trigger").click();
  await page.locator(".queue-dialog").waitFor();
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("Control+s");
  await page.keyboard.press("Escape");
  await page.locator(".queue-dialog").waitFor({ state: "hidden" });
  assert.match(await page.locator(".asset-thumbnail.is-active").innerText(), /dst-test0/);
  assert.equal(await page.evaluate(() => window.__media.saves), 0);
  await page.locator(".asset-thumbnail").nth(1).click();
  await save.waitFor();
  await page.locator(".annotation-more-actions summary").click();
  await page.getByRole("button", { name: "光流追踪上一帧" }).click();
  await page.waitForFunction(() => Boolean(window.__media.finishTrack));
  await page.locator(".asset-thumbnail").nth(2).click();
  await save.waitFor();
  await page.evaluate(() => window.__media.finishTrack());
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.match(await page.locator(".asset-thumbnail.is-active").innerText(), /dst-test2/);
  assert.equal(await page.locator(".annotation-canvas circle").count(), 0);
  assert.equal(await page.locator(".annotation-tool-summary .is-dirty").count(), 0);
}

async function projectDesk(page, origin) {
  await page.goto(origin + "/__workstation?lang=zh&results");
  await navigate(page, 0, 0);
  const desk = page.locator(".project-desk");
  await desk.getByRole("button", { name: "项目流程" }).click();
  await desk.getByText(/Fixture disconnected/).waitFor();
  await desk.getByRole("button", { name: "结束流程" }).waitFor();
  assert.equal(await desk.getByRole("button", { name: /从当前步继续/ }).isDisabled(), true);
  assert.equal(await desk.getByRole("button", { name: "结束流程" }).isEnabled(), true);
  assert.equal(await page.evaluate(() => window.__media.workflowReads), 3);
  await desk.getByRole("button", { name: "成片对比与检查" }).click();
  await desk.getByLabel("成片版本名称").fill("Fixture");
  const save = desk.getByRole("button", { name: /保留视频与遮罩副本/ });
  await save.click();
  await desk.getByText(/No receipt/).waitFor();
  assert.equal(await save.isDisabled(), true);
  assert.equal(await page.evaluate(() => window.__media.checkedUnrelated),true);
  await desk.getByRole("button", { name: "读取已保留版本" }).click();
  await desk.locator("button:enabled").filter({ hasText: "保留视频与遮罩副本" }).waitFor();
  assert.equal(await page.evaluate(() => window.__media.preserves), 1);
  await page.evaluate(() => {
    window.__media.acceptCopy = true;
    window.__media.loseRead = true;
    window.__media.versions = [
      { id:"missing-copy",status:"missing",file:"result_mask.mp4",urls:[] },
      { id:"broken-copy",status:"damaged",file:"receipt.json",urls:[] },
      { id:"good-copy",status:"ready",label:"Healthy",urls:["/clips/result.mp4","/clips/result_mask.mp4"] },
    ];
  });
  await save.click();
  await desk.getByText(/No receipt/).waitFor();
  await desk.getByRole("button", { name:"读取已保留版本" }).click();
  await desk.getByText(/Fixture progress unavailable/).waitFor();
  await desk.getByText("42%").waitFor();
  assert.equal(await save.isDisabled(),true);
  await desk.getByText("缺件",{exact:true}).waitFor();
  await desk.getByText("损坏或不可读",{exact:true}).waitFor();
  assert.equal(await desk.locator("option").filter({hasText:"Healthy"}).count(),4);
  await desk.getByRole("button",{name:"检查进度"}).click();
  await desk.getByRole("button",{name:"取消操作"}).click();
  await desk.getByText("已取消",{exact:true}).waitFor();
  assert.equal(await page.evaluate(() => window.__media.preserves),2);
  assert.ok(await page.evaluate(() => !!window.__media.firstRequestId &&
    window.__media.firstRequestId === window.__media.retriedRequestId));
}

async function staleWorkspace(page, origin) {
  await page.goto(origin + "/__workstation?lang=zh&results");
  await navigate(page, 0, 0);
  const header = page.locator(".workspace-manager-header");
  await header.waitFor();
  await page.evaluate(() => { window.__media.readFailed = true; });
  await header.locator("button").last().click();
  await page.locator(".workspace-manager [role=alert]").waitFor();
  await header.locator("button").first().click();
  await page.locator(".export-view video").waitFor();
  assert.ok(await page.locator(".export-recommended button").isDisabled());
  await page.locator(".export-view [role=alert]").waitFor();
  await navigate(page, 0, 0);
  await page.locator(".workspace-manager .workspace-read-error").waitFor();
  assert.equal(await page.locator(".material-preview").count(), 2);
  assert.ok(await page.locator(".material-import").first().isDisabled());
  await page.evaluate(() => { window.__media.readFailed = false; });
  await header.locator("button").last().click();
  await page.locator(".material-import:enabled").first().waitFor();
}

async function publishing(page, origin) {
  for (const uncertain of [false, true]) {
    await page.goto(origin + "/__workstation?lang=zh&results&publishing" + (uncertain ? "&uncertain" : ""));
    await navigate(page, 2, 1);
    await page.locator(".export-view .output-warning").waitFor();
    assert.equal(await page.locator(".export-view video, .export-view .output-warning button").count(), 0);
    assert.match(await page.locator(".workflow-step.is-current").innerText(), uncertain ? /退出未确认/ : /进行中/);
    assert.doesNotMatch(await page.locator(".export-view").innerText(), /重新执行|已暂停读取成片/);
    await navigate(page, 0, 0);
    const desk = page.locator(".project-desk");
    await desk.getByRole("button", { name: "成片对比与检查" }).click();
    await desk.getByText(/暂停读取当前成片/).waitFor();
    assert.equal(await desk.locator("video").count(), 0);
    await page.setViewportSize({width:320,height:640});
    await navigate(page, 0, 1);
    await page.locator(".dataset-view").waitFor();
    await page.locator("#workflow-stages").waitFor();
    assert.equal(await page.locator(".dataset-steps-toggle").count(),0);
    await page.setViewportSize({width:1366,height:768});
  }
}

async function reviewExport(page, origin) {
  await page.goto(origin + "/__workstation?lang=en&results");
  await navigate(page, 0, 0);
  await page.locator(".material-steps .is-current").waitFor();
  await page.locator(".material-steps .is-stale").waitFor();
  await responsive(page);
  await page.locator(".workspace-manager-header button").first().click();
  const player = page.locator(".export-view video");
  await page.waitForFunction(() => document.querySelector(".export-view video")?.readyState > 0);
  await responsive(page);
  await player.evaluate(video => { video.currentTime = 1.25; });
  await page.locator(".output-variants button").nth(1).click();
  await page.waitForFunction(() => {
    const video = document.querySelector(".export-view video");
    return video?.currentSrc.includes("result_mask.mp4") && !video.seeking && Math.abs(video.currentTime - 1.25) < 0.05;
  });
  assert.equal(await player.evaluate(video => video.paused), true);
  await page.locator(".output-picker select").selectOption(".nut");
  assert.equal(await player.count(), 0);
  assert.equal(await page.locator(".output-actions a[download]").getAttribute("download"), "result_mask.nut");
  await page.locator(".output-picker select").selectOption(".mp4");
  const refresh = page.locator(".export-view .operation-header button").last();
  await page.evaluate(() => { window.__media.readFailed = true; });
  await refresh.click();
  await page.locator(".export-view [role=alert]").waitFor();
  assert.match(await player.getAttribute("src"), /result_mask\.mp4/);
  assert.equal(await page.locator(".export-recommended button").isDisabled(), true);
  await page.evaluate(() => {
    window.__media.readFailed = false;
    window.__media.workspace.videoDeliveryPending = { commandId: "encode.quality" };
  });
  await refresh.click();
  const warning = page.locator(".export-view .output-warning");
  const retry = warning.locator("button.primary");
  const restore = warning.getByRole("button", { name:"Restore previous files only", exact:true });
  await retry.waitFor();
  assert.ok(await retry.isEnabled());
  assert.ok(await restore.isEnabled());
  assert.equal(await player.count(), 0);
  assert.equal(await page.locator(".export-recommended").count(), 0);
  await page.evaluate(() => { window.__media.workspace.videoDeliveryPending.commandId = null; });
  await refresh.click();
  await retry.waitFor({ state: "detached" });
  assert.ok(await restore.isVisible());
  assert.ok(await warning.isVisible());
  assert.equal(await page.locator(".export-readiness .tabler-icon-check").count(), 0);
  assert.doesNotMatch(await page.locator(".export-readiness").innerText(), /Counts match/i);
  await page.evaluate(() => {
    window.__media.workspace.videoDeliveryPending = null;
    window.__media.workspace.materials.dst = null;
  });
  await refresh.click();
  await player.waitFor();
  assert.ok(await page.locator(".export-recommended button").isDisabled());
  assert.equal(await page.locator(".export-formats").first().locator(".command-row:enabled").count(), 0);
  await page.locator(".export-readiness button").click();
  await page.locator(".material-empty").waitFor();
}

test("non-training media workflows use only the isolated UI fixture", { timeout: 120_000 }, async t => {
  const evidence = process.env.DFL_MEDIA_QA_ROOT || await mkdtemp(path.join(os.tmpdir(), "dfl-media-"));
  const { browser, origin } = await startWorkstationFixture(t, evidence, fixture);
  for (const [name, run] of [
    ["import confirmation, dataset tools, scan errors and side-specific extraction", prepareMedia],
    ["phone navigation and retained faces after a failed refresh", browseFaces],
    ["keyboard paging, quarantine, restore and ambiguous move responses", reviewFaces],
    ["inspect job settings and open the exact sample or current side", reviewQueue],
    ["ME reconfiguration waits for a fresh inventory and preserves sample-only intent on retry", reviewQueueInventory],
    ["XSeg blocks saving to stale JPGs until a successful rescan", staleAnnotations],
    ["modal shortcuts and delayed tracking never affect another XSeg image", annotationScope],
    ["the workflow reconnects without replay and a lost copy response needs a read", projectDesk],
    ["workspace read errors and last good inventory survive page changes", staleWorkspace],
    ["a live delivery must not be described as a failed export", publishing],
    ["linked zoom, keyboard wipe, incomplete samples and full-merge actions", reviewSamples],
    ["paired playback, NUT, retained inventory and pending delivery", reviewExport],
  ]) {
    await t.test(name, async () => {
      const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
      const issues = [];
      page.on("pageerror", error => issues.push(error.message));
      page.setDefaultTimeout(25_000);
      await intercept(page, origin, issues);
      try {
        await run(page, origin);
        await responsive(page);
        assert.deepEqual(issues, []);
      } catch (error) {
        await page.screenshot({ path: path.join(evidence, run.name + ".png") });
        console.error({ evidence, issues });
        throw error;
      } finally {
        await page.close();
      }
    });
  }
});
