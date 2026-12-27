// Deliberately pause the second batch and the independent quarantine read.
import assert from "node:assert/strict";
import path from "node:path";
import { createHash } from "node:crypto";
import { copyFile, readFile, realpath } from "node:fs/promises";
import { chromium } from "playwright";
import { PATHS } from "../server/paths.mjs";
import { RuntimeServer } from "../server/app-server.mjs";

const tmp = process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(tmp), /^dflsn-webui-tests-/);
assert.equal(await realpath(PATHS.workspaceRoot), await realpath(path.join(tmp, "repo", "workspace")));
const dir = path.join(PATHS.workspaceRoot, "data_dst", "aligned");
const tile = i => String(i).padStart(6,"0") + "_0.jpg";
for (let i=3; i<405; i++) await copyFile(path.join(dir,tile(i%3)),path.join(dir,tile(i)));

const server = new RuntimeServer();
const {port} = await server.start({port:0});
const origin = "http://127.0.0.1:"+port;
let browser;
try {
  for (const channel of ["chrome","msedge",undefined]) {
    try { browser = await chromium.launch({channel,headless:true}); break; }
    catch(err) { if(!channel) throw err; }
  }
  for (const changed of [false,true]) {
    const page = await browser.newPage({viewport:{width:1440,height:980}});
    const errors = [];
    page.setDefaultTimeout(20000);
    page.on("pageerror",e=>errors.push(e.message));
    const tail = Promise.withResolvers(), history = Promise.withResolvers();
    const turn = Promise.withResolvers(), routeChunk = Promise.withResolvers();
    const detail = Promise.withResolvers();
    let recoveryReads = 0, staleReads = 0, pageReads = 0, prefetches = 0;
    try {
      await page.route("**/*", async route => {
        const url = new URL(route.request().url());
        if(url.origin !== origin) return route.abort();
        if (changed && /\/OperationsView-[^/]+\.js$/.test(url.pathname)) await routeChunk.promise;
        if (url.pathname.endsWith("/src/aligned")) staleReads++;
        if (url.pathname.endsWith("/"+tile(21)+"/annotation")) await detail.promise;
        if (url.searchParams.has("warm")) prefetches++;
        if (url.pathname.endsWith("/dst/quarantine")) { recoveryReads++; await history.promise; }
        if (url.pathname.endsWith("/dst/aligned") && url.searchParams.get("offset") === "200"
            && !url.searchParams.has("warm")) {
          await turn.promise;
          pageReads++;
          if (changed && pageReads === 1) {
            return route.fulfill({status:409,json:{ok:false,error:{code:"PAGE_CHANGED",message:"Changed"}}});
          }
        }
        if(url.searchParams.has("generation")) await tail.promise;
        return route.continue();
      });
      await page.goto(origin+"/?lang=zh");
      await page.getByText("本地服务在线",{exact:true}).first().waitFor();
      if (changed) {
        const requested = page.waitForRequest(r => /\/OperationsView-[^/]+\.js$/.test(new URL(r.url()).pathname));
        await page.locator(".sidebar button").filter({hasText:"SRC 数据"}).first().click();
        await requested;
        await page.locator(".route-loading-state").waitFor();
        assert.equal(await page.locator(".asset-thumbnail").count(),0);
      }
      await page.locator(".sidebar button").filter({hasText:"DST 数据"}).first().click();
      await page.locator(".sidebar button[aria-current=page]").filter({hasText:"DST 数据"}).waitFor();
      routeChunk.resolve();
      const tiles = page.locator(".asset-thumbnail");
      await tiles.nth(59).waitFor();
      assert.equal(await tiles.count(),60);
      const start = performance.now();
      const reading = page.waitForRequest(r=>r.url().endsWith("/"+tile(21)+"/annotation"));
      await tiles.nth(20).click();
      await tiles.nth(20).press("ArrowRight");
      const current = i => page.locator(".asset-thumbnail.is-active:focus").filter({hasText:tile(i)}).waitFor();
      await current(21);
      console.log("First batch selection with history and tail blocked (ms)", Math.round(performance.now()-start));
      if (changed) await copyFile(path.join(dir,tile(2)),path.join(dir,tile(405)));
      const response = page.waitForResponse(r=>r.url().includes("generation="));
      tail.resolve();
      assert.equal((await response).status(),changed?409:200);
      await tiles.nth(199).waitFor();
      await current(21);
      assert.equal(await tiles.count(),200);
      // Delay the current photo through an idle opportunity. Its annotation
      // must not be forced out of the shared reader by a speculative page.
      await reading;
      await page.evaluate(() => new Promise(done => requestAnimationFrame(() =>
        requestAnimationFrame(() => requestIdleCallback(() => done(), {timeout:1000})))));
      assert.equal(prefetches,0);
      const warmed = page.waitForResponse(r => r.url().includes("warm=1"));
      detail.resolve();
      const summary = (await (await warmed).json()).data;
      assert.equal(summary.offset, 200);
      assert.equal(summary.items, undefined);
      // A change between prefetch and display must invalidate the warmed page.
      if (changed) await copyFile(path.join(dir,tile(1)),path.join(dir,tile(224)));
      const opened = url => url.includes("/dst/aligned?offset=200") && !url.includes("warm=");
      const requested = page.waitForRequest(r => opened(r.url()));
      const responsePage = page.waitForResponse(r => opened(r.url()) && r.ok());
      const moved = performance.now();
      await tiles.nth(21).press("PageDown");
      await requested;
      for (let n = 0; n < 5; n++) await page.keyboard.press("ArrowRight");
      for (let n = 0; n < 2; n++) await page.keyboard.press("ArrowLeft");
      turn.resolve();
      const values = (await (await responsePage).json()).data;
      const revision = createHash("sha256").update(await readFile(path.join(dir,tile(224)))).digest("hex").slice(0,20);
      assert.equal(values.items[24].revision, revision);
      assert.equal(pageReads, changed ? 2 : 1);
      await current(224);
      const preview = page.locator(".asset-preview-canvas");
      await page.waitForFunction(name => {
        const node = document.querySelector(".asset-preview-canvas");
        return node?.querySelector("image")?.getAttribute("href").endsWith(name)
          && node.viewBox.baseVal.width > 1;
      }, tile(224));
      assert.ok((await preview.getAttribute("aria-label")).includes(tile(224)));
      assert.equal(recoveryReads, 1);
      history.resolve();
      await page.locator(".dataset-mode-count").filter({hasText:/^0$/}).waitFor();
      await page.keyboard.press("End");
      await current(changed ? 405 : 404);
      await page.keyboard.press("Home");
      await current(0);
      assert.equal(staleReads,0);
      assert.deepEqual(errors,[]);
      console.log("PASS", {changed, threePageJumpsMs:Math.round(performance.now()-moved)});
    } finally { detail.resolve(); routeChunk.resolve(); tail.resolve(); history.resolve(); turn.resolve(); await page.close(); }
  }
} finally { await browser?.close(); await server.stop(); }
