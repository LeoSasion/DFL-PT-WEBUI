import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { copyFile, mkdir, mkdtemp, readFile, rename, rm, symlink, unlink, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { promisify } from "node:util";
import { isSourceSnapshotPath } from "../../release/source-integrity.mjs";

const run = promisify(execFile);

async function fixture(t) {
  const root = await mkdtemp(path.join(os.tmpdir(), "pt-dist-test-"));
  t.after(async () => {
    assert.equal(path.dirname(root), path.resolve(os.tmpdir()));
    assert.match(path.basename(root), /^pt-dist-test-/);
    await rm(root, { recursive: true, force: true, maxRetries: 3 });
  });
  const file = name => path.join(root, name);
  const put = async (name, data) => {
    await mkdir(path.dirname(file(name)), { recursive: true });
    await writeFile(file(name), data);
  };
  const worker = "export default {};\n";
  for (const [name, content] of Object.entries({
    "webui/index.html": "<script type='module' src='/src/main.jsx'></script>\n",
    "webui/package.json": "{}", "webui/pnpm-lock.yaml": "packages: {}", "webui/vite.config.mjs": "export default {}",
    "webui/src/main.jsx": "app", "webui/shared/shared.js": "shared",
    "webui/public/icon.png": Buffer.from([0, 1, 13, 10]),
    "webui/worker/index.js": worker, "webui/scripts/prepare-sites-build.mjs": "// fixture",
    "release/version.json": "{}", "release/version.mjs": "export default {}",
    "webui/dist/client/index.html": "<script type='module' src='/assets/app.js'></script>",
    "webui/dist/client/assets/app.js": "123", "webui/dist/client/assets/style.css": "abc",
    "webui/dist/server/index.js": worker,
  })) await put(name, content);
  await mkdir(file("tools"));
  for (const name of ["tools/dist-provenance.mjs", "release/source-integrity.mjs"]) {
    await copyFile(new URL("../../" + name, import.meta.url), file(name));
  }
  const receipt = file("webui/dist/.build-provenance.json");
  const invoke = mode => run(process.execPath, [file("tools/dist-provenance.mjs"), mode], { cwd: root, timeout: 15000 });
  return { file, receipt, put, invoke };
}

test("the application HTML entry is a source snapshot and dist build input", async t => {
  assert.equal(isSourceSnapshotPath("webui/index.html"), true);
  for (const name of ["webui/indexXhtml", "webui/index.html.bak", "webui/dist/client/index.html"]) {
    assert.equal(isSourceSnapshotPath(name), false);
  }
  const { invoke, put, file, receipt } = await fixture(t);
  await invoke("write");
  const input = await readFile(file("webui/index.html"), "utf8");
  const before = await readFile(receipt);
  await put("webui/index.html", input.replace("\n", "\r\n"));
  await invoke("check");
  await put("webui/index.html", input.replace("main", "next"));
  await assert.rejects(invoke("check"), /dist is stale/);
  assert.deepEqual(await readFile(receipt), before);
});

test("a changed, missing, renamed or additional output invalidates a byte-exact dist receipt", async t => {
  const { invoke, file, put, receipt } = await fixture(t);
  await invoke("write");
  const stamp = JSON.parse(await readFile(receipt, "utf8"));
  assert.equal(stamp.schemaVersion, 2);
  assert.equal(stamp.outputFileCount, 4);
  assert.match(stamp.outputSha256, /^[a-f0-9]{64}$/);
  await put("webui/dist/.openai/hosting.json", "local binding excluded from portable build");
  await invoke("check");
  for (const output of ["client/assets/app.js", "client/assets/style.css", "client/index.html", "server/index.js"]) {
    const target = file("webui/dist/" + output);
    const original = await readFile(target);
    await writeFile(target, Buffer.alloc(original.length, 45));
    await assert.rejects(invoke("check"), /dist is stale/);
    await writeFile(target, original);
  }
  const css = file("webui/dist/client/assets/style.css");
  await rename(css, css + ".old");
  await assert.rejects(invoke("check"), /dist is stale/);
  await unlink(css + ".old");
  await assert.rejects(invoke("check"), /dist is stale/);
  await writeFile(css, "abc");
  await put("webui/dist/client/assets/extra.js", "extra");
  await assert.rejects(invoke("check"), /dist is stale/);
});

test("old input-only stamps and inconsistent workers cannot pass", async t => {
  const { invoke, put, receipt } = await fixture(t);
  await invoke("write");
  const old = JSON.parse(await readFile(receipt, "utf8"));
  delete old.outputSha256;
  delete old.outputFileCount;
  old.schemaVersion = 1;
  await writeFile(receipt, JSON.stringify(old));
  await assert.rejects(invoke("check"), /dist is stale/);
  await put("webui/dist/server/index.js", "stale worker");
  await assert.rejects(invoke("write"), /worker differs/);
  assert.deepEqual(JSON.parse(await readFile(receipt, "utf8")), old);
  await put("webui/dist/client/index.html", "");
  await assert.rejects(invoke("write"), /missing build output/);
});

test("a redirected output directory cannot supply dist assets", async t => {
  const { invoke, file } = await fixture(t);
  await invoke("write");
  const assets = file("webui/dist/client/assets");
  const moved = file("elsewhere");
  await rename(assets, moved);
  await symlink(moved, assets, process.platform === "win32" ? "junction" : "dir");
  await assert.rejects(invoke("check"), /Unsupported link/);
  await assert.rejects(invoke("write"), /Unsupported link/);
});

test("a build missing a directly referenced local script cannot become the baseline", async t => {
  const { invoke, file, receipt } = await fixture(t);
  await unlink(file("webui/dist/client/assets/app.js"));
  await assert.rejects(invoke("write"), /Missing built client asset: assets\/app\.js/);
  await assert.rejects(readFile(receipt), { code: "ENOENT" });
});
