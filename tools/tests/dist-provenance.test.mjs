import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { copyFile, mkdir, mkdtemp, readFile, readdir, rename, rm, symlink, unlink, utimes, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { promisify } from "node:util";
import { inspectInstallation } from "../../release/installation.mjs";
import { isSourceSnapshotPath, sourceFileHash } from "../../release/source-integrity.mjs";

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
  for (const name of ["tools/dist-provenance.mjs", "release/source-integrity.mjs", "release/build-integrity.mjs", "release/installation.mjs"]) {
    await copyFile(new URL("../../" + name, import.meta.url), file(name));
  }
  const receipt = file("webui/dist/.build-provenance.json");
  const invoke = mode => run(process.execPath, [file("tools/dist-provenance.mjs"), mode], { cwd: root, timeout: 15000 });
  return { file, receipt, put, invoke };
}

test("all required installation files are in the local source integrity scope", async () => {
  const installer = await readFile(new URL("../../launcher/install-project.ps1", import.meta.url), "utf8");
  const identity = installer.split("function Assert-ProjectInstallIdentity")[1].split(")) {")[0];
  const inputs = Array.from(identity.matchAll(/'([^']+)'/g), m => m[1]);
  for (const file of ["requirements.txt", "webui/pnpm-workspace.yaml", "install-source.bat", "_internal/setenv.bat"]) {
    assert.ok(inputs.includes(file));
    assert.equal(isSourceSnapshotPath(file + ".bak"), false);
  }
  for (const file of inputs) assert.equal(isSourceSnapshotPath(file), true, file);
});

test("root launch scripts are verified by name, while older inventories keep their original scope", async t => {
  const { file, put } = await fixture(t);
  const content = Buffer.from("@echo off\n");
  const record = name => ({ path: name, sha256: sourceFileHash(name, content) });
  const files = [record("install-source.bat")];
  const writeManifest = () => put("release/source-files.json", JSON.stringify({ schemaVersion: 1, product: "DFL-PT-WEBUI", files }));
  const verified = async () => (await inspectInstallation(file("."))).source.localVerified;
  await put("install-source.bat", content);
  await writeManifest();
  assert.equal(await verified(), true);
  for (const name of ["启动 WebUI.bat", "传统命令菜单.bat"]) {
    assert.equal(isSourceSnapshotPath(name), true);
    for (const other of [name + ".bak", name + "/nested", "../" + name, "workspace/" + name, "custom.bat"]) {
      assert.equal(isSourceSnapshotPath(other), false, other);
    }
    files.push(record(name));
    await writeManifest();
    assert.equal(await verified(), false, "missing " + name);
    await put(name, "@echo off\r\n");
    assert.equal(await verified(), true, "CRLF " + name);
    await put(name, "@echo changed\r\n");
    assert.equal(await verified(), false, "modified " + name);
    await put(name, content);
  }
});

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

async function startup(t) {
  const f = await fixture(t);
  const { file, put } = f;
  await copyFile(new URL("../../webui/scripts/local-manager.mjs", import.meta.url), file("webui/scripts/local-manager.mjs"));
  await put("webui/scripts/project-recovery.mjs", "export const projectStartup=null, openRecovery=null");
  await put("webui/server/runtime-stop.mjs", "export const MANAGED_STOP_EXIT=76");
  await put("webui/node_modules/vite/bin/vite.js", `
    const fs = require("node:fs");
    const dir = process.argv[process.argv.indexOf("--outDir")+1];
    fs.appendFileSync("builds.txt","b");
    if (fs.existsSync("fail")) process.exit(2);
    fs.mkdirSync(dir + "/assets",{recursive:true});
    fs.writeFileSync(dir + "/index.html",'<script src="/assets/new.js"></script>');
    fs.writeFileSync(dir + "/assets/new.js","rebuilt");
    if (fs.existsSync("drift")) fs.appendFileSync("src/main.jsx","external edit");
  `);
  const start = (online = false) => run(process.execPath, ["--input-type=module", "-e",
    'import { ensureClientBuild } from "./webui/scripts/local-manager.mjs"; ensureClientBuild({online:' + online + '})'],
  { cwd: file("."), timeout: 15000 });
  const ready = async () => JSON.parse((await run(process.execPath, [
    file("release/installation.mjs"), "--root", file("."), "--verify-build",
  ])).stdout).buildVerified;
  return { ...f, start, ready };
}

test("daily startup checks the same outputs as the launcher and rebuilds only when offline", async t => {
  const { file, start, ready, invoke } = await startup(t);
  await invoke("write");
  assert.equal(await ready(), true);
  await start();
  await assert.rejects(readFile(file("webui/builds.txt")), { code: "ENOENT" });
  await unlink(file("webui/dist/client/assets/app.js"));
  assert.equal(await ready(), false);
  await assert.rejects(start(true), /verification failed|界面核验失败/);
  await assert.rejects(readFile(file("webui/builds.txt")), { code: "ENOENT" });
  await start();
  await invoke("check");
  assert.equal(await ready(), true);
  assert.equal(await readFile(file("webui/builds.txt"), "utf8"), "b");
  assert.equal(await readFile(file("webui/dist/client/assets/new.js"), "utf8"), "rebuilt");
  const [session] = await readdir(file("webui/.runtime"));
  assert.match(await readFile(file("webui/.runtime/" + session + "/previous/client/index.html"), "utf8"), /app.js/);
});

test("a busy staging directory cannot displace the previous UI and activation can retry or roll back", async t => {
  const {file, put, invoke} = await startup(t);
  await invoke("write");
  await put("webui/src/main.jsx", "changed source");
  await put("simulate-lock.cjs", `
    const fs = require("node:fs/promises");
    const path = require("node:path");
    const rename = fs.rename;
    let failures = 0;
    fs.rename = async (from, to) => {
      if (process.env.STICKY_LOCK === "2" && path.basename(from) === "staged")
        throw Object.assign(new Error("staging tree locked"), {code:"EBUSY"});
      if (process.env.STICKY_LOCK === "2" && path.basename(from) === "dist") throw Error("moved existing build");
      if (path.basename(from) === "dist" && path.basename(to) === "dist"
          && (process.env.STICKY_LOCK === "1" || failures++ < 2)) {
        throw Object.assign(new Error("temporary build handle"), {code:"EPERM"});
      }
      return rename(from, to);
    };
    require("node:module").syncBuiltinESMExports();
  `);
  const ensure = sticky => run(process.execPath,
    ["--require", file("simulate-lock.cjs"), file("tools/dist-provenance.mjs"), "ensure"],
    { cwd:file("."), env:{...process.env, STICKY_LOCK:String(sticky)}, timeout:15000 });
  await assert.rejects(ensure(2), /staging tree locked/);
  assert.equal(await readFile(file("webui/dist/client/assets/app.js"), "utf8"), "123");
  await assert.rejects(ensure(1), /temporary build handle/);
  assert.equal(await readFile(file("webui/dist/client/assets/app.js"), "utf8"), "123");
  await ensure(0);
  await invoke("check");
  assert.equal(await readFile(file("webui/builds.txt"), "utf8"), "bbb");
});

test("same-time source replacement, missing receipt and absent dist all rebuild with verified outputs", async t => {
  const { file, start, put, receipt, invoke } = await startup(t);
  await invoke("write");
  const source = file("webui/src/main.jsx");
  await utimes(source, 1000, 1000);
  await put("webui/src/main.jsx", "alt");
  await utimes(source, 1000, 1000);
  await start();
  await invoke("check");
  await unlink(receipt);
  await invoke("ensure");
  await rename(file("webui/dist"), file("webui/elsewhere"));
  await invoke("ensure");
  await invoke("check");
  assert.equal(await readFile(file("webui/builds.txt"), "utf8"), "bbb");
});

test("a failed build or a concurrent input edit leaves the previous distribution intact", async t => {
  const { put, file, receipt, start, invoke } = await startup(t);
  await invoke("write");
  const before = await readFile(receipt);
  await put("webui/src/main.jsx", "changed");
  for (const fault of ["fail", "drift"]) {
    await put("webui/" + fault, "");
    await assert.rejects(start(), /build failed|重建失败/);
    assert.deepEqual(await readFile(receipt), before);
    assert.equal(await readFile(file("webui/dist/client/assets/app.js"), "utf8"), "123");
    await unlink(file("webui/" + fault));
  }
});
