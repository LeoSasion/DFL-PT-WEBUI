import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { releaseVersion } from "../../release/version.mjs";

test("each workstation Node installer and runtime pin must agree before installation", async t => {
  const root = await mkdtemp(path.join(os.tmpdir(), "pt-version-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const pins = ["launcher/install-source.ps1", "launcher/runtime-manifest.json",
    "launcher/host/LauncherConstants.cs", "webui/scripts/install-node.ps1", "启动 WebUI.bat"];
  for (const file of [...pins, "release/version.json", "release/version.mjs", "tools/verify-version.mjs",
    "tools/launcher-release.mjs", "launcher/host/AssemblyInfo.cs", "launcher/update-channel.json",
    "webui/package.json", "webui/server/app-server.mjs"]) {
    await mkdir(path.dirname(path.join(root, file)), { recursive: true });
    await writeFile(path.join(root, file), await readFile(new URL("../../" + file, import.meta.url)));
  }
  const check = () => spawnSync(process.execPath, ["tools/verify-version.mjs"], { cwd: root, encoding: "utf8" });
  const valid = check();
  assert.equal(valid.status, 0, valid.stderr);
  for (const file of pins) {
    const location = path.join(root, file);
    const original = await readFile(location, "utf8");
    await writeFile(location, original.replaceAll(releaseVersion.nodeVersion, "99.99.99"));
    const result = check();
    assert.equal(result.status, 1, file);
    assert.ok(result.stderr.includes(file), result.stderr);
    await writeFile(location, original);
  }
});
