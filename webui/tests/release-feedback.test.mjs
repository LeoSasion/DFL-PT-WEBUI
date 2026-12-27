import { inspectBuild } from "../server/build-identity.mjs";
import assert from "node:assert/strict";
import test from "node:test";
import { mkdtemp, mkdir, writeFile, rm } from "node:fs/promises";
import { createHash } from "node:crypto";
import os from "node:os";
import path from "node:path";
import { prepareFeedback } from "../../release/feedback.mjs";
import { inspectInstallation } from "../../release/installation.mjs";
import { inspectToolResources } from "../server/system-readiness.mjs";

test("inventory matches, installation receipt and upgrade target stay distinct", async t => {
  const root = await mkdtemp(path.join(os.tmpdir(), "pt-receipt-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  await mkdir(path.join(root, "release"));
  const base = { schemaVersion: 1, product: "DFL-PT-WEBUI" };
  const write = (name, value) => writeFile(path.join(root, "release", name + ".json"), JSON.stringify(value));
  const digest = value => createHash("sha256").update(JSON.stringify(value)).digest("hex");
  const version = { ...base, version: "1.2.3-preview", launcherVersion: "1.2.4-preview" };
  const manifest = { ...base, files: [{ path: "release/version.json", sha256: digest(version) }] };
  const receipt = { ...base, applicationVersion: version.version, installationSource: "portable",
    sourceCommit: "a".repeat(40), sourceTree: "b".repeat(40), manifestSha256: digest(manifest) };
  await write("version", version);
  await write("source-files", manifest);
  await write("source-pin", { ...receipt, sourceCommit: "c".repeat(40) });
  async function expectStatus(status, localVerified = true) {
    const release = await inspectInstallation(root);
    assert.equal(release.source.localVerified, localVerified);
    assert.equal(release.source.receiptStatus, status);
    assert.equal(release.source.verified, status === "matched");
    assert.equal(release.source.revision, status === "matched" ? receipt.sourceCommit : null);
    const preview = prepareFeedback({ release, failureStep: "upgrade" }).preview;
    assert.ok(preview.includes(status));
    assert.ok(!preview.includes("c".repeat(40)));
    return release;
  }
  assert.equal((await expectStatus("missing")).portable, null);
  const local = await inspectBuild(root, [{id:"merge.preview_tae"}]);
  assert.equal(local.build.channel, "local");
  assert.equal(local.build.taePreview, true);
  assert.equal(local.build.clientSha256, null);
  assert.equal(local.build.pinnedRevision, "c".repeat(40));
  assert.equal(local.source.revision, null);
  await write("installation", { ...receipt, manifestSha256: undefined });
  await expectStatus("unbound");
  await write("installation", { ...receipt, applicationVersion: "1.2.2-preview" });
  await expectStatus("mismatch");
  await write("installation", receipt);
  assert.equal((await expectStatus("matched")).portable.version, version.version);
  assert.equal((await inspectBuild(root, [])).build.channel, "installed");
  await write("source-pin", receipt);
  const fixed = await inspectBuild(root, []);
  assert.equal(fixed.build.channel, "fixed");
  assert.equal(fixed.build.taePreview, false);
  await write("installation", { ...receipt, installationSource: "official-source", archiveSha256: "d".repeat(64) });
  assert.equal((await expectStatus("matched")).portable, null);
  // The application archive was committed before the launcher acquired its ZIP hash.
  await write("source-pin", { ...receipt, applicationVersion: "1.2.2-preview", sourceCommit: "c".repeat(40) });
  const fromLauncher = await inspectBuild(root, []);
  assert.equal(fromLauncher.build.pinnedRevision, receipt.sourceCommit);
  assert.equal(fromLauncher.build.channel, "installed");
  await write("installation", receipt);
  assert.equal((await inspectBuild(root, [])).build.pinnedRevision, null);
  await write("installation", { ...receipt, installationSource: "official-source", archiveSha256: "d".repeat(64) });
  await write("source-pin", { ...receipt, sourceCommit: "c".repeat(40) });
  const otherTarget = await inspectBuild(root, []);
  assert.equal(otherTarget.build.pinnedRevision, "c".repeat(40));
  assert.equal(otherTarget.build.channel, "installed");
  await write("source-pin", { ...receipt, applicationVersion: "1.2.2-preview" });
  const changed = { ...version, launcherVersion: "1.2.5-preview" };
  await write("version", changed);
  await expectStatus("mismatch", false);
  assert.equal((await inspectBuild(root, [])).build.pinnedRevision, null);
  manifest.files[0].sha256 = digest(changed);
  await write("source-files", manifest);
  await expectStatus("mismatch");
});

test("feedback uses allowlisted diagnostics without private paths, project identity, raw errors or credentials", () => {
  const feedback = prepareFeedback({
    release: { appVersion: "0.1.2-preview", launcherVersion: "0.1.3-preview", installationSource: "official-source", source: { revision: "a".repeat(40), tree: "b".repeat(40), archiveSha256: "c".repeat(64), status: "content-verified" }, secret: "sk-private" },
    failureStep: "C:\\Users\\Private\\key.txt",
    diagnostics: { product: { node: "24.19.0", platform: "win32" }, workspace: { projectId: "private-person", modelCount: 2 }, telemetry: { error: "sk-private", gpus: [{ name: "private" }] }, jobs: [{ commandId: "src.extract_faces", status: "failed", args: ["sk-private"], output: "C:\\Users\\Private" }] },
  });
  const serialized = JSON.stringify(feedback);
  assert.doesNotMatch(serialized, /Private|sk-private|private-person/);
  assert.equal(feedback.failureStep, "unknown");
  assert.match(feedback.preview, /0.1.2-preview/);
  assert.match(feedback.preview, /src.extract_faces/);
  assert.equal(new URL(feedback.issueUrl).searchParams.get("body"), null);
  assert.equal(feedback.diagnostics.runtime.pythonAvailable, null);
  assert.equal(feedback.diagnostics.tasks[0].exitCode, null);
});

test("resource presence and GPU training evidence remain separate", async t => {
  const root = await mkdtemp(path.join(os.tmpdir(), "pt-resources-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const missing = await inspectToolResources(root);
  assert.equal(missing.toolsReady, false);
  assert.equal(missing.trainingReady, null);
  for (const file of [".venv/Scripts/python.exe", "_internal/ffmpeg/ffmpeg.exe", "_internal/ffmpeg/ffprobe.exe", "_internal/DeepFaceLab/main.py", "_internal/DeepFaceLab/me.py", "_internal/DeepFaceLab/facelib/S3FD.npy", "_internal/DeepFaceLab/facelib/2DFAN.npy"]) {
    await mkdir(path.dirname(path.join(root, file)), { recursive: true });
    await writeFile(path.join(root, file), "resource fixture");
  }
  const present = await inspectToolResources(root);
  assert.equal(present.toolsReady, true);
  assert.equal(present.toolsStatus, "resource-presence-checked");
  assert.equal(present.trainingReady, null);
});

test("installation verifies source bytes and marks changed or missing source unverified", async t => {
  const root = await mkdtemp(path.join(os.tmpdir(), "pt-source-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  await mkdir(path.join(root, "release"));
  await mkdir(path.join(root, "webui", "src"), { recursive: true });
  const source = path.join(root, "webui", "src", "App.jsx");
  await writeFile(source, "approved");
  await mkdir(path.join(root, "webui", "python"), { recursive: true });
  const python = path.join(root, "webui", "python", "vision_assets.py");
  await writeFile(python, "# approved helper\r\n");
  await mkdir(path.join(root, "_internal", "DeepFaceLab"), { recursive: true });
  await writeFile(path.join(root, "_internal", "DeepFaceLab", "LICENSE"), "license\r\ntext\r\n");
  await writeFile(path.join(root, "release", "version.json"), JSON.stringify({ version: "0.1.2-preview", launcherVersion: "0.1.3-preview" }));
  await writeFile(path.join(root, "release", "source-files.json"), JSON.stringify({ product: "DFL-PT-WEBUI", files: [{ path: "webui/src/App.jsx", sha256: createHash("sha256").update("approved").digest("hex") }, { path: "webui/python/vision_assets.py", sha256: createHash("sha256").update("# approved helper\n").digest("hex") }, { path: "_internal/DeepFaceLab/LICENSE", sha256: createHash("sha256").update("license\ntext\n").digest("hex") }] }));
  assert.equal((await inspectInstallation(root)).source.localVerified, true);
  await writeFile(python, "changed helper");
  assert.equal((await inspectInstallation(root)).source.localVerified, false);
  await writeFile(python, "# approved helper\n");
  assert.equal((await inspectInstallation(root)).source.localVerified, true);
  await writeFile(source, "changed");
  assert.equal((await inspectInstallation(root)).source.status, "modified-or-incomplete");
  await writeFile(path.join(root, "release", "source-files.json"), JSON.stringify({ product: "DFL-PT-WEBUI", files: [{ path: "../private", sha256: "a".repeat(64) }] }));
  assert.equal((await inspectInstallation(root)).source.localVerified, false);
});
