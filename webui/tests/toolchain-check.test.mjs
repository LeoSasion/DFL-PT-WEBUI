import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import os from "node:os";
import { coreResources, inspectToolResources } from "../server/system-readiness.mjs";
import { inspectLocalToolchain } from "../server/toolchain-check.mjs";

async function fixture(t) {
  const root = await mkdtemp(path.join(os.tmpdir(), "dfl-toolchain-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const put = async (file, data) => {
    const target = path.join(root, file);
    await mkdir(path.dirname(target), { recursive: true });
    await writeFile(target, data);
  };
  for (const key of ["ffmpeg", "ffprobe", "python"]) await put(coreResources[key], "fixture");
  return { root, put };
}
const byKey = report => Object.fromEntries(report.items.map(item => [item.key, item]));

test("manual inspection checks isolated executables, availability and actual pinned bytes separately", async t => {
  const { root, put } = await fixture(t);
  const sha256 = createHash("sha256").update("expected").digest("hex");
  await put("release/generic-xseg.json", JSON.stringify({ converted: { sha256 }, metadata: { sha256 } }));
  await put("_internal/model_generic_xseg/XSeg_256.pth", "expected");
  await put("_internal/model_generic_xseg/XSeg_data.dat", "corrupt");
  await put(coreResources.extractor, "present");
  const calls = [];
  const report = await inspectLocalToolchain(root, async (file, args, options) => {
    calls.push([file, args, options]);
    const tool = path.basename(file, ".exe");
    return { stdout: tool === "python" ? 'notice\n{"python":"3.12.14","torch":"2.9.1+cu128","cuda":false}'
      : tool + " version 9.0.1-essentials_build-www.gyan.dev (test)" };
  });
  assert.equal(calls.length, 3);
  for (const [file, args, options] of calls) {
    const name = path.basename(file, ".exe");
    assert.equal(file, path.join(root, coreResources[name]));
    assert.deepEqual(args.slice(0, 3), name === "python" ? ["-I", "-B", "-c"] : ["-version"]);
    assert.equal(options.windowsHide, true);
    assert.equal(options.cwd, root);
    assert.ok(options.timeout > 0 && options.maxBuffer > 0 && !options.shell);
  }
  assert.ok(!JSON.stringify(report).includes(JSON.stringify(root).slice(1,-1)));
  const items = byKey(report);
  assert.equal(items.python.version, "3.12.14");
  assert.equal(items.torch.version, "2.9.1+cu128");
  assert.equal(items.cuda.status, "unavailable");
  assert.equal(items.ffmpeg.status, "passed");
  assert.equal(items.ffprobe.status, "passed");
  assert.equal(items.extractor.status, "present");
  assert.equal(items.xseg.status, "verified");
  assert.equal(items.xsegData.status, "invalid");
  assert.equal(items.codec.status, "missing");
});

test("empty files, directories, missing pins and failed probes never report readiness", async t => {
  const { root, put } = await fixture(t);
  await put(coreResources.me, "");
  await mkdir(path.join(root, coreResources.extractor), { recursive: true });
  await put("_internal/model_generic_xseg/XSeg_256.pth", "untrusted");
  const readiness = await inspectToolResources(root);
  assert.equal(readiness.checks.me, false);
  assert.equal(readiness.checks.extractor, false);
  const report = await inspectLocalToolchain(root, async file => {
    if (file.endsWith("python.exe")) throw Object.assign(new Error(root), { killed: true });
    if (file.endsWith("ffprobe.exe")) throw Object.assign(new Error(root), { code: "EACCES" });
    return { stdout: "ffprobe version 1.1" };
  });
  const items = byKey(report);
  for (const [key, expected] of Object.entries({ python: "timeout", torch: "unknown", cuda: "unknown",
    ffmpeg: "failed", ffprobe: "denied", me: "invalid", extractor: "invalid", xseg: "unknown" })) {
    assert.equal(items[key].status, expected, key);
  }
});
