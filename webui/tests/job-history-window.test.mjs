import test from "node:test";
import assert from "node:assert/strict";
import path from "node:path";
import { runtimeApi } from "../src/runtime/api.js";

test("large history path templates are opt-in and round trip the full public projection", {
  skip: !process.env.DFLSN_ISOLATED_TEST_ROOT,
}, async t => {
  const { RuntimeServer } = await import("../server/app-server.mjs");
  const { JobManager } = await import("../server/job-manager.mjs");
  const { jobDirectory } = await import("../server/paths.mjs");
  const manager = new JobManager();
  for (let i = 0; i < 1002; i++) {
    const id = "history-" + i;
    const directory = jobDirectory(id);
    manager.jobs.set(id, {
      id, directory, eventsFile: path.join(directory, "events.ndjson"),
      previewFile: path.join(directory, i ? "preview.png" : "旧版预览.png"),
      historyOnly: true, state: i ? "succeeded" : "failed", error: i ? null : "错误",
      createdAt: new Date(1700000000000 + i).toISOString(), sequence: i,
      commandId: "src.extract_faces", label: "任务 " + i, parameters: { detector: "s3fd" },
      commandLine: "synthetic-" + i, workspaceAccess: [{ path: "data_src/aligned", mode: "write" }],
    });
  }
  const server = new RuntimeServer({ jobManager: manager });
  const original = globalThis.fetch;
  t.after(() => { globalThis.fetch = original; });
  let raw;
  globalThis.fetch = async (url, { headers }) => {
    const request = { method: "GET", headers: Object.fromEntries(new Headers(headers)) };
    await server.handleApi(request, {
      writeHead(status) { assert.equal(status, 200); },
      end(text) { raw = text; },
    }, new URL(url, "http://127.0.0.1"));
    return new Response(raw);
  };
  const plain = await runtimeApi.jobs();
  const headers = { "X-DFL-Job-Window": "all" };
  const legacy = await runtimeApi.jobs({ headers });
  const legacySize = Buffer.byteLength(raw);
  assert.deepEqual(legacy.jobs, plain);
  assert.equal(legacy.pathTemplate, undefined);
  headers["X-DFL-Job-Paths"] = "template-v1";
  const full = await runtimeApi.jobs({ headers });
  const wire = JSON.parse(raw).data;
  assert.equal(wire.jobs[0].paths, null);
  assert.deepEqual(wire.jobs.at(-1).paths, plain.at(-1).paths);
  assert.deepEqual(full.jobs, plain);
  assert.ok(Buffer.byteLength(raw) < legacySize);
  t.diagnostic("1002 public job rows, bytes " + legacySize + " -> " + Buffer.byteLength(raw));
  headers["X-DFL-History-Version"] = full.version;
  const delta = await runtimeApi.jobs({ headers });
  assert.deepEqual(delta.jobs, []);
  assert.equal(delta.retained, true);
  assert.equal(delta.pathTemplate, undefined);
  manager.jobs.delete("history-1");
  const archived = await runtimeApi.jobs({ headers });
  assert.equal(archived.retained, false);
  assert.deepEqual(archived.jobs, plain.filter(row => row.id !== "history-1"));
});
