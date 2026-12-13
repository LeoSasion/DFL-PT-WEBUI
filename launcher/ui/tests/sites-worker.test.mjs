import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { access, copyFile, mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import worker from "../worker/index.js";

test("serves existing static assets without a fallback", async () => {
  const calls = [];
  const response = await worker.fetch(new Request("https://example.test/assets/app.js"), {
    ASSETS: {
      fetch: async (request) => {
        calls.push(new URL(request.url).pathname);
        return new Response("asset", { status: 200 });
      },
    },
  });

  assert.equal(response.status, 200);
  assert.deepEqual(calls, ["/assets/app.js"]);
});

test("falls back to index.html for an unknown app route", async () => {
  const calls = [];
  const response = await worker.fetch(
    new Request("https://example.test/flow/step-two?source=share", {
      headers: { accept: "text/html" },
    }),
    {
      ASSETS: {
        fetch: async (request) => {
          const url = new URL(request.url);
          calls.push(url.pathname + url.search);
          return new Response(url.pathname === "/index.html" ? "app" : "missing", {
            status: url.pathname === "/index.html" ? 200 : 404,
          });
        },
      },
    },
  );

  assert.equal(response.status, 200);
  assert.deepEqual(calls, ["/flow/step-two?source=share", "/index.html"]);
});

test("does not turn missing API or write requests into the app shell", async () => {
  for (const request of [
    new Request("https://example.test/api/missing", { headers: { accept: "application/json" } }),
    new Request("https://example.test/flow", { method: "POST", headers: { accept: "text/html" } }),
  ]) {
    let calls = 0;
    const response = await worker.fetch(request, {
      ASSETS: {
        fetch: async () => {
          calls += 1;
          return new Response("missing", { status: 404 });
        },
      },
    });

    assert.equal(response.status, 404);
    assert.equal(calls, 1);
  }
});

test("emits the files required by Sites packaging", async () => {
  await access(new URL("../dist/client/index.html", import.meta.url));
  await access(new URL("../dist/server/index.js", import.meta.url));
  await access(new URL("../dist/.openai/hosting.json", import.meta.url));
});

test("a public launcher build works without a local binding and never reuses stale bindings", async t => {
  const root = await mkdtemp(path.join(os.tmpdir(), "launcher-sites-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  for (const folder of ["scripts", "worker", "dist/client", ".openai"]) {
    await mkdir(path.join(root, folder), { recursive: true });
  }
  const script = path.join(root, "scripts/prepare-sites-build.mjs");
  const source = path.join(root, ".openai/hosting.json");
  const target = path.join(root, "dist/.openai/hosting.json");
  await copyFile(new URL("../scripts/prepare-sites-build.mjs", import.meta.url), script);
  await writeFile(path.join(root, "dist/client/index.html"), "launcher");
  await writeFile(path.join(root, "worker/index.js"), "export default {}");
  await writeFile(source, JSON.stringify({ d1: "fixture", r2: null }));
  execFileSync(process.execPath, [script]);
  assert.equal(await readFile(target, "utf8"), await readFile(source, "utf8"));
  await rm(source);
  execFileSync(process.execPath, [script]);
  assert.deepEqual(JSON.parse(await readFile(target, "utf8")), { d1: null, r2: null });
  await assert.rejects(access(source), { code: "ENOENT" });
});
