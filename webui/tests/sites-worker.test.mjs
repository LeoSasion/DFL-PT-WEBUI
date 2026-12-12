import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { access, copyFile, mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { promisify } from "node:util";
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

test("a normal production build contains the client and worker without a local deployment binding", async () => {
  assert.ok((await readFile(new URL("../dist/client/index.html", import.meta.url))).length);
  assert.deepEqual(await readFile(new URL("../dist/server/index.js", import.meta.url)),
    await readFile(new URL("../worker/index.js", import.meta.url)));
  await assert.rejects(access(new URL("../dist/.openai/hosting.json", import.meta.url)), { code: "ENOENT" });
});

test("explicit Sites preparation requires and copies its binding, then local preparation removes it", async t => {
  const root = await mkdtemp(path.join(os.tmpdir(), "pt-sites-test-"));
  t.after(async () => {
    assert.equal(path.dirname(root), path.resolve(os.tmpdir()));
    assert.match(path.basename(root), /^pt-sites-test-/);
    await rm(root, { recursive: true, force: true, maxRetries: 3 });
  });
  for (const folder of ["scripts", "worker", "dist/client", ".openai"]) {
    await mkdir(path.join(root, folder), { recursive: true });
  }
  const script = path.join(root, "scripts/prepare-sites-build.mjs");
  await copyFile(new URL("../scripts/prepare-sites-build.mjs", import.meta.url), script);
  await writeFile(path.join(root, "dist/client/index.html"), "<html></html>");
  await writeFile(path.join(root, "worker/index.js"), "export default {};");
  const prepare = (...args) => promisify(execFile)(process.execPath, [script, ...args], { cwd: root, timeout: 15000 });
  await assert.rejects(prepare("--sites"), /Missing Sites build input/);
  const config = path.join(root, ".openai/hosting.json");
  const output = path.join(root, "dist/.openai/hosting.json");
  const fixture = '{"project":"test-only"}';
  await writeFile(config, fixture);
  await prepare("--sites");
  assert.equal(await readFile(output, "utf8"), fixture);
  assert.equal(await readFile(path.join(root, "dist/server/index.js"), "utf8"), "export default {};");
  await prepare();
  await assert.rejects(access(output), { code: "ENOENT" });
  assert.equal(await readFile(config, "utf8"), fixture);
});
