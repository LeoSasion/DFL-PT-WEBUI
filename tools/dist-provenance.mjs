import { spawnSync } from "node:child_process";
import { copyFile, mkdir, mkdtemp, lstat, rename } from "node:fs/promises";
import path from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { fileURLToPath } from "node:url";
import { buildInputs, verifyDistribution } from "../release/build-integrity.mjs";

const toolsRoot = path.dirname(fileURLToPath(import.meta.url));
const repositoryRoot = path.resolve(toolsRoot, "..");
const webuiRoot = path.join(repositoryRoot, "webui");
const dist = path.join(webuiRoot, "dist");
const mode = process.argv[2] ?? "check";

async function existingDirectory(directory) {
  const info = await lstat(directory).catch(error => {
    if (error.code !== "ENOENT") throw error;
  });
  if (info && !info.isDirectory()) throw new Error("Expected an ordinary directory: " + directory);
  return Boolean(info);
}

// Windows may still be closing handles on a freshly verified build. Keep the
// existing rollback path, and never retry into an occupied destination.
async function moveBuild(from, to) {
  for (let attempt = 0; ; attempt++) {
    try { return await rename(from, to); }
    catch (error) {
      if (attempt >= 5 || !["EPERM", "EACCES", "EBUSY"].includes(error.code)) throw error;
      await delay(25 * 2 ** attempt);
      if (await existingDirectory(to) || !await existingDirectory(from)) throw error;
    }
  }
}

async function ensureDistribution(source) {
  const exists = await existingDirectory(dist);
  if (exists) {
    try { return await verifyDistribution(repositoryRoot, dist, source, false); }
    catch (error) {
      // Rebuild only a stale or incomplete tree. Never follow redirected output.
      if (error.code && error.code !== "ENOENT") throw error;
      if (!(error instanceof SyntaxError) && error.code !== "ENOENT"
          && !/^(webui\/dist is stale|missing build output)/.test(error.message)) throw error;
      console.warn("[WebUI] " + error.message);
    }
  }
  const runtime = path.join(webuiRoot, ".runtime");
  if (!await existingDirectory(runtime)) await mkdir(runtime);
  const session = await mkdtemp(path.join(runtime, "rebuild-"));
  const staged = path.join(session, "staged");
  const ready = path.join(session, "dist");
  const previous = path.join(session, "previous");
  console.log("[WebUI] Building and checking the interface in " + session);
  const result = spawnSync(process.execPath, [
    path.join(webuiRoot, "node_modules/vite/bin/vite.js"), "build", "--configLoader", "runner",
    "--outDir", path.join(staged, "client"),
  ], { cwd: webuiRoot, stdio: "inherit", windowsHide: true });
  if (result.status !== 0) throw result.error ?? new Error("WebUI build failed. Previous files unchanged.");
  // Same local (non-Sites) worker as prepare-sites-build. Never copy a local
  // hosting binding into a production build or modify the previous tree.
  await mkdir(path.join(staged, "server"));
  await copyFile(path.join(webuiRoot, "worker/index.js"), path.join(staged, "server/index.js"));
  await verifyDistribution(repositoryRoot, staged, source, true);
  await verifyDistribution(repositoryRoot, staged, await buildInputs(repositoryRoot), false);
  // Probe the whole tree before moving the last known UI. A recursive watcher
  // on the staging directory can otherwise block activation AND rollback.
  await moveBuild(staged, ready);
  if (exists) await moveBuild(dist, previous);
  try {
    await moveBuild(ready, dist);
  } catch (error) {
    if (exists && !await existingDirectory(dist)) await moveBuild(previous, dist);
    throw error;
  }
  if (exists) console.log("[WebUI] Previous interface retained at " + previous);
  await verifyDistribution(repositoryRoot, dist, await buildInputs(repositoryRoot), false);
}

if (!["write", "check", "ensure"].includes(mode)) throw new Error("usage: node tools/dist-provenance.mjs <write|check|ensure>");
const source = await buildInputs(repositoryRoot);
if (mode === "ensure") await ensureDistribution(source);
else await verifyDistribution(repositoryRoot, dist, source, mode === "write");
if (mode === "check") console.log("dist freshness check passed: source " + source.sha256);
