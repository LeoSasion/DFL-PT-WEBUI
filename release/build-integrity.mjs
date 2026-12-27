import { createHash } from "node:crypto";
import { lstat, readdir, readFile, rename, writeFile } from "node:fs/promises";
import path from "node:path";
import { sourceFileHash } from "./source-integrity.mjs";

import { fileURLToPath } from "node:url";

export async function buildInputs(repositoryRoot) {
  const webuiRoot = path.join(repositoryRoot, "webui");
  const inputs = [
    path.join(webuiRoot, "index.html"),
    path.join(webuiRoot, "package.json"),
    path.join(webuiRoot, "pnpm-lock.yaml"),
    path.join(webuiRoot, "vite.config.mjs"),
    path.join(webuiRoot, "worker", "index.js"),
    path.join(webuiRoot, "scripts", "prepare-sites-build.mjs"),
    path.join(webuiRoot, "src"),
    path.join(webuiRoot, "shared"),
    path.join(webuiRoot, "public"),
    path.join(repositoryRoot, "release", "version.json"),
    path.join(repositoryRoot, "release", "version.mjs"),
    path.join(repositoryRoot, "release", "source-integrity.mjs"),

    path.join(repositoryRoot, "tools", "dist-provenance.mjs"),
  ];
  // Older fixed archives predate this shared verifier. The launcher still
  // records a full output receipt for them, without copying new source in.
  const verifier = path.join(repositoryRoot, "release", "build-integrity.mjs");
  const exists = await lstat(verifier).catch(error => {
    if (error.code !== "ENOENT") throw error;
  });
  if (exists || (await readFile(path.join(repositoryRoot, "tools/dist-provenance.mjs"), "utf8")).includes("build-integrity.mjs")) {
    inputs.push(verifier);
  }
  return fingerprint(inputs, repositoryRoot);
}

async function filesUnder(target, outputRoot) {
  const info = await lstat(target);
  if (info.isFile()) return [target];
  if (!info.isDirectory()) throw new Error(`Unsupported link or special build file: ${target}`);
  const entries = await readdir(target);
  const nested = await Promise.all(entries
    // The local Sites binding is deliberately outside both portable packages and this receipt.
    .filter(name => target !== outputRoot || ![".build-provenance.json", ".openai"].includes(name))
    .map(name => filesUnder(path.join(target, name), outputRoot)));
  return nested.flat();
}

async function fingerprint(roots, repositoryRoot) {
  const source = Boolean(repositoryRoot);
  const outputRoot = source ? undefined : roots[0];
  const files = (await Promise.all(roots.map(root => filesUnder(root, outputRoot)))).flat()
    .map(file => path.relative(source ? repositoryRoot : outputRoot, file).replaceAll("\\", "/")).sort();
  const hash = createHash("sha256");
  for (const relative of files) {
    const bytes = await readFile(path.join(source ? repositoryRoot : outputRoot, relative));
    // Text sources may be restored by Git with different line endings. Built
    // assets must remain byte-for-byte identical, including bundled binaries.
    const digest = source ? sourceFileHash(relative, bytes) : createHash("sha256").update(bytes).digest("hex");
    hash.update(source ? relative : "webui/dist/" + relative).update("\0").update(digest).update("\0");
  }
  return { sha256: hash.digest("hex"), fileCount: files.length, files };
}

export async function verifyDistribution(repositoryRoot, dist, source, write = false) {
  const webuiRoot = path.join(repositoryRoot, "webui");
  const provenancePath = path.join(dist, ".build-provenance.json");
  const output = await fingerprint([dist], false);
  for (const relative of ["client/index.html", "server/index.js"]) {
    const info = await lstat(path.join(dist, relative)).catch(() => null);
    if (!info?.isFile() || info.size === 0) throw new Error(`missing build output: webui/dist/${relative}`);
  }

  const receipt = await lstat(provenancePath).catch(error => {
    if (error.code !== "ENOENT") throw error;
  });
  if (receipt && !receipt.isFile()) throw new Error("Invalid WebUI build receipt path");
  if (write) {
    // A truncated Vite build must not become the new baseline. Resolve only
    // generated local asset names against the inventory, never against the host.
    const index = await readFile(path.join(dist, "client/index.html"), "utf8");
    const built = new Set(output.files);
    for (const [, asset] of index.matchAll(/\b(?:src|href)\s*=\s*["'](?:\.?\/)?(assets\/[^"'?#]+)/gi)) {
      if (!built.has("client/" + asset)) throw new Error(`Missing built client asset: ${asset}`);
    }
    const worker = await readFile(path.join(webuiRoot, "worker", "index.js"));
    if (!worker.equals(await readFile(path.join(dist, "server", "index.js")))) {
      throw new Error("Built worker differs from webui/worker/index.js");
    }
    const payload = {
      schemaVersion: 2,
      sourceSha256: source.sha256,
      sourceFileCount: source.fileCount,
      outputSha256: output.sha256,
      outputFileCount: output.fileCount,
      nodeMajor: Number(process.versions.node.split(".")[0]),
    };
    const temporary = `${provenancePath}.${process.pid}.tmp`;
    await writeFile(temporary, `${JSON.stringify(payload, null, 2)}\n`, { encoding: "utf8", flag: "wx" });
    await rename(temporary, provenancePath);
    console.log(`build provenance written: ${payload.sourceSha256}`);
  } else {
    const payload = JSON.parse(await readFile(provenancePath, "utf8"));
    if (payload?.schemaVersion !== 2
        || payload.sourceSha256 !== source.sha256 || payload.sourceFileCount !== source.fileCount
        || payload.outputSha256 !== output.sha256 || payload.outputFileCount !== output.fileCount) {
      throw new Error("webui/dist is stale; run the pinned production build before packaging");
    }
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [, , action, root] = process.argv;
  if (!["check", "write"].includes(action) || !root || !path.isAbsolute(root)) throw new Error("Expected check|write and an absolute project root");
  const dist = path.join(root, "webui/dist");
  if (action === "write") await verifyDistribution(root, dist, await buildInputs(root), true);
  await verifyDistribution(root, dist, await buildInputs(root));
}
