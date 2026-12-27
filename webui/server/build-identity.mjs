import path from "node:path";
import { lstat, readFile } from "node:fs/promises";
import { buildInputs, verifyDistribution } from "../../release/build-integrity.mjs";
import { inspectInstallation } from "../../release/installation.mjs";

async function readLocal(file) {
  const info = await lstat(file);
  if (!info.isFile() || info.size > 65536) throw new Error("Invalid build record");
  return JSON.parse(await readFile(file, "utf8"));
}

async function clientBuild(root) {
  const dist = path.join(root, "webui", "dist");
  const source = await buildInputs(root);
  await verifyDistribution(root, dist, source);
  const receipt = await readLocal(path.join(dist, ".build-provenance.json"));
  if (receipt.sourceSha256 !== source.sha256 || !/^[a-f0-9]{64}$/.test(receipt.outputSha256)) return null;
  return receipt.outputSha256;
}

// A local manifest alone proves neither a release revision nor a current client.
export async function inspectBuild(root, commands) {
  const [release, pin, clientSha256] = await Promise.all([
    inspectInstallation(root),
    readLocal(path.join(root, "release", "source-pin.json")).catch(() => null),
    clientBuild(root).catch(() => null),
  ]);
  const configuredPin = pin?.applicationVersion === release.appVersion
    && /^[a-f0-9]{40}$/.test(pin.sourceCommit) ? pin.sourceCommit : null;
  // An official ZIP predates its own launcher pin. The verified install receipt
  // records that pin but cannot independently prove a match with a configured target.
  const pinnedRevision = configuredPin ?? (release.installationSource === "official-source" && release.source.verified
    ? release.source.revision : null);
  const channel = release.source.verified
    ? (release.source.revision === configuredPin ? "fixed" : "installed")
    : release.installationSource === "local-source" ? "local" : "unverified";
  return { ...release, build: { channel, clientSha256, pinnedRevision,
    taePreview: commands.some(command => command.id === "merge.preview_tae") } };
}
