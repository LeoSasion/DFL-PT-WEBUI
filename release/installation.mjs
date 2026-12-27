import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { isSourceSnapshotPath, sourceFileHash } from "./source-integrity.mjs";

const defaultRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const hashPattern = /^[a-f0-9]{64}$/i;
const commitPattern = /^[a-f0-9]{40}$/i;
const version = value => /^\d+\.\d+\.\d+(?:-[a-z0-9.-]+)?$/i.test(value ?? "") ? value : "unknown";
async function json(root, relative) {
  try { return JSON.parse(await readFile(path.join(root, relative), "utf8")); }
  catch { return null; }
}

// This allowlist never reads user settings, Git's private HEAD, or runtime logs.
export async function inspectInstallation(root = defaultRoot) {
  const [release, record, inventory] = await Promise.all([
    json(root, "release/version.json"), json(root, "release/installation.json"),
    readFile(path.join(root, "release/source-files.json")).catch(() => null),
  ]);
  let manifest;
  try { manifest = JSON.parse(inventory?.toString("utf8")); } catch { /* unreadable inventory */ }
  const manifestSha256 = inventory ? createHash("sha256").update(inventory).digest("hex") : null;
  const paths = new Set();
  let localVerified = false;
  if (manifest?.product === "DFL-PT-WEBUI" && Array.isArray(manifest.files) && manifest.files.length > 0) {
    localVerified = true;
    for (const entry of manifest.files) {
      if (!entry || !hashPattern.test(entry.sha256 ?? "") || typeof entry.path !== "string"
        || !isSourceSnapshotPath(entry.path) || paths.has(entry.path.toLowerCase())) { localVerified = false; break; }
      paths.add(entry.path.toLowerCase());
      try {
        const bytes = await readFile(path.join(root, entry.path));
        if (sourceFileHash(entry.path, bytes) !== entry.sha256) { localVerified = false; break; }
      } catch { localVerified = false; break; }
    }
  }
  // The embedded pin names an upgrade target. Only an installer receipt can
  // associate this particular inventory with a source revision.
  const installed = record?.schemaVersion === 1 && record.product === "DFL-PT-WEBUI"
    && ["official-source", "source", "portable"].includes(record.installationSource) ? record : null;
  const appVersion = version(release?.version);
  const bound = Boolean(installed && appVersion !== "unknown" && release.product === installed.product
    && installed.applicationVersion === appVersion && manifest?.schemaVersion === 1
    && manifestSha256 && installed.manifestSha256 === manifestSha256
    && commitPattern.test(installed.sourceCommit ?? "")
    && (installed.installationSource === "official-source"
      ? hashPattern.test(installed.archiveSha256 ?? "") : commitPattern.test(installed.sourceTree ?? "")));
  const verified = localVerified && bound;
  const source = verified ? installed : {};
  return {
    product: "DFL-PT-WEBUI",
    appVersion,
    launcherVersion: version(release?.launcherVersion),
    installationSource: installed?.installationSource ?? "local-source",
    source: {
      revision: commitPattern.test(source.sourceCommit ?? "") ? source.sourceCommit : null,
      tree: commitPattern.test(source.sourceTree ?? "") ? source.sourceTree : null,
      archiveSha256: hashPattern.test(source.archiveSha256 ?? "") ? source.archiveSha256 : null,
      contentSha256: manifest ? createHash("sha256").update(JSON.stringify(manifest.files ?? [])).digest("hex") : null,
      localVerified, verified,
      status: localVerified ? "content-verified" : inventory ? "modified-or-incomplete" : "unverified",
      receiptStatus: verified ? "matched" : !record ? "missing"
        : installed && !installed.manifestSha256 ? "unbound" : "mismatch",
    },
    portable: source.installationSource === "portable" ? { version: appVersion, status: "installed" } : null,
  };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const index = process.argv.indexOf("--root");
  const root = index >= 0 ? process.argv[index + 1] : defaultRoot;
  const installation = await inspectInstallation(root);
  if (process.argv.includes("--verify-build")) {
    // This probe also runs from the embedded launcher. Never import code
    // from the selected project just to display its readiness.
    try {
      const { buildInputs, verifyDistribution } = await import("./build-integrity.mjs");
      await verifyDistribution(root, path.join(root, "webui/dist"), await buildInputs(root));
      installation.buildVerified = true;
    } catch { installation.buildVerified = false; }
  }
  console.log(JSON.stringify(installation));
}
