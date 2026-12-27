import { createHash } from "node:crypto";
import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";

const hash = value => createHash("sha256").update(value).digest("hex");
const argument = (launch, flag) => launch.args[launch.args.indexOf(flag) + 1];
const json = (file, value) => writeFile(file, JSON.stringify(value));
function canonical(value) {
  if (Array.isArray(value)) return "[" + value.map(canonical).join(",") + "]";
  if (value && typeof value === "object") return "{" + Object.keys(value).sort()
    .map(key => JSON.stringify(key) + ":" + canonical(value[key])).join(",") + "}";
  return JSON.stringify(value);
}

export async function publish(manager, job, launch) {
  const { modelKey, mode, iteration, checkpointSha256, vaeSha256 } = job.evaluation;
  const datasets = { src: { fingerprint: hash("src") }, dst: { fingerprint: hash("dst") } };
  const samples = ["src", "dst"].map(side => ({ id: side + "-p0-y0-01", side, cellId: "p0-y0", yaw: 0, pitch: 0 }));
  const manifest = { schemaVersion: 1, modelKey, modelClass: "TAE", modelName: job.parameters.forceModelName,
    evaluationMode: mode, identityIndependentHoldoutVerified: false, datasets, samples };
  const manifestId = hash(canonical(manifest)).slice(0, 24);
  const modelSignature = { modelClass: "TAE", vaeSha256 };
  const report = { mode, identityIndependentHoldoutVerified: false, checkpointSha256, nonComparableMetrics: [],
    comparisonKey: hash(canonical([modelKey, manifestId, modelSignature, 1, mode])) };
  const summary = { schemaVersion: 1, manifestId, iteration, modelKey, metricSchemaVersion: 1, modelSignature,
    integrityVersion: 1, integrityNonce: "1234567890abcdef", createdAt: "2026-12-12T00:00:00Z", evaluation: report,
    samples: samples.map(sample => ({ ...sample, metrics: {}, variants: ["input"], variantSha256: { input: hash("image") } })) };
  const snapshotId = "iter-00000007-" + hash("ME-evaluation-snapshot-v1\0" + canonical(summary)).slice(0, 24);
  const target = manager.snapshotDirectory(modelKey, snapshotId);
  await mkdir(target, { recursive: true });
  const file = manager.manifestPath(modelKey, manifestId);
  await mkdir(path.dirname(file), { recursive: true });
  await json(file, { ...manifest, manifestId });
  const receipt = { modelKey, manifestId, iteration, checkpointSha256 };
  await json(path.join(target, "summary.json"), { ...summary, snapshotId });
  await json(path.join(target, "attestation.json"), { schemaVersion: 1, ...receipt, modelClass: "TAE", vaeSha256, datasets, evaluationMode: mode });
  await json(argument(launch, "--result-file"), { ...receipt, snapshotId });
  return { snapshotId, manifestId, target };
}
