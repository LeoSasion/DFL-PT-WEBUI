import { stat } from "node:fs/promises";
import path from "node:path";
import { sha256File } from "./hash-file.mjs";
import { PATHS } from "./paths.mjs";

// Pinned in tae/_vendor/PROVENANCE.json. The source URL is shown to the
// operator only. The local WebUI never fetches or installs this asset.
export const TAE_VAE_SHA256 = "6578b31cc5e336233a2c842eba61b56425bbcac97c7088705f7c7db93291887e";
const expectedBytes = 30591264;
const sourceUrl = "https://huggingface.co/madebyollin/taeqi2_1/resolve/379cc3f29b1fdbf3bc02781792d88f81036780da/taeqi2_1.safetensors";

export function localTaeWeightsPath(value) {
  return typeof value === "string" && value.length <= 2048 && path.isAbsolute(value)
    && !/^[\\/]{2}|[\u0000-\u001f]/.test(value) && /\.safetensors$/i.test(value);
}

export function defaultTaeWeightsPath() {
  return process.env.TAE_VAE_WEIGHTS || PATHS.taeWeights;
}

// Passive workspace refreshes only stat the file. Explicit verification
// always reads it again, including after a failed or interrupted copy.
export async function inspectTaeWeights(value, { verify = false, hash = sha256File } = {}) {
  const selected = value || defaultTaeWeightsPath();
  const result = { sourceUrl, targetPath: PATHS.taeWeights, path: selected,
    expectedBytes, expectedSha256: TAE_VAE_SHA256, bytes: null, sha256: null, status: "invalid" };
  if (!localTaeWeightsPath(selected)) return result;
  try {
    const before = await stat(selected);
    if (!before.isFile()) return result;
    result.bytes = before.size;
    if (before.size !== expectedBytes) return result;
    if (!verify) return { ...result, status: "unverified" };
    const digest = await hash(selected);
    const after = await stat(selected);
    if (["dev", "ino", "size", "mtimeMs", "ctimeMs"].some(key => before[key] !== after[key])) return result;
    result.sha256 = digest;
    if (digest === TAE_VAE_SHA256) result.status = "verified";
  } catch (error) {
    if (error.code === "ENOENT" || error.code === "ENOTDIR") result.status = "missing";
  }
  return result;
}
