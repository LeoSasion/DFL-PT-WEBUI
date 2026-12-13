import { generateKeyPairSync } from "node:crypto";
import { writeFile } from "node:fs/promises";
import { join } from "node:path";
import { signUpdateChannel, verifyUpdateChannelPolicy } from "../../tools/update-channel-signature.mjs";

// Only the ephemeral public key and the signed fixtures leave this process.
const dir = process.argv[2];
const pair = generateKeyPairSync("ed25519");
const input = {
  version: "0.3.0", schemaVersion: 1, product: "DFL-PT-WEBUI Launcher", size: 3000000,
  sha256: "b".repeat(64), publishedAt: "2026-01-01T00:00:00Z",
  sources: ["github", "gitee"].map(provider => ({ provider,
    url: "https://" + provider + ".com/LeoSasion/DFL-PT-WEBUI/releases/download/v0.3.0/launcher.exe" })),
  extra: { description: "示例 😃\n\t\"\\/\u0001", list: [true, false, null, -5, 12345678900] },
};
const signed = signUpdateChannel(input, pair.privateKey);
const policy = { schemaVersion: 1, requiredFromVersion: "0.3.0", trustedKeys: [{
  keyId: signed.signature.keyId,
  publicKeySpkiBase64: pair.publicKey.export({ type: "spki", format: "der" }).toString("base64"),
}] };
const legacy = { ...input, version: "0.2.9" };
const examples = {
  signed, legacy, missing: input, altered: { ...signed, size: input.size + 1 },
  substituted: { ...signed, sources: [input.sources[0]] },
  unknownField: { ...signed, description: "changed" },
  wrongKey: signUpdateChannel(input, generateKeyPairSync("ed25519").privateKey, signed.signature.keyId),
  unknownKey: signUpdateChannel(input, generateKeyPairSync("ed25519").privateKey),
  badEncoding: { ...signed, signature: { ...signed.signature, value: signed.signature.value + "\n" } },
  wrongAlgorithm: { ...signed, signature: { ...signed.signature, algorithm: "rsa" } },
  badLegacySignature: { ...legacy, signature: signed.signature },
  signedLegacy: signUpdateChannel(legacy, pair.privateKey),
  fourthVersion: { ...legacy, version: "0.2.9.1" },
  numericString: { ...legacy, size: String(legacy.size) },
  badSource: { ...legacy, sources: [{ ...input.sources[0], url: input.sources[0].url.replace("LeoSasion", "Elsewhere") }] },
  pathAlias: { ...legacy, sources: [{ ...input.sources[0], url: input.sources[0].url.replace("v0.3.0", "%2fnot-a-tag") }] },
};
await writeFile(join(dir, "policy.json"), JSON.stringify(policy), { flag: "wx" });
for (const [name, candidate] of Object.entries(examples)) {
  let actual;
  try { actual = verifyUpdateChannelPolicy(candidate, policy).verified ? "trusted" : "legacy"; }
  catch { actual = "rejected"; }
  const expected = ["signed", "signedLegacy"].includes(name) ? "trusted" : name === "legacy" ? "legacy" : "rejected";
  if (actual !== expected) throw new Error("Unexpected Node result for " + name);
  await writeFile(join(dir, name + ".json"), JSON.stringify(candidate, null, 2), { flag: "wx" });
}
