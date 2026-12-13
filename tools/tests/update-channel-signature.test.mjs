import assert from "node:assert/strict";
import { generateKeyPairSync } from "node:crypto";
import { spawnSync } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";
import { checkLauncherChannel, checkMirrorAgreement, checkUpdateManifest, launcherVersionNumber } from "../launcher-release.mjs";
import {
  publicKeyId,
  signUpdateChannel,
  verifyUpdateChannel,
  verifyUpdateChannelPolicy,
} from "../update-channel-signature.mjs";

function manifest(version = "0.3.0") {
  return {
    schemaVersion: 1,
    product: "DFL-PT-WEBUI Launcher",
    version,
    publishedAt: "2026-08-31T00:00:00Z",
    sha256: "b".repeat(64),
    size: 2_448_384,
    sources: [{
      provider: "github",
      url: `https://github.com/LeoSasion/DFL-PT-WEBUI/releases/download/v${version}/launcher.exe`,
    }],
  };
}

test("preview channel matches EXE constants independently of the app and cannot be signed as a candidate", async () => {
  const read = file => readFile(new URL("../../launcher/" + file, import.meta.url), "utf8");
  const channel = JSON.parse(await read("update-channel.json"));
  const constants = await read("host/LauncherConstants.cs");
  checkLauncherChannel(channel, channel.version, constants);
  assert.equal(launcherVersionNumber("0.1.8-preview"), "0.1.8");
  assert.throws(() => checkLauncherChannel(channel, "9.9.9", constants), /matching launcher version/);
  assert.equal(channel.enabled, false);
  assert.throws(() => checkLauncherChannel({ ...channel, enabled: true }, channel.version, constants));
  assert.throws(() => checkLauncherChannel(channel, channel.version,
    constants.replace("LauncherSelfUpdatesEnabled = false", "LauncherSelfUpdatesEnabled = true")), /must be disabled/);
  assert.throws(() => checkLauncherChannel(channel, channel.version, constants.replace("OnlineUpdatesEnabled = false", "OnlineUpdatesEnabled = true")));
  assert.throws(() => checkLauncherChannel({ ...channel, sources: [channel.sources[0], channel.sources[0]] }, channel.version, constants), /endpoint/);
  assert.throws(() => signUpdateChannel(channel, null), /executable manifest/);
  assert.throws(() => verifyUpdateChannelPolicy(channel, {}), /executable manifest/);
});

test("candidate verification requires an explicit executable manifest", () => {
  const script = fileURLToPath(new URL("../update-channel-signature.mjs", import.meta.url));
  const result = spawnSync(process.execPath, [script, "verify-policy"], { encoding: "utf8" });
  assert.equal(result.status, 1);
  assert.match(result.stderr, /--manifest must name/);
});

test("CLI verifies each mirror independently with a temporary trusted key", async t => {
  const folder = await mkdtemp(join(tmpdir(), "pt-update-test-"));
  t.after(() => rm(folder, { recursive: true, force: true }));
  const script = fileURLToPath(new URL("../update-channel-signature.mjs", import.meta.url));
  const primary = join(folder, "primary.json"), mirror = join(folder, "mirror.json"), policy = join(folder, "policy.json");
  const { privateKey, publicKey } = generateKeyPairSync("ed25519");
  const signed = signUpdateChannel(manifest(), privateKey);
  const key = {
    keyId: signed.signature.keyId,
    publicKeySpkiBase64: publicKey.export({ type: "spki", format: "der" }).toString("base64"),
  };
  await writeFile(policy, JSON.stringify({ schemaVersion: 1, requiredFromVersion: "0.3.0", trustedKeys: [key] }));
  await writeFile(primary, JSON.stringify(signed));
  const run = async value => {
    await writeFile(mirror, JSON.stringify(value));
    return spawnSync(process.execPath, [script, "verify-policy", "--manifest", primary, "--mirror", mirror,
      "--policy", policy, "--expected-version", "0.3.0-preview"], { encoding: "utf8", timeout: 10000 });
  };
  const valid = await run(signed);
  assert.equal(valid.status, 0, valid.stderr);
  assert.match(valid.stdout, /mirrors agree/);
  assert.match((await run(manifest())).stderr, /requires an Ed25519/);
  assert.match((await run({ ...signed, size: signed.size + 1 })).stderr, /signature is invalid/);
  const other = generateKeyPairSync("ed25519");
  assert.match((await run(signUpdateChannel(manifest(), other.privateKey, key.keyId))).stderr, /signature is invalid/);
  assert.match((await run(signUpdateChannel({ ...manifest(), size: signed.size + 1 }, privateKey))).stderr, /disagree/);
});

test("numeric candidates match preview assemblies and mirrored executable metadata", () => {
  const candidate = manifest("0.1.8");
  const mirror = manifest("0.1.8");
  mirror.sources[0].provider = "gitee";
  mirror.sources[0].url = mirror.sources[0].url.replace("github.com", "gitee.com");
  checkUpdateManifest(candidate, "0.1.8-preview");
  checkUpdateManifest(mirror, "0.1.8-preview");
  checkMirrorAgreement(candidate, mirror);
  assert.throws(() => checkUpdateManifest(candidate, "0.1.9-preview"), /expected launcher version/);
  assert.throws(() => checkUpdateManifest(manifest("0.1.8-preview")), /numeric/);
  for (const change of [{ version: "0.1.9" }, { size: 2419712 }, { sha256: "a".repeat(64) }]) {
    assert.throws(() => checkMirrorAgreement(candidate, { ...mirror, ...change }), /disagree/);
  }
});

test("legacy unsigned policy still checks product, size, SHA-256 and official PT repository", () => {
  const candidate = manifest("0.1.8");
  const policy = { schemaVersion: 1, requiredFromVersion: "0.3.0", trustedKeys: [] };
  for (const change of [{ product: "other" }, { size: 23 }, { sha256: "abc" }, { sources: [] }, { signature: null }]) {
    assert.throws(() => verifyUpdateChannelPolicy({ ...candidate, ...change }, policy));
  }
  for (const replacement of ["https://github.com/other/project", "http://github.com/LeoSasion/DFL-PT-WEBUI",
    "https://user@github.com/LeoSasion/DFL-PT-WEBUI", "https://github.com:444/LeoSasion/DFL-PT-WEBUI"]) {
    const url = replacement + "/releases/download/v0.1.8/launcher.exe";
    assert.throws(() => verifyUpdateChannelPolicy({ ...candidate, sources: [{ provider: "github", url }] }, policy), /PT release/);
  }
});

test("Ed25519 channel signatures verify and reject payload tampering", () => {
  const { privateKey, publicKey } = generateKeyPairSync("ed25519");
  const signed = signUpdateChannel(manifest(), privateKey);
  assert.equal(signed.signature.keyId, publicKeyId(publicKey));
  assert.equal(verifyUpdateChannel(signed, publicKey), true);
  assert.equal(verifyUpdateChannel({ ...signed, size: signed.size + 1 }, publicKey), false);
  assert.equal(verifyUpdateChannel({ ...signed, version: "0.3.1" }, publicKey), false);
});

test("signature policy accepts legacy releases and requires trusted future keys", () => {
  const { privateKey, publicKey } = generateKeyPairSync("ed25519");
  const signed = signUpdateChannel(manifest(), privateKey);
  const publicKeySpkiBase64 = publicKey.export({ type: "spki", format: "der" }).toString("base64");
  const policy = {
    schemaVersion: 1,
    requiredFromVersion: "0.3.0",
    trustedKeys: [{ keyId: signed.signature.keyId, publicKeySpkiBase64 }],
  };
  assert.equal(verifyUpdateChannelPolicy(manifest("0.2.0"), policy).legacy, true);
  assert.throws(() => verifyUpdateChannelPolicy(manifest("0.3.0"), policy), /requires an Ed25519 signature/);
  assert.equal(verifyUpdateChannelPolicy(signed, policy).verified, true);
  assert.throws(
    () => verifyUpdateChannelPolicy(signed, { ...policy, trustedKeys: [] }),
    /not trusted/,
  );
});
