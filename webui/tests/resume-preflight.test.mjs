import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { getCommandDefinition, prepareCommand } from "../server/command-registry.mjs";
import { PATHS } from "../server/paths.mjs";
import { ME_DEFAULT_CONFIG } from "../shared/me-training-options.mjs";
import { TAE_DEFAULT_CONFIG } from "../shared/tae-training-options.mjs";
import { reusableParameters } from "../src/domain/desk-review.js";
import { createTaskConfiguration } from "../src/domain/task-configuration.js";
import { resumeModelParameters } from "../src/domain/training-context.js";

const root = process.env.DFLSN_ISOLATED_TEST_ROOT;
const isolated = { skip: root ? false : "requires isolated fixture" };

// Stop at the access check, after the real intent validation and before
// opening any facesets. These synthetic files are never loaded as weights.
async function fixture(t, type, config) {
  assert.equal(PATHS.workspaceRoot, path.join(root, "repo", "workspace"));
  const models = path.join(PATHS.workspaceRoot, "model");
  await mkdir(models, { recursive: true });
  const dir = await mkdtemp(path.join(models, "intent-"));
  const name = path.basename(dir);
  const checkpoint = type === "ME" ? "me.pt" : "tae.pt";
  const format = type === "ME" ? "me-pytorch" : "tae-liae-pytorch";
  const vae_weights = path.join(dir, "fixture.safetensors");
  const metadata = JSON.stringify({ name, format, model_class: type, version: 1, checkpoint, config, iteration: 5,
    vae_weights, vae_sha256: "6578b31cc5e336233a2c842eba61b56425bbcac97c7088705f7c7db93291887e" });
  await writeFile(path.join(dir, checkpoint), "fixture");
  await writeFile(path.join(dir, "metadata.json"), metadata);
  if (type === "TAE") await writeFile(vae_weights, "fixture");
  t.after(async () => {
    try {
      assert.equal(await readFile(path.join(dir, checkpoint), "utf8"), "fixture");
      assert.equal(await readFile(path.join(dir, "metadata.json"), "utf8"), metadata);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });
  return { name, type, format, config, files: [checkpoint], vae_weights };
}

async function verifyResume(command, parameters) {
  const stop = new Error("intent checked");
  await assert.rejects(prepareCommand(command.id, { launchMode: "guided", parameters,
    checkAccess: (_definition, _parameters, { training }) => {
      assert.equal(training.resumed, true);
      assert.ok(!training.initializeFrom);
      throw stop;
    },
  }), error => error === stop);
}

test("saved ME creation reopens as a resume through server preflight", isolated, async t => {
  const command = getCommandDefinition("train.me");
  const model = await fixture(t, "ME", ME_DEFAULT_CONFIG);
  const job = { commandId: command.id, state: "succeeded", parameters: {
    forceModelName: model.name, initializeFrom: "old-parent", silentStart: false, cpuOnly: true,
  } };
  const inputs = reusableParameters(job, [command], [model]);
  await verifyResume(command, createTaskConfiguration(command, inputs, [model]).parameters);
});

test("expired TAE cutoff blocks another 600 minutes until explicitly changed or removed", isolated, async t => {
  const command = getCommandDefinition("train.tae");
  const model = await fixture(t, "TAE", TAE_DEFAULT_CONFIG);
  const job = { commandId: command.id, parameters: {
    forceModelName: model.name, cpuOnly: true, maxMinutes: 600, stopAtUtc: "2000-01-01T08:00:00+08:00",
  } };
  const inputs = resumeModelParameters(job, model);
  const { parameters } = createTaskConfiguration(command, inputs, [model]);
  assert.equal(parameters.maxMinutes, 600);
  await assert.rejects(prepareCommand(command.id, { launchMode: "guided", parameters }),
    error => error.code === "PARAMETER_INVALID" && /固定截止时间/.test(error.message));
  for (const stopAtUtc of ["", "2099-01-01T08:00:00+08:00"]) {
    await verifyResume(command, { ...parameters, stopAtUtc });
  }
});
