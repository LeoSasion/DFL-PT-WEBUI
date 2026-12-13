import assert from "node:assert/strict";
import childProcess from "node:child_process";
import { constants } from "node:fs";
import { copyFile, rm, writeFile } from "node:fs/promises";
import { syncBuiltinESMExports } from "node:module";
import path from "node:path";
import test from "node:test";
import {
  auditAlignedAssets,
  buildAlignedPoseAtlas,
  inspectAlignedAnnotation,
  inspectExtractionCoverage,
} from "../server/asset-manager.mjs";
import { PATHS } from "../server/paths.mjs";

const isolated = Boolean(process.env.DFLSN_ISOLATED_TEST_ROOT);

test("annotation reads share only verified images and reload after external edits or failures", {
  skip: !isolated || !PATHS.workspaceRoot.startsWith(path.resolve(process.env.DFLSN_ISOLATED_TEST_ROOT) + path.sep),
}, async t => {
  const directory = path.join(PATHS.workspaceRoot, "data_src", "aligned");
  const name = "annotation-cache-test.jpg";
  const target = path.join(directory, name);
  await copyFile(path.join(directory, "000000_0.jpg"), target, constants.COPYFILE_EXCL);
  t.after(() => rm(target, { force: true }));
  const spawn = t.mock.method(childProcess, "spawn");
  syncBuiltinESMExports();
  t.after(() => { spawn.mock.restore(); syncBuiltinESMExports(); });
  const inspect = () => inspectAlignedAnnotation("src", name);
  const [first, second] = await Promise.all([inspect(), inspect()]);
  assert.equal(first.sourceFilename, "000000.png");
  assert.deepEqual(first, second);
  first.landmarks.length = 0;
  assert.equal((await inspect()).landmarks.length, 68);
  assert.equal(spawn.mock.callCount(), 1);
  await copyFile(path.join(directory, "000001_0.jpg"), target);
  assert.equal((await inspect()).sourceFilename, "000001.png");
  await writeFile(target, "invalid image");
  await assert.rejects(inspect(), { code: "DFL_METADATA_FAILED" });
  await assert.rejects(inspect(), { code: "DFL_METADATA_FAILED" });
  assert.equal(spawn.mock.callCount(), 4, "failures must be retried");
  await rm(target);
  await assert.rejects(inspect(), { code: "IMAGE_MISSING" });
});

test("asset helpers expose real determinate progress without polluting their JSON result", {
  skip: isolated ? false : "requires the isolated generated DFL fixture",
}, async () => {
  const auditProgress = [];
  const audit = await auditAlignedAssets("src", {
    refresh: true,
    limit: 3,
    onProgress: (update) => auditProgress.push(update),
  });
  assert.equal(audit.analyzedCount, 3);
  assert.equal(auditProgress[0].stage, "audit-samples");
  assert.equal(auditProgress[0].current, 0);
  assert.equal(auditProgress.at(-1).current, auditProgress.at(-1).total);
  assert.equal(auditProgress.at(-1).percent, 100);

  const atlasProgress = [];
  const atlas = await buildAlignedPoseAtlas("dst", {
    onProgress: (update) => atlasProgress.push(update),
  });
  assert.equal(atlas.total, 3);
  assert.equal(atlasProgress[0].stage, "pose-atlas");
  assert.equal(atlasProgress.at(-1).current, atlasProgress.at(-1).total);
  assert.equal(atlasProgress.at(-1).percent, 100);

  const coverageProgress = [];
  const coverage = await inspectExtractionCoverage("src", {
    refresh: true,
    limit: 3,
    onProgress: (update) => coverageProgress.push(update),
  });
  assert.equal(coverage.analyzedCount, 3);
  assert.equal(coverageProgress[0].stage, "coverage-alignments");
  assert.equal(coverageProgress.at(-1).current, coverageProgress.at(-1).total);
  assert.equal(coverageProgress.at(-1).percent, 100);
});
