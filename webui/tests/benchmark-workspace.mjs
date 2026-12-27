// Run via tests/run-isolated.mjs --benchmark-workspace. Never populate a real project.
import assert from "node:assert/strict";
import { readFile, realpath, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { listAlignedAssets } from "../server/asset-manager.mjs";
import { PATHS } from "../server/paths.mjs";
import { inspectWorkspace, listMergeReview } from "../server/workspace-manager.mjs";

export async function populate(large = false) {
  const root = process.env.DFLSN_ISOLATED_TEST_ROOT;
  assert.ok(root && path.dirname(root) === path.resolve(os.tmpdir()) && path.basename(root).startsWith("dflsn-webui-tests-"));
  // Windows may spell the same temp directory with an 8.3 alias.
  const workspace = path.join(await realpath(os.tmpdir()), path.basename(root), "repo", "workspace");
  assert.equal(await realpath(PATHS.workspaceRoot), workspace);
  for (const slot of ["data_src", "data_dst", "data_src/aligned", "data_dst/aligned", "data_dst/merged", "data_dst/merged_mask"]) {
    const directory = path.join(workspace, slot);
    assert.equal(await realpath(directory), directory);
    const aligned = slot.endsWith("/aligned");
    const count = large ? slot === "data_src/aligned" ? 50000 : aligned || slot === "data_src" ? 3 : 30000
      : slot === "data_src/aligned" ? 12000 : 4800;
    const file = i => path.join(directory, String(i).padStart(6, "0") + (aligned ? "_0.jpg" : ".png"));
    // Only the aligned page reads image metadata. The other slots exercise
    // naming, timestamps and pairing on a legacy sequence without a receipt.
    const sample = await Promise.all([0, 1, 2].map(i => aligned ? readFile(file(i)) : Buffer.from("frame")));
    for (let i = 3; i < count; i += 32) {
      await Promise.all(Array.from({ length: Math.min(32, count - i) }, (_, j) =>
        writeFile(file(i + j), large && aligned && i+j >= 100 ? Buffer.from("metadata") : sample[(i + j) % 3], { flag: "wx" })));
    }
  }
}

async function measure(name, run) {
  const expected = await run();
  const times = [];
  for (let i = 0; i < 7; i++) {
    const start = performance.now();
    const actual = await run();
    times.push(Number((performance.now() - start).toFixed(2)));
    assert.deepEqual(actual, expected);
  }
  console.log(name, { medianMs: [...times].sort((a, b) => a - b)[3], samplesMs: times });
  return expected;
}

if (!process.argv[1].endsWith("benchmark-desk.mjs")) test("workspace inventory and browsing benchmark", async () => {
  await populate();
  const snapshot = await measure("workspace", async () => {
    const { datasets, readiness } = await inspectWorkspace();
    return { datasets, readiness };
  });
  assert.equal(Object.values(snapshot.datasets).reduce((sum, row) => sum + row.count, 0), 36000);
  assert.equal(snapshot.readiness.frameIdsMatch, true);
  const page = await measure("aligned", () => listAlignedAssets("src", { offset: 4200, limit: 60 }));
  assert.equal(page.total, 12000);
  assert.equal(page.items.filter(item => item.hasDflMetadata).length, 60);
  const review = await measure("merge", () => listMergeReview({ offset: 2000, limit: 120 }));
  assert.equal(review.items.length, 120);
  assert.equal(review.completeCount, 4800);
  assert.equal(review.sequenceVerification.provenance, "unverified");
});
