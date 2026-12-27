import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import test from "node:test";
import { buildAlignedRoleGroups, buildAlignedSimilarityGroups, roleDatasetSnapshot,
  retainAlignedRoles, listAlignedAssets } from "../server/asset-manager.mjs";
import { PATHS } from "../server/paths.mjs";
import { RuntimeServer } from "../server/app-server.mjs";

test("role analysis respects existing GPU owners and releases only its own lease", () => {
  const original = process.env.DFL_ROLE_DEVICE;
  const runtime = new RuntimeServer();
  const manager = runtime.jobManager;
  try {
    delete process.env.DFL_ROLE_DEVICE;
    manager.acquireLocks("other-job", ["gpu"]);
    assert.equal(runtime.reserveRoleGpu(), null);
    assert.equal(manager.locks.get("gpu"), "other-job");
    manager.releaseLocks({id:"other-job", locks:["gpu"]});
    const release = runtime.reserveRoleGpu();
    assert.equal(typeof release, "function");
    assert.equal(runtime.reserveRoleGpu(), null);
    assert.throws(() => manager.acquireLocks("other-job", ["gpu"]), {code:"RESOURCE_LOCKED"});
    release();
    assert.ok(!manager.locks.has("gpu"));
    process.env.DFL_ROLE_DEVICE = "cpu";
    assert.equal(runtime.reserveRoleGpu(), null);
  } finally {
    if (original === undefined) delete process.env.DFL_ROLE_DEVICE;
    else process.env.DFL_ROLE_DEVICE = original;
  }
});

test("person grouping separates cooccurrence, weak bridges and invalid descriptors", () => {
  const result = spawnSync(process.env.DFLSN_TEST_PYTHON || PATHS.python,
    ["tests/role-grouping-contract.py"], { encoding: "utf8", timeout: 60_000 });
  assert.equal(result.status, 0, `${result.stdout}\n${result.stderr}`);
});

test("role retention rejects empty, unsafe and outdated selections without moving images", {
  skip: process.env.DFLSN_ISOLATED_TEST_ROOT ? false : "requires isolated fixture",
}, async () => {
  const before = await listAlignedAssets("src");
  for (const names of [[], ["../outside.jpg"], ["a.jpg", null], Array(2001).fill("a.jpg")]) {
    await assert.rejects(retainAlignedRoles("src", { names, fingerprint: "old" }),
      { code: "ROLE_SELECTION_INVALID" });
  }
  await assert.rejects(retainAlignedRoles("src", { names: [before.items[0].name], fingerprint: "old" }),
    { code: "ROLE_DATASET_CHANGED", status: 409 });
  const after = await listAlignedAssets("src");
  assert.deepEqual(after.items.map(item => item.name), before.items.map(item => item.name));
  await assert.rejects(buildAlignedRoleGroups("src", { threshold: .99 }), { code: "ROLE_THRESHOLD_INVALID" });
});


test("inventory and review scans stop on cancellation before starting analysis or reserving the GPU", {
  skip: !process.env.DFLSN_ISOLATED_TEST_ROOT,
}, async () => {
  for (const scan of [roleDatasetSnapshot, buildAlignedRoleGroups, buildAlignedSimilarityGroups]) {
    for (const alreadyAborted of [false, true]) {
      const controller = new AbortController();
      const reason = new DOMException("cancelled during inventory", "AbortError");
      if (alreadyAborted) controller.abort(reason);
      const result = scan("src", {
        signal:controller.signal, reserveGpu:() => assert.fail("late GPU reservation"),
      });
      if (!alreadyAborted) controller.abort(reason);
      await assert.rejects(result, error => error === reason);
    }
  }
});
