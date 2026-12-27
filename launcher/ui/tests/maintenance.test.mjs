import test from "node:test";
import assert from "node:assert/strict";
import { maintenanceBlock, reviewedPackage, upgradeBlock } from "../src/maintenance.js";
import sourcePin from "../../../release/source-pin.json" with { type: "json" };

test("feature notes bind the exact reviewed commit, application and archive", () => {
  assert.ok(reviewedPackage(sourcePin));
  for (const change of [{ sourceCommit: "e".repeat(40) }, { archiveSha256: "f".repeat(64) },
    { applicationVersion: "unverified" }]) {
    assert.equal(reviewedPackage({ ...sourcePin, ...change }), false);
  }
  assert.equal(reviewedPackage(null), false);
});

const project = "C:/example";
const target = { applicationVersion: "1.0.10-preview", sourceCommit: "a".repeat(40), archiveSha256: "b".repeat(64) };
const state = { projectDir: project, environmentStatus: "ready", upgradeTarget: target, release: { applicationVersion: "1.0.9-preview" } };
test("numeric order and explicit same-version predecessors are directional", () => {
  const old = { ...target, sourceCommit: "f".repeat(40), receiptStatus: "matched", sourceStatus: "content-verified" };
  const next = { ...target, receiptStatus: "matched", sourceStatus: "content-verified", upgradeFrom: [old.sourceCommit] };
  assert.equal(upgradeBlock(old, next), null);
  assert.match(upgradeBlock(next, old), /阻止覆盖/);
  assert.match(upgradeBlock(next, next), /无需升级/);
  assert.match(upgradeBlock(next, state.release), /阻止降级/);
  assert.ok(upgradeBlock({ ...old, receiptStatus: "unbound" }, next));
  assert.ok(upgradeBlock({ ...old, sourceStatus: "modified-or-incomplete" }, next));
  assert.ok(upgradeBlock(undefined, next));
});
const upgrade = { project, kind: "upgrade", commit: target.sourceCommit, digest: target.archiveSha256 };
const repair = { project, kind: "repair" };

test("maintenance stays scoped to the reviewed idle project", () => {
  for (const review of [repair, upgrade]) {
    assert.equal(maintenanceBlock(state, review), null);
    for (const change of [{ projectDir: "C:/different" }, { projectReady: false }, { upgradePending: true },
      { runtimeRepairPending: true }, { terminalRunning: true }, { webuiRunning: true },
      { cudaRuntime: { canRecover: true } }, { cudaRuntime: { status: "switching" } }]) {
      assert.ok(maintenanceBlock({ ...state, ...change }, review));
    }
  }
});

test("archive upgrade needs an unchanged pinned target and never replaces a Git copy", () => {
  for (const change of [{ gitWorkingCopy: true }, { upgradeTarget: null },
    { upgradeTarget: { ...target, archiveSha256: "unverified" } },
    { upgradeTarget: { ...target, sourceCommit: "c".repeat(40) } }]) {
    assert.ok(maintenanceBlock({ ...state, ...change }, upgrade));
    assert.equal(maintenanceBlock({ ...state, ...change }, repair), null);
  }
});
