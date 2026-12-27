import assert from "node:assert/strict";
import test from "node:test";
import { verifySourcePin } from "../verify-source-pin.mjs";

const product = "DFL-PT-WEBUI";
const commit = "a".repeat(40);
const version = { schemaVersion: 1, product, version: "0.1.7-preview" };
const inventory = { schemaVersion: 1, product, files: [{ path: "release/version.json", sha256: "1".repeat(64) }] };
const pin = { schemaVersion: 1, product, sourceCommit: commit, sourceTree: "b".repeat(40),
  applicationVersion: version.version, archiveRoot: product + "-" + commit, archiveSha256: "c".repeat(64) };
const git = (command, ref) => {
  if (command === "rev-parse" && ref === commit + "^{tree}") return pin.sourceTree;
  assert.equal(command, "show");
  if (ref === commit + ":release/version.json") return JSON.stringify(version);
  if (ref === commit + ":docs/WORKSTATION_GUIDE.md") return "# Guide";
  assert.equal(ref, commit + ":release/source-files.json");
  return JSON.stringify(inventory);
};
const check = changes => verifySourcePin({ pin, version, inventory, git, dirty: false, ...changes });

test("application P may lead the published pin during development, never at release", () => {
  const next = { version: { ...version, version: "0.1.8-preview" }, inventory: { files: [] } };
  assert.deepEqual(check(next), { sameSources: false, sameVersion: false });
  assert.throws(() => check({ ...next, release: true }), /发行版本/);
});

test("launcher Q must match the reviewed P and have a clean checkout", () => {
  assert.deepEqual(check({ release: true }), { sameVersion: true, sameSources: true });
  assert.throws(() => check({ release: true, inventory: { files: [] } }), /发行内容/);
  assert.throws(() => check({ release: true, dirty: true }), /干净工作树/);
});

test("both gates reject a pin that misstates the version, archive root or tree of P", () => {
  for (const release of [false, true]) {
    for (const changed of [{ applicationVersion: "0.1.8-preview" }, { archiveRoot: "main" }, { sourceTree: "a".repeat(40) }]) {
      assert.throws(() => check({ release, pin: { ...pin, ...changed } }));
    }
  }
});

test("a reviewed workstation guide belongs to the pinned application, not the launcher", () => {
  const reviewed = { ...pin, workstationGuideCommit: commit };
  check({ pin: reviewed, release: true });
  assert.throws(() => check({ pin: { ...reviewed, workstationGuideCommit: "d".repeat(40) } }), /指南必须/);
  assert.throws(() => check({ pin: reviewed,
    git: (command, ref) => ref.endsWith(".md") ? "" : git(command, ref) }), /缺少工作站指南/);
});
