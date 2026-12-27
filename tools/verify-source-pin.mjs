import assert from "node:assert/strict";

// A development checkout can be ahead of the last published application.
// Always verify the pin against the immutable tree it names, never HEAD.
export function verifySourcePin({ pin, version, inventory, git, dirty, release }) {
  assert.equal(pin.schemaVersion, 1);
  assert.equal(pin.product, "DFL-PT-WEBUI");
  assert.equal(pin.product, version.product);
  assert.match(pin.archiveSha256, /^[0-9a-f]{64}$/);
  assert.match(pin.sourceCommit, /^[0-9a-f]{40}$/);
  assert.equal(pin.archiveRoot, pin.product + "-" + pin.sourceCommit);
  assert.equal(git("rev-parse", pin.sourceCommit + "^{tree}"), pin.sourceTree);
  const pinned = name => JSON.parse(git("show", pin.sourceCommit + ":release/" + name + ".json"));
  if (pin.workstationGuideCommit !== undefined) {
    assert.equal(pin.workstationGuideCommit, pin.sourceCommit, "工作站指南必须与固定来源对应");
    assert.ok(git("show", pin.sourceCommit + ":docs/WORKSTATION_GUIDE.md").trim(), "固定来源缺少工作站指南");
  }
  const application = pinned("version");
  assert.equal(application.schemaVersion, 1);
  assert.equal(application.product, pin.product);
  assert.match(pin.applicationVersion, /^\d+\.\d+\.\d+(?:-preview)?$/);
  assert.equal(application.version, pin.applicationVersion, "固定来源中的应用版本和记录不一致");
  const snapshot = pinned("source-files");
  assert.equal(snapshot.product, pin.product);
  assert.equal(snapshot.schemaVersion, 1);
  assert.ok(Array.isArray(snapshot.files) && snapshot.files.length > 0);
  const sameSources = JSON.stringify(inventory.files) === JSON.stringify(snapshot.files);
  const sameVersion = pin.applicationVersion === version.version;
  if (release) {
    assert.ok(sameVersion, "发行版本必须与固定来源一致");
    assert.ok(sameSources, "发行内容必须与固定来源一致");
    assert.ok(!dirty, "发行检查需要干净工作树");
  }
  return { sameVersion, sameSources };
}
