import test from "node:test";
import assert from "node:assert/strict";
import { listCommands } from "../server/command-registry.mjs";
import { searchTaskCommands, taskOutputLocations } from "../src/domain/task-configuration.js";
import { pairedCommands, searchTools, toolTabs } from "../src/domain/tool-search.js";

const commands = listCommands();
test("catalog pairs are ordered by operation without changing registry order", () => {
  const all = commands.filter(item => ["dataset", "mask", "sort", "video"].includes(item.category));
  const sorted = pairedCommands(all);
  assert.deepEqual(new Set(sorted), new Set(all));
  for (const [index, item] of sorted.entries()) {
    if (item.side === "src") assert.equal(sorted[index + 1].id, item.id.replace("src", "dst"));
  }
});
const search = query => searchTools(commands, query, label => label);
test("dataset tool picker includes the entire selected side and keeps native review available offline", () => {
  for (const side of ["src", "dst"]) {
    const lookup = (query, online = true) => searchTools(online ? commands : [], query, label => label, side);
    const entries = lookup("");
    assert.ok(entries.every(entry => entry.side === side));
    const expected = commands.filter(command => command.side === side && ["extract", "dataset", "sort"].includes(command.category));
    assert.deepEqual(entries.filter(entry => entry.target === "command").map(entry => entry.id), expected.map(command => command.id));
    assert.equal(lookup("metadata_restore")[0].id, side + ".metadata_restore");
    assert.equal(lookup("相似", false)[0].focus.mode, "similarity");
    assert.ok(lookup("", false).every(entry => entry.target === "tools"));
    assert.deepEqual(lookup(side === "src" ? "dst" : "src"), []);
  }
});
test("file-changing commands show actual targets and the terminal deletion defaults before submission", () => {
  for (const side of ["src", "dst"]) {
    const lookup = id => commands.find(command => command.id === id);
    const pack = lookup(side + ".faces_pack");
    const fetch = lookup("xseg." + side + "_fetch_labels");
    for (const command of [pack, fetch]) {
      assert.match(command.description, /默认保留原图.*删除原图需单独确认/);
      assert.doesNotMatch(command.description, /回车会删除/);
      assert.equal(taskOutputLocations(command).note, "file-change");
    }
    assert.deepEqual(taskOutputLocations(pack, {}, { archiveType: "zip" }).paths, ["data_" + side + "/aligned/faceset.zip"]);
    assert.deepEqual(taskOutputLocations(lookup(side + ".metadata_save")).paths,
      ["data_" + side + "/aligned/meta.dat", "data_" + side + "/aligned/meta.dat.manifest.json"]);
    assert.match(lookup(side + ".faces_unpack").description, /确认后解包.*归档原包.*回执恢复/);
  }
});

test("tool search routes to the requested native mode and dataset or a registered command", () => {
  assert.deepEqual(search("  DST   相似 ")[0].focus, { tab: "audit", mode: "similarity", side: "dst" });
  assert.deepEqual(search("修复 src").find(item => item.focus)?.focus, { tab: "quality", mode: "restoration", side: "src" });
  assert.equal(search("FFmpeg")[0].target, "environment");
  assert.equal(search("not-an-operation").length, 0);
  const all = search("");
  assert.deepEqual(new Set(all.filter(item => item.focus).map(item => item.focus.tab)), new Set(toolTabs.map(item => item.tab)));
  assert.deepEqual(all.filter(item => item.target === "command").map(item => item.id), commands.map(command => command.id));
  assert.equal(new Set(all.map(item => item.id)).size, all.length);
});
test("explicit dataset filter wins over incidental text and configuration stays read-only", () => {
  const fixtures = [{ id: "a", label: "src dst 排序", side: "src" }, { id: "b", label: "排序", side: "dst" }];
  assert.deepEqual(searchTaskCommands(fixtures, "排序 DST"), [fixtures[1]]);
  assert.deepEqual(taskOutputLocations({ id: "tune.tae" }), { paths: [], note: "benchmark" });
});
