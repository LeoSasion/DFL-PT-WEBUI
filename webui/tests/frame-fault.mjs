import fs from "node:fs/promises";
import { syncBuiltinESMExports } from "node:module";
import path from "node:path";
import assert from "node:assert/strict";
import { Readable } from "node:stream";
const tmp = process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.ok(tmp && (await fs.realpath(process.cwd())).startsWith(await fs.realpath(tmp) + path.sep));
const [kind, side, id, method, suffix, nth] = process.argv.slice(2);
const work = fs[method];
let count = 0;
fs[method] = async (...args) => {
  const result = await work(...args);
  if (String(args[method === "unlink" ? 0 : 1]).endsWith(suffix) && ++count === +nth) {
    process.kill(process.pid,"SIGKILL");
  }
  return result;
};
syncBuiltinESMExports();
const video = await import("../server/video-tool-manager.mjs");
if (kind === "frames") await video.restoreFrameArchive(side,id);
if (kind === "extract") await video.extractVideoSegments(side,{...await video.inspectVideoTimeline(side), segments:[{start:0,end:0.8}]});
if (kind === "recover") await (await import("../server/frame-transaction.mjs")).recoverFrames(side,id,"rolled-back");
if (kind === "material") {
  const { currentMaterial, importWorkspaceVideo } = await import("../server/material-guard.mjs");
  const request = Readable.from(["new-video"]);
  request.headers = {};
  await importWorkspaceVideo(side,request,{requestId:id, expected:(await currentMaterial(side)).revision,replace:true,encodedFileName:"input.mp4"});
}
if (kind === "material-restore") {
  const manager = await import("../server/material-guard.mjs");
  const [archive] = await manager.listWorkspaceMaterialArchives(side);
  await manager.restoreWorkspaceMaterial(side,archive.token,{requestId:id,
    expected:(await manager.currentMaterial(side)).revision,archiveRevision:archive.revision});
}
throw new Error("fault point was not reached");
