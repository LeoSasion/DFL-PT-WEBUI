import assert from "node:assert/strict";
import { readFile, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import path from "node:path";
import test from "node:test";
import { PATHS } from "../server/paths.mjs";
import { invalidateViews } from "../server/view-cache.mjs";
import { listAlignedAssets } from "../server/asset-manager.mjs";
import { listMergeReview, inspectWorkspace } from "../server/workspace-manager.mjs";
import { populate } from "./benchmark-workspace.mjs";

const hash = data => createHash("sha256").update(data).digest("hex");
const name = i => String(i).padStart(6,"0")+".png";
const dst = path.join(PATHS.workspaceRoot,"data_dst");
async function receipts() {
  const timeline = [], frames = [];
  for (let i=0;i<30000;i++) {
    const file = name(i), hashes=[];
    for (const sub of ["","merged","merged_mask"]) hashes.push(i<3 ?
      hash(await readFile(path.join(dst,sub,file))) : hash("frame"));
    const timing = { file, pts:i, timeBase:[1,25], durationPts:1, sourceFrameIndex:i, imageSha256:hashes[0] };
    timeline.push(timing);
    frames.push({ file, timing:{...timing, seconds:i/25}, sourceSha256:hashes[0], outputSha256:hashes[1], outputMaskSha256:hashes[2] });
  }
  const sourceSha256 = hash(await readFile(path.join(PATHS.workspaceRoot,"data_dst.mp4")));
  const doc = JSON.stringify({schemaVersion:1,kind:"extracted-frames",source:{sha256:sourceSha256},sourceFrameCount:30000,frames:timeline});
  await writeFile(path.join(dst,"frames.timeline.json"),doc,{flag:"wx"});
  await writeFile(path.join(dst,"merged","merge.audit.json"),JSON.stringify({schemaVersion:1,kind:"merge-quality-audit",
    status:"complete", timeline:{status:"bound",sha256:hash(doc),sourceSha256},frames}),{flag:"wx"});
}
async function measure(label, action) {
  const samples = [];
  for(let i=0;i<8;i++) {
    const start=performance.now();
    await action(i);
    samples.push(Math.round((performance.now()-start)*100)/100);
  }
  const cold=samples.shift();
  samples.sort((a,b)=>a-b);
  console.log(label,{cold,median:samples[3],p95:samples[6]});
}
test("large synthetic project",async () => {
  await populate(true);
  await receipts();
  await measure("workspace",async () => assert.equal((await inspectWorkspace()).datasets.srcFaces.count,50000));
  await measure("aligned 60",async () => {
    const page = await listAlignedAssets("src");
    assert.equal(page.items.filter(i=>i.thumbnail).length,60);
  });
  const start = performance.now();
  const full = await listMergeReview({limit:60});
  assert.equal(full.sequenceVerification.provenance,"verified",full.sequenceVerification.error);
  console.log("full check ms",Math.round(performance.now()-start));
  await measure("browse 120", async i => {
    const page = await listMergeReview({browse:true,offset:i*120});
    assert.equal(page.items[0].name,name(i*120));
  });
  const deadline = Date.now()+90000;
  let result;
  do {
    await new Promise(resolve => setTimeout(resolve,400));
    result = (await listMergeReview({browse:true})).sequenceVerification;
  } while(result.provenance==="pending" && Date.now()<deadline);
  assert.equal(result.provenance,"verified",result.error);
  await writeFile(path.join(dst,"merged_mask","029999.png"),"changed");
  await new Promise(resolve => setTimeout(resolve,150));
  assert.notEqual((await listMergeReview({browse:true})).sequenceVerification.provenance,"verified");
  assert.equal((await listMergeReview()).sequenceVerification.provenance,"invalid");
  invalidateViews();
});
