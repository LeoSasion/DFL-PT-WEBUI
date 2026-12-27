import assert from "node:assert/strict";
import { lstat, readdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { prepareDelivery, exportBatch, interruptCopy, workspace, versions } from "./delivery-fixture.mjs";

const {currentFiles,preserveDelivery,listPendingDeliveries,listDeliveries,verifySavedDelivery,recoverySpace} =
  await import("../server/delivery-center.mjs");
const out=process.env.DFL_RECOVERY_OUTPUT;
assert.ok(path.isAbsolute(out));
const before=process.env.DFL_RECOVERY_BEFORE==="1";
const ms=start=>Math.round((performance.now()-start)*100)/100;
const rows=[];
await prepareDelivery();
for (let i=1;i<=3;i++) {
  const start=performance.now();
  const batch=await exportBatch(i);
  const exportMs=ms(start);
  assert.match(batch,/^[a-f0-9]{32}$/);
  const captured=await currentFiles("quality");
  const id=i===3 ? await interruptCopy() : null;
  const [plan]=await listPendingDeliveries();
  if (id) {assert.equal(plan.id,id);assert.equal(plan.completed,4);assert.deepEqual(plan.urls,[]);}
  const begin=performance.now();
  const copy=await preserveDelivery({extension:"quality",label:id?"part":"copy",
    ...(id && {resumeId:id,planRevision:plan.revision})},{captured});
  const preserveMs=ms(begin);
  if (id) assert.equal(copy.id,id);
  assert.equal(copy.batchVerified,true);
  assert.equal(Object.keys(copy.members).length,8);
  rows.push({exportMs,preserveMs,resumed:!!id,bytes:copy.bytes,id:copy.id});
}
assert.deepEqual(await listPendingDeliveries(),[]);
global.gc?.();
const start=performance.now();
for (const row of rows) {
  const begin=performance.now();
  const result=await verifySavedDelivery(row.id);
  row.verifyMs=ms(begin);
  row.integrity=result.integrity;
  assert.equal(result.integrity,"verified");
  assert.equal(result.batchVerified,true);
  assert.equal(result.urls.length,4);
  delete row.id;
}
const verifyMs=ms(start);
const ready=(await listDeliveries()).filter(row=>row.status==="ready").length;
assert.equal(ready,3);
let fragments=0,attached=0;
async function size(folder) {
  let bytes=0;
  for(const name of await readdir(folder)) {
    const file=path.join(folder,name),info=await lstat(file);
    if (info.isDirectory()) bytes+=await size(file);
    else {
      assert.ok(info.isFile());
      bytes+=info.size;
      if (name.startsWith(".part-")) {
        fragments+=info.size;
        if (/^[a-f0-9-]{36}$/.test(path.basename(folder))) attached+=info.size;
      }
    }
  }
  return bytes;
}
const retainedBytes=await size(versions);
let backupBytes=0;
for(const name of await readdir(workspace)) if(name.startsWith(".video-export-backup-"))
  backupBytes+=await size(path.join(workspace,name));
const reported=(await recoverySpace()).find(row=>row.name==="deliveries");
assert.equal(reported.bytes,retainedBytes);
const countedFragments=reported.batches.filter(row=>row.kind==="fragment").reduce((n,row)=>n+row.bytes,0);
assert.equal(fragments,262144);
if (!before) {assert.equal(attached,0);assert.equal(countedFragments,fragments);}
const currentBytes=rows.at(-1).bytes;
const result={before,rows,verifyMs,ready,currentBytes,retainedBytes,backupBytes,fragments,attached,countedFragments,
  amplification:(currentBytes+retainedBytes+backupBytes)/currentBytes,peakNodeRSSKiB:process.resourceUsage().maxRSS};
console.log(JSON.stringify(result));
await writeFile(out,JSON.stringify(result,null,2));
