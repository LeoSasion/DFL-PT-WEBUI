import assert from "node:assert/strict";
import path from "node:path";
import { readFile, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { PATHS } from "../server/paths.mjs";
import { ThumbnailReader } from "../server/thumbnail-reader.mjs";
import { buildAlignedRoleGroups, listAlignedAssets, roleDatasetSnapshot } from "../server/asset-manager.mjs";

assert.equal(path.resolve(process.env.DFLSN_ISOLATED_TEST_ROOT, "repo","workspace"), PATHS.workspaceRoot);
const directory = path.join(PATHS.workspaceRoot,"data_src","aligned");
const stem = n => String(n).padStart(6,"0");
const file = n => stem(n)+"_0.jpg";
const templates = await Promise.all([0,1,2].map(i=>readFile(path.join(directory,file(i)))));
for (let start=3;start<10000;start+=16) {
  await Promise.all(Array.from({length:Math.min(16,10000-start)},async (_,i)=>{
    const index=start+i;
    const sample=Buffer.from(templates[index%3]);
    const frame=sample.indexOf(stem(index%3)+".png");
    assert.ok(frame>0);
    sample.write(stem(index),frame);
    await writeFile(path.join(directory,file(index)),sample,{flag:"wx"});
  }));
}
const time = async (step,fn) => {
  const start=performance.now();
  const result=await fn();
  console.log(JSON.stringify({step,ms:Math.round(performance.now()-start)}));
  return result;
};
const digest = value => createHash("sha256").update(JSON.stringify(value)).digest("hex");
const reader=new ThumbnailReader();
try {
  for (const offset of [0,5000,9940,9940]) {
    const page=await time("browse-"+offset,()=>listAlignedAssets("src",{offset,limit:60,first:true},reader));
    assert.equal(page.total,10000);
    assert.deepEqual(page.items.map(item=>item.name), Array.from({length:60},(_,i)=>file(offset+i)));
    console.log("page",digest(page.items));
  }
  for (const index of [56,9921,5001,7093,9999]) {
    const page=await time("locate-"+index,()=>listAlignedAssets("src",{locate:file(index),limit:60},reader));
    assert.equal(page.total,10000);
    assert.equal(page.offset,Math.floor(index/60)*60);
    assert.equal(page.items[index%60].name,file(index));
    console.log("located",digest(page.items));
  }
  if (process.env.DFL_LARGE_SOAK==="1") {
    const delays=[], sizes=[], retained=[];
    const sampleHeap=()=>{
      if(process.env.DFL_LARGE_GC_CHECK!=="1") return;
      global.gc();
      const {heapUsed,rss,external}=process.memoryUsage();
      retained.push([heapUsed,rss,external].map(value=>+(value/1048576).toFixed(2)));
    };
    sampleHeap();
    let fallbacks=0;
    const start=performance.now();
    for(let i=0;i<1000;i++){
      const offset=(i*73%166)*60;
      const t=performance.now();
      // Match the UI's one unversioned retry when a 30s watcher expires.
      let page;
      try { page=await listAlignedAssets("src",{offset,limit:60,first:true},reader); }
      catch(error) {
        if(error.code!=="PAGE_CHANGED") throw error;
        fallbacks++;
        page=await listAlignedAssets("src",{offset,limit:60},reader);
      }
      assert.equal(page.total,10000);
      delays.push(performance.now()-t);
      assert.equal(page.items.length,60);
      assert.equal(page.items[0].name,file(offset));
      assert.equal(page.items.at(-1).name,file(offset+59));
      if(i%100===99) sizes.push(Math.round(process.memoryUsage().rss/1048576));
      if(i%250===249) sampleHeap();
    }
    if(retained.length) console.log("POST_GC_MIB heap/rss/external", JSON.stringify(retained));
    delays.sort((a,b)=>a-b);
    console.log("SOAK",JSON.stringify({pages:delays.length,fallbacks,elapsedMs:Math.round(performance.now()-start),
      p50Ms:+delays[499].toFixed(2),p95Ms:+delays[949].toFixed(2),nodeRssMiB:sizes}));
  }
} finally {await reader.close();}
const snapshot=await time("snapshot",()=>roleDatasetSnapshot("src"));
const seen=new Set();
if (process.env.DFL_LARGE_BROWSE_ONLY==="1") process.exit(0);
for (let offset=0;offset<10000;offset+=2000) {
  const result=await time("role-"+offset,()=>buildAlignedRoleGroups("src",{offset}));
  assert.equal(result.total,10000);
  assert.equal(result.analyzedCount,2000);
  assert.equal(result.fingerprint,snapshot.fingerprint);
  const members=result.groups.flatMap(g=>g.members);
  assert.deepEqual(members.map(m=>m.name).sort(),snapshot.names.slice(offset,offset+2000));
  for(const item of members) seen.add(item.name);
  console.log("groups",result.groups.length,digest(result.groups));
  if(result.offset===undefined) break;
}
console.log("covered",seen.size);
assert.equal(seen.size,process.env.DFL_LARGE_REFERENCE==="1"?2000:10000);
