// run-isolated --benchmark-quarantine, DFL_QUARANTINE_REFERENCE=1 for the frozen old server.
import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {createHash} from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";
import {PATHS} from "../server/paths.mjs";
import {recoverySpace} from "../server/recovery-space.mjs";
import {quarantineAlignedImages, restoreBatch, listAlignedQuarantine} from "../server/asset-manager.mjs";
import {cleaningLog} from "../server/cleaning.mjs";
const tmp=process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(tmp),/^dflsn-webui-tests-/);
assert.equal(await fs.realpath(PATHS.workspaceRoot),await fs.realpath(path.join(tmp,"repo","workspace")));
const reference=process.env.DFL_QUARANTINE_REFERENCE==="1";
const dir=path.join(PATHS.workspaceRoot,"data_src","aligned"),side="src";
const names=Array.from({length:1500},(_,i)=>String(i).padStart(6,"0")+"_0.jpg");
for (let i=3;i<1500;i++) await fs.copyFile(path.join(dir,names[i%3]),path.join(dir,names[i]),fs.constants.COPYFILE_EXCL);
const hash=async (files,root=dir)=>{
  const digest=createHash("sha256");
  for (const name of files) digest.update(name).update(await fs.readFile(path.join(root,name)));
  return digest.digest("hex");
};
const expected=await hash(names), removed=names.slice(300), subset=await hash(removed);
const root=path.join(PATHS.runtimeRoot,"quarantine",side);
const elapsed=start=>Math.round(performance.now()-start);
for (const size of [400,1200]) {
  const batches=[],result={reference,size,previewMs:0,applyMs:0,restored:0,parts:[],segments:[]};
  const start=performance.now();
  for(let i=0;i<1200;i+=size) batches.push(await quarantineAlignedImages(side,removed.slice(i,i+size),{maximum:2000}));
  result.isolationMs=elapsed(start);
  assert.deepEqual((await fs.readdir(dir)).filter(n=>n.endsWith(".jpg")).sort(),names.slice(0,300));
  const search=performance.now();
  const inventory=(await recoverySpace()).find(row=>row.name==="quarantine");
  let visible;
  if (reference) {
    const tokens=new Set();
    for (const side of ["src","dst"]) {
      const page=await listAlignedQuarantine(side,{limit:200});
      for (const item of page.items) tokens.add(item.token);
    }
    visible=batches.filter(b=>tokens.has(b.token)).length;
  } else {
    visible=batches.filter(b=>inventory.tokens.some(group=>group.token===b.token && group.count===size)).length;
    assert.equal(visible,batches.length);
  }
  result.lookupMs=elapsed(search);
  result.found=visible;
  for (const {token} of batches) {
    let remaining=size;
    while(remaining) {
      const check=performance.now();
      let preview;
      try {preview=await restoreBatch({side,token});}
      catch(e) {
        assert.ok(reference && size===1200 && e.code==="BATCH_LIMIT",e.stack);
        result.rejected=e.code;
        result.rejectionMs=elapsed(check);
        assert.equal(await hash(removed,path.join(root,token)),subset);
        result.quarantineDigest=subset;
        break;
      }
      const previewMs=elapsed(check);
      result.previewMs+=previewMs;
      assert.ok(preview.files.length && preview.files.length<=500 && preview.trusted);
      const apply=performance.now();
      const response=await restoreBatch({...preview,apply:true,names:preview.files});
      const applyMs=elapsed(apply);
      result.segments.push({count:response.restored,previewMs,applyMs});
      result.applyMs+=applyMs;
      assert.equal(response.restored,preview.files.length);
      assert.ok(response.cleaning.verified);
      result.parts.push(response.restored);
      result.restored+=response.restored;
      remaining-=response.restored;
    }
  }
  if(!result.rejected) {
    assert.equal(result.restored,1200);
    assert.equal(await hash(names),expected);
    for (const {token} of batches) assert.ok(!(await fs.readdir(path.join(root,token))).some(n=>n.endsWith(".jpg")));
    result.alignedDigest=expected;
  }
  if (!result.rejected) result.totalMs=result.isolationMs+result.lookupMs+result.previewMs+result.applyMs;
  console.log(JSON.stringify(result));
}
// Kill the child immediately after its first real move. Do not catch errors or run rollback.
const child=spawnSync(process.execPath,["--input-type=module","-e",`
  import fs from "node:fs/promises";
  import {syncBuiltinESMExports} from "node:module";
  import {quarantineAlignedImages} from "./server/asset-manager.mjs";
  const move=fs.rename;
  fs.rename=async(a,b)=>{await move(a,b); if (a.endsWith(".jpg")) process.exit(83);};
  syncBuiltinESMExports();
  await quarantineAlignedImages("src",JSON.parse(process.argv[1]));
`,JSON.stringify(names.slice(0,2))],{encoding:"utf8",timeout:15000});
assert.equal(child.status,83,child.stderr);
const tokens=await fs.readdir(root);
const token=(await Promise.all(tokens.map(async t=>(await fs.readdir(path.join(root,t))).includes(names[0])?t:null))).find(Boolean);
assert.ok(token);
const files=await fs.readdir(PATHS.runtimeRoot);
const crash={reference,moved:1,receipt:(await cleaningLog(side)).some(r=>r.token===token),
  intent:files.includes("quarantine-intent-src.json"),manifest:files.includes("cleaning-src-"+token+".json")};
assert.equal(crash.intent,!reference);
console.log(JSON.stringify(crash));
