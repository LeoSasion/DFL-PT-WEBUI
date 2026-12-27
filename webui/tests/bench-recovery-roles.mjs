import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import { PATHS } from "../server/paths.mjs";
import { roleDatasetSnapshot } from "../server/asset-manager.mjs";
import { issueRoleWindow, reviewProgress } from "../server/review-progress.mjs";
import * as role from "../server/role-assignment-manager.mjs";

const root=process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(root),/^dflsn-webui-tests-/);
assert.equal(await fs.realpath(PATHS.workspaceRoot),await fs.realpath(path.join(root,"repo","workspace")));
const before=process.env.DFL_RECOVERY_BEFORE==="1";
assert.equal(typeof role.previewRoleRestore,before ? "undefined" : "function");
const dir=side=>path.join(PATHS.workspaceRoot,"data_"+side,"aligned");
const file=i=>String(i).padStart(6,"0")+"_0.jpg";
const total=10000;
const report={before,total,node:process.version,platform:process.platform,started:new Date().toISOString(),sampleMs:25};
async function measure(name,action) {
  global.gc?.();
  const startRss=process.memoryUsage.rss();
  let peak=startRss;
  const sample=()=>{peak=Math.max(peak,process.memoryUsage.rss());};
  const timer=setInterval(sample,report.sampleMs);
  const start=performance.now();
  try { return await action(); }
  finally {
    const ms=performance.now()-start;
    clearInterval(timer);
    sample();
    const mib=x=>+(x/1048576).toFixed(2);
    report[name]={ms:+ms.toFixed(2),rssStartMiB:mib(startRss),rssPeakMiB:mib(peak),rssEndMiB:mib(process.memoryUsage.rss())};
    console.log(name,report[name]);
  }
}
async function each(first,action) {
  for(let i=first;i<total;i+=16) await Promise.all(Array.from({length:Math.min(16,total-i)},(_,j)=>action(i+j)));
}
const images={};
for(const side of ["src","dst"]){
  const samples=await Promise.all([0,1,2].map(i=>fs.readFile(path.join(dir(side),file(i)))));
  images[side]=i=>{
    const jpg=Buffer.from(samples[i%3]);
    const pos=jpg.indexOf(file(i%3).slice(0,6)+".png");
    assert.ok(pos>0);
    jpg.write(file(i).slice(0,6),pos);
    return jpg;
  };
  await each(3,i=>fs.writeFile(path.join(dir(side),file(i)),images[side](i),{flag:"wx"}));
}
const src=await roleDatasetSnapshot("src"), dst=await roleDatasetSnapshot("dst");
assert.equal(src.names.length,total);
assert.equal(dst.names.length,total);
const scope={kind:"roles",side:"src",version:src.fingerprint,total,threshold:0.5};
let {revision}=await reviewProgress({scope});
for(let offset=0;offset<total;offset+=2000) {
  const names=src.names.slice(offset,offset+2000);
  const {ticket,allowed}=issueRoleWindow(scope,offset,names,{groups:[{members:names.map(name=>({name}))}],invalid:[]});
  ({revision}=await reviewProgress({scope,change:{ticket,revision,keep:allowed}},roleDatasetSnapshot));
}
const options={name:"合成角色",targetSide:"dst",fingerprint:src.fingerprint,review:{threshold:scope.threshold,revision}};
const preview=await measure("preview",()=>role.previewRoleAssignment("src",options));
report.target={files:preview.files,bytes:preview.bytes};
options.targetRevision=preview.targetRevision;
const applied=await measure("apply",()=>role.assignRole("src",options,{interactive:true}));
assert.equal(applied.keptCount,total);
async function verify(side,expected) {
  await each(0,async i=>assert.ok((await fs.readFile(path.join(dir(side),file(i)))).equals(images[expected](i))));
}
await verify("dst","src");
const token=applied.assignmentToken;
const undo=before ? undefined : await measure("undoPreview",()=>role.previewRoleRestore(token));
const result=await measure("undo",()=>role.restoreRoleAssignment(token,undo));
assert.ok(result.undoToken);
assert.equal((await role.restoreRoleAssignment(token,undo)).alreadyRestored,true);
await verify("dst","dst");
await verify("src","src");
assert.deepEqual(await roleDatasetSnapshot("dst"),dst);
assert.deepEqual(await roleDatasetSnapshot("src"),src);
report.verified={copied:total,restored:total,preserved:total,retry:true};
console.log("RESULT",JSON.stringify(report));
const output=process.env.DFL_RECOVERY_OUTPUT;
if(output) {
  assert.ok(path.isAbsolute(output));
  await fs.writeFile(output,JSON.stringify(report,null,2)+"\n",{flag:"wx"});
}
