import assert from "node:assert/strict";
import test from "node:test";
import path from "node:path";
import { realpath } from "node:fs/promises";

test("only confirmed windows from this exact inventory and threshold can be assigned", {
  skip: !process.env.DFLSN_ISOLATED_TEST_ROOT,
},async()=>{
  const { PATHS }=await import("../server/paths.mjs");
  assert.equal(await realpath(PATHS.workspaceRoot),await realpath(path.join(process.env.DFLSN_ISOLATED_TEST_ROOT,"repo","workspace")));
  const { issueRoleWindow,reviewProgress,reviewedRoleNames } = await import("../server/review-progress.mjs");
  const names=Array.from({length:2002},(_,i)=>i+".jpg");
  const inventory={names,fingerprint:"a".repeat(64)};
  const scope={kind:"roles",side:"src",version:inventory.fingerprint,total:names.length,threshold:0.63};
  const snapshot=async()=>inventory;
  const start=await reviewProgress({scope});
  const first=issueRoleWindow(scope,0,names.slice(0,2000),{groups:[{members:names.slice(0,2000).map(name=>({name}))}],invalid:[]});
  const last=issueRoleWindow(scope,2000,names.slice(2000),{groups:[{members:[{name:names[2001]}]}],invalid:[{name:names[2000]}]});
  const save=(ticket,keep,revision)=>reviewProgress({scope,change:{ticket,keep,revision}},snapshot);
  const select=(revision,same=true)=>reviewedRoleNames("src",inventory,{threshold:scope.threshold,revision},same);
  await assert.rejects(save(first.ticket,[2001],start.revision),{code:"REVIEW_INVALID"});
  const partial=await save(first.ticket,[0,3],start.revision);
  await assert.rejects(select(partial.revision),{code:"REVIEW_CHANGED"});
  await assert.rejects(save(last.ticket,[2001],start.revision),{code:"REVIEW_CHANGED"});
  await assert.rejects(save(last.ticket,[2000],partial.revision),{code:"REVIEW_INVALID"});
  const done=await save(last.ticket,[2001],partial.revision);
  assert.deepEqual(await select(done.revision,false),["0.jpg","3.jpg","2001.jpg"]);
  assert.deepEqual(await select(done.revision),["0.jpg","3.jpg","2001.jpg","2000.jpg"]);
  const restarted=await import("../server/review-progress.mjs?restart");
  assert.deepEqual(await restarted.reviewProgress({scope}),done);
  assert.deepEqual((await reviewProgress({scope:{...scope,threshold:0.64}})).rows,[]);
  inventory.fingerprint="b".repeat(64);
  await assert.rejects(select(done.revision),{code:"REVIEW_CHANGED"});
  await assert.rejects(save(first.ticket,[0],done.revision),{code:"REVIEW_CHANGED"});
});

test("similarity progress rejects overlapping or out-of-range pairs and stale updates",{
  skip: !process.env.DFLSN_ISOLATED_TEST_ROOT,
},async()=>{
  const { reviewProgress }=await import("../server/review-progress.mjs");
  const scope={kind:"similarity",mode:"paired",side:"dst",version:"c".repeat(64),threshold:0.78,total:510};
  const {revision}=await reviewProgress({scope});
  const save=mark=>reviewProgress({scope,change:{mark,checked:true,revision}},
    async()=>({fingerprint:scope.version,names:Array(scope.total)}));
  for (const mark of ["0+0","1+251","0+750","0","500+250"]) await assert.rejects(save(mark),{code:"REVIEW_INVALID"});
  assert.deepEqual((await save("0+500")).rows,["0+500"]);
  await assert.rejects(save("0+250"),{code:"REVIEW_CHANGED"});
  assert.deepEqual((await reviewProgress({scope:{...scope,mode:"batch"}})).rows,[]);
});
