import test from "node:test";
import assert from "node:assert/strict";
import { nextSimilarityWindow, pendingSimilarityReview, rememberSimilarityReview, clearSimilarityReview } from "../src/domain/similarity-review.js";
import { readRoleDraft, roleDraftKey, persistRoleDraft, matchesRoleDraft, hasRoleDraft } from "../src/domain/role-review.js";

test("unchecked ranges wrap once and unordered pairs share exactly one mark",()=>{
  assert.deepEqual(nextSimilarityWindow(1001,500,null,["500","1000"]),[0,null]);
  assert.deepEqual(nextSimilarityWindow(1001,1000,null,["0"]),[500,null]);
  assert.equal(nextSimilarityWindow(501,500,null,["0"]),null);
  assert.equal(nextSimilarityWindow(500,0,null,[]),null);
  assert.equal(nextSimilarityWindow(500,0,250,[]),null);
  assert.deepEqual(nextSimilarityWindow(1000,250,0,["0+500","0+750"]),[250,500]);
  assert.deepEqual(nextSimilarityWindow(1000,750,500,["0+250","0+500"]),[0,750]);
  assert.equal(nextSimilarityWindow(501,500,0,["0+250","250+500"]),null);
  assert.deepEqual(nextSimilarityWindow(10000000,0,250,[]),[0,500]);
});

function storage(t) {
  const fake={
    setItem(k,v){this[k]=v;},
    getItem(k){return this[k]??null;},
    removeItem(k){delete this[k];},
  };
  Object.defineProperty(globalThis,"sessionStorage",{configurable:true,value:fake});
  globalThis.window={};
  t.after(()=>{delete globalThis.sessionStorage;delete globalThis.window;});
  return fake;
}
test("tab draft is project/side specific and cannot restore another window or server revision",t=>{
  const fake=storage(t);
  const key=roleDraftKey("project","src");
  const draft={key,side:"src",targetSide:"dst",offset:2000,roleName:"访谈",threshold:0.51,
    fingerprint:"a".repeat(64),revision:"b".repeat(64),windowDigest:"c".repeat(64),selected:["a.jpg"]};
  assert.equal(persistRoleDraft(key,draft),true);
  assert.deepEqual(readRoleDraft(key,"src"),draft);
  assert.equal(hasRoleDraft("project"),true);
  assert.equal(hasRoleDraft("elsewhere"),false);
  assert.equal(readRoleDraft(roleDraftKey("project","dst"),"dst"),null);
  const groups={...draft,batch:{revision:draft.revision},groups:[{members:[{name:"a.jpg"}]}]};
  assert.ok(matchesRoleDraft(draft,groups));
  for(const change of [{batch:null},{batch:{revision:"a".repeat(64)}},{threshold:0.52},{offset:0},
    {windowDigest:null},{windowDigest:"d".repeat(64)},{side:"dst"},{fingerprint:"0".repeat(64)},{groups:[]}])
    assert.equal(matchesRoleDraft(draft,{...groups,...change}),false);
  fake[key]="{}";
  assert.ok(readRoleDraft(key,"src").invalid);
  assert.ok(persistRoleDraft(key,null));
  assert.equal(hasRoleDraft("project"),false);
  fake.setItem=()=>{throw Error("quota");};
  assert.equal(persistRoleDraft(key,draft),false);
  assert.equal(hasRoleDraft("project"),true);
  persistRoleDraft(key,null);
});
test("pending similarity survives a reload as a read-only check without a replayable review",async t=>{
  storage(t);
  const action={workspaceKey:"synthetic",side:"src",names:["a.jpg"],review:{private:true}};
  rememberSimilarityReview(action);
  const fresh=await import("../src/domain/similarity-review.js?reload");
  const pending=fresh.pendingSimilarityReview("synthetic","src");
  assert.deepEqual(pending,{workspaceKey:"synthetic",side:"src",names:["a.jpg"]});
  assert.equal(pendingSimilarityReview("synthetic","dst"),null);
  fresh.clearSimilarityReview(pending);
  clearSimilarityReview(action);
});
