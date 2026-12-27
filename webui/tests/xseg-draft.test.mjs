import assert from "node:assert/strict";
import test from "node:test";
import { draftKey, draftKeys, readDraft, updateDraft } from "../src/domain/xseg-draft.js";

function tab(t) {
  const previous = Object.getOwnPropertyDescriptor(globalThis,"sessionStorage");
  const storage = {
    getItem(key) { return this[key] ?? null; },
    setItem(key,value) { this[key]=value; },
    removeItem(key) { delete this[key]; },
  };
  Object.defineProperty(globalThis,"sessionStorage",{value:storage,configurable:true});
  t.after(()=>{
    if (previous) Object.defineProperty(globalThis,"sessionStorage",previous);
    else delete globalThis.sessionStorage;
  });
  return storage;
}

const sample = {
  version:1, projectId:"clip", side:"src", name:"a.jpg", width:256, height:256,
  revision:"a".repeat(64), polygonType:"exclude", draft:[[13,7],[24,18]],
  polygons:[{type:"include",points:[[0,0],[0,240],[256,130]]}],
};
const key = draftKey("clip","src","a.jpg");

test("draft scope, original revision, preview and explicit discard", t => {
  const storage = tab(t);
  const raw = updateDraft(key,null,sample);
  assert.deepEqual(readDraft(key,sample).review,{row:sample,conflict:false});
  for (const other of [draftKey("clip","dst","a.jpg"),draftKey("clip2","src","a.jpg"),draftKey("clip","src","b.jpg")]) {
    assert.deepEqual(readDraft(other,sample),{raw:null});
    storage.setItem(other,raw);
    assert.equal(readDraft(other,sample).review.invalid,true);
    storage.removeItem(other);
  }
  assert.equal(readDraft(key,{...sample,width:512}).review.conflict,true);
  assert.equal(readDraft(key,{...sample,revision:"b".repeat(64)}).review.conflict,true);
  assert.equal(readDraft(key,{...sample,revision:""}).unavailable,true);
  assert.throws(()=>updateDraft(key,null,null));
  assert.equal(storage.getItem(key),raw);
  updateDraft(key,raw,null);
  assert.equal(draftKeys().size,0);
});

test("malformed and oversized drafts cannot enter the canvas or erase other drafts", t => {
  const storage = tab(t);
  for (const raw of ["{","null"," ".repeat(400000),...[{draft:[[null,1]]},{draft:[[257,0]]},
    {polygonType:"__proto__"},{polygons:[{}]},{draft:Array(8200).fill([0,0])}].map(update=>JSON.stringify({...sample,...update}))]) {
    storage.setItem(key,raw);
    assert.deepEqual(readDraft(key,sample).review,{invalid:true});
    assert.equal(storage.getItem(key),raw);
  }
  storage.removeItem(key);
  for (let i=0;i<48;i++) updateDraft(draftKey("clip","src",i+".jpg"),null,{...sample,name:i+".jpg"});
  assert.throws(()=>updateDraft(key,null,sample));
  assert.equal(draftKeys().size,48);
  storage.getItem = () => { throw new Error("unavailable"); };
  assert.equal(readDraft(key,sample).unavailable,true);
});
