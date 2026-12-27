import assert from "node:assert/strict";
import { realpath } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { setTimeout as delay } from "node:timers/promises";
import { PATHS } from "../server/paths.mjs";
import { ThumbnailReader } from "../server/thumbnail-reader.mjs";
import { activeHelperProcesses, runHelperProcess } from "../server/helper-process.mjs";

const page = { side: "src", offset: 0, limit: 2 };
test("read-only reader reuses one interpreter, rejects invalid pages, and exits on idle", {
  skip: !process.env.DFLSN_ISOLATED_TEST_ROOT, timeout: 15_000,
}, async () => {
  const expected = path.join(process.env.DFLSN_ISOLATED_TEST_ROOT, "repo", "workspace");
  assert.equal(await realpath(PATHS.workspaceRoot), await realpath(expected));
  const reader = new ThumbnailReader({ idleMs: 250 });
  try {
    reader.warm();
    const [initial] = activeHelperProcesses();
    const first = reader.read(page);
    assert.equal(await reader.read(page), null); // concurrent caller uses the existing CLI
    const result = await first;
    assert.equal(result.items.length, 2);
    assert.ok(result.items.every(item => item.thumbnail && item.hasDflMetadata));
    for (const invalid of [{ side: "../dst" }, { offset: -1 }, { limit: 201 }]) {
      await assert.rejects(reader.read({ ...page, ...invalid }), { code: "DFL_METADATA_FAILED" });
    }
    const name = result.items[0].name;
    const detail = await reader.read({side:"src", inspect:name});
    assert.equal(detail.name, name);
    assert.ok(detail.revision.startsWith(result.items[0].revision));
    for (const inspect of ["../"+name,"C:/"+name,"outside.png",name+":other"]) {
      await assert.rejects(reader.read({side:"src", inspect}), {code:"DFL_METADATA_FAILED"});
    }
    assert.equal((await reader.read({ ...page, side: "dst", offset: 2 })).items.length, 1);
    assert.deepEqual(activeHelperProcesses(), [initial]);
    for (let n = 0; n < 100 && activeHelperProcesses().length; n++) await delay(50);
    assert.deepEqual(activeHelperProcesses(), []);
    assert.deepEqual(await reader.read(page), result);
  } finally { await reader.close(); }
  assert.deepEqual(activeHelperProcesses(), []);
  await assert.rejects(reader.read(page), { code: "OPERATION_CANCELLED" });
});

test("overlapping preview reads reuse a busy worker, time out, and preserve shutdown failures", async () => {
  let pushes = 0, emit;
  const session = Promise.withResolvers();
  const reader = new ThumbnailReader({ run: (_exe, _args, { onSession, onStdout }) => {
    onSession({ send() { pushes++; }, end() { session.resolve(); } });
    emit = () => onStdout(Buffer.from('{"data":{"items":[]}}\n'));
    return session.promise;
  }});
  try {
    const first = reader.read(page);
    assert.equal(await reader.read(page, {waitMs:5}), null);
    const second = reader.read(page, {waitMs:2000});
    assert.equal(pushes, 1);
    emit();
    assert.deepEqual(await first, {items:[]});
    await delay(0);
    assert.equal(pushes, 2);
    emit();
    assert.deepEqual(await second, {items:[]});
    const a = reader.read(page);
    const b = reader.read(page, {waitMs:2000});
    session.reject(Object.assign(new Error("unconfirmed"), {code:"HELPER_STOP_UNCONFIRMED"}));
    await Promise.all([a,b].map(request => assert.rejects(request, {code:"HELPER_STOP_UNCONFIRMED"})));
    assert.equal(pushes, 3);
  } finally { await reader.close(); }
});

test("an exited reader allows CLI fallback, a stop failure is never retried", async () => {
  let attempts = 0;
  const reader = new ThumbnailReader({ run: async (_exe, _args, { onSession }) => {
    onSession({ send() {}, end() {} });
    if (attempts++) throw Object.assign(new Error("unconfirmed"), {code:"HELPER_STOP_UNCONFIRMED"});
    return { code: 1 };
  }});
  assert.equal(await reader.read(page), null);
  await assert.rejects(reader.read(page), {code:"HELPER_STOP_UNCONFIRMED"});
  await reader.close();
});

test("streaming helpers cap each response without accumulating prior pages", async () => {
  let session, count = 0;
  const result = await runHelperProcess(process.execPath, ["-e",
    "process.stdin.on('data', () => process.stdout.write('abcd'))"], {
    maxBytes: 4,
    onSession(input) { session = input; session.send(page); },
    onStdout(chunk) {
      count += chunk.length;
      if (count === 4) session.send(page);
      if (count === 8) session.end();
    },
    timeoutMs: 5000,
  });
  assert.equal(count, 8);
  assert.deepEqual(result, { code: 0, stdout: "", stderr: "" });
});

import { loadFirstPage, loadWholePage } from "../src/runtime/thumbnail-page.js";

test("ordinary paging retries only one invalidated read and respects cancellation", async () => {
  const controller = new AbortController();
  const page = {offset:200, limit:200, signal:controller.signal};
  const changed = Object.assign(new Error("Changed"), {code:"PAGE_CHANGED"});
  let attempts = 0;
  const read = async (_, args) => {
    assert.equal(args.offset, page.offset);
    if (++attempts !== 2) throw changed;
    return {items:["current"]};
  };
  assert.deepEqual(await loadWholePage(read, "src", page), {items:["current"]});
  assert.equal(attempts, 2);
  await assert.rejects(loadWholePage(read, "src", page), changed);
  assert.equal(attempts, 4);
  await assert.rejects(loadWholePage(read, "src", {...page,generation:"fixed"}), changed);
  assert.equal(attempts, 5);
  await assert.rejects(loadWholePage(async () => {
    attempts++;
    controller.abort();
    throw changed;
  }, "src", page), {name:"AbortError"});
  assert.equal(attempts, 6);
});
import { invalidateViews, suspendViews } from "../server/view-cache.mjs";
import { listAlignedAssets } from "../server/asset-manager.mjs";

test("first page discards a changed listing and cannot append after cancellation", async () => {
  const signal = new AbortController();
  const head = {side:"src", items:["old"], total:2, offset:0, generation:"one"};
  const whole = {side:"src", items:["new","two"], total:2, offset:0};
  const seen = [];
  const requested = [];
  const read = async (_, opts) => {
    requested.push(opts);
    if (opts.first) return head;
    if (opts.generation) return { ...head, items:["mixed"], offset:1, generation:"two" };
    return whole;
  };
  assert.deepEqual(await loadFirstPage(read, "src", 200, signal.signal, list => seen.push(list)), whole);
  assert.equal(requested.length, 3);
  assert.equal(requested[1].offset,1);
  assert.equal(requested[1].limit,199);
  assert.deepEqual(seen,[{...head,pending:true}]);
  await assert.rejects(loadFirstPage(read, "src", 200, signal.signal, () => signal.abort()), {name:"AbortError"});
  assert.equal(requested.length,4); // cancellation did not start a second read
});

test("folder invalidation rejects an earlier continuation and disabled watches fall back to full pages", {
  skip: !process.env.DFLSN_ISOLATED_TEST_ROOT,
}, async () => {
  const listings = [];
  const reader = { read: async ({offset,limit,generation}) => {
    listings.push(generation);
    return {items:[],total:0,offset,limit};
  } };
  const options = { first:true,limit:200 };
  const first = await listAlignedAssets("src",options,reader);
  assert.equal(first.limit,60);
  assert.ok(first.generation);
  const next = await listAlignedAssets("src", {offset:200,limit:200}, reader);
  assert.equal(next.generation, undefined);
  assert.deepEqual(listings, [first.generation, first.generation]);
  invalidateViews();
  await listAlignedAssets("src", {offset:200,limit:200}, reader);
  assert.ok(listings[2] && listings[2] !== listings[1]);
  await assert.rejects(listAlignedAssets("src",{offset:60,limit:140,generation:first.generation},reader), {code:"PAGE_CHANGED"});
  const resume = suspendViews();
  try {
    const full = await listAlignedAssets("src",options,reader);
    assert.equal(full.generation,undefined);
    assert.equal(full.limit,200);
    assert.equal(listings.at(-1), null);
  } finally { resume(); }
  const changing = { read: async args => { invalidateViews(); return reader.read(args); } };
  await assert.rejects(listAlignedAssets("src",options,changing), {code:"PAGE_CHANGED"});
  await assert.rejects(listAlignedAssets("src",{offset:400,limit:200},changing), {code:"PAGE_CHANGED"});
});

test("review marks compare fresh directory metadata and reject stale versions even with the same names", {
  skip:!process.env.DFLSN_ISOLATED_TEST_ROOT,timeout:15000,
},async()=>{
  const {readFile,writeFile}=await import("node:fs/promises");
  const {roleDatasetSnapshot,roleReviewSnapshot}=await import("../server/asset-manager.mjs");
  const {reviewProgress}=await import("../server/review-progress.mjs");
  const reader=new ThumbnailReader();
  const fixture=path.join(process.env.DFLSN_ISOLATED_TEST_ROOT,"repo","workspace");
  assert.match(path.basename(process.env.DFLSN_ISOLATED_TEST_ROOT),/^dflsn-webui-tests-/);
  assert.equal(await realpath(PATHS.workspaceRoot),await realpath(fixture));
  const file=path.join(PATHS.workspaceRoot,"data_src","aligned","000000_0.jpg");
  const original=await readFile(file);
  const expected=await roleDatasetSnapshot("src");
  const scope={kind:"similarity",side:"src",version:expected.fingerprint,total:expected.names.length,mode:"batch",threshold:.86};
  const check=()=>roleReviewSnapshot("src",reader,scope.version);
  try {
    const response=await reader.read({side:"src",roleInventory:true});
    if (process.platform==="win32") assert.equal(response.snapshot?.fingerprint,scope.version);
    assert.deepEqual(await check(),expected);
    const {revision}=await reviewProgress({scope});
    await writeFile(file,Buffer.alloc(original.length));
    assert.notEqual((await check()).fingerprint,scope.version);
    await assert.rejects(reviewProgress({scope,change:{mark:"0",checked:true,revision}},check),{code:"REVIEW_CHANGED"});
  } finally { await writeFile(file,original); await reader.close(); }
});
