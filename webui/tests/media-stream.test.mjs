import assert from "node:assert/strict";
import { once } from "node:events";
import { open, realpath, rename, rm, writeFile } from "node:fs/promises";
import { get } from "node:http";
import path from "node:path";
import test from "node:test";
import { setTimeout as delay } from "node:timers/promises";
import { RuntimeServer } from "../server/app-server.mjs";
import { PATHS } from "../server/paths.mjs";

test("preview ranges and interrupted downloads leave the next delivery writable", async t => {
  const root = process.env.DFLSN_ISOLATED_TEST_ROOT;
  assert.match(path.basename(root), /^dflsn-webui-tests-/);
  assert.equal(await realpath(PATHS.workspaceRoot), await realpath(path.join(root,"repo","workspace")));
  const target = path.join(PATHS.workspaceRoot,"result_mask.mov");
  const first = await open(target,"wx");
  await first.close();
  t.after(() => rm(target, {force:true}));
  const server = new RuntimeServer();
  const {port} = await server.start({port:0});
  t.after(() => server.stop());
  const origin = "http://127.0.0.1:" + port;
  const url = origin + "/api/workspace/artifacts/result_mask.mov";

  await t.test("suffix, open-ended and empty ranges", async () => {
    await writeFile(target,"0123456789");
    for (const [range, code, contentRange, text] of [
      ["bytes=-3",206,"bytes 7-9/10","789"],
      ["bytes=-99",206,"bytes 0-9/10","0123456789"],
      ["bytes=7-",206,"bytes 7-9/10","789"],
      ["bytes=1-3",206,"bytes 1-3/10","123"],
      ["bytes=-0",416,"bytes */10",""],
      ["bytes=-",416,"bytes */10",""],
      ["bytes=20-",416,"bytes */10",""],
    ]) {
      const response = await fetch(url,{headers:{Origin:origin,Range:range}});
      const body = await response.text();
      assert.equal(response.status,code,range);
      assert.equal(response.headers.get("content-range"),contentRange,range);
      assert.equal(body,text,range);
    }
  });

  for (const range of [null,"bytes=20-"]) await t.test("abort " + (range || "full download"), async () => {
    // Larger than the socket buffer so the source cannot simply reach EOF.
    const file = await open(target,"w");
    try { await file.truncate(32 * 1024 * 1024); } finally { await file.close(); }
    const request = get(url,{agent:false,headers:{Origin:origin,...(range && {Range:range})}});
    const [response] = await once(request,"response");
    assert.equal(response.statusCode,range ? 206 : 200);
    await once(response,"data");
    response.destroy();
    await once(request,"close");
    const staged = path.join(root,range ? "next-range.mov" : "next-full.mov");
    await writeFile(staged, "replacement", {flag:"wx"});
    // A leaked or paused stream blocks replacing this file on Windows.
    const until = Date.now() + 1200;
    for (;;) {
      try { await rename(staged,target); break; }
      catch (error) {
        if (!["EBUSY","EACCES","EPERM"].includes(error.code) || Date.now() >= until) throw error;
        await delay(20);
      }
    }
    const next = await fetch(url,{headers:{Origin:origin}});
    assert.equal(await next.text(),"replacement");
  });
});
