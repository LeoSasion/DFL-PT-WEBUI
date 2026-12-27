// Real browser + service, private synthetic project only. No live workspace.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import { syncBuiltinESMExports } from "node:module";
import path from "node:path";
import { chromium } from "playwright";
import { PATHS } from "../server/paths.mjs";
import { RuntimeServer } from "../server/app-server.mjs";
import { quarantineAlignedImages } from "../server/asset-manager.mjs";
import { cleaningLog } from "../server/cleaning.mjs";
import { projectStamp,recordOrigin } from "../server/lineage.mjs";

const tmp=process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(tmp),/^dflsn-webui-tests-/);
assert.equal(await fs.realpath(PATHS.workspaceRoot),await fs.realpath(path.join(tmp,"repo","workspace")));
const dir=path.join(PATHS.workspaceRoot,"data_src","aligned");
const filename=i=>String(i).padStart(6,"0")+"_0.jpg";
const target=i=>path.join(dir,filename(i));
const data=await fs.readFile(target(1));
let cursor=3;
async function populate() {
  while (cursor<10000) await fs.writeFile(target(cursor++),data,{flag:"wx"});
}
await Promise.all(Array.from({length:12},populate));
const name=filename(9999);
const {token}=await quarantineAlignedImages("src",[name]);
const quarantine=path.join(PATHS.runtimeRoot,"quarantine","src",token,name);
let browser,page,server,origin;
const errors=[];
async function start() {
  server=new RuntimeServer();
  const {port}=await server.start({port:0});
  origin="http://127.0.0.1:"+port;
}
const button=(name,scope=page)=>scope.getByRole("button",{name,exact:true});
async function recovery(){
  await page.goto(origin+"/?lang=zh");
  await button("素材管理",page.locator(".sidebar")).click();
  await button("空间与恢复").click();
  await page.locator(".pending-review").waitFor();
}
try {
  for(const channel of ["chrome","msedge",undefined]){
    try {browser=await chromium.launch({channel,headless:true});break;}
    catch(error){if(!channel)throw error;}
  }
  await start();
  page=await browser.newPage({viewport:{width:1440,height:1080}});
  page.setDefaultTimeout(22000);
  page.on("pageerror",error=>errors.push(error.message));
  await page.route("**/*",route=>route.request().url().startsWith(origin+"/")?route.continue():route.abort());
  await recovery();
  const inventory=page.getByText("按侧和批号查看逻辑字节与路径",{exact:true});
  await inventory.click();
  const filter=page.getByRole("searchbox",{name:"筛选路径或批号"});
  await filter.fill(token);
  await page.locator("summary").filter({hasText:/^原件 ·/}).click();
  await page.getByText(".webui/quarantine/src/"+token,{exact:true}).waitFor();
  await inventory.click();
  await button("SRC · 预检 "+token).click();
  const apply=button("确认恢复本批到 SRC，不覆盖同名项");
  await apply.waitFor();
  const rename=fs.rename;
  let errorsInjected=0;
  fs.rename=async(a,b)=>{
    if(b===path.join(PATHS.runtimeRoot,"cleaning-src.json")){
      errorsInjected++;
      throw Object.assign(new Error("synthetic disk full"),{code:"ENOSPC"});
    }
    return rename(a,b);
  };
  syncBuiltinESMExports();
  try {
    const response=page.waitForResponse(r=>r.url().endsWith("/api/desk/restore"));
    await apply.click();
    const result=await response;
    assert.equal(result.status(),409,await result.text());
    assert.match(await result.text(),/RESTORE_PENDING/);
    assert.equal(errorsInjected,1);
  } finally {fs.rename=rename;syncBuiltinESMExports();}
  assert.deepEqual(await fs.readFile(target(9999)),data);
  assert.deepEqual(await fs.readFile(quarantine),data);
  await page.goto("about:blank");
  await server.stop();
  await start();
  await recovery();
  const panel=page.locator(".pending-review");
  await panel.getByText(/隔离恢复/).first().waitFor();
  const loaded=page.waitForResponse(r=>r.url().includes("/"+name+"/annotation"));
  await button("查看图片",panel).click();
  await page.locator(".asset-thumbnail.is-active").filter({hasText:name}).waitFor();
  const inspected=await loaded;
  assert.equal(inspected.status(),200,await inspected.text());
  const selected=page.locator(".asset-thumbnail.is-active img");
  await selected.waitFor();
  await page.waitForFunction(()=>document.querySelector(".asset-thumbnail.is-active img")?.naturalWidth>0);
  console.log("PASS actual pending restore opens image 10000, metadata and rendered preview after restart");

  await recovery();
  await button("补回执",panel).click();
  const settled=page.waitForResponse(r=>r.url().endsWith("/api/edit-recovery"));
  await button("确认核对",panel).click();
  const result=await settled;
  assert.equal(result.status(),200,await result.text());
  await panel.getByText("当前项目没有待核对事项。").waitFor();
  assert.deepEqual(await fs.readFile(target(9999)),data);
  await assert.rejects(fs.stat(quarantine),{code:"ENOENT"});
  const rows=(await cleaningLog("src")).filter(row=>row.token===token);
  assert.deepEqual(rows.map(row=>[row.kind,row.verified]),[["quarantine",true],["restore",true]]);
  console.log("PASS one durable restore receipt, checked quarantine cleanup, bytes intact");

  const locate=name=>page.request.get(origin+"/api/assets/src/aligned?limit=200&locate="+encodeURIComponent(name));
  const next=await locate(filename(200));
  assert.equal(next.status(),200,await next.text());
  const {data:assets}=await next.json();
  assert.equal(assets.offset,200);
  assert.equal(assets.items[0].name,filename(200));
  assert.ok(assets.items[0].hasDflMetadata && assets.items[0].imageUrl);
  await fs.rename(target(200),target(200)+".moved");
  assert.equal((await locate(filename(200))).status(),404);
  console.log("PASS image 201 resolves to its real page, removed image returns 404");
  const single=await quarantineAlignedImages("src",[filename(1)]);
  const original=path.join(PATHS.runtimeRoot,"quarantine","src",single.token,filename(1));
  await page.locator(".sidebar button").filter({hasText:"SRC 数据"}).first().click();
  await button("切换到恢复区").click();
  await page.locator(".asset-thumbnail.is-active").filter({hasText:filename(1)}).waitFor();
  await page.locator(".dataset-context-action.is-restore").click();
  const dialog=page.locator(".face-move-dialog");
  await dialog.locator("img").first().waitFor();
  const restored=page.waitForResponse(r=>r.url().endsWith("/"+filename(1)+"/restore"));
  await dialog.locator(".primary").click();
  const reply=await restored;
  assert.equal(reply.status(),200,await reply.text());
  assert.match(reply.request().postDataJSON().revision,/^[0-9a-f]{64}$/);
  assert.deepEqual(await fs.readFile(target(1)),data);
  const retained=path.join(path.dirname(original),".retained-"+(await reply.json()).data.cleaning.id,filename(1));
  assert.deepEqual(await fs.readFile(retained),data);
  assert.notEqual((await fs.stat(retained,{bigint:true})).ino,(await fs.stat(target(1),{bigint:true})).ino);
  console.log("PASS single image restore from reviewed SHA-256 keeps an independent original");

  // Both windows inspect A before a new synthetic extraction publishes B.
  async function extract(id,index) {
    const inputStamp=await projectStamp();
    await fs.writeFile(target(index),data,{flag:"wx"});
    await recordOrigin({id,commandId:"src.extract_faces",state:"succeeded",inputStamp});
  }
  await extract("browser-extract-a",10001);
  const batch=await quarantineAlignedImages("src",[filename(10001)]);
  const isolated=path.join(PATHS.runtimeRoot,"quarantine","src",batch.token,filename(10001));
  await recovery();
  const preflight=button("SRC · 预检 "+batch.token);
  await preflight.click();
  await apply.waitFor();
  const other=await browser.newPage({viewport:{width:1440,height:1080}});
  other.setDefaultTimeout(30000);
  other.on("pageerror",error=>errors.push(error.message));
  await other.route("**/*",route=>route.request().url().startsWith(origin+"/")?route.continue():route.abort());
  await other.goto(origin+"/?lang=zh");
  await other.locator(".sidebar button").filter({hasText:"SRC 数据"}).first().click();
  await button("切换到恢复区",other).click();
  await other.locator(".asset-thumbnail.is-active").filter({hasText:filename(10001)}).waitFor();
  await other.locator(".dataset-context-action.is-restore").click();
  const commit=other.locator(".face-move-dialog .primary:enabled");
  await commit.waitFor();
  await extract("browser-extract-b",10002);
  for (const [window,submit,suffix] of [[page,apply,"/api/desk/restore"],[other,commit,"/"+filename(10001)+"/restore"]]) {
    const response=window.waitForResponse(r=>r.url().endsWith(suffix));
    await submit.click();
    const result=await response;
    assert.equal(result.status(),409,await result.text());
    assert.match(await result.text(),/RESTORE_CONFLICT/);
  }
  await other.close();
  await assert.rejects(fs.stat(target(10001)),{code:"ENOENT"});
  assert.deepEqual(await fs.readFile(target(10002)),data);
  assert.deepEqual(await fs.readFile(isolated),data);
  await preflight.click();
  await page.getByText(/来自其他批次/).waitFor();
  await page.getByText(/browser-extract-a/).first().waitFor();
  await page.getByText(/browser-extract-b/).first().waitFor();
  assert.ok(await apply.isDisabled());
  await page.getByRole("checkbox",{name:/我已核对来源/}).check();
  assert.ok(await apply.isEnabled());
  const imported=page.waitForResponse(r=>r.url().endsWith("/api/desk/restore"));
  await apply.click();
  const importedResponse=await imported;
  assert.equal(importedResponse.status(),200,await importedResponse.text());
  const receipt=(await importedResponse.json()).data.cleaning;
  assert.equal(receipt.verified,false);
  assert.equal(receipt.source.jobId,"browser-extract-a");
  assert.equal(receipt.jobId,"browser-extract-b");
  assert.deepEqual(await fs.readFile(path.join(path.dirname(isolated),".retained-"+receipt.id,filename(10001))),data);
  console.log("PASS two windows reject stale batch and single previews, show both extraction jobs and require separate confirmation");
  assert.deepEqual(errors,[]);
} catch(error) {
  console.log("Browser diagnostics",errors,(await page?.locator("body").innerText())?.slice(-2000));
  throw error;
} finally {
  await browser?.close();
  await server?.stop();
}
