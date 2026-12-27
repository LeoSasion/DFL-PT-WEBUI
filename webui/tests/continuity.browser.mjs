// Actual HTTP, CLI, journal, CPU checkpoint and restore. Fake codec and evaluation samples only.
import assert from "node:assert/strict";
import { execFile, spawnSync } from "node:child_process";
import { promisify } from "node:util";
import fs from "node:fs/promises";
import path from "node:path";
import { chromium } from "playwright";
import { PATHS } from "../server/paths.mjs";
import { TAE_VAE_SHA256 } from "../server/tae-weights.mjs";
import { ModelBackupManager } from "../server/model-backup-manager.mjs";
import { createTrainingModelKey } from "../server/training-evaluation-manager.mjs";
import { sha256File } from "../server/hash-file.mjs";
import { RuntimeServer } from "../server/app-server.mjs";
import { publish } from "./tae-evaluation-fixture.mjs";

const tmp=process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(tmp),/^dflsn-webui-tests-/);
assert.equal(await fs.realpath(PATHS.workspaceRoot),await fs.realpath(path.join(tmp,"repo","workspace")));
const run=promisify(execFile);
const fixture=[path.resolve("tests/continuity-fixture.py"),TAE_VAE_SHA256];
function setup(expected,...args) {
  const result=spawnSync(PATHS.python,[...fixture,...args],{encoding:"utf8",timeout:45000});
  assert.equal(result.status,expected,result.stderr+result.stdout);
}
setup(53,"interrupt");
setup(0,"fixture","7");
const modelBackupManager=new ModelBackupManager({executor:(python,args,options)=>{
  if(args[0]!==PATHS.taeMain) return run(python,args,options);
  return run(python,[...fixture,...args.slice(1)],{...options,env:{...options.env,DFLSN_ISOLATED_TEST_ROOT:tmp}});
}});
const server=new RuntimeServer({modelBackupManager});
let browser,page;
const modelKey=createTrainingModelKey("evaluated","TAE");
const target=path.join(PATHS.workspaceRoot,"model","evaluated","tae.pt");
const checkpointSha256=await sha256File(target);
const evaluation={modelKey,mode:"fixed",iteration:7,checkpointSha256,vaeSha256:TAE_VAE_SHA256};
try {
  const {port}=await server.start({port:0});
  const manager=server.trainingEvaluationManager;
  const {snapshotId,manifestId}=await publish(manager,
    {evaluation,parameters:{forceModelName:"evaluated"}},{args:["--result-file",path.join(tmp,"receipt.json")]});
  await manager.registerTaeSnapshot({modelKey,manifestId,iteration:7,checkpointSha256,snapshotId},evaluation);
  for(const channel of ["chrome","msedge",undefined]){
    try { browser=await chromium.launch({channel,headless:true}); break; }
    catch(error){if(!channel) throw error;}
  }
  const origin="http://127.0.0.1:"+port, errors=[];
  page=await browser.newPage({viewport:{width:1360,height:940}});
  page.setDefaultTimeout(24000);
  page.on("pageerror",error=>errors.push(error.message));
  page.on("response",r=>{if(r.status()>=400) console.log("status",r.status(),new URL(r.url()).pathname);});
  await page.route("**/*",route=>new URL(route.request().url()).origin===origin?route.continue():route.abort());
  const button=(name,scope=page)=>scope.getByRole("button",{name,exact:true});
  const nav=name=>button(name,page.locator(".sidebar")).click();
  const capture=async (locator,file)=>{
    if(!process.env.DFL_CONTINUITY_EVIDENCE) return;
    await locator.screenshot({path:path.join(process.env.DFL_CONTINUITY_EVIDENCE,file+".png"),animations:"disabled"});
  };
  const confirm=async (route,label="确认操作")=>{
    const pending=page.waitForResponse(r=>r.request().method()==="POST"&&r.url().endsWith(route));
    await button(label).click();
    const response=await pending, json=await response.json();
    assert.equal(response.status(),200,JSON.stringify(json.error));
    return json.data;
  };
  await page.goto(origin+"/?lang=zh");
  await nav("素材管理");
  await button("核对未完成的模型保存",page.locator(".first-use-guide")).click();
  await page.waitForFunction(()=>document.activeElement?.classList.contains("workspace-models"));
  await button("继续模型保存").click();
  await capture(page.locator(".workspace-action-dialog"),"recover");
  const marker=path.join(PATHS.workspaceRoot,"model","interrupted",".checkpoint-save","state.json");
  const record=await fs.readFile(marker);
  await fs.appendFile(marker," ");
  const stale=page.waitForResponse(r=>r.url().endsWith("/recover-save"));
  await button("确认操作").click();
  assert.equal((await stale).status(),409);
  await fs.writeFile(marker,record);
  await page.reload();
  if(!await page.locator(".workspace-manager").isVisible()) await nav("素材管理");
  await button("继续模型保存").click();
  assert.equal((await confirm("/recover-save")).recoveredIteration,12);
  await button("继续模型保存").waitFor({state:"hidden"});
  assert.equal((await fs.readFile(path.join(path.dirname(marker),"..","me.pt"),"utf8")),"synthetic weights");
  const evaluated=page.locator(".workspace-model").filter({hasText:"evaluated"});
  await evaluated.waitFor();
  if(await button("使用模型",evaluated).count()) await button("使用模型",evaluated).click();
  await nav("质量诊断");
  await button("标为本组最佳").click();
  await button("保留此评测版本").click();
  await capture(page.locator(".tae-evaluation-summary"),"retain");
  const kept=await confirm("/retain-evaluation","确认保留");
  assert.equal(kept.evaluationSnapshotId,snapshotId);
  assert.equal(kept.sha256["tae.pt"],checkpointSha256);
  setup(0,"fixture","8");
  const step8 = await sha256File(target);
  assert.notEqual(step8,checkpointSha256);
  await nav("素材管理");
  await button("查看模型恢复点",evaluated).click();
  const row=page.locator(".material-history-list article").filter({hasText:snapshotId});
  await capture(row,"restore");
  await button("恢复",row).click();
  const restored=await confirm("/backups/restore");
  assert.equal(restored.restoredIteration,7);
  assert.ok(restored.rollbackId);
  assert.equal(await sha256File(target),checkpointSha256);
  // Restoring the rollback makes a newer ordinary backup of step 7.
  await button("查看模型恢复点",evaluated).click();
  const rollback=page.locator(".material-history-list article").filter({hasText:/迭代 8/});
  await button("恢复",rollback).click();
  const reverted=await confirm("/backups/restore");
  assert.equal(reverted.restoredIteration,8);
  assert.equal(await sha256File(target),step8);
  const manual=path.join(path.dirname(target),"backups","manual");
  const before=(await fs.readdir(manual)).sort();
  assert.ok(before.includes(reverted.rollbackId.split("/")[1]));
  assert.ok(reverted.rollbackId>kept.id);
  await nav("质量诊断");
  await button("保留此评测版本").click();
  const again=await confirm("/retain-evaluation","确认保留");
  assert.equal(again.id,kept.id);
  assert.deepEqual((await fs.readdir(manual)).sort(),before);
  assert.equal(await sha256File(target),step8);
  console.log("PASS 7 -> 8 -> 7 -> 8: repeat retention reused the original ID and left the active checkpoint unchanged");
  await button("版本与反馈").first().click();
  await page.getByText("界面构建 SHA-256",{exact:true}).waitFor();
  await page.getByText("TAEQI2.1 小样命令",{exact:true}).waitFor();
  const receipt=await fs.readFile(path.resolve("dist/.build-provenance.json"),"utf8").catch(()=>null);
  if(receipt) await page.locator(".release-facts").getByText(JSON.parse(receipt).outputSha256,{exact:true}).waitFor();
  await capture(page.locator(".release-facts"),"version");
  assert.deepEqual(errors,[]);
  console.log("CONTINUITY",JSON.stringify({exit:53,stale:409,recovered:12,retained:7,restored:7,rollback:8,errors}));
} catch(error) {
  if(page) console.error((await page.locator("body").innerText()).slice(-1800));
  throw error;
} finally {
  await browser?.close();
  await server.stop();
}
