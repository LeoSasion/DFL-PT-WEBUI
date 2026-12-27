// Browser, runtime, and a killed writer in one private project.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import {spawnSync} from "node:child_process";
import path from "node:path";
import {chromium} from "playwright";
import {PATHS} from "../server/paths.mjs";
import {RuntimeServer} from "../server/app-server.mjs";
import {cleaningLog} from "../server/cleaning.mjs";
import {inspectRoleLabels} from "../server/role-assignment-manager.mjs";
import {restoreBatch} from "../server/asset-manager.mjs";

const tmp=process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(tmp),/^dflsn-webui-tests-/);
assert.equal(await fs.realpath(PATHS.workspaceRoot),await fs.realpath(path.join(tmp,"repo","workspace")));
const dir=path.join(PATHS.workspaceRoot,"data_src","aligned");
const names=Array.from({length:1500},(_,i)=>String(i).padStart(6,"0")+"_0.jpg");
const target=i=>path.join(dir,names[i]);
const images=await Promise.all([0,1,2].map(i=>fs.readFile(target(i))));
for (let i=3;i<1500;i++) await fs.writeFile(target(i),images[i%3],{flag:"wx"});
const worker=spawnSync(process.execPath,["--input-type=module","-e",`
  import fs from "node:fs/promises";
  import {syncBuiltinESMExports} from "node:module";
  import {assignRole} from "./server/role-assignment-manager.mjs";
  import {roleDatasetSnapshot} from "./server/asset-manager.mjs";
  const {names,fingerprint}=await roleDatasetSnapshot("src");
  const rename=fs.rename;
  let n=0;
  fs.rename=async(a,b)=>{await rename(a,b);if (a.endsWith(".jpg") && ++n===1200) process.exit(83);};
  syncBuiltinESMExports();
  await assignRole("src",{name:"检验角色",names:names.slice(0,300),fingerprint});
`],{encoding:"utf8",timeout:60000});
assert.equal(worker.status,83,worker.stderr);
const plan=JSON.parse(await fs.readFile(path.join(PATHS.runtimeRoot,"quarantine-intent-src.json")));
const {token}=plan;
assert.equal(plan.items.length,1200);
assert.equal(plan.label.count,300);
const batch=path.join(PATHS.runtimeRoot,"quarantine","src",token);
let page,browser,server,origin;
const errors=[];
const button=(name,scope=page)=>scope.getByRole("button",{name,exact:true});
async function start() {
  server=new RuntimeServer();
  const {port}=await server.start({port:0});
  origin="http://127.0.0.1:"+port;
  await page.goto(origin+"/?lang=zh");
  await button("素材管理",page.locator(".sidebar")).click();
  await button("空间与恢复").click();
  await page.locator(".pending-review").waitFor();
}
const check=()=>button("SRC · 预检 "+token).click();
const apply=()=>button("确认恢复本批到 SRC，不覆盖同名项");
async function restore(count,drop=false) {
  const route="**/api/desk/restore";
  let payload;
  if (drop) await page.route(route,async intercepted=>{
    payload=intercepted.request().postDataJSON();
    const result=await intercepted.fetch({timeout:60000});
    assert.equal(result.status(),200,await result.text());
    await intercepted.abort("failed");
  },{times:1});
  await apply().click();
  await page.getByText(new RegExp("待恢复 "+count+" 张")).first().waitFor();
  if (drop) {
    const echo=await restoreBatch(payload);
    assert.equal(echo.alreadyRestored,true);
    assert.equal(echo.restored,500);
    await assert.rejects(restoreBatch({...payload,names:payload.names.slice(1)}),{code:"RESTORE_CONFLICT"});
  }
}
try {
  for (const channel of ["chrome","msedge",undefined]) {
    try {browser=await chromium.launch({channel,headless:true});break;}
    catch(error){if(!channel)throw error;}
  }
  page=await browser.newPage({viewport:{width:1440,height:1080}});
  page.setDefaultTimeout(45000);
  page.on("pageerror",error=>errors.push(error.message));
  await page.route("**/*",route=>route.request().url().startsWith(origin+"/")?route.continue():route.abort());
  await start();
  const panel=page.locator(".pending-review");
  await panel.getByText(/1200 \/ 1200/).waitFor();
  await button("补回执",panel).click();
  await button("确认核对",panel).click();
  await panel.getByText("当前项目没有待核对事项。").waitFor();
  assert.ok((await inspectRoleLabels()).src.current);
  const filter=page.getByRole("searchbox",{name:"查找隔离批号"});
  await filter.fill("absent");
  await page.getByText("没有匹配的恢复记录",{exact:true}).last().waitFor();
  await filter.fill(token);
  await fs.writeFile(target(301),"collision",{flag:"wx"});
  await check();
  await page.getByText(/存在同名文件/).waitFor();
  assert.ok(await apply().isDisabled());
  assert.equal(await fs.readFile(target(301),"utf8"),"collision");
  await fs.rename(target(301),target(301)+".external");
  await check();
  await button("预检 1–500 · 500 张").waitFor();
  if (await apply().isDisabled()) await page.getByRole("checkbox",{name:/我已核对来源/}).check();
  await restore(700,true);
  await page.goto("about:blank");
  await server.stop();
  await start();
  await check();
  await button("预检 501–1000 · 500 张").waitFor();
  await restore(200);
  await check();
  await button("预检 1001–1200 · 200 张").waitFor();
  await restore(0);
  await page.getByText("恢复回执 · 1200 张",{exact:true}).click();
  const rows=(await cleaningLog("src")).filter(row=>row.token===token);
  assert.deepEqual(rows.map(row=>row.count),[1200,500,500,200]);
  assert.equal(rows[0].id,plan.id);
  assert.deepEqual(rows.slice(1).flatMap(row=>row.names),names.slice(300));
  assert.equal(new Set(rows.map(row=>row.id)).size,4);
  for (let i=0;i<1500;i++) assert.deepEqual(await fs.readFile(target(i)),images[i%3]);
  for (const row of rows.slice(1)) for (const name of row.names)
    assert.deepEqual(await fs.readFile(path.join(batch,".retained-"+row.id,name)),images[Number(name.slice(0,6))%3]);
  assert.equal((await fs.readdir(batch)).filter(n=>n.endsWith(".jpg")).length,0);
  assert.deepEqual(errors,[]);
  console.log("PASS crash at move 1200, original role and token, search, conflict, lost response, duplicate receipt, restart, 500/500/200 and 2700 byte checks");
} catch(error) {
  console.log(errors,(await page?.locator("body").innerText())?.slice(-2100));
  throw error;
} finally {
  await browser?.close();
  await server?.stop();
}
