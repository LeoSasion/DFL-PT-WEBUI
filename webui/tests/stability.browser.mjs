import assert from "node:assert/strict";
import path from "node:path";
import { mkdir, readFile, realpath, writeFile } from "node:fs/promises";
import { chromium } from "playwright";
import { RuntimeServer } from "../server/app-server.mjs";
import { PATHS } from "../server/paths.mjs";
import { roleDatasetSnapshot } from "../server/asset-manager.mjs";

const root=process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(root),/^dflsn-webui-tests-/);
const ws=PATHS.workspaceRoot;
assert.equal(await realpath(ws),await realpath(path.join(root,"repo","workspace")));
const invalid=path.join(ws,"data_src","aligned","z_invalid.jpg");
const output=path.join(ws,"result.mp4");
await writeFile(invalid,"invalid",{flag:"wx"});
await writeFile(output,"version1",{flag:"wx"});
const before=await roleDatasetSnapshot("src"), dst=await roleDatasetSnapshot("dst");
const server=new RuntimeServer(), errors=[], responses=[];
let browser,page;
try {
  for(const channel of ["chrome","msedge",undefined]){
    try {browser=await chromium.launch({channel,headless:true});break;}
    catch(e){if(!channel) throw e;}
  }
  const {port}=await server.start({port:0});
  const origin="http://127.0.0.1:"+port;
  page=await browser.newPage({viewport:{width:1366,height:768}});
  page.setDefaultTimeout(18000);
  page.on("pageerror",err=>errors.push(err.message));
  page.on("console",msg=>{
    if(["error","warning"].includes(msg.type()) && !msg.text().includes("409 (Conflict)")) errors.push(msg.text());
  });
  page.on("response",res=>{
    if(res.url().endsWith("/roles/assign"))responses.push(res.status());
    else if(res.status()>=400) errors.push(res.status()+" "+res.url());
  });
  await page.route("**/*",route=>route.request().url().startsWith(origin+"/")?route.continue():route.abort());
  await page.goto(origin+"/?lang=zh");
  const button=(name,scope=page)=>scope.getByRole("button",{name,exact:true});
  await button("SRC 数据",page.locator(".sidebar")).click();
  await button("选择人物").click();
  assert.ok(page.url().startsWith(origin+"/") && (await page.title()).trim().length>0);
  console.log(page.url(),await page.title());
  const role=page.locator(".role-workbench"), dialog=page.getByRole("dialog");
  await button("分析角色",role).click();
  await role.getByLabel("角色名称").waitFor({timeout:60000});
  await role.getByLabel("角色名称").fill("合成复核");
  await button("选择整组",role).first().click();
  await role.getByLabel("分配用途").selectOption("dst");
  await button("复核并分配",role).click();
  await dialog.getByText(/result\.mp4/).waitFor();
  await dialog.getByText(/无法分析的 1 张留在原侧/).waitFor();
  for(const [width,height] of [[390,844],[1366,768]]){
    await page.setViewportSize({width,height});
    assert.ok(await dialog.evaluate(el=>el.scrollWidth<=el.clientWidth+1&&el.getBoundingClientRect().bottom<=innerHeight+1));
    if(process.env.DFL_STABILITY_PROOF) {
      await mkdir(process.env.DFL_STABILITY_PROOF,{recursive:true});
      await page.screenshot({path:path.join(process.env.DFL_STABILITY_PROOF,"role-"+width+".png")});
    }
  }
  await writeFile(output,"version2");
  await button("确认分配",dialog).click();
  await button("重新核对分配范围",role).waitFor();
  assert.deepEqual(responses,[409]);
  assert.equal(await readFile(output,"utf8"),"version2");
  assert.deepEqual(await roleDatasetSnapshot("dst"),dst);
  await button("重新核对分配范围",role).click();
  await button("确认分配",dialog).click();
  await button("恢复此次分配",role).waitFor();
  assert.deepEqual(responses,[409,200]);
  const copied=await roleDatasetSnapshot("dst");
  assert.ok(copied.names.length>0&&!copied.names.includes("z_invalid.jpg"));
  assert.deepEqual(await roleDatasetSnapshot("src"),before);
  await assert.rejects(readFile(output),{code:"ENOENT"});
  await button("恢复此次分配",role).click();
  await button("确认恢复",dialog).click();
  await dialog.waitFor({state:"hidden"});
  assert.deepEqual(await roleDatasetSnapshot("dst"),dst);
  assert.equal(await readFile(output,"utf8"),"version2");
  assert.equal(await readFile(invalid,"utf8"),"invalid");
  assert.equal(await page.locator("vite-error-overlay").count(),0);
  assert.deepEqual(errors,[]);
  console.log("real role analysis, stale preview blocked, recheck, assignment, invalid preservation and undo passed");
} catch(e){
  console.error(errors,responses,(await page?.locator("body").innerText())?.slice(-1250));
  throw e;
} finally {
  await browser?.close();await server.stop();
}
