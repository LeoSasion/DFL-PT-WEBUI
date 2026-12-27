import assert from "node:assert/strict";
import test from "node:test";
import { mkdtemp, rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { startWorkstationFixture } from "./workstation-fixture.mjs";

const fixture = `
jobs = [];
const state = {
  activeId:"render-fixture",
  projects:[
    {id:"render-fixture",name:"Current",managed:true,ready:true},
    {id:"old",name:"Moved",managed:true,ready:false,workspaceRoot:"workspaces/old",
      status:"missing",missing:["data_src","model"],revision:"missing-revision"},
  ],
  available:[{id:"link",workspaceRoot:"workspaces/link",revision:"folder-revision",missing:[],ready:true}],
};
window.projectWrites = [];
Object.assign(runtimeApi, {
  projects:async () => structuredClone(state),
  associateProject:async body => {
    window.projectWrites.push(body);
    state.projects.push({...state.available.pop(), name:body.name,managed:true});
  },
  repairProject:async (id,body) => {
    window.projectWrites.push({id,...body});
    state.projects[1].ready = true;
    throw new Error("Disconnected");
  },
  activateProject:async () => { throw new Error("Unexpected switch"); },
});`;

test("project picker distinguishes link, create and repair, rechecks a lost write without replay", async t => {
  const root = await mkdtemp(path.join(os.tmpdir(),"dfl-project-ui-"));
  const { browser, origin } = await startWorkstationFixture(t, root, fixture);
  t.after(() => rm(root, {recursive:true,force:true,maxRetries:3}));
  const page = await browser.newPage({viewport:{width:1200,height:800}});
  page.setDefaultTimeout(10000);
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  await page.goto(origin + "/__workstation?lang=zh");
  const button = name => page.getByRole("button", {name,exact:true});
  await button("打开项目菜单").click();
  const dialog = page.locator(".project-picker-dialog");
  const moved = dialog.locator("article").filter({hasText:"Moved"});
  await moved.getByText("workspaces/old").waitFor();
  assert.equal(await moved.getByRole("button",{name:"切换"}).count(),0);
  await dialog.getByLabel("项目名称").fill("Linked project");
  await dialog.getByLabel("项目标识").fill("link");
  assert.equal(await button("创建受管项目").isDisabled(),true);
  await button("关联已有目录").click();
  await dialog.getByText("workspaces/link").waitFor();
  await button("取消").click();
  assert.deepEqual(await page.evaluate(() => window.projectWrites),[]);
  await button("关联已有目录").click();
  await button("确认关联").click();
  await dialog.getByText("Linked project",{exact:true}).waitFor();
  await button("修复目录").click();
  await dialog.getByText(/无法找回素材或模型/).waitFor();
  await page.setViewportSize({width:1000,height:720});
  assert.equal(await dialog.evaluate(el => el.scrollWidth <= el.clientWidth+2),true);
  await button("确认补建空目录").click();
  await button("刷新并核对结果").waitFor();
  assert.equal(await button("确认补建空目录").isDisabled(),true);
  await button("刷新并核对结果").click();
  await moved.getByRole("button",{name:"切换"}).waitFor();
  assert.deepEqual(await page.evaluate(() => window.projectWrites),[
    {id:"link",name:"Linked project",confirm:true,revision:"folder-revision"},
    {id:"old",confirm:true,revision:"missing-revision"},
  ]);
  assert.deepEqual(errors, []);
});
