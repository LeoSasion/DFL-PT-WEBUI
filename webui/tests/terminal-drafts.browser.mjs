import assert from "node:assert/strict";
import test from "node:test";
import { mkdtemp, rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { startWorkstationFixture } from "./workstation-fixture.mjs";

const fixture = `
window.demoScope = "alpha";
jobs = [{id:"same-job",commandId:"src.sort_faces",state:"waiting_input",sequence:1,label:"Sort",
  latestPrompt:"[5]",promptInfo:{id:1,kind:"number"},parameters:{},controls:[]}];
runtimeApi.health = async () => ({project:{id:window.demoScope,name:window.demoScope},
  runtime:{current:{workspace:window.demoScope},workspaceAvailable:true}});
runtimeApi.workspace = async () => ({root:window.demoScope,projectId:window.demoScope,
  models:[],materials:{},datasets:{},readiness:{},outputs:[],roles:{}});
runtimeApi.jobs = async () => jobs.map(job=>({...job,label:window.demoScope}));
window.keysSent = [];
FixtureSocket.prototype.send = payload => {
  const frame = JSON.parse(payload);
  if (frame.type === "terminal.input") window.keysSent.push(frame);
};
`;

test("matching job IDs cannot leak drafts across projects or into the next question", async t => {
  const root = await mkdtemp(path.join(os.tmpdir(),"dfl-terminal-drafts-"));
  const {browser,origin} = await startWorkstationFixture(t,root,fixture);
  t.after(()=>rm(root,{recursive:true,force:true,maxRetries:3}));
  const page = await browser.newPage({viewport:{width:1360,height:900}});
  const errors = [];
  page.on("pageerror",error=>errors.push(error.message));
  page.setDefaultTimeout(15000);
  await page.goto(origin+"/__workstation?lang=zh");
  const toggle = page.locator(".console-title-button");
  if (await toggle.getAttribute("aria-expanded") === "false") await toggle.click();
  const field = page.getByLabel("CLI 输入");
  const select = async scope => {
    await page.evaluate(id => {window.demoScope=id;},scope);
    await page.locator(".terminal-tab").getByText(scope,{exact:true}).waitFor();
  };
  await field.fill("alpha draft");
  await page.locator(".terminal-draft-hint").waitFor();
  assert.equal(await page.evaluate(() => [localStorage,sessionStorage].some(store =>
    Object.values(store).some(value => value.includes("alpha draft")))),false);
  await select("beta");
  assert.equal(await field.inputValue(),"");
  await field.fill("beta draft");
  await select("alpha");
  assert.equal(await field.inputValue(),"alpha draft");
  await page.evaluate(() => window.__trainingFixture.emit({jobId:"same-job",type:"terminal.prompt",sequence:2,
    payload:{prompt:"[5]",promptInfo:{id:2,kind:"number"}}}));
  await page.getByPlaceholder("问题已变化，旧草稿已清除。请核对上方问题。").waitFor();
  assert.equal(await page.locator(".terminal-draft-hint").count(),0);
  assert.equal(await field.inputValue(),"");
  await page.evaluate(() => window.__trainingFixture.emit({jobId:"same-job",type:"terminal.prompt",sequence:3,
    payload:{prompt:"Confirm",promptInfo:{id:3,kind:"confirm",action:"pack_delete"}}}));
  await page.getByRole("group",{name:"原件保护"}).waitFor();
  await toggle.click();
  await toggle.click();
  await page.getByRole("group",{name:"原件保护"}).waitFor();
  assert.equal(await field.count(),0);
  assert.deepEqual(await page.evaluate(()=>window.keysSent),[]);
  assert.deepEqual(errors,[]);
});
