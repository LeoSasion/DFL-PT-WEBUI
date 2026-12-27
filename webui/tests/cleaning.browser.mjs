import assert from "node:assert/strict";
import test from "node:test";
import { mkdtemp, rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { startWorkstationFixture } from "./workstation-fixture.mjs";

const fixture = `
jobs = [];
const formats = ["mp4","avi","nut"].flatMap(ext=>["result.","result_mask."].map(prefix=>({
  name:prefix+ext,extension:"."+ext,url:"/fixture/"+prefix+ext,bytes:32,modifiedAt:"2026-12-12T00:00:00Z"
})));
const row = {side:"dst", id:"batch", kind:"quarantine", token:"20261212000000-1234567890", jobId:"extract",
  count:1, before:{count:3,version:"a".repeat(64)}, after:{count:2,version:"b".repeat(64)}, time:"2026-12-12T00:00:00Z"};
window.writes = [];
Object.assign(runtimeApi, {
  workspace: async () => ({root:projectRoot, projectId:"render-fixture", models:[], materials:{}, outputs:formats, roles:{},
    lineage:{"encoded-mp4":{status:"stale"},"encoded-avi":{status:"current"},"encoded-nut":{status:"unknown"}},
    readiness:{}, datasets:{dstFaces:{count:2}}}),
  desk: async (route, body) => {
    if (route === "versions") return [];
    if (route !== "workflow") throw new Error(route);
    if (body) window.writes.push(JSON.parse(JSON.stringify(body)));
    const confirmed = window.writes.length > 0;
    return {revision:7, templates:[], run:{name:"fixture", status:"review", index:1,
      steps:[{id:"dst.extract_faces"}, {id:"merge.preview_me"}], results:[{jobId:"extract",audit:{sampled:3,total:3},
        cleaning:confirmed ? row.after : null}]},
      cleaning:[{side:"dst",stepId:"extract",blocked:!confirmed,history:[row],pending:confirmed ? [] : [row],
        approved:confirmed ? row.id : null, status:confirmed ? "current" : "stale"}]};
  },
});`;

test("cleaning confirmation binds the displayed batch, preserves the original audit and unlocks resume", async t => {
  const root = await mkdtemp(path.join(os.tmpdir(),"dfl-cleaning-ui-"));
  const { browser, origin } = await startWorkstationFixture(t, root, fixture);
  t.after(() => rm(root, {recursive:true,force:true,maxRetries:3}));
  const page = await browser.newPage({viewport:{width:1200,height:800}});
  page.setDefaultTimeout(12000);
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  await page.goto(origin + "/__workstation?lang=zh");
  await page.locator(".sidebar").getByRole("button", {name:"素材管理",exact:true}).click();
  const desk = page.locator(".project-desk");
  const button = name => desk.getByRole("button", {name,exact:true});
  await button("项目流程").click();
  await desk.getByText("DST 待核对 · 3 → 2 张").waitFor();
  assert.equal(await button("复核后从当前步继续").isDisabled(), true);
  await desk.getByRole("group",{name:"核对清洗批次"}).locator("summary").click();
  await page.setViewportSize({width:1000,height:720});
  assert.equal(await desk.evaluate(el => el.scrollWidth <= el.clientWidth + 2), true);
  await button("核对清洗批次").click();
  await button("取消").click();
  assert.deepEqual(await page.evaluate(() => window.writes), []);
  await button("核对清洗批次").click();
  await button("确认采用清洗后版本").click();
  await desk.getByText(/质量抽检 3 \/ 3 张.*核对后 2 张/).waitFor();
  await desk.getByText(/DST 清洗记录/).click();
  await desk.getByText(/已核对/).waitFor();
  assert.deepEqual(await page.evaluate(() => window.writes), [{projectId:"render-fixture", action:"confirm-cleaning",
    revision:7, side:"dst", jobId:"extract", cleaningId:"batch", confirm:true}]);
  assert.equal(await button("复核后从当前步继续").isEnabled(), true);
  const gallery = page.locator(".output-gallery");
  await gallery.getByText("result.avi",{exact:true}).waitFor();
  assert.equal(await gallery.getByLabel("成片格式").inputValue(),".avi");
  await gallery.getByLabel("成片格式").selectOption(".mp4");
  await gallery.getByText("素材或成片已变动，请核对来源后再使用。").waitFor();
  assert.equal(await gallery.locator("a[download]").getAttribute("download"),"result.mp4");
  await button("成片对比与检查").click();
  await desk.getByLabel("当前成片").waitFor();
  assert.equal(await desk.getByLabel("当前成片").inputValue(),"avi");
  assert.equal(await desk.getByLabel("左侧版本").inputValue(),"avi-0");
  assert.equal(await desk.getByLabel("右侧版本").inputValue(),"avi-1");
  await desk.getByLabel("当前成片").selectOption("mp4");
  await desk.getByText("素材或成片已变动，请核对来源后再使用。").waitFor();
  assert.deepEqual(errors, []);
});

test("a long review pages through real UI controls and approves the entire chain by its last ID", async t => {
  const root=await mkdtemp(path.join(os.tmpdir(),"dfl-cleaning-pages-"));
  const extension=fixture+`
    const desk=runtimeApi.desk;
    runtimeApi.desk=async (route,body)=>{
      if (!route.startsWith("workflow") || body) return desk(route,body);
      const view=await desk("workflow");
      view.projectId="render-fixture";
      const query=new URLSearchParams(route.split("?")[1]);
      const start=Number(query.get("offset"));
      if (query.size && (query.get("last")!==row.id || query.get("revision")!=="7" || query.get("side")!=="dst"))
        throw new Error("stale page request");
      Object.assign(view.cleaning[0],{pendingOffset:start,pendingFirst:row.before,pendingLast:row,pendingCount:10000,
        pending:Array.from({length:30},(_,i)=>({...row,id:"row-"+(start+i),name:"file-"+(start+i)+".jpg"}))});
      return view;
    };
  `;
  const {browser,origin}=await startWorkstationFixture(t,root,extension);
  t.after(()=>rm(root,{recursive:true,force:true,maxRetries:3}));
  const page=await browser.newPage({viewport:{width:1360,height:960}});
  page.setDefaultTimeout(15000);
  await page.goto(origin+"/__workstation?lang=zh");
  await page.locator(".sidebar").getByRole("button",{name:"素材管理",exact:true}).click();
  const desk=page.locator(".project-desk");
  await desk.getByRole("button",{name:"项目流程",exact:true}).click();
  const group=desk.getByRole("group",{name:"核对清洗批次"});
  const button=name=>group.getByRole("button",{name,exact:true});
  await group.getByText(/全部 10000 条，当前显示 1–30/).waitFor();
  assert.equal(await group.locator("li").count(),30);
  await button("下一页").click();
  await group.getByText("file-30.jpg",{exact:true}).waitFor();
  assert.equal(await group.locator("li").count(),30);
  await button("上一页").click();
  await group.getByText("file-0.jpg",{exact:true}).waitFor();
  await button("核对清洗批次").click();
  await button("确认采用清洗后版本").click();
  await group.waitFor({state:"hidden"});
  assert.equal(await page.evaluate(()=>window.writes[0].cleaningId),"batch");
});
