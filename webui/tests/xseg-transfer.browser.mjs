import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import path from "node:path";
import { copyFile, readFile, realpath } from "node:fs/promises";
import { chromium } from "playwright";
import { PATHS } from "../server/paths.mjs";
import { RuntimeServer } from "../server/app-server.mjs";

const tmp = process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(tmp), /^dflsn-webui-tests-/);
assert.equal(await realpath(PATHS.workspaceRoot), await realpath(path.join(tmp,"repo","workspace")));
const root = path.join(PATHS.workspaceRoot,"data_src","aligned");
const name = n => String(n).padStart(6,"0")+"_0.jpg";
for (let i=3;i<=199;i++) await copyFile(path.join(root,name(1)),path.join(root,name(i)));
// Keep the generated DFL metadata and applied mask, with two other pixel sizes.
const setup = spawnSync(PATHS.python, ["-I","-B","-c",`
import sys, cv2
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from DFLIMG import DFLJPG
root = Path(sys.argv[2])
source = str(root/"000001_0.jpg")
for index, shape in [(200,(512,512)),(201,(512,256))]:
    dst = str(root/f"{index:06d}_0.jpg")
    cv2.imwrite(dst,cv2.resize(cv2.imread(source),shape))
    jpg = DFLJPG.load(dst)
    jpg.set_dict(DFLJPG.load(source).get_dict())
    jpg.save()
`,path.join(PATHS.repositoryRoot,"_internal","DeepFaceLab"),root], {encoding:"utf8",windowsHide:true});
assert.equal(setup.status,0,setup.stderr);
const server = new RuntimeServer();
const {port} = await server.start({port:0});
const origin = "http://127.0.0.1:"+port;
let browser, page;
try {
  for (const channel of ["chrome","msedge",undefined]) {
    try { browser = await chromium.launch({channel,headless:true}); break; }
    catch (err) { if (!channel) throw err; }
  }
  page = await browser.newPage({ viewport:{width:1440,height:960} });
  page.setDefaultTimeout(18000);
  const errors = [];
  page.on("pageerror",error=>errors.push(error.message));
  await page.route("**/*",route=>route.request().url().startsWith(origin+"/") ? route.continue() : route.abort());
  await page.goto(origin+"/?lang=zh");
  await page.getByText("本地服务在线",{exact:true}).first().waitFor();
  await page.locator(".sidebar button").filter({hasText:"SRC 数据"}).first().click();
  await page.locator(".asset-thumbnail").filter({hasText:name(199)}).click();
  await page.getByRole("toolbar",{name:"素材操作"}).getByRole("button",{name:"XSeg 编辑",exact:true}).click();
  const editor = n => page.locator('.annotation-canvas[aria-disabled=false][aria-label*="'+name(n)+'"]').waitFor();
  const canvas = page.locator(".annotation-canvas"), polygon = canvas.locator("polygon");
  const preview = page.locator(".annotation-preview");
  const accept = () => preview.getByText("替换草稿").click();
  const point = async () => (await polygon.getAttribute("points")).split(" ")[0].split(",").map(Number);
  const draw = async points => canvas.evaluate((svg,points)=>{
    const rect = svg.getBoundingClientRect();
    for (const [x,y] of points) svg.dispatchEvent(new PointerEvent("pointerdown",{bubbles:true,button:0,
      clientX:rect.left+rect.width*x/256,clientY:rect.top+rect.height*y/256}));
  },points);
  const close = () => page.locator('[title="闭合当前多边形"]').click();
  const save = async (side,n) => {
    const url = origin+"/api/assets/"+side+"/aligned/"+name(n)+"/annotation";
    const reply = page.waitForResponse(r=>r.url()===url && r.request().method()==="PUT");
    await page.keyboard.press("Control+s");
    assert.equal((await reply).status(),200);
    await editor(n);
    return (await (await page.request.get(url)).json()).data.polygons[0].points[0];
  };
  await editor(199);
  await draw([[200,200],[50,200],[50,50]]);
  await close();
  const draftHint = page.getByText("本页已暂存",{exact:true});
  await draftHint.waitFor();
  const original = await save("src",199);
  await draftHint.waitFor({state:"hidden"});
  assert.ok(original.every(x=>Math.abs(x-200)<1));
  await page.keyboard.press("Control+c");
  await page.keyboard.press("ArrowRight");
  await editor(200);
  await page.locator(".annotation-more-actions summary").click();
  await page.getByText("继承上一张",{exact:true}).click();
  await preview.waitFor();
  assert.match(await preview.innerText(),/SRC 256×256 → SRC 512×512/);
  assert.ok(await page.locator(".annotation-save-button").isDisabled());
  assert.deepEqual(await point(),original.map(x=>x*2));
  await accept();
  await page.keyboard.press("Control+z");
  assert.equal(await polygon.count(),0);
  await draw([[20,30],[40,50],[60,10]]);
  await close();
  await draw([[10,20]]);
  const closed = await polygon.getAttribute("points");
  const open = await canvas.locator("polyline").getAttribute("points");
  await page.keyboard.press("Control+v");
  await preview.getByText("取消").click();
  assert.equal(await polygon.getAttribute("points"),closed);
  for (const action of ["g","Control+v"]) {
    await page.keyboard.press(action);
    await accept();
    assert.notEqual(await polygon.first().getAttribute("points"),closed);
    await page.keyboard.press("Control+z");
    assert.equal(await polygon.getAttribute("points"),closed);
    assert.equal(await canvas.locator("polyline").getAttribute("points"),open);
  }
  await page.keyboard.press("Control+v");
  await accept();
  assert.deepEqual(await save("src",200),original.map(x=>x*2));
  await page.keyboard.press("Control+c");
  const before = await readFile(path.join(root,name(201)));
  await page.keyboard.press("ArrowRight");
  await editor(201);
  await page.keyboard.press("Control+v");
  await page.getByText(/宽高比不一致/).first().waitFor();
  assert.equal(await polygon.count(),0);
  assert.deepEqual(await readFile(path.join(root,name(201))),before);
  await page.locator(".dataset-header-actions .side-switch").getByText("DST").click();
  await editor(0);
  await page.keyboard.press("Control+v");
  assert.match(await preview.innerText(),/SRC 512×512 → DST 256×256/);
  await accept();
  assert.deepEqual(await save("dst",0),original);
  assert.deepEqual(errors,[]);
  console.log("PASS XSeg page boundary, resize preview, cancel, undo, aspect refusal, SRC and DST JPG roundtrip", original);
} catch (error) {
  console.error((await page?.locator("body").innerText())?.slice(-1250));
  throw error;
} finally {
  await browser?.close();
  await server.stop();
}
