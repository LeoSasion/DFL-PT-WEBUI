// Production bundle and synthetic media only. Run via run-isolated.mjs --recovery.
import assert from "node:assert/strict";
import test from "node:test";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { copyFile, mkdir, readFile, readdir, realpath } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { checkPendingReview } from "./pending-review.browser.mjs";

test("production workspace opens a terminal receipt, restores, withdraws additions and undoes alignment", async t => {
  const tmp = process.env.DFLSN_ISOLATED_TEST_ROOT;
  assert.match(path.basename(tmp), /^dflsn-webui-tests-/);
  const root = await realpath(path.join(tmp,"repo"));
  assert.equal(await realpath(fileURLToPath(new URL("../../", import.meta.url))), root);
  const { PATHS } = await import("../server/paths.mjs");
  assert.equal(await realpath(PATHS.workspaceRoot), path.join(root, "workspace"));
  const { chromium } = await import("playwright");
  const { RuntimeServer } = await import("../server/app-server.mjs");
  const { JobManager } = await import("../server/job-manager.mjs");
  const { createPtyRunner } = await import("../server/pty-runner.mjs");
  const manager = new JobManager({ runnerFactory:createPtyRunner });
  const server = new RuntimeServer({ jobManager:manager });
  const { port } = await server.start({ port:0 });
  let browser;
  t.after(async () => {
    await browser?.close();
    for (const job of manager.activeJobs()) await manager.control(job.id,"force-kill").catch(()=>{});
    await server.stop();
  });
  const aligned = path.join(PATHS.workspaceRoot,"data_src/aligned");
  const names = (await readdir(aligned)).filter(name => name.endsWith(".jpg")).sort();
  // The middle SRC fixture alone contains an XSeg mask.
  const first = path.join(aligned,names[1]);
  const second = path.join(aligned,names[0]);
  const orig = await readFile(first), other = await readFile(second);
  assert.notDeepEqual(other, orig);
  const backup = path.join(PATHS.runtimeRoot,"alignment-backups/src/20260101010101-ab12345678");
  await mkdir(backup, { recursive:true });
  await copyFile(second, path.join(backup,names[1]));
  const debug = aligned + "_debug";
  await mkdir(debug);
  const script = "import sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); from core.faceset_transaction import execute_plan; execute_plan(sys.argv[2],[],operation='extract_overwrite',additions={'new.jpg':Path(sys.argv[3])})";
  await promisify(execFile)(PATHS.python, ["-I","-B","-c",script,PATHS.dflRoot,await realpath(debug),first]);
  for (const channel of ["chrome","msedge",undefined]) {
    try { browser = await chromium.launch({ channel, headless:true }); break; }
    catch (err) { if (!channel) throw err; }
  }
  const page = await browser.newPage({ viewport:{width:1360,height:900} });
  const origin = "http://127.0.0.1:" + port;
  const errors = [];
  page.setDefaultTimeout(15000);
  page.on("pageerror", error => errors.push(error.message));
  await page.route("**/*", route => route.request().url().startsWith(origin + "/") ? route.continue() : route.abort());
  const press = (name, scope = page) => scope.getByRole("button", { name, exact:true }).click();
  await manager.start("xseg.src_remove_mask", { launchMode:"guided", parameters:{} });
  await page.goto(origin + "/?lang=zh");
  const toggle = page.locator(".console-title-button");
  await toggle.waitFor();
  if (await toggle.getAttribute("aria-expanded") === "false") await toggle.click();
  const center = page.locator(".media-recovery");
  const preview = page.locator(".media-recovery-preview");
  const row = label => page.locator(".media-recovery-row").filter({ hasText:label }).first();
  try {
    await page.getByRole("button",{name:"确认移除已应用的遮罩", exact:true}).click({timeout:30_000});
    const confirmed=performance.now();
    await page.getByRole("button",{name:"恢复预览",exact:true}).click({timeout:45_000});
    console.log("XSeg recovery receipt after confirmation",Math.round(performance.now()-confirmed),"ms");
    await preview.waitFor();
    assert.match(await preview.innerText(), /SRC.*移除遮罩/);
    assert.notDeepEqual(await readFile(first), orig);
    await press("确认恢复原件", preview);
    await center.getByText("已完成本批恢复。").waitFor();
    assert.deepEqual(await readFile(first), orig);
    await press("仅本次任务", center);
    await press("预览",row("重新提取"));
    await preview.waitFor();
    assert.ok(await preview.locator("button.media-recovery-apply").isDisabled());
    await preview.getByRole("checkbox").check();
    await press("确认恢复并撤回新增文件",preview);
    await center.getByText("已完成本批恢复。").waitFor();
    assert.deepEqual(await readdir(debug), []);
    await press("预览",row("对齐修复快照"));
    await press("确认恢复原件",preview);
    await row("撤销上次恢复").waitFor();
    assert.deepEqual(await readFile(first), other);
    await press("预览",row("撤销上次恢复"));
    await press("确认恢复原件",preview);
    await center.getByText("已恢复，可从撤销记录找回原版本。").waitFor();
    await center.getByText("正在核对恢复记录…").waitFor({ state:"hidden" });
    assert.deepEqual(await readFile(first), orig);

    // Exit the real recovery helper after withdrawing one of two new images.
    // A fresh preview must show the previously confirmed scope, even though
    // previews of new batches default to retaining additions.
    const labels = aligned + "_xseg";
    await mkdir(labels);
    const crash = `import os,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from core.faceset_transaction import execute_plan, recover_transaction
folder, staged = Path(sys.argv[2]), Path(sys.argv[3])
(folder/'old.jpg').write_bytes(Path(sys.argv[4]).read_bytes())
receipt = execute_plan(folder,[dict(source='old.jpg',target='old.jpg',payload_path=staged)],
    operation='xseg_fetch_overwrite',additions={'a.jpg':staged,'b.jpg':staged})
unlink = Path.unlink
def interrupted(self, *args, **kwargs):
    unlink(self, *args, **kwargs)
    if self.name == 'a.jpg':
        os._exit(73)
Path.unlink = interrupted
recover_transaction(receipt['receipt_path'],withdraw_added=True)`;
    await assert.rejects(promisify(execFile)(PATHS.python,
      ["-I","-B","-c",crash,PATHS.dflRoot,await realpath(labels),first,second]), { code:73 });
    assert.deepEqual((await readdir(labels)).sort(), [".faceset-transaction.lock","b.jpg","old.jpg"]);
    await press("刷新恢复记录", center);
    await press("预览", row("提取标注副本"));
    await preview.getByText("继续上次恢复，沿用已确认的范围。").waitFor();
    assert.ok(await preview.getByRole("checkbox").isChecked());
    assert.ok(await preview.getByRole("checkbox").isDisabled());
    await press("确认恢复并撤回新增文件", preview);
    await center.getByText("已完成本批恢复。").waitFor();
    assert.deepEqual(await readdir(labels), ["old.jpg"]);
    assert.deepEqual(await readFile(path.join(labels, "old.jpg")), other);
    const [batch] = await readdir(labels + "_history");
    for (const name of ["000000.bin","000001.bin"])
      assert.deepEqual(await readFile(path.join(labels + "_history",batch,"withdrawn",name)), orig);

    // Apply masks to an isolated copy using a deterministic inference stand-in.
    const apply = `import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,sys.argv[1])
from mainscripts import XSegUtil
predict = SimpleNamespace(extract=lambda _:np.zeros((128,128,1),np.float32))
XSegUtil._load_xseg = lambda *_:(predict,None,128)
folder=Path(sys.argv[2])
XSegUtil.apply_xseg(folder,folder.parent)`;
    await promisify(execFile)(PATHS.python, ["-I","-B","-c",apply,PATHS.dflRoot,await realpath(labels)]);
    assert.notDeepEqual(await readFile(path.join(labels, "old.jpg")), other);
    await press("刷新恢复记录", center);
    await press("预览", row("应用 XSeg 遮罩"));
    await press("确认恢复原件", preview);
    await center.getByText("已完成本批恢复。").waitFor();
    assert.deepEqual(await readFile(path.join(labels, "old.jpg")), other);
    // The files no longer collide by name. Recovery must still find the later
    // rename in _trash and offer its preview from the earlier _history record.
    const order = `import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from core.faceset_transaction import execute_plan
folder=Path(sys.argv[2])
(folder/'frame.jpg').write_bytes(Path(sys.argv[3]).read_bytes())
execute_plan(folder,[dict(source='frame.jpg',target='frame.jpg',payload_path=Path(sys.argv[4]))],operation='metadata-restore')
execute_plan(folder,[dict(source='frame.jpg',target='sorted-frame.jpg')],operation='sort')`;
    await promisify(execFile)(PATHS.python, ["-I","-B","-c",order,PATHS.dflRoot,await realpath(aligned),first,second]);
    const expected = await readFile(first);
    await press("刷新恢复记录",center);
    await press("预览",row("恢复元数据"));
    await preview.getByText(/请先核对后续批次.*frame.jpg/).waitFor();
    assert.ok(await preview.locator("button.media-recovery-apply").isDisabled());
    await preview.getByRole("button",{name:/预览后续批次.*排序/}).click();
    await preview.getByText(/本次恢复涉及当前目录的 2 个文件名/).waitFor();
    await press("确认恢复原件",preview);
    await center.getByText("已完成本批恢复。").waitFor();
    assert.deepEqual(await readFile(path.join(aligned,"frame.jpg")),other);
    await press("预览",row("恢复元数据"));
    await press("确认恢复原件",preview);
    await center.getByText("已完成本批恢复。").waitFor();
    assert.deepEqual(await readFile(path.join(aligned,"frame.jpg")),expected);
    assert.ok(!(await readdir(aligned)).includes("sorted-frame.jpg"));
    await checkPendingReview({ page, first, orig, other, press });
    assert.deepEqual(errors, []);
    if (process.env.DFL_MEDIA_RECOVERY_SCREENSHOT)
      await center.screenshot({ path:process.env.DFL_MEDIA_RECOVERY_SCREENSHOT });
  } catch (err) {
    console.log("Browser diagnostics", errors, await center.allInnerTexts(), await page.locator(".pending-review").allInnerTexts(),
      (await page.locator("body").innerText()).slice(-1000), manager.list().map(job => [job.commandId,job.state,job.error,job.promptInfo]));
    throw err;
  }
});
