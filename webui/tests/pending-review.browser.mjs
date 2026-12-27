// Called from the isolated production media-recovery test, never a live project.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs/promises";
import { syncBuiltinESMExports } from "node:module";
import path from "node:path";

export async function checkPendingReview({ page, first, orig, other, press }) {
  const tmp = process.env.DFLSN_ISOLATED_TEST_ROOT;
  assert.match(path.basename(tmp), /^dflsn-webui-tests-/);
  const { PATHS } = await import("../server/paths.mjs");
  assert.equal(await fs.realpath(PATHS.workspaceRoot), path.join(await fs.realpath(tmp), "repo", "workspace"));
  assert.equal(path.dirname(first), path.join(PATHS.workspaceRoot,"data_src","aligned"));
  const { trackAlignedEdit, cleaningLog } = await import("../server/cleaning.mjs");
  const panel = page.getByRole("region", {name:"待核对事项"});
  const read = async () => {
    await press("重新检查待核对事项",panel);
    await panel.getByText("正在核对记录…").waitFor({state:"hidden"});
  };
  const intent = path.join(PATHS.runtimeRoot,"edit-intent-src.json");
  const log = path.join(PATHS.runtimeRoot,"cleaning-src.json");
  const writes = [];
  await page.route("**/api/edit-recovery", async route => {
    const body = route.request().postDataJSON();
    writes.push(body);
    if (body.status !== "recorded") return route.continue();
    const response = await route.fetch();
    assert.equal(response.status(),200);
    await route.abort();
  });
  async function interrupt(status, bytes) {
    const { rename, unlink } = fs;
    let injected = false;
    function fail() {
      injected = true;
      throw Object.assign(new Error("synthetic disk full"), {code:"ENOSPC"});
    }
    fs.rename = async (from,to) => {
      if (status !== "recorded" && status !== "original" && to === log) fail();
      return rename(from,to);
    };
    fs.unlink = async file => {
      if (status === "recorded" && file === intent) fail();
      return unlink(file);
    };
    syncBuiltinESMExports();
    try {
      await assert.rejects(trackAlignedEdit("src",first,"annotation",async stage => {
        await fs.writeFile(stage,bytes,{flag:"wx"});
        return {preparedSha256:createHash("sha256").update(bytes).digest("hex")};
      },undefined,status==="original" ? {replace:fail} : {}), {code:"EDIT_PENDING"});
      assert.ok(injected);
    } finally {
      fs.rename = rename; fs.unlink = unlink;
      syncBuiltinESMExports();
    }
    return JSON.parse(await fs.readFile(intent,"utf8"));
  }
  const initial = (await cleaningLog("src")).length;
  await checkPendingRole({page,press});
  const actions = [
    ["original","核对未写入",other],
    ["applied","补回执",other],
    ["recorded","确认已有回执",orig],
    ["conflict","保留当前文件，标为未核实",other],
  ];
  for (const [status,action,bytes] of actions) {
    const saved = await interrupt(status,bytes);
    if (status === "conflict") await fs.writeFile(first,Buffer.concat([orig,Buffer.from("external edit")]));
    const before = await fs.readFile(first);
    await read();
    await panel.getByText(saved.id,{exact:true}).waitFor();
    if (status === "applied") {
      await page.route("**/api/pending-review", route => route.abort(), { times:1 });
      await read();
      await panel.getByText(/未能读取当前项目/).waitFor();
      assert.ok(await panel.getByRole("button",{name:action,exact:true}).isDisabled());
      await panel.getByText(saved.id,{exact:true}).waitFor();
      await read();
    }
    await press(action,panel);
    await press("确认核对",panel);
    await panel.getByText(status === "recorded" ? /操作结果未确认/ : /已核对编辑记录/).waitFor();
    await panel.getByText(saved.id,{exact:true}).waitFor({state:"hidden"});
    assert.deepEqual(writes.at(-1),{side:"src",id:saved.id,status,confirm:true});
    assert.deepEqual(await fs.readFile(first),before);
    await assert.rejects(fs.stat(intent),{code:"ENOENT"});
  }
  assert.equal(writes.length,4);
  const records = (await cleaningLog("src")).slice(initial);
  assert.deepEqual(records.map(row => row.verified),[true,true,false]);
  await fs.writeFile(intent,"{broken",{flag:"wx"});
  await read();
  await panel.getByText(/记录损坏/).waitFor();
  assert.equal(await panel.getByText("当前项目没有待核对事项。").count(),0);
}

export async function checkPendingRole({page,press}) {
  const tmp=process.env.DFLSN_ISOLATED_TEST_ROOT;
  assert.match(path.basename(tmp),/^dflsn-webui-tests-/);
  const { PATHS } = await import("../server/paths.mjs");
  assert.equal(await fs.realpath(PATHS.workspaceRoot), path.join(await fs.realpath(tmp),"repo","workspace"));
  const panel=page.getByRole("region",{name:"待核对事项"});
  const read=async()=>{
    await press("重新检查待核对事项",panel);
    await panel.getByText("正在核对记录…").waitFor({state:"hidden"});
  };
  // Interrupt a real cross-side installation, then let two windows observe
  // the same failed rollback. One response is lost after durable success.
  const roles = await import("../server/role-assignment-manager.mjs");
  const { roleDatasetSnapshot } = await import("../server/asset-manager.mjs");
  const snapshot = await roleDatasetSnapshot("src");
  const output = path.join(PATHS.workspaceRoot,"result.nut");
  await fs.writeFile(output,"original role output",{flag:"wx"});
  const originalRename = fs.rename;
  fs.rename = async (from,to) => {
    if (from.includes(path.sep + "stage-") && to === path.join(PATHS.workspaceRoot,"data_dst.mp4"))
      throw Object.assign(new Error("disk full"),{code:"ENOSPC"});
    if (to === output) throw Object.assign(new Error("busy"),{code:"EBUSY"});
    return originalRename(from,to);
  };
  syncBuiltinESMExports();
  try {
    await assert.rejects(roles.assignRole("src",{targetSide:"dst",name:"测试角色",names:[snapshot.names[0]],
      fingerprint:snapshot.fingerprint}),{code:"ROLE_RECOVERY_REQUIRED"});
  } finally { fs.rename = originalRename; syncBuiltinESMExports(); }
  const [record] = await roles.listRoleAssignments();
  assert.ok(record.pending);
  const second = await page.context().browser().newPage({viewport:{width:1360,height:900}});
  try {
    const origin = new URL(page.url()).origin;
    await second.route("**/*",route=>route.request().url().startsWith(origin + "/") ? route.continue() : route.abort());
    await second.goto(origin + "/?lang=zh");
    await press("素材管理",second.locator(".sidebar"));
    await press("空间与恢复",second);
    const otherPanel = second.locator(".pending-review");
    await read();
    for (const view of [panel,otherPanel]) {
      await view.getByText(record.token,{exact:true}).waitFor();
      await press("恢复原角色素材",view);
    }
    await page.route("**/api/roles/assignments/*/restore",async route=>{
      assert.equal((await route.fetch()).status(),200);
      await route.abort();
    },{times:1});
    await press("确认核对",panel);
    await panel.getByText(/操作结果未确认/).waitFor();
    await panel.getByText(record.token,{exact:true}).waitFor({state:"hidden"});
    await press("确认核对",otherPanel);
    await otherPanel.getByText("角色分配已恢复").waitFor();
    assert.equal(await fs.readFile(output,"utf8"),"original role output");
    assert.deepEqual(await roles.listRoleAssignments(),[]);
  } finally { await second.close(); }
}
