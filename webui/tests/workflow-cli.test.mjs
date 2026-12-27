import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { realpath, writeFile } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { promisify } from "node:util";
import { RuntimeServer } from "../server/app-server.mjs";
import { PATHS } from "../server/paths.mjs";
import { readState, saveState } from "../server/lineage.mjs";

test("workflow CLI binds a real local session and rejects stale, unconfirmed or cross-project writes",
  { skip: !process.env.DFLSN_ISOLATED_TEST_ROOT, timeout: 30000 }, async t => {
    const tmp = process.env.DFLSN_ISOLATED_TEST_ROOT;
    assert.equal(await realpath(PATHS.workspaceRoot), await realpath(path.join(tmp, "repo", "workspace")));
    const previous = await readState("workflow.json", {revision:0,templates:[],run:null});
    const server = new RuntimeServer();
    const { port } = await server.start({port:0});
    t.after(async () => { await server.stop(); await saveState("workflow.json", previous); });
    const file = path.join(tmp,"模板.json");
    await writeFile(file, "\uFEFF" + JSON.stringify({name:"命令行预检", steps:[{id:"dst.extract_frames"}]}));
    const cli = async (...args) => {
      const {stdout,stderr} = await promisify(execFile)(process.execPath, ["scripts/workflow.mjs", ...args],
        {env:{...process.env,DFL_WEBUI_PORT:String(port)},windowsHide:true,timeout:8000});
      assert.ok(!(stdout+stderr).includes(server.sessionToken));
      return JSON.parse(stdout);
    };
    const before = await cli("status");
    const rev = String(before.revision);
    await assert.rejects(cli("save",file,"other",rev), /确认当前项目/);
    const after = await cli("save",file,"default",rev);
    assert.equal(after.templates[0].name, "命令行预检");
    assert.equal(after.revision,before.revision+1);
    await assert.rejects(cli("save",file,"default",rev), /重新读取/);
    await assert.rejects(cli("end","-","default",String(after.revision)), /--confirm/);
    assert.deepEqual(await cli("status"),after);
  });
