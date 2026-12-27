import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import fs from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import {PATHS} from "../server/paths.mjs";
import {cleaningLog} from "../server/cleaning.mjs";
import {listPendingQuarantines,resolvePendingQuarantine} from "../server/quarantine-journal.mjs";
import {withAlignedMutation} from "../server/media-mutation.mjs";
import {readState,saveState,stateFile} from "../server/project-state.mjs";
import {quarantineAlignedImages,restoreBatch} from "../server/asset-manager.mjs";
import {inspectRoleLabels} from "../server/role-assignment-manager.mjs";

const tmp=process.env.DFLSN_ISOLATED_TEST_ROOT;
const isolated=tmp && /^dflsn-webui-tests-/.test(path.basename(tmp)) &&
  await fs.realpath(PATHS.workspaceRoot)===await fs.realpath(path.join(tmp,"repo","workspace"));
const worker=`
import fs from "node:fs/promises";
import {syncBuiltinESMExports} from "node:module";
import path from "node:path";
import {assignRole} from "./server/role-assignment-manager.mjs";
import {roleDatasetSnapshot} from "./server/asset-manager.mjs";
const phase=process.argv[1],stop=()=>process.exit(83);
const rename=fs.rename;
let moved=0;
fs.rename=async(a,b)=>{
  await rename(a,b);
  if (a.endsWith(".jpg") && ++moved===1 && ["partial","conflict","damaged"].includes(phase)) stop();
  const n=path.basename(b);
  if (phase==="intent" && n==="quarantine-intent-src.json" ||
    phase==="label" && n==="roles.json" ||
    phase==="manifest" && n.startsWith("cleaning-src-") ||
    phase==="receipt" && n==="cleaning-src.json") stop();
};
syncBuiltinESMExports();
const {names,fingerprint}=await roleDatasetSnapshot("src");
await assignRole("src",{names:names.filter(n=>!n.startsWith("crash-")),fingerprint,name:"角色甲"});
`;
const pending={code:"QUARANTINE_PENDING"};
for (const phase of ["intent","partial","label","manifest","receipt","conflict","damaged"]) {
  test("same-side role quarantine interrupted at "+phase,{skip:!isolated},async t=>{
    const dir=path.join(PATHS.workspaceRoot,"data_src","aligned");
    const names=["crash-a.jpg","crash-b.jpg"];
    for (const name of names) await fs.writeFile(path.join(dir,name),name,{flag:"wx"});
    const saved=await readState("cleaning-src.json",[]);
    const roles=await readState("roles.json",{});
    const file=await stateFile("quarantine-intent-src.json");
    await assert.rejects(fs.stat(file),{code:"ENOENT"});
    const child=spawnSync(process.execPath,["--input-type=module","-e",worker,phase],{encoding:"utf8",timeout:25000});
    assert.equal(child.status,83,child.stderr);
    const plan=JSON.parse(await fs.readFile(file));
    assert.deepEqual(plan.items.map(item=>item.name),names);
    const batch=path.join(PATHS.runtimeRoot,"quarantine","src",plan.token);
    t.after(async()=>{
      await saveState("cleaning-src.json",saved);
      await saveState("roles.json",roles);
      for (const name of names) await fs.rm(path.join(dir,name),{force:true});
      await fs.rm(file,{force:true});
      await fs.rm(await stateFile("quarantine-resolved-"+plan.id+".json"),{force:true});
      await fs.rm(batch,{recursive:true,force:true});
      await fs.rm(await stateFile("cleaning-src-"+plan.token+".json"),{force:true});
    });
    await assert.rejects(quarantineAlignedImages("src",names),pending);
    await assert.rejects(restoreBatch({side:"src",token:plan.token,apply:true}),pending);
    await withAlignedMutation("dst",async()=>true);
    const [first]=await listPendingQuarantines();
    assert.equal(first.id,plan.id);
    assert.equal(first.token,plan.token);
    assert.equal(first.status,phase==="intent"?"original":phase==="receipt"?"recorded":"applied");
    const confirm=row=>resolvePendingQuarantine({...row,confirm:true});
    await assert.rejects(confirm({...first,reviewId:"stale"}),pending);
    if (phase==="damaged") {
      await saveState("quarantine-intent-src.json",{...plan,items:plan.items.slice(0,1)});
      assert.equal((await listPendingQuarantines())[0].status,"damaged");
      await assert.rejects(confirm(first),pending);
      await assert.rejects(quarantineAlignedImages("src",names),pending);
      return;
    }
    if (phase==="conflict") {
      await fs.writeFile(path.join(batch,names[0]),"external");
      await assert.rejects(confirm(first),pending);
      const [changed]=await listPendingQuarantines();
      assert.equal(changed.status,"conflict");
      await confirm(changed);
      assert.equal((await cleaningLog("src")).at(-1).verified,false);
      assert.equal(await fs.readFile(path.join(batch,names[0]),"utf8"),"external");
      return;
    }
    const count=phase==="intent"?0:phase==="partial"?1:2;
    assert.equal(first.completed,count);
    await confirm(first);
    assert.equal((await confirm(first)).alreadyResolved,true);
    assert.deepEqual(await listPendingQuarantines(),[]);
    const rows=(await cleaningLog("src")).filter(row=>row.token===plan.token);
    assert.equal(rows.length,count?1:0);
    if (count) {
      assert.equal(rows[0].id,plan.id);
      assert.equal(rows[0].count,count);
      assert.equal(rows[0].verified,true);
      assert.equal(rows[0].assigned,count===2);
      if(count===2) assert.ok((await inspectRoleLabels()).src.current);
      else assert.deepEqual(await readState("roles.json",{}),roles);
    }
    for (const [i,name] of names.entries()) assert.equal(await fs.readFile(path.join(i<count?batch:dir,name),"utf8"),name);
  });
}
