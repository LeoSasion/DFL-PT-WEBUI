import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import fs from "node:fs/promises";
import { syncBuiltinESMExports } from "node:module";
import path from "node:path";
import test from "node:test";
import { PATHS } from "../server/paths.mjs";
import { stateFile, readState, saveState } from "../server/project-state.mjs";
import { directFileStats } from "../server/directory-files.mjs";
import { replaceAligned, trackAlignedEdit, cleaningLog, hasEditToken, listPendingEdits, resolvePendingEdit, beginCleaning } from "../server/cleaning.mjs";
import { ThumbnailReader } from "../server/thumbnail-reader.mjs";

const root = process.env.DFLSN_ISOLATED_TEST_ROOT;
const enabled = root && /^dflsn-webui-tests-/.test(path.basename(root)) &&
  await fs.realpath(PATHS.workspaceRoot) === await fs.realpath(path.join(root,"repo","workspace"));
const directory = path.join(PATHS.workspaceRoot,"data_src","aligned");
const target = path.join(directory,"journal.jpg");
const digest = data => createHash("sha256").update(data).digest("hex");
const log = "cleaning-src.json", intent = "edit-intent-src.json";
function isolated(title,run) {
  test(title,{skip:!enabled},async t=>{
    const saved = await readState(log,[]);
    assert.equal(await readState(intent),null);
    await fs.writeFile(target,"old",{flag:"wx"});
    t.after(async ()=>{
      await fs.unlink(target);
      await saveState(log,saved);
      await fs.rm(await stateFile(intent),{force:true});
    });
    await run(t);
  });
}
async function inject(member,match,effect,run) {
  const original = fs[member];
  fs[member] = async (...args)=>match(...args) ? effect(original,...args) : original(...args);
  syncBuiltinESMExports();
  try { return await run(); }
  finally { fs[member]=original; syncBuiltinESMExports(); }
}
const noSpace = () => { throw Object.assign(new Error("disk full"),{code:"ENOSPC"}); };
const failPublish = (file,run) => inject("rename",(_,b)=>b===path.join(PATHS.runtimeRoot,file),noSpace,run);
async function stage(file) {
  await fs.writeFile(file,"new",{flag:"wx"});
  return {preparedSha256:digest("new")};
}
const edit = (prepare=stage,options={}) => trackAlignedEdit("src",target,"annotation",prepare,randomUUID(),options);
const pending = {code:"EDIT_PENDING"};
const confirm = row => resolvePendingEdit({...row,confirm:true});

isolated("ENOSPC before the intent or a mismatched producer digest leaves the original unchanged",async ()=>{
  await assert.rejects(failPublish(intent,()=>edit()),{code:"ENOSPC"});
  await assert.rejects(edit(async file=>{await stage(file);return {preparedSha256:digest("wrong")};}),{code:"ALIGNED_IMAGE_CHANGED"});
  assert.equal(await fs.readFile(target,"utf8"),"old");
  assert.equal(await readState(intent),null);
  assert.ok(!(await fs.readdir(directory)).some(name=>name.startsWith(".dfl-edit-")));
});

isolated("ENOSPC after replacement blocks further edits and permits one checked receipt after restart",async ()=>{
  const prior = (await cleaningLog("src")).length;
  await assert.rejects(failPublish(log,()=>edit()),pending);
  assert.equal(await fs.readFile(target,"utf8"),"new");
  await assert.rejects(edit(),pending);
  await assert.rejects(beginCleaning("src",directory,"quarantine","token",directory),pending);
  const fresh = await import("../server/cleaning.mjs?restart");
  const [row] = await fresh.listPendingEdits();
  assert.equal(row.status,"applied");
  await assert.rejects(fresh.resolvePendingEdit(row),pending);
  await fresh.resolvePendingEdit({...row,confirm:true});
  await assert.rejects(confirm(row),pending);
  const rows = await fresh.cleaningLog("src");
  assert.equal(rows.length,prior+1);
  assert.ok(rows.at(-1).verified);
  assert.equal(rows.at(-1).updated,digest("new"));
});

isolated("a process exit after file publication is recoverable without replaying the producer",async ()=>{
  const program = [
    'import fs from "node:fs/promises"; import {syncBuiltinESMExports} from "node:module";',
    'import {trackAlignedEdit} from "./server/cleaning.mjs";',
    'import {replaceAligned} from "./server/cleaning.mjs";',
    'const target = process.argv[1];',
    'const replace=async(...args)=>{await replaceAligned(...args);process.exit(91)};',
    'await trackAlignedEdit("src",target,"annotation",async stage=>{',
    'await fs.writeFile(stage,"new",{flag:"wx"});return {preparedSha256:process.argv[2]};},undefined,{replace});',
  ].join("\n");
  const child = spawnSync(process.execPath,["--input-type=module","-e",program,target,digest("new")],
    {cwd:PATHS.webuiRoot,encoding:"utf8",timeout:15000,windowsHide:true});
  assert.equal(child.status,91,child.stderr);
  const [row] = await listPendingEdits();
  assert.equal(row.status,"applied");
  const identity = await fs.stat(target,{bigint:true});
  await confirm(row);
  assert.equal((await fs.stat(target,{bigint:true})).ino,identity.ino);
  assert.equal((await cleaningLog("src")).at(-1).updated,digest("new"));
});

isolated("failure before publish and failure after receipt have distinct idempotent recovery",async ()=>{
  const prior = (await cleaningLog("src")).length;
  await assert.rejects(edit(stage,{replace:noSpace}),pending);
  let [row] = await listPendingEdits();
  assert.equal(row.status,"original");
  await confirm(row);
  assert.equal((await cleaningLog("src")).length,prior);
  await assert.rejects(inject("unlink",a=>a===path.join(PATHS.runtimeRoot,intent),noSpace,()=>edit()),pending);
  [row] = await listPendingEdits();
  assert.equal(row.status,"recorded");
  await confirm(row);
  assert.equal((await cleaningLog("src")).length,prior+1);
});

isolated("an external replacement before recording is never certified or overwritten by reconciliation",async ()=>{
  await assert.rejects(edit(stage,{replace:async(...args)=>{
    await replaceAligned(...args);
    await fs.writeFile(target,"third-party");
  }}),pending);
  const [row] = await listPendingEdits();
  assert.equal(row.status,"conflict");
  await assert.rejects(confirm({...row,status:"applied"}),pending);
  await assert.rejects(inject("unlink",a=>a===path.join(PATHS.runtimeRoot,intent),noSpace,()=>confirm(row)),{code:"ENOSPC"});
  const count = (await cleaningLog("src")).length;
  const [recorded] = await listPendingEdits();
  assert.equal(recorded.status,"recorded");
  await confirm(recorded);
  assert.equal((await cleaningLog("src")).length,count);
  assert.equal(await fs.readFile(target,"utf8"),"third-party");
  const receipt = (await cleaningLog("src")).at(-1);
  assert.equal(receipt.verified,false);
  assert.equal(receipt.updated,digest("new"));
});

if (process.platform==="win32") isolated("the real Windows swap retains an unexpected last-moment replacement",async t=>{
  await assert.rejects(edit(stage,{replace:async(...args)=>{
    await fs.writeFile(target+".incoming","third-party",{flag:"wx"});
    await fs.rename(target+".incoming",target);
    await replaceAligned(...args);
  }}),pending);
  const [row]=await listPendingEdits();
  assert.equal(row.status,"conflict");
  const backup=path.join(PATHS.workspaceRoot,row.retained);
  t.after(()=>fs.unlink(backup));
  assert.equal(await fs.readFile(backup,"utf8"),"third-party");
  await confirm(row);
  assert.equal(await fs.readFile(backup,"utf8"),"third-party");
  assert.equal((await cleaningLog("src")).at(-1).verified,false);
});

isolated("an unrelated change during review invalidates the earlier decision",async t=>{
  await assert.rejects(failPublish(log,()=>edit()),pending);
  const [row] = await listPendingEdits();
  assert.equal(row.status,"applied");
  const other = path.join(directory,"unrelated.jpg");
  await fs.writeFile(other,"added",{flag:"wx"});
  t.after(()=>fs.unlink(other));
  await assert.rejects(confirm(row),pending);
  assert.equal((await listPendingEdits())[0].status,"conflict");
});

isolated("bulk identity snapshot matches the existing version and detects a same-size replacement",async t=>{
  const reader = new ThumbnailReader();
  const other = path.join(directory,"测试😀],[.JPG");
  await fs.writeFile(other,"xxx",{flag:"wx"});
  t.after(async ()=>{await reader.close(); await fs.unlink(other);});
  const time = 1700000000;
  await fs.utimes(other,time,time);
  const names = (await fs.readdir(directory)).filter(name=>/\.(png|jpe?g|tiff?)$/i.test(name)).sort();
  const before = await directFileStats(directory,null,{selectedNames:names,versions:true});
  const snapshot = (await reader.read({side:"src",editSnapshot:"journal.jpg"})).snapshot;
  if (process.platform === "win32") {
    assert.equal(snapshot?.version,before.version);
    assert.equal(snapshot?.count,names.length);
  }
  const {cleaning} = await edit(async file=>{
    await fs.writeFile(other+".swap","yyy",{flag:"wx"});
    await fs.utimes(other+".swap",time,time);
    await fs.rename(other+".swap",other);
    return stage(file);
  },{reader});
  assert.equal(cleaning.verified,false);
});

isolated("a busy shared reader cannot downgrade the identity algorithm between snapshots",async t=>{
  const worker = new ThumbnailReader();
  t.after(()=>worker.close());
  let reads = 0;
  const reader = {read:async page=>++reads === 2 ? null : worker.read(page)};
  const {cleaning} = await edit(stage,{reader});
  assert.equal(cleaning.verified,true);
  if (process.platform === "win32") assert.equal(reads,3);
});

isolated("long legacy history rolls over without losing earlier receipts",async t=>{
  const rows = Array.from({length:128},()=>({id:randomUUID()}));
  rows[0].token = randomUUID();
  await saveState(log,rows);
  const {cleaning} = await edit();
  const data = await readState(log);
  assert.equal(data.rows.length,1);
  assert.equal(data.pages.length,1);
  assert.ok(await hasEditToken("src",rows[0].token));
  assert.ok(!await hasEditToken("src",randomUUID()));
  t.after(async()=>fs.unlink(await stateFile("cleaning-src-page-"+data.pages[0]+".json")));
  assert.deepEqual(await cleaningLog("src"),[...rows,JSON.parse(JSON.stringify(cleaning))]);
});
