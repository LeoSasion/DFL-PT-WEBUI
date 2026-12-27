import test from "node:test";
import assert from "node:assert/strict";
import path from "node:path";
import os from "node:os";
import { fileURLToPath, pathToFileURL } from "node:url";
import { cp, mkdir, mkdtemp, readFile, readdir, realpath, rename, rm, symlink, writeFile } from "node:fs/promises";
import { execFile } from "node:child_process";
import { once } from "node:events";
import { promisify } from "node:util";

const webui = fileURLToPath(new URL("../", import.meta.url));
const backend = path.resolve(webui, "../_internal/DeepFaceLab");
const python = path.resolve(webui, "../.venv/Scripts/python.exe");
const projectId = "default";
const command = promisify(execFile);
const fixture = async t => {
  // Import only the copy. Even importing the installed paths module would
  // inspect the user's active project before tests get to create fixtures.
  const root = await realpath(await mkdtemp(path.join(os.tmpdir(), "media-recovery-")));
  t.after(() => rm(root, { recursive:true, force:true, maxRetries:3 }));
  const server = path.join(root, "webui/server");
  await cp(path.join(webui,"server"), server, { recursive:true });
  await cp(path.join(webui,"shared"), path.join(root,"webui/shared"), { recursive:true });
  const paths = path.join(server, "paths.mjs");
  const source = (await readFile(paths, "utf8"))
    .replace('path.join(internalRoot, "DeepFaceLab")', JSON.stringify(backend))
    .replace('path.join(repositoryRoot, ".venv", "Scripts", "python.exe")', JSON.stringify(python));
  await writeFile(paths, source);
  const ws = path.join(root, "workspace");
  const aligned = path.join(ws, "data_src/aligned");
  await mkdir(aligned, { recursive:true });
  const api = await import(pathToFileURL(path.join(server, "media-recovery.mjs")));
  const { PATHS } = await import(pathToFileURL(paths));
  assert.equal(PATHS.workspaceRoot, ws);
  assert.equal(PATHS.python, python);
  assert.equal(PATHS.dflRoot, backend);
  async function batch(dir, operation = "extract_overwrite", onlyNew = false) {
    await mkdir(dir, { recursive:true });
    const code = "import sys\nsys.path.insert(0,sys.argv[1])\n" +
      "from core.faceset_transaction import execute_plan\nfrom pathlib import Path\n" +
      "folder=Path(sys.argv[2]); new=folder.parent/'stage.bin'; new.write_bytes(b'new')\n" +
      "changes=[]\nif sys.argv[4]=='0':\n (folder/'old.jpg').write_bytes(b'old')\n changes=[dict(source='old.jpg', target='old.jpg',payload=b'changed')]\n" +
      "print(execute_plan(folder,changes,operation=sys.argv[3], additions={'new.jpg':new},group_id='a'*32)['receipt_path'])";
    const { stdout } = await command(python, ["-I","-B","-c",code,backend,dir,operation,onlyNew?"1":"0"], { cwd:root, env:{ ...process.env, PYTHONIOENCODING:"utf-8" } });
    return stdout.trim();
  }
  const run = (code, dir=aligned) => command(python, ["-I","-B","-c",
    "import sys,os\nfrom pathlib import Path\nsys.path.insert(0,sys.argv[1])\n" +
    "from core import faceset_transaction as tx\nfolder=Path(sys.argv[2])\n" + code,
    backend,dir], { cwd:root, env:{ ...process.env, PYTHONIOENCODING:"utf-8" } });
  const module = name => import(pathToFileURL(path.join(server, name + ".mjs")));
  return { api, ws, aligned, batch, root, run, module };
};

const choice = (row, withdrawAdded=false) => ({ projectId, key:row.key, withdrawAdded });
const apply = (api, row, preview, withdraw=false) => api.applyMediaRecovery({
  ...choice(row, withdraw), confirm:true, revision:preview.revision,
});

test("overlapping newer sort blocks an earlier replacement in both CLI and WebUI, independent edits stay recoverable", async t => {
  const { api, aligned, run } = await fixture(t);
  await run(`(folder/'frame.jpg').write_bytes(b'original')
tx.execute_plan(folder,[dict(source='frame.jpg',target='frame.jpg',payload=b'edited')],operation='xseg_apply')`);
  const [a] = (await api.listMediaRecovery(projectId)).rows;
  const stale = await api.previewMediaRecovery(choice(a));
  await run(`tx.execute_plan(folder,[dict(source='frame.jpg',target='00000.jpg')],operation='sort')
(folder/'other.jpg').write_bytes(b'other')
tx.execute_plan(folder,[dict(source='other.jpg',target='other.jpg',payload=b'unrelated')],operation='metadata-restore')`);
  const {rows} = await api.listMediaRecovery(projectId);
  const b = rows.find(item=>item.operation === "sort");
  const preview = await api.previewMediaRecovery(choice(a));
  assert.deepEqual(preview.dependencies,[{id:b.id,count:1,files:["frame.jpg"]}]);
  assert.equal(preview.affectedCount,1);
  await assert.rejects(apply(api,a,stale),{code:"MEDIA_RECOVERY_CONFLICT"});
  await assert.rejects(run(`tx.recover_transaction(folder.parent/'aligned_history'/'${a.id}'/'receipt.json')`),/Restore later batch first/);
  assert.deepEqual((await readdir(aligned)).sort(), ["00000.jpg","other.jpg"]);
  await apply(api,b,await api.previewMediaRecovery(choice(b)));
  assert.deepEqual((await api.previewMediaRecovery(choice(a))).conflicts,[]);
  await apply(api,a,await api.previewMediaRecovery(choice(a)));
  assert.equal(await readFile(path.join(aligned,"frame.jpg"),"utf8"),"original");
  assert.equal(await readFile(path.join(aligned,"other.jpg"),"utf8"),"unrelated");
});

test("Windows and CLI share a side lease, reject either pending intent and release on process exit", async t => {
  const { run, module, ws, aligned } = await fixture(t);
  const { withAlignedMutation } = await module("media-mutation");
  const replace = "tx.execute_plan(folder,[dict(source='a.jpg',target='a.jpg',payload=b'new')],operation='xseg_apply')";
  const dst = path.join(ws,"data_dst/aligned");
  await mkdir(dst,{recursive:true});
  for (const dir of [aligned,dst]) await writeFile(path.join(dir,"a.jpg"),"original");
  await withAlignedMutation("src",async () => {
    await assert.rejects(run(replace), /Mutation lock busy/);
    await run(replace,dst);
  });
  assert.equal(await readFile(path.join(dst,"a.jpg"),"utf8"),"new");
  const holder = execFile(python,["-I","-B","-c",`import os,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from core import faceset_transaction as tx
with tx._mutation_guard(Path(sys.argv[2])):
    print('holding',flush=True)
    sys.stdin.readline()
    os._exit(42)`,backend,aligned]);
  const exit = once(holder,"exit");
  try {
    const [ready] = await Promise.race([once(holder.stdout,"data"),exit]);
    assert.equal(String(ready).trim(),"holding");
    await assert.rejects(withAlignedMutation("src",()=>assert.fail()),{code:"MEDIA_MUTATION_BUSY"});
    await withAlignedMutation("dst",()=>true);
  } finally { holder.stdin.end(); }
  assert.equal((await exit)[0],42);
  await withAlignedMutation("src",()=>true);
  for (const kind of ["edit","restore"]) {
    const intent = path.join(ws,".webui",kind + "-intent-src.json");
    await writeFile(intent,"{}");
    await assert.rejects(run(replace), /requires verification/);
    await assert.rejects(withAlignedMutation("src",()=>assert.fail(),{resolve:kind === "edit" ? "restore" : "edit"}),
      {code:kind.toUpperCase() + "_PENDING"});
    await withAlignedMutation("src",()=>true,{resolve:kind});
    await rm(intent);
  }
  assert.equal(await readFile(path.join(aligned,"a.jpg"),"utf8"),"original");
  assert.deepEqual(await readdir(aligned),["a.jpg"]);
});

test("a partial CLI publication blocks annotation, quarantine and role replacement until recovery", async t => {
  const { api, run, module, ws, aligned } = await fixture(t);
  await assert.rejects(run(`for name in ('a.jpg','b.jpg'):
    (folder/name).write_bytes(b'original')
def stop():
    if (folder/'a.jpg').exists() and (folder/'a.jpg').read_bytes()==b'published':
        os._exit(23)
tx.execute_plan(folder,[dict(source=n,target=n,payload=b'published') for n in ('a.jpg','b.jpg')],
                operation='xseg_apply',cancel_check=stop)`), {code:23});
  const { trackAlignedEdit } = await module("cleaning");
  const { quarantineAlignedImages } = await module("asset-manager");
  const { assignRole } = await module("role-assignment-manager");
  const busy = {code:"MEDIA_MUTATION_BUSY",status:409};
  const file = path.join(aligned,"a.jpg");
  await assert.rejects(trackAlignedEdit("src",file,"annotation",()=>assert.fail("must not stage")),busy);
  await assert.rejects(quarantineAlignedImages("src",["a.jpg"]),busy);
  for (const [source,targetSide] of [["src","src"],["src","dst"],["dst","src"]]) {
    await assert.rejects(assignRole(source,{targetSide,names:["a.jpg"],name:"fixture"}),busy);
  }
  assert.equal(await readFile(file,"utf8"),"published");
  assert.deepEqual((await readdir(aligned)).sort(),[".faceset-transaction.lock","a.jpg"]);
  const [row] = (await api.listPendingMediaRecovery()).rows;
  const preview = await api.previewMediaRecovery(choice(row));
  assert.deepEqual(preview.conflicts,[]);
  await apply(api,row,preview);
  for (const name of ["a.jpg","b.jpg"]) assert.equal(await readFile(path.join(aligned,name),"utf8"),"original");
  assert.deepEqual((await readdir(aligned)).sort(),["a.jpg","b.jpg"]);
  assert.ok(!(await readdir(ws)).includes("data_dst"));
});

test("even an exit immediately after claiming the directory leaves a resolvable receipt", async t => {
  const { api, run, aligned } = await fixture(t);
  await assert.rejects(run(`(folder/'a.jpg').write_bytes(b'original')
real = tx._claim_lock
def crash(*args):
    real(*args)
    os._exit(43)
tx._claim_lock = crash
tx.execute_plan(folder,[dict(source='a.jpg',target='a.jpg',payload=b'new')],operation='xseg_apply')`), {code:43});
  const { rows, issues } = await api.listPendingMediaRecovery();
  assert.deepEqual(issues,[]);
  assert.equal(rows.length,1);
  assert.equal(rows[0].state,"preparing");
  assert.equal(rows[0].id, await readFile(path.join(aligned,".faceset-transaction.lock"),"ascii"));
  const preview = await api.previewMediaRecovery(choice(rows[0]));
  assert.equal(preview.affectedCount,0);
  await apply(api,rows[0],preview);
  assert.deepEqual(await readdir(aligned),["a.jpg"]);
  assert.equal(await readFile(path.join(aligned,"a.jpg"),"utf8"),"original");
});

test("managed history covers frames, aligned, debug, labels, person, sort and separates projects and links", async t => {
  const { api, ws, aligned, batch, root } = await fixture(t);
  const dirs = [aligned, aligned + "_debug", aligned + "_xseg", path.join(ws, "data_dst"), path.join(aligned, "人物")];
  for (const dir of dirs) await batch(dir);
  const dst = path.join(ws, "data_dst/aligned");
  await batch(dst, "sort");
  const outside = path.join(root, "other");
  await batch(outside);
  await symlink(outside + "_history", dst + "_debug_history", "junction");
  const { rows, issues } = await api.listMediaRecovery(projectId);
  assert.equal(rows.length, 6);
  assert.equal(new Set(rows.map(row => row.key)).size, 6);
  assert.ok(rows.every(row => row.originalCount === 1 && row.addedCount === 1 && row.group === "a".repeat(32)));
  assert.deepEqual(issues, ["data_dst/aligned_debug_history"]);
  assert.ok(!JSON.stringify(rows).includes(root));
  await assert.rejects(api.listMediaRecovery("another"), { code:"MEDIA_RECOVERY_PROJECT" });
  await assert.rejects(api.previewMediaRecovery({ projectId, key:"../../outside", withdrawAdded:false }));
});

test("a redirected receipt directory after preview never reaches apply", async t => {
  const { api, aligned, batch, root } = await fixture(t);
  const receipt = await batch(aligned);
  const [row] = (await api.listMediaRecovery(projectId)).rows;
  const reviewed = await api.previewMediaRecovery(choice(row));
  const relocated = path.join(root, "moved");
  await rename(path.dirname(receipt), relocated);
  await symlink(relocated, path.dirname(receipt), "junction");
  await assert.rejects(apply(api,row,reviewed));
  assert.equal(await readFile(path.join(aligned,"old.jpg"),"utf8"), "changed");
  const inventory = await api.listMediaRecovery(projectId);
  assert.equal(inventory.rows.length, 0);
  assert.equal(inventory.issues.length, 1);
});

test("real Python preview binds content, withdrawal and project and rejects changes after preview", async t => {
  const { api, aligned, batch } = await fixture(t);
  const receipt = await batch(aligned);
  const [row] = (await api.listMediaRecovery(projectId)).rows;
  const before = await readFile(receipt, "utf8");
  const preview = await api.previewMediaRecovery(choice(row));
  assert.equal(await readFile(receipt, "utf8"), before);
  assert.deepEqual(preview.conflicts, []);
  await assert.rejects(api.applyMediaRecovery({ ...choice(row), revision:preview.revision }));
  await assert.rejects(apply(api, row, preview, true));
  await writeFile(receipt, before + " ");
  await assert.rejects(apply(api, row, preview));
  await writeFile(receipt, before);
  await writeFile(path.join(aligned,"old.jpg"), "external");
  await assert.rejects(apply(api, row, preview));
  assert.ok((await api.previewMediaRecovery(choice(row))).conflicts.length);
  await writeFile(path.join(aligned,"old.jpg"), "changed");
  const success = await apply(api, row, preview);
  assert.equal(success.restored, true);
  assert.equal(await readFile(path.join(aligned,"old.jpg"),"utf8"), "old");
  assert.equal(await readFile(path.join(aligned,"new.jpg"),"utf8"), "new");
  assert.equal((await api.previewMediaRecovery(choice(row))).completed, true);
  await assert.rejects(apply(api, row, preview));
});

test("additions require explicit choice and a verified retained copy", async t => {
  const { api, aligned, batch } = await fixture(t);
  const receipt = await batch(aligned,"extract_overwrite",true);
  const [row] = (await api.listMediaRecovery(projectId)).rows;
  await assert.rejects(apply(api,row,await api.previewMediaRecovery(choice(row))));
  const reviewed = await api.previewMediaRecovery(choice(row,true));
  await writeFile(path.join(aligned,"new.jpg"),"edit");
  await assert.rejects(apply(api,row,reviewed,true));
  await writeFile(path.join(aligned,"new.jpg"),"new");
  await apply(api,row,reviewed,true);
  assert.deepEqual(await readdir(aligned), []);
  assert.equal(await readFile(path.join(path.dirname(receipt),"withdrawn/000000.bin"),"utf8"),"new");
});

test("resuming recovery cannot reduce or expand its confirmed scope, including legacy receipts", async t => {
  const { api, aligned, batch } = await fixture(t);
  for (const withdraw of [true, false]) {
    const folder = withdraw ? aligned : aligned + "_debug";
    const receipt = await batch(folder);
    const record = JSON.parse(await readFile(receipt, "utf8"));
    assert.deepEqual((await api.listPendingMediaRecovery()).rows, []);
    const lock = path.join(folder, ".faceset-transaction.lock");
    await writeFile(lock, record.id);
    assert.equal((await api.listPendingMediaRecovery()).rows[0].lockPending, true);
    // owner_pid was the real, now exited child which produced these files.
    await writeFile(receipt, JSON.stringify({ ...record, state:withdraw ? "committed" : "recovering",
      recovery_pid:record.owner_pid, recovery_identity:record.owner_identity, withdraw_added:withdraw }));
    const { rows, issues } = await api.listPendingMediaRecovery(projectId);
    assert.deepEqual(issues, []);
    assert.equal(rows.length, 1);
    const [row] = rows;
    assert.equal(row.state, "recovering");
    const preview = await api.previewMediaRecovery(choice(row, !withdraw));
    assert.ok(preview.scopeLocked);
    assert.equal(preview.withdrawAdded, withdraw);
    await assert.rejects(apply(api, row, preview, !withdraw));
    assert.equal((await apply(api, row, preview, withdraw)).withdrawn, withdraw);
    assert.equal((await readdir(folder)).includes("new.jpg"), !withdraw);
    assert.deepEqual((await api.listPendingMediaRecovery()).rows, []);
  }
  await assert.rejects(api.listPendingMediaRecovery("another"), { code:"MEDIA_RECOVERY_PROJECT" });
  await writeFile(path.join(aligned, ".faceset-transaction.lock"), "faceset-" + "0".repeat(32));
  assert.deepEqual((await api.listPendingMediaRecovery()).issues, ["data_src/aligned/.faceset-transaction.lock"]);
});

test("alignment snapshot preserves the current version, refuses conflicts and supports undo", async t => {
  const { api, aligned, ws } = await fixture(t);
  const backup = path.join(ws, ".webui/alignment-backups/src/20260101101010-123456789a");
  await mkdir(backup, { recursive:true });
  const target = path.join(aligned, "图.jpg");
  await writeFile(target, "current");
  await writeFile(path.join(backup, "图.jpg"), "before");
  const [row] = (await api.listMediaRecovery(projectId)).rows;
  const reviewed = await api.previewMediaRecovery(choice(row));
  await writeFile(target, "edit");
  await assert.rejects(apply(api,row,reviewed));
  assert.equal(await readFile(target,"utf8"),"edit");
  const result = await apply(api,row,await api.previewMediaRecovery(choice(row)));
  assert.equal(await readFile(target,"utf8"),"before");
  const undo = (await api.listMediaRecovery(projectId)).rows.find(item => item.id === result.undoToken);
  assert.ok(undo.undo);
  await apply(api,undo,await api.previewMediaRecovery(choice(undo)));
  assert.equal(await readFile(target,"utf8"),"edit");
});
