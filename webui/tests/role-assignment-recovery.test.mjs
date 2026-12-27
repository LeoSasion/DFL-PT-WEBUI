import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import childProcess, { spawnSync } from "node:child_process";
import { promisify } from "node:util";
import test from "node:test";
import fs from "node:fs";
import * as promises from "node:fs/promises";
import { syncBuiltinESMExports } from "node:module";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const originalFs = { ...promises };
const serverRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../server");
const injectedError = code => Object.assign(new Error(`Injected ${code}`), { code });

// Each test loads the production managers from a tiny, private repository. These
// tests never resolve PATHS against the user's project and require no Python/video decoding.
async function fixture(run) {
  const root = await originalFs.mkdtemp(path.join(os.tmpdir(), "dfl-role-recovery-"));
  const workspace = path.join(root, "workspace");
  const runtime = path.join(workspace, ".webui");
  const server = path.join(root, "webui", "server");
  const restores = [];
  try {
    await originalFs.mkdir(server, { recursive:true });
    await originalFs.cp(path.resolve(serverRoot, "../shared"), path.resolve(server, "../shared"), { recursive: true });
    await originalFs.cp(serverRoot, server, { recursive:true,
      filter: file => file === serverRoot || file.endsWith(".mjs") });
    await originalFs.mkdir(runtime, { recursive:true });
    for (const side of ["src", "dst"]) {
      await originalFs.mkdir(path.join(workspace, `data_${side}`, "aligned"), { recursive:true });
      await originalFs.writeFile(path.join(workspace, `data_${side}`, "aligned", "one.jpg"), `${side}-face-one`);
      await originalFs.writeFile(path.join(workspace, `data_${side}`, "aligned", "two.jpg"), `${side}-face-two`);
      await originalFs.writeFile(path.join(workspace, `data_${side}`, "frame.jpg"), `${side}-frame`);
      await originalFs.writeFile(path.join(workspace, `data_${side}.mp4`), `${side}-video`);
    }
    await originalFs.writeFile(path.join(workspace, "result.mp4"), "original-result");
    await originalFs.writeFile(path.join(workspace, "result_mask.mp4"), "original-mask");
    const manager = await import(pathToFileURL(path.join(server, "role-assignment-manager.mjs")));
    const assets = await import(pathToFileURL(path.join(server, "asset-manager.mjs")));
    const source = await assets.roleDatasetSnapshot("src");
    const options = { targetSide:"dst", names:["one.jpg"], fingerprint:source.fingerprint, name:"访谈嘉宾" };
    function fault(method, replacement) {
      const previous = fs.promises[method];
      fs.promises[method] = (...args) => replacement(previous, ...args);
      syncBuiltinESMExports();
      const restore = () => { fs.promises[method] = previous; syncBuiltinESMExports(); };
      restores.push(restore);
      return restore;
    }
    await run({ root, workspace, runtime, manager, assets, source, options, fault });
  } finally {
    for (const restore of restores.reverse()) restore();
    // The absolute deletion target is a unique direct child of the system temp directory.
    assert.equal(path.dirname(path.resolve(root)).toLowerCase(), path.resolve(os.tmpdir()).toLowerCase());
    assert.match(path.basename(root), /^dfl-role-recovery-/);
    await originalFs.rm(root, { recursive:true, force:true, maxRetries:3, retryDelay:100 });
  }
}

async function restore(manager,token) {
  return manager.restoreRoleAssignment(token,await manager.previewRoleRestore(token));
}

async function tree(directory) {
  const result = {};
  for (const entry of await originalFs.readdir(directory, { withFileTypes:true })) {
    const target = path.join(directory, entry.name);
    result[entry.name] = entry.isDirectory() ? await tree(target) : await originalFs.readFile(target, "utf8");
  }
  return result;
}

async function loadWorkspace(root) {
  await originalFs.mkdir(path.join(root,"release"));
  for (const name of ["version.mjs","version.json"]) {
    await originalFs.copyFile(path.resolve(serverRoot,"../../release",name),path.join(root,"release",name));
  }
  return import(pathToFileURL(path.join(root,"webui","server","workspace-manager.mjs")));
}

test("workspace readers share one probe per video revision, skip passive probes during edits and retry failed probes", () =>
  fixture(async ({workspace,root,fault}) => {
    const {suspendViews} = await import(pathToFileURL(path.join(root,"webui","server","view-cache.mjs")));
    const original = childProcess.execFile;
    const video = path.join(workspace,"data_dst.mp4");
    let calls=0;
    const first = Promise.withResolvers();
    const release = Promise.withResolvers();
    const probe = () => { throw new Error("Expected promisified FFprobe"); };
    probe[promisify.custom] = async (file,args) => {
      assert.equal(path.basename(file),"ffprobe.exe");
      assert.equal(args.at(-1),video);
      calls++;
      if (calls === 1) { first.resolve(); await release.promise; }
      if (calls === 2) throw injectedError("EBUSY");
      return {stdout:JSON.stringify({streams:[{codec_type:"video",width:1920,height:1080}],format:{duration:"7"}})};
    };
    childProcess.execFile = probe;
    syncBuiltinESMExports();
    try {
      const {findMaterial,resolveWorkspaceMaterial} = await loadWorkspace(root);
      assert.equal(await resolveWorkspaceMaterial("dst"),video);
      const resume = suspendViews();
      try { assert.equal((await findMaterial("dst",{passive:true})).width,undefined); }
      finally { resume(); }
      assert.equal(calls,0);
      // Hold FFprobe until every tab has fetched file info. Returning early
      // would only test the resolved cache, not in-flight deduplication.
      let stats=0;
      const allRead = Promise.withResolvers();
      fault("lstat",async (stat,file,opts) => {
        const info = await stat(file,opts);
        if (file===video && ++stats===13) setImmediate(allRead.resolve);
        return info;
      });
      const pending = findMaterial("dst");
      await first.promise;
      const other = Array.from({length:12},()=>findMaterial("dst",{passive:true}));
      await allRead.promise;
      release.resolve();
      const rows = await Promise.all([pending,...other]);
      assert.equal(calls,1);
      assert.ok(rows.every(row=>row.width===1920 && row.durationSeconds===7));
      await originalFs.writeFile(video,"updated-video");
      const failed = await findMaterial("dst");
      assert.notEqual(failed.revision,rows[0].revision);
      assert.equal(failed.width,undefined);
      assert.equal((await findMaterial("dst")).width,1920);
      assert.equal(calls,3);
    } finally {
      release.resolve();
      childProcess.execFile = original;
      syncBuiltinESMExports();
    }
  }));

test("workspace reads across a role swap return a coherent snapshot and still surface unrelated failures", () =>
  fixture(async ({root,workspace,manager,options,fault}) => {
    const {inspectWorkspace} = await loadWorkspace(root);
    const {assignmentToken} = await manager.assignRole("src",options);
    const early = Promise.withResolvers();
    const moving = Promise.withResolvers();
    const resume = Promise.withResolvers();
    let reads=0;
    const crossing = manager.readStableRoleView(async () => {
      if (reads++ === 0) {
        early.resolve();
        await moving.promise;
        throw injectedError("ENOENT");
      }
      return inspectWorkspace();
    });
    await early.promise;
    fault("rename",async (rename,from,to) => {
      await rename(from,to);
      if (from === path.join(workspace,"data_dst")) {
        moving.resolve();
        await resume.promise;
      }
    });
    const applying = restore(manager,assignmentToken);
    await Promise.race([moving.promise, applying.then(()=>assert.fail("Missing swap"))]);
    const inside = inspectWorkspace();
    resume.resolve();
    const [,a,b] = await Promise.all([applying,inside,crossing]);
    assert.equal(reads,2);
    for (const row of [a,b]) {
      assert.equal(row.datasets.dstFaces.count,2);
      assert.equal(row.materials.dst.name,"data_dst.mp4");
      assert.equal(row.roles.dst,null);
    }
    await assert.rejects(manager.readStableRoleView(async()=>{throw injectedError("EACCES");}),{code:"EACCES"});
  }));

test("briefly busy video stays in one restore transaction and produces one undo record", () =>
  fixture(async ({workspace,manager,options,fault}) => {
    const {assignmentToken} = await manager.assignRole("src",options);
    const video = path.join(workspace,"data_dst.mp4");
    let attempts=0;
    fault("rename", (rename,from,to) => {
      if (from === video && ++attempts <= 2) throw injectedError("EBUSY");
      return rename(from,to);
    });
    const result = await restore(manager,assignmentToken);
    assert.equal(attempts,3);
    assert.equal(await originalFs.readFile(video,"utf8"),"dst-video");
    const receipt = await restore(manager,assignmentToken);
    assert.ok(receipt.alreadyRestored);
    assert.equal(receipt.undoToken,result.undoToken);
    assert.equal(attempts,3);
  }));

test("persistent video use returns a conflict only after rollback and permits a fresh preview", () =>
  fixture(async ({workspace,runtime,manager,options,fault}) => {
    const {assignmentToken} = await manager.assignRole("src",options);
    const video = path.join(workspace,"data_dst.mp4");
    const archive = path.join(runtime,"role-assignments",assignmentToken,"previous");
    const before = await tree(archive);
    let attempts=0;
    const release = fault("rename", (rename,from,to) => {
      if (from === video) { attempts++; throw injectedError("EBUSY"); }
      return rename(from,to);
    });
    await assert.rejects(restore(manager,assignmentToken),{code:"ROLE_MEDIA_BUSY",status:409});
    assert.equal(attempts,6);
    assert.equal(await originalFs.readFile(video,"utf8"),"src-video");
    assert.equal(await originalFs.readFile(path.join(workspace,"data_dst","aligned","one.jpg"),"utf8"),"src-face-one");
    assert.deepEqual(await tree(archive),before);
    release();
    assert.ok((await restore(manager,assignmentToken)).undoToken);
    assert.equal(await originalFs.readFile(video,"utf8"),"dst-video");
  }));

for (const endpoint of ["source","destination"]) {
  test(`a changed ${endpoint} during a busy rename is preserved and requires review`, () =>
    fixture(async ({workspace,manager,options,fault}) => {
      const {assignmentToken} = await manager.assignRole("src",options);
      const video = path.join(workspace,"data_dst.mp4");
      let changed, attempts=0;
      fault("rename", async (rename,from,to) => {
        if (from !== video) return rename(from,to);
        attempts++;
        changed = endpoint === "source" ? from : to;
        await originalFs.writeFile(changed,"externally changed",{flag:endpoint === "source" ? "w" : "wx"});
        throw injectedError("EBUSY");
      });
      await assert.rejects(restore(manager,assignmentToken),error =>
        error.code==="ROLE_RECOVERY_REQUIRED" && error.details.originalCode==="ROLE_RESTORE_CONFLICT");
      assert.equal(attempts,1);
      assert.equal(await originalFs.readFile(changed,"utf8"),"externally changed");
      if (endpoint === "destination") assert.equal(await originalFs.readFile(video,"utf8"),"src-video");
    }));
}

test("cross-side assignment and undo honor pending writes and nested batch locks", () =>
  fixture(async ({ workspace,runtime,manager,options }) => {
    const pending = path.join(runtime,"restore-intent-dst.json");
    await originalFs.writeFile(pending,"{}");
    await assert.rejects(manager.assignRole("src",options),{code:"RESTORE_PENDING"});
    await originalFs.unlink(pending);
    const assigned = await manager.assignRole("src",options);
    const person = path.join(workspace,"data_dst","aligned","person");
    await originalFs.mkdir(person);
    const lock = path.join(person,".faceset-transaction.lock");
    await originalFs.writeFile(lock,"faceset-" + "1".repeat(32));
    await assert.rejects(manager.restoreRoleAssignment(assigned.assignmentToken),{code:"MEDIA_MUTATION_BUSY"});
    await originalFs.unlink(lock);
    await originalFs.writeFile(pending,"{}");
    await assert.rejects(manager.restoreRoleAssignment(assigned.assignmentToken),{code:"RESTORE_PENDING"});
    await originalFs.unlink(pending);
    await restore(manager,assigned.assignmentToken);
    assert.equal(await originalFs.readFile(path.join(workspace,"data_dst","aligned","one.jpg"),"utf8"),"dst-face-one");
  }));

test("role inventory batches preserve the exact legacy fingerprint and reviewed identities", () =>
  fixture(async ({ workspace, assets, fault }) => {
    const directory = path.join(workspace, "data_src", "aligned");
    for (let index = 0; index < 32; index++) {
      await originalFs.writeFile(path.join(directory, `访谈-${index}.JPG`), String(index));
    }
    const names = (await originalFs.readdir(directory)).sort((a, b) => a.localeCompare(b, "en"));
    const rows = await Promise.all(names.map(async name => {
      const info = await originalFs.lstat(path.join(directory, name), { bigint:true });
      return [name, String(info.size), String(info.mtimeNs), String(info.ctimeNs)];
    }));
    let active = 0, maximum = 0, directoryChecks = 0;
    fault("lstat", async (read, target, ...args) => {
      if (target === directory) directoryChecks++;
      if (path.dirname(target) !== directory) return read(target, ...args);
      maximum = Math.max(maximum, ++active);
      try { return await read(target, ...args); } finally { active--; }
    });
    const snapshot = await assets.roleDatasetSnapshot("src", { includeIdentities:true });
    assert.deepEqual(snapshot.names, names);
    assert.deepEqual([...snapshot.identities.keys()], names);
    assert.equal(snapshot.fingerprint, createHash("sha256").update(JSON.stringify(rows)).digest("hex"));
    assert.ok(maximum > 1 && maximum <= 16);
    assert.equal(directoryChecks, 2, "check the parent before and after the scan");
    await originalFs.writeFile(path.join(directory, "one.jpg"), "changed");
    assert.notEqual((await assets.roleDatasetSnapshot("src")).fingerprint, snapshot.fingerprint);
  }));

test("role inventory rejects an image added after enumeration and includes it on retry", () =>
  fixture(async ({ workspace, assets, source, fault }) => {
    const directory = path.join(workspace, "data_src", "aligned");
    // Keep the initial timestamp distinct even on filesystems with coarse clocks.
    await originalFs.utimes(directory, 1600000000, 1600000000);
    const restore = fault("readdir", async (read, target, ...args) => {
      const names = await read(target, ...args);
      if (target === directory) {
        await originalFs.writeFile(path.join(directory, "late.jpg"), "new-face", { flag:"wx" });
      }
      return names;
    });
    await assert.rejects(assets.roleDatasetSnapshot("src"), { code:"ROLE_DATASET_CHANGED" });
    restore();
    const refreshed = await assets.roleDatasetSnapshot("src");
    assert.deepEqual(refreshed.names, ["late.jpg", "one.jpg", "two.jpg"]);
    assert.notEqual(refreshed.fingerprint, source.fingerprint);
  }));

test("role inventory rejects a redirected file or a replaced aligned directory", () =>
  fixture(async ({ workspace, assets, fault }) => {
    const directory = path.join(workspace, "data_src", "aligned");
    const restore = fault("realpath", (read, target) =>
      target === path.join(directory, "one.jpg") ? path.join(workspace, "outside.jpg") : read(target));
    await assert.rejects(assets.roleDatasetSnapshot("src"), { code:"ALIGNED_PATH_UNSAFE" });
    restore();
    let checks = 0;
    fault("lstat", async (read, target, ...args) => {
      const info = await read(target, ...args);
      if (target === directory && ++checks === 2) info.ino += 1n;
      return info;
    });
    await assert.rejects(assets.roleDatasetSnapshot("src"), { code:"ROLE_DATASET_CHANGED" });
  }));
async function stages(runtime) {
  return (await originalFs.readdir(path.join(runtime, "role-assignments"))).filter(name => name.startsWith("stage-"));
}

test("same-side label failures do not silently leave a filtered dataset", async () => fixture(async ({ workspace, runtime, manager, assets, options, fault }) => {
  const before = await tree(path.join(workspace, "data_src"));
  const labels = path.join(runtime, "roles.json");
  await originalFs.writeFile(labels, "{}");
  fault("rename", (rename, from, to) => {
    if (to === labels) throw injectedError("EACCES");
    return rename(from, to);
  });
  await assert.rejects(manager.assignRole("src", { ...options, targetSide:"src" }), { code:"EACCES" });
  assert.deepEqual(await tree(path.join(workspace, "data_src")), before);
  assert.deepEqual(await manager.readRoleLabels(), {});
  assert.equal((await assets.roleDatasetSnapshot("src")).names.length, 2);
}));

test("unreadable role metadata is checked before same-side face moves", async () => fixture(async ({ workspace, runtime, manager, options }) => {
  const before = await tree(path.join(workspace, "data_src"));
  await originalFs.writeFile(path.join(runtime, "roles.json"), "{broken");
  await assert.rejects(manager.assignRole("src", { ...options, targetSide:"src" }), SyntaxError);
  assert.deepEqual(await tree(path.join(workspace, "data_src")), before);
}));

test("failed destination install rolls back frames, video, outputs and staged copies", async () => fixture(async ({ workspace, runtime, manager, assets, source, options, fault }) => {
  const before = await tree(path.join(workspace, "data_dst"));
  fault("rename", (rename, from, to) => {
    if (from.includes(`${path.sep}stage-`) && to === path.join(workspace, "data_dst.mp4")) throw injectedError("EACCES");
    return rename(from, to);
  });
  await assert.rejects(manager.assignRole("src", options), { code:"EACCES" });
  assert.deepEqual(await tree(path.join(workspace, "data_dst")), before);
  assert.equal(await originalFs.readFile(path.join(workspace, "data_dst.mp4"), "utf8"), "dst-video");
  assert.equal(await originalFs.readFile(path.join(workspace, "result.mp4"), "utf8"), "original-result");
  assert.equal(await originalFs.readFile(path.join(workspace, "result_mask.mp4"), "utf8"), "original-mask");
  assert.deepEqual(await assets.roleDatasetSnapshot("src"), source);
  assert.deepEqual(await stages(runtime), []);
  assert.deepEqual(await manager.listRoleAssignments(), []);
}));

test("rollback attempts remaining files after an error and retains recovery evidence", async () => fixture(async ({ workspace, runtime, manager, options, fault }) => {
  const reset = fault("rename", (rename, from, to) => {
    if (from.includes(`${path.sep}stage-`) && to === path.join(workspace, "data_dst.mp4")) throw injectedError("ENOSPC");
    if (from.includes(`${path.sep}previous${path.sep}`) && to === path.join(workspace, "result.mp4")) throw injectedError("EACCES");
    return rename(from, to);
  });
  let failure;
  await assert.rejects(manager.assignRole("src", options), error => {
    failure = error;
    return error.code === "ROLE_RECOVERY_REQUIRED" && error.details.originalCode === "ENOSPC";
  });
  assert.equal(await originalFs.readFile(path.join(workspace, "data_dst.mp4"), "utf8"), "dst-video");
  assert.equal(await originalFs.readFile(path.join(workspace, "data_dst", "aligned", "one.jpg"), "utf8"), "dst-face-one");
  assert.equal(await originalFs.readFile(path.join(workspace, "result_mask.mp4"), "utf8"), "original-mask");
  const recovery = path.join(runtime, "role-assignments", failure.details.token);
  assert.equal(await originalFs.readFile(path.join(recovery, "previous", "result.mp4"), "utf8"), "original-result");
  const manifest = JSON.parse(await originalFs.readFile(path.join(recovery, "manifest.json"), "utf8"));
  assert.equal(manifest.state, "recovery-required");
  assert.equal(manifest.failure.rollbackErrors.length, 1);
  assert.equal((await stages(runtime)).length, 1);
  reset();
  const restarted = await import(pathToFileURL(path.join(path.dirname(workspace), "webui/server/role-assignment-manager.mjs")) + "?restart");
  const [pending] = await restarted.listRoleAssignments();
  assert.equal(pending?.token, failure.details.token);
  assert.equal(pending.pending,true);
  assert.deepEqual(pending.previous,["result.mp4"]);
  assert.match(pending.restoreRevision,/^[a-f0-9]{64}$/);
  await assert.rejects(restarted.restoreRoleAssignment(pending.token),{code:"ROLE_RESTORE_CHANGED",status:409});
  await assert.rejects(restarted.restoreRoleAssignment(pending.token,{restoreRevision:"stale"}),{code:"ROLE_RESTORE_CHANGED",status:409});
  await assert.rejects(restarted.assignRole("src",options),{code:"ROLE_RECOVERY_REQUIRED"});
  await restarted.assignRole("src",{...options,targetSide:"src"});
  const target = path.join(workspace,"result.mp4");
  await originalFs.writeFile(target,"external");
  await assert.rejects(restarted.restoreRoleAssignment(pending.token),{code:"ROLE_RESTORE_CONFLICT"});
  assert.equal(await originalFs.readFile(target,"utf8"), "external");
  await originalFs.rename(target, target + ".external");
  assert.equal((await restarted.restoreRoleAssignment(pending.token,pending)).rolledBack,true);
  assert.equal(await originalFs.readFile(target,"utf8"),"original-result");
  assert.equal((await restore(restarted,pending.token)).alreadyRestored,true);
  assert.deepEqual(await restarted.listRoleAssignments(),[]);
}));

test("every assignment and undo move is recoverable before and after an abrupt exit", async () => {
  for (const undo of [false,true]) for (const boundary of ["before","after"]) for (let index=1; index<=6; index++) {
    await fixture(async ({root,workspace,manager,options})=>{
      const token = undo && (await manager.assignRole("src",options)).assignmentToken;
      const before = await tree(workspace);
      delete before[".webui"];
      const script = `
        import fs from "node:fs/promises";
        import path from "node:path";
        import { syncBuiltinESMExports } from "node:module";
        import { assignRole, restoreRoleAssignment, previewRoleRestore } from "./webui/server/role-assignment-manager.mjs";
        const rename = fs.rename;
        let moves = 0;
        fs.rename = async (from,to) => {
          const hit = [from,to].some(file=>path.dirname(file)===path.resolve("workspace")) && ++moves === ${index};
          if (hit && "${boundary}" === "before") process.exit(79);
          await rename(from,to);
          if (hit) process.exit(79);
        };
        syncBuiltinESMExports();
        if (${Boolean(undo)}) await restoreRoleAssignment(${JSON.stringify(token)},await previewRoleRestore(${JSON.stringify(token)}));
        else await assignRole("src",${JSON.stringify(options)});`;
      const child = spawnSync(process.execPath,["--input-type=module","-e",script],{cwd:root,encoding:"utf8",timeout:15000});
      assert.equal(child.status,79,child.stderr);
      const [pending] = await manager.listRoleAssignments();
      assert.ok(pending.pending && !pending.manual,JSON.stringify(pending));
      await restore(manager,pending.token);
      const after = await tree(workspace);
      delete after[".webui"];
      assert.deepEqual(after,before);
      assert.equal((await restore(manager,pending.token)).alreadyRestored,true);
      if (undo) assert.ok((await restore(manager,token)).undoToken);
    });
  }
});

test("a failed final journal commit rolls back the saved role label with the original dataset", async () => fixture(async ({ workspace, runtime, manager, assets, options, fault }) => {
  const previousLabel = { name:"原目标", count:2, fingerprint:(await assets.roleDatasetSnapshot("dst")).fingerprint };
  const labels = { src:{ name:"原来源" }, dst:previousLabel };
  await originalFs.writeFile(path.join(runtime, "roles.json"), JSON.stringify(labels));
  const before = await tree(path.join(workspace, "data_dst"));
  fault("writeFile", (write, target, content, ...args) => {
    if (path.basename(target).startsWith("manifest.json.") && typeof content === "string" && JSON.parse(content).state === "complete") {
      throw injectedError("ENOSPC");
    }
    return write(target, content, ...args);
  });
  await assert.rejects(manager.assignRole("src", options), { code:"ENOSPC" });
  assert.deepEqual(await tree(path.join(workspace, "data_dst")), before);
  assert.deepEqual(await manager.readRoleLabels(), labels);
  assert.equal((await manager.inspectRoleLabels()).dst.current, true);
  assert.deepEqual(await stages(runtime), []);
}));

test("insufficient copy space is rejected before copies or destination changes", async () => fixture(async ({ workspace, runtime, manager, options, fault }) => {
  const before = await tree(path.join(workspace, "data_dst"));
  let copies = 0;
  fault("statfs", () => ({ bavail:0n, bsize:4096n }));
  fault("copyFile", (copy, ...args) => { copies++; return copy(...args); });
  await assert.rejects(manager.assignRole("src", options), { code:"ROLE_SPACE_INSUFFICIENT" });
  assert.equal(copies, 0);
  assert.deepEqual(await tree(path.join(workspace, "data_dst")), before);
  assert.deepEqual(await stages(runtime), []);
}));

test("cleanup errors preserve the original copy failure", async () => fixture(async ({ workspace, manager, options, fault }) => {
  fault("copyFile", () => { throw injectedError("ENOSPC"); });
  fault("rm", (remove, target, options) => {
    if (path.basename(target).startsWith("stage-")) throw injectedError("EACCES");
    return remove(target, options);
  });
  await assert.rejects(manager.assignRole("src", options), error => error.code === "ENOSPC" && error.details.cleanupPending === true);
  assert.equal(await originalFs.readFile(path.join(workspace, "data_dst.mp4"), "utf8"), "dst-video");
}));

test("cleanup failure does not misreport a committed assignment as failed", async () => fixture(async ({ manager, options, fault }) => {
  const reset = fault("rm", (remove, target, options) => {
    if (path.basename(target).startsWith("stage-")) throw injectedError("EBUSY");
    return remove(target, options);
  });
  const assigned = await manager.assignRole("src", options);
  assert.equal(assigned.cleanupPending, true);
  assert.equal(assigned.keptCount, 1);
  reset();
  assert.ok((await restore(manager,assigned.assignmentToken)).undoToken);
}));

test("destination role restore returns every video and matching media receipt", async () => fixture(async ({ workspace, manager, options }) => {
  const outputs = ["mp4", "avi", "mov", "nut"].flatMap(ext => ["result", "result_mask"]
    .flatMap(stem => [`${stem}.${ext}`, `${stem}.${ext}.media.json`]));
  for (const name of outputs) await originalFs.writeFile(path.join(workspace, name), "original-" + name);
  const assigned = await manager.assignRole("src", options);
  for (const name of outputs) await assert.rejects(originalFs.stat(path.join(workspace, name)), { code: "ENOENT" });
  await restore(manager,assigned.assignmentToken);
  for (const name of outputs) assert.equal(await originalFs.readFile(path.join(workspace, name), "utf8"), "original-" + name);
}));

test("an interrupted export blocks both replacement and restore of the destination", async () => fixture(async ({ workspace, manager, options }) => {
  const marker = path.join(workspace, ".video-delivery-pending.json");
  await originalFs.writeFile(marker, JSON.stringify({mode: "quality"}));
  await assert.rejects(manager.assignRole("src", options), {code: "VIDEO_DELIVERY_PENDING"});
  assert.equal(await originalFs.readFile(path.join(workspace, "result.mp4"), "utf8"), "original-result");
  await originalFs.unlink(marker);
  const assigned = await manager.assignRole("src", options);
  await originalFs.writeFile(marker, "{incomplete");
  await originalFs.writeFile(path.join(workspace, "result.nut"), "partial");
  const before = await tree(workspace);
  await assert.rejects(manager.restoreRoleAssignment(assigned.assignmentToken), {code: "VIDEO_DELIVERY_PENDING"});
  assert.deepEqual(await tree(workspace), before);
  await originalFs.unlink(marker);
  assert.ok((await restore(manager,assigned.assignmentToken)).undoToken);
}));

test("restore receipt makes retries safe even when the old manifest update fails", async () => fixture(async ({ workspace, runtime, manager, options, fault }) => {
  const assigned = await manager.assignRole("src", options);
  const oldJournal = path.join(runtime, "role-assignments", assigned.assignmentToken, "manifest.json");
  fault("rename", (rename, from, to) => {
    if (to === oldJournal) throw injectedError("EACCES");
    return rename(from, to);
  });
  const restored = await restore(manager,assigned.assignmentToken);
  assert.equal(restored.recoveryRecordPending, true);
  assert.equal(await originalFs.readFile(path.join(workspace, "data_dst.mp4"), "utf8"), "dst-video");
  const beforeRetry = await tree(workspace);
  const repeated = await restore(manager,assigned.assignmentToken);
  assert.equal(repeated.undoToken, restored.undoToken);
  assert.equal(repeated.alreadyRestored, true);
  assert.deepEqual(await tree(workspace), beforeRetry);
  assert.equal((await manager.listRoleAssignments()).some(record => record.token === assigned.assignmentToken), false);
}));

test("restoring a dataset preserves its previous review status instead of approving stale faces", async () => fixture(async ({ runtime, manager, options }) => {
  const oldLabel = { name:"此前已变化的素材", count:1, fingerprint:"outdated-review" };
  await originalFs.writeFile(path.join(runtime, "roles.json"), JSON.stringify({ dst:oldLabel }));
  assert.equal((await manager.inspectRoleLabels()).dst.current, false);
  const assigned = await manager.assignRole("src", options);
  assert.equal((await manager.inspectRoleLabels()).dst.current, true);
  const restored = await restore(manager,assigned.assignmentToken);
  assert.deepEqual((await manager.readRoleLabels()).dst, oldLabel);
  assert.equal((await manager.inspectRoleLabels()).dst.current, false);
  const repeat = await restore(manager,assigned.assignmentToken);
  assert.equal(repeat.undoToken, restored.undoToken);
  assert.equal(repeat.alreadyRestored, true);
}));

test("overlapping role mutations cannot install two transactions at once", async () => fixture(async ({ manager, options, fault }) => {
  let release;
  let entered;
  const enteredPromise = new Promise(resolve => { entered = resolve; });
  const releasePromise = new Promise(resolve => { release = resolve; });
  fault("copyFile", async (copy, ...args) => { entered(); await releasePromise; return copy(...args); });
  const first = manager.assignRole("src", options);
  await enteredPromise;
  try {
    await assert.rejects(manager.assignRole("src", options), { code:"ROLE_ASSIGNMENT_BUSY" });
  } finally { release(); }
  assert.ok((await first).assignmentToken);
}));

test("large cross-side assignment ignores client names and copies only approved candidates, never unknowns", () =>
  fixture(async ({root,workspace,assets,manager,options}) => {
    const progress = await import(pathToFileURL(path.join(root,"webui","server","review-progress.mjs")));
    const directory = path.join(workspace,"data_src","aligned");
    for (let start=0;start<2000;start+=16) {
      await Promise.all(Array.from({length:16},(_,i)=>
        originalFs.writeFile(path.join(directory,String(start+i).padStart(4,"0")+".jpg"),"fixture-"+(start+i),{flag:"wx"})));
    }
    const source = await assets.roleDatasetSnapshot("src");
    const before = await assets.roleDatasetSnapshot("dst");
    assert.equal(source.names.length,2002);
    const scope={kind:"roles",side:"src",threshold:0.5,version:source.fingerprint,total:source.names.length};
    const confirm=async(offset,keep,revision)=>{
      const batch=source.names.slice(offset,offset+2000);
      const invalid=offset ? [{name:batch[1]}] : [];
      const members=batch.slice(0,batch.length-invalid.length).map(name=>({name}));
      const {ticket}=progress.issueRoleWindow(scope,offset,batch,{groups:[{members}],invalid});
      return progress.reviewProgress({scope,change:{ticket,keep,revision}},assets.roleDatasetSnapshot);
    };
    const assign=review=>manager.assignRole("src",{...options,fingerprint:source.fingerprint,
      names:[source.names.at(-1)],review:review&&{revision:review.revision,threshold:scope.threshold}});
    await assert.rejects(assign(),{code:"ROLE_SELECTION_INVALID"});
    const first=await confirm(0,[0],(await progress.reviewProgress({scope})).revision);
    await assert.rejects(assign(first),{code:"REVIEW_CHANGED"});
    assert.deepEqual(await assets.roleDatasetSnapshot("dst"),before);
    const done=await confirm(2000,[2000],first.revision);
    const assigned=await assign(done);
    assert.equal(assigned.keptCount,2);
    assert.deepEqual((await assets.roleDatasetSnapshot("dst")).names,[source.names[0],source.names[2000]]);
    assert.deepEqual(await assets.roleDatasetSnapshot("src"),source);
    await restore(manager,assigned.assignmentToken);
    assert.deepEqual(await assets.roleDatasetSnapshot("dst"),before);
  }));

test("interactive cross-side approval binds the exact destination, including equal-size outputs", () =>
  fixture(async ({root,workspace,manager,source,options})=>{
    const progress=await import(pathToFileURL(path.join(root,"webui","server","review-progress.mjs")));
    const scope={kind:"roles",side:"src",threshold:0.5,version:source.fingerprint,total:2};
    const {ticket}=progress.issueRoleWindow(scope,0,source.names,{groups:[{members:[{name:"one.jpg"}]}],invalid:[{name:"two.jpg"}]});
    const submit=(extra={})=>manager.assignRole("src",{...options,ticket,...extra},{interactive:true});
    const preview=()=>manager.previewRoleAssignment("src",{targetSide:"dst"});
    const {targetRevision,files,bytes,paths}=await preview();
    assert.equal(files,6);
    assert.ok(bytes>0 && paths.includes("result.mp4") && paths.includes("data_dst"));
    await assert.rejects(submit(),{code:"ROLE_TARGET_CHANGED"});
    await assert.rejects(submit({targetRevision,ticket:null}),{code:"REVIEW_CHANGED"});
    await assert.rejects(submit({targetRevision,names:["two.jpg"]}),{code:"REVIEW_INVALID"});
    const result=path.join(workspace,"result.mp4");
    await originalFs.writeFile(result,"modified-result");
    const media=async()=>{ const result=await tree(workspace);delete result[".webui"];return result; };
    const changed=await media();
    await assert.rejects(submit({targetRevision}),{code:"ROLE_TARGET_CHANGED"});
    assert.deepEqual(await media(),changed);
    const record=await submit({targetRevision:(await preview()).targetRevision});
    assert.equal(record.keptCount,1);
    await restore(manager,record.assignmentToken);
    assert.deepEqual(await media(),changed);
  }));

for (const total of [1999,2000,2001]) test("same-side approval preserves unanalyzable faces at "+total,()=>
  fixture(async ({root,workspace,assets,manager,options})=>{
    const progress=await import(pathToFileURL(path.join(root,"webui","server","review-progress.mjs")));
    const dir=path.join(workspace,"data_src","aligned");
    for(let i=2;i<total;i+=16) await Promise.all(Array.from({length:Math.min(16,total-i)},(_,j)=>
      originalFs.writeFile(path.join(dir,(i+j)+".jpg"),"sample",{flag:"wx"})));
    const {names,fingerprint}=await assets.roleDatasetSnapshot("src");
    const scope={kind:"roles",side:"src",threshold:0.5,version:fingerprint,total};
    const selection={...options,targetSide:"src",fingerprint,names:names.slice(0,-2)};
    let revision = total>2000 ? (await progress.reviewProgress({scope})).revision : null;
    for(let offset=0;offset<total;offset+=2000) {
      const batch=names.slice(offset,offset+2000);
      const invalid=batch.filter(name=>name===names.at(-1)).map(name=>({name}));
      const members=batch.filter(name=>name!==names.at(-1)).map(name=>({name}));
      const {ticket,allowed}=progress.issueRoleWindow(scope,offset,batch,{groups:[{members}],invalid});
      if(total<=2000) selection.ticket=ticket;
      else {
        const keep=allowed.filter(i=>i<total-2);
        revision=(await progress.reviewProgress({scope,change:{revision,ticket,keep}},assets.roleDatasetSnapshot)).revision;
        selection.review={revision,threshold:scope.threshold};
      }
    }
    const applied=await manager.assignRole("src",selection,{interactive:true});
    assert.equal(applied.keptCount,total-1);
    const after=await assets.roleDatasetSnapshot("src");
    assert.deepEqual(after.names,[...names.slice(0,-2),names.at(-1)]);
    assert.equal(await originalFs.readFile(path.join(dir,names.at(-1)),"utf8"),"src-face-two");
  }));

test("cross-side plans preserve case and reject ambiguous source media",()=>fixture(async({manager,workspace,options})=>{
  const movie=path.join(workspace,"data_dst.MP4");
  await originalFs.rename(path.join(workspace,"data_dst.mp4"),movie);
  const {targetRevision}=await manager.previewRoleAssignment("src",options);
  const result=await manager.assignRole("src",{...options,targetRevision});
  assert.equal(await originalFs.readFile(movie,"utf8"),"src-video");
  await restore(manager,result.assignmentToken);
  assert.equal(await originalFs.readFile(movie,"utf8"),"dst-video");
  await originalFs.writeFile(path.join(workspace,"data_src.nut"),"other-video",{flag:"wx"});
  await assert.rejects(manager.previewRoleAssignment("src",options),{code:"MATERIAL_AMBIGUOUS"});
  await assert.rejects(manager.assignRole("src",options),{code:"MATERIAL_AMBIGUOUS"});
  assert.equal(await originalFs.readFile(movie,"utf8"),"dst-video");
}));

test("legacy assignment without recorded identities must never trust archive names alone",()=>fixture(async({manager,root,runtime,workspace,options})=>{
  const {assignmentToken:token}=await manager.assignRole("src",options);
  const {recoverySpace}=await import(pathToFileURL(path.join(root,"webui/server/recovery-space.mjs")));
  const batches=async()=>(await recoverySpace()).find(row=>row.name==="role-assignments").batches.filter(row=>row.id===token);
  assert.deepEqual((await batches()).map(row=>row.kind),["rollback"]);
  const dir=path.join(runtime,"role-assignments",token);
  const journal=path.join(dir,"manifest.json");
  const manifest=JSON.parse(await originalFs.readFile(journal));
  delete manifest.plan;
  await originalFs.writeFile(journal,JSON.stringify(manifest));
  await originalFs.writeFile(path.join(dir,"previous","data_dst.mp4"),"tampered!");
  const before=await tree(workspace);
  assert.deepEqual((await batches()).map(row=>row.kind),["unknown"]);
  await assert.rejects(manager.previewRoleRestore(token),{code:"ROLE_RESTORE_CONFLICT",status:409});
  await assert.rejects(manager.restoreRoleAssignment(token),{code:"ROLE_RESTORE_CONFLICT",status:409});
  assert.deepEqual(await tree(workspace),before);
  assert.equal((await manager.listRoleAssignments())[0].manual,true);
}));

test("restore approval binds live target, journal and archived identities before the first rename",()=>fixture(async({manager,runtime,workspace,options,fault})=>{
  const {assignmentToken:token}=await manager.assignRole("src",options);
  const dir=path.join(runtime,"role-assignments",token);
  const journal=path.join(dir,"manifest.json");
  const original=JSON.parse(await originalFs.readFile(journal));
  const unchanged=async(approval,code="ROLE_RESTORE_CHANGED")=>{
    const before=await tree(workspace);
    const reset=fault("rename",()=>assert.fail("no move allowed"));
    try { await assert.rejects(manager.restoreRoleAssignment(token,approval),{status:409,code}); }
    finally { reset(); }
    assert.deepEqual(await tree(workspace),before);
  };
  await unchanged();
  const approval=await manager.previewRoleRestore(token);
  assert.equal(approval.current.files,3);
  assert.equal(approval.archive.files,6);
  await originalFs.writeFile(path.join(workspace,"data_dst.mp4"),"different");
  await unchanged(approval);
  const fresh=await manager.previewRoleRestore(token);
  await originalFs.writeFile(journal,JSON.stringify({...original,previousLabel:{name:"unexpected"}}));
  await unchanged(fresh);
  await originalFs.writeFile(journal,JSON.stringify(original));
  const archive=path.join(dir,"previous","data_dst.mp4");
  await originalFs.writeFile(archive,"different");
  await unchanged(fresh,"ROLE_RESTORE_CONFLICT");
  await assert.rejects(manager.previewRoleRestore(token),{code:"ROLE_RESTORE_CONFLICT"});
  await originalFs.writeFile(archive,"dst-video");
  const success=await manager.restoreRoleAssignment(token,fresh);
  const before=await tree(workspace);
  const retry=await manager.restoreRoleAssignment(token,approval);
  assert.equal(retry.undoToken,success.undoToken);
  assert.ok(retry.alreadyRestored);
  assert.deepEqual(await tree(workspace),before);
}));
