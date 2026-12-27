import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { once } from "node:events";
import { copyFile, lstat, mkdir, readFile, readdir, rename, rm, symlink, writeFile } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { RuntimeServer } from "../server/app-server.mjs";
import { JobManager } from "../server/job-manager.mjs";
import { jobDirectory, PATHS } from "../server/paths.mjs";

const isolated = Boolean(process.env.DFLSN_ISOLATED_TEST_ROOT)
  && PATHS.jobsRoot.startsWith(path.resolve(process.env.DFLSN_ISOLATED_TEST_ROOT) + path.sep);
const claim = id => path.join(PATHS.runtimeRoot, "job-occupancy", id + ".json");

test("fast job paths require exactly one validated ID under this project's jobs root", () => {
  for (const id of ["abc123", "job-ABC123", "f".repeat(64)]) {
    assert.equal(jobDirectory(id), path.join(PATHS.jobsRoot, id));
  }
  for (const id of ["", ".", "..", "q".repeat(65), "../other", "job\\other", "job/other",
    "D:other", "a:b123", "job123\n", "job123.", "job123 ", ["job123"], null, 123456]) {
    assert.throws(() => jobDirectory(id), /任务 ID 不合法/);
  }
});

async function listen(t) {
  const server = new RuntimeServer();
  const { port } = await server.start({ port: 0 });
  t.after(() => { if (server.httpServer.listening) return server.stop(); });
  const base = "http://127.0.0.1:" + port;
  const response = await fetch(base + "/api/health");
  const { data } = await response.json();
  const headers = { Cookie: response.headers.get("set-cookie").split(";")[0],
    "X-DFL-Project": data.project.id, "X-DFL-Instance": data.instanceId, "Content-Type": "application/json" };
  return { server, request: async (url, body) => {
    const result = await fetch(base + url, { headers, method: body ? "POST" : "GET", body: JSON.stringify(body) });
    return { status: result.status, ...await result.json() };
  } };
}

for (const missingDirectory of [true, false]) test(
  "abrupt service exit, live worker and two HTTP restarts " + (missingDirectory ? "with lost directory then junction" : "with lost then corrupt metadata"),
  { skip: !isolated, timeout: 30000 }, async t => {
    // The test owns the independent worker. Even a failed assertion can
    // safely stop it by handle without sending a signal to a recovered PID.
    const worker = spawn(process.execPath, ["-e", "setTimeout(()=>{},45000)"], { windowsHide: true, stdio: "ignore" });
    await once(worker, "spawn");
    t.after(() => { if (worker.exitCode === null && !worker.killed) worker.kill(); });
    const launch = spawnSync(process.execPath, ["--input-type=module", "-e", `
      import {JobManager} from "./server/job-manager.mjs";
      import {RuntimeServer} from "./server/app-server.mjs";
      const jobManager = new JobManager({runnerFactory:()=>({pid:${worker.pid}, onData(){}, onExit(){}})});
      const server = new RuntimeServer({jobManager});
      await server.start({port:0});
      const job = await jobManager.start("src.sort_faces",{launchMode:"guided"});
      await jobManager.waitForWrites(job.id);
      process.stdout.write(job.id,()=>process.exit(23));
    `], { cwd: PATHS.webuiRoot, windowsHide: true, encoding: "utf8", timeout: 10000 });
    assert.equal(launch.status, 23, launch.stderr);
    const id = launch.stdout.trim();
    const directory = jobDirectory(id);
    const file = path.join(directory, "metadata.json");
    const displaced = path.join(PATHS.runtimeRoot,"displaced-" + id);
    const decoy = path.join(PATHS.runtimeRoot,"decoy-" + id);
    const { record } = JSON.parse(await readFile(claim(id), "utf8"));
    assert.equal(record.held, true);
    assert.match(record.identities[worker.pid], /^\d+$/);
    assert.match(record.boot, /^[0-9a-f]{32}$/);
    assert.equal(record.commandLine, undefined);
    const aligned = path.join(PATHS.workspaceRoot, "data_src", "aligned");
    const name = "occupancy-" + id + ".jpg";
    const image = path.join(aligned, name);
    await copyFile(path.join(aligned, (await readdir(aligned)).find(n => n.endsWith(".jpg"))), image);
    const original = await readFile(image);
    const revision = createHash("sha256").update(original).digest("hex").slice(0,20);
    const url = "/api/assets/src/aligned/" + name + "/quarantine";
    for (const restart of [1, 2]) {
      if (missingDirectory && restart === 1) await rename(directory, displaced);
      else if (missingDirectory) {
        await mkdir(decoy);
        // A linked directory may belong to an unrelated, still running job.
        await writeFile(path.join(decoy,"trainer-heartbeat.json"),JSON.stringify({pid:process.pid}));
        await symlink(decoy, directory, process.platform === "win32" ? "junction" : "dir");
      }
      else if (restart === 1) await rm(file);
      else await writeFile(file, "{");
      const { server, request } = await listen(t);
      const result = await request(url, { revision });
      assert.equal(result.status, 409, JSON.stringify(result));
      assert.equal(result.error.code, "WORKSPACE_JOB_BUSY");
      assert.match(result.error.message, new RegExp(id));
      assert.deepEqual(await readFile(image), original);
      const current = async () => (await request("/api/jobs")).data.find(job => job.id === id);
      assert.equal((await current()).exitUnconfirmed, true);
      assert.equal((await request("/api/projects/other/activate", {})).status, 409);
      assert.equal((await request("/api/commands/src.sort_faces/preflight", { launchMode:"guided" })).status, 409);
      assert.equal((await server.jobManager.previewArchive()).jobIds.includes(id), false);
      if (restart === 1) {
        await server.stop();
        await assert.rejects(readFile(file), { code: "ENOENT" });
        if (missingDirectory) await assert.rejects(lstat(directory), { code:"ENOENT" });
        continue;
      }
      const stopped = once(worker, "exit");
      worker.kill();
      await stopped;
      const after = await request(url, { revision });
      assert.equal(after.status, 200, JSON.stringify(after));
      assert.equal((await current()).exitUnconfirmed, false);
      if (!missingDirectory) assert.equal(await readFile(file, "utf8"), "{");
      else assert.equal((await server.jobManager.previewArchive()).jobIds.includes(id), false);
      await assert.rejects(readFile(image), { code: "ENOENT" });
      assert.deepEqual(await readFile(path.join(PATHS.runtimeRoot, "quarantine", "src", after.data.token, name)), original);
      await server.stop();
      if (missingDirectory) {
        assert.deepEqual(await readdir(decoy), ["trainer-heartbeat.json"]);
        assert.deepEqual(JSON.parse(await readFile(path.join(decoy,"trainer-heartbeat.json"),"utf8")),{pid:process.pid});
        await rm(directory);
        assert.equal((await new JobManager().initialize()).activeJobs().some(job => job.id === id), false);
        await rename(displaced,directory);
        assert.equal((await new JobManager().initialize()).activeJobs().some(job => job.id === id), false);
      }
      await rm(directory, { recursive:true,force:true });
    }
  });

test("a reused PID and inaccessible identity never authorize process control",
  { skip: !isolated }, async t => {
    let created = "1000", kills = 0;
    const options = {
      runnerFactory: () => ({ pid: 12345, onData(){}, onExit(){}, kill(){ kills++; } }),
      isProcessAlive: pid => pid === 12345,
      probeProcesses: async () => ({ boot: "a".repeat(32), processes: {12345: created} }),
    };
    const manager = new JobManager(options);
    const { id } = await manager.start("src.sort_faces", { launchMode: "guided" });
    const directory = jobDirectory(id);
    t.after(() => rm(directory, {recursive:true,force:true}));
    await manager.waitForWrites(id);
    const file = path.join(directory,"metadata.json");
    const metadata = JSON.parse(await readFile(file,"utf8"));
    // Even syntactically valid but inconsistent metadata cannot override a live guard.
    await writeFile(file,JSON.stringify({ ...metadata, state:"succeeded" }));
    created = "unknown";
    const first = await new JobManager(options).initialize();
    assert.equal(first.get(id).exitUnconfirmed, true);
    await assert.rejects(first.control(id,"force-kill"), { code:"JOB_NOT_RUNNING" });
    await assert.rejects(first.retry(id), { status:409 });
    first.assertAvailable([], [{ path:"data_dst/aligned", mode:"write" }]);
    created = "2000";
    const next = await new JobManager(options).initialize();
    assert.equal(next.get(id).exitUnconfirmed, false);
    assert.equal(next.get(id).state, "orphaned");
    assert.equal(kills, 0);
    next.assertAvailable([], [{ path:"data_src/aligned", mode:"write" }]);
  });

test("unreadable occupancy and metadata fail closed until a proven boot change or original record recovery",
  { skip: !isolated }, async t => {
    for (const recovery of ["restore", "reboot"]) {
      const id = recovery + "-" + Date.now();
      const directory = jobDirectory(id);
      t.after(() => rm(directory, {recursive:true,force:true}));
      await mkdir(directory, {recursive:true});
      const metadata = path.join(directory,"metadata.json");
      await writeFile(metadata, "{}");
      await writeFile(claim(id), "{");
      let boot = "a".repeat(32);
      const create = () => new JobManager({ isProcessAlive: () => false,
        probeProcesses: async () => ({boot}) }).initialize();
      for (let attempt=0; attempt<2; attempt++) {
        const manager = await create();
        assert.equal(manager.get(id).exitUnconfirmed,true);
        assert.match(manager.get(id).error, /重启电脑/);
        assert.throws(() => manager.assertAvailable(["gpu"], []), {status:409});
        await assert.rejects(new RuntimeServer({jobManager:manager}).withWorkspaceMutation("写入", () => assert.fail()),
          {code:"WORKSPACE_JOB_BUSY"});
        await manager.flushAll();
        assert.equal(await readFile(metadata,"utf8"),"{}");
      }
      if (recovery === "restore") {
        await writeFile(metadata,JSON.stringify({id, commandId:"legacy", state:"failed", createdAt:new Date().toISOString()}));
      } else boot = "b".repeat(32);
      const cleared = await create();
      assert.equal(cleared.get(id).exitUnconfirmed,false);
      assert.equal(cleared.get(id).state,recovery === "restore" ? "failed" : "orphaned");
      cleared.assertAvailable(["gpu"], []);
    }
  });

test("terminal legacy history stays readable without a process scan", { skip: !isolated }, async t => {
  const ids = Array.from({ length: 35 }, (_, index) => "history-" + String(index).padStart(3, "0"));
  const createdAt = new Date().toISOString();
  await Promise.all(ids.map(async id => {
    const directory = jobDirectory(id);
    await mkdir(directory, { recursive:true });
    t.after(() => rm(directory, { recursive:true,force:true }));
    await writeFile(path.join(directory, "metadata.json"), JSON.stringify({id, commandId:"legacy", state:"succeeded", createdAt}));
  }));
  const manager = await new JobManager({ probeProcesses: () => assert.fail("no live task") }).initialize();
  assert.deepEqual(manager.list().map(job => job.id).filter(id => ids.includes(id)), ids.toReversed());
  assert.equal(manager.activeJobs().length,0);
});

test("finished and archived jobs leave no active claim after restart", {skip: !isolated}, async () => {
  const manager = new JobManager({ runnerFactory: () => ({
    pid: 56789, onData(){}, onExit(){}, dispose(){},
  }), isProcessAlive: () => true });
  const { id } = await manager.start("src.sort_faces", { launchMode:"guided" });
  await manager.handleExit(manager.getInternal(id), 1, null);
  await assert.rejects(readFile(claim(id)), { code:"ENOENT" });
  const terminal = path.join(PATHS.runtimeRoot,"job-occupancy","closed",id + ".json");
  assert.equal(JSON.parse(await readFile(terminal,"utf8")).record.held, false);
  const before = await new JobManager({ isProcessAlive: () => true }).initialize();
  assert.equal(before.get(id).state, "failed");
  const preview = await before.previewArchive({ jobIds:[id] });
  assert.deepEqual(preview.jobIds,[id]);
  assert.equal((await before.archiveCompleted({preview})).archived,1);
  const after = await new JobManager({ isProcessAlive: () => true }).initialize();
  assert.throws(() => after.get(id),{code:"JOB_NOT_FOUND"});
  assert.equal(after.pathReservations.has(id), false);
});

test("a damaged legacy training record retains the observed worker through sidecar loss",
  { skip: !isolated }, async t => {
    const id = "legacy-" + Date.now();
    const directory = jobDirectory(id);
    await mkdir(directory, { recursive: true });
    t.after(() => rm(directory, { recursive: true, force: true }));
    const heartbeat = path.join(directory, "trainer-heartbeat.json");
    await writeFile(heartbeat, JSON.stringify({ pid: 112233, at: new Date().toISOString() }));
    await writeFile(path.join(directory,"metadata.json"), "{");
    let live = true;
    for (const attempt of [1, 2]) {
      const manager = await new JobManager({ isProcessAlive: pid => live && pid === 112233,
        meRunnerFactory: () => assert.fail("damaged metadata must never authorize attachment") }).initialize();
      assert.equal(manager.get(id).exitUnconfirmed, true);
      assert.throws(() => manager.assertAvailable(["workspace:model"], []), { status: 409 });
      await manager.flushAll();
      if (attempt === 1) await rm(heartbeat);
      else {
        live = false;
        await manager.refreshTrainerExits();
        assert.equal(manager.get(id).exitUnconfirmed, false);
      }
    }
  });

test("a damaged trainer's independently observed child vetoes a stale exit even after a second restart",
  { skip: !isolated }, async t => {
    const live = new Set([301, 302]);
    const options = {
      isProcessAlive: pid => live.has(pid),
      trainingEvaluationManager: { initialize: async () => {}, createOrReuseManifest: async () => null },
      meRunnerFactory: async ({directory, token, attach}) => {
        assert.ok(!attach);
        const pending = JSON.parse(await readFile(claim(path.basename(directory)),"utf8"));
        assert.equal(pending.record.held, true);
        assert.deepEqual(pending.record.pids, []);
        assert.ok(!JSON.stringify(pending).includes(token));
        return { pid:301, state:{launcherPid:301, supervisorPid:300, trainerPid:302},
          onData(){}, onExit(){}, dispose(){} };
      },
    };
    const initial = new JobManager(options);
    const { id } = await initial.start("train.me", { launchMode:"guided",
      parameters: { cpuOnly:true, forceModelName:"mock-occupancy" } });
    const directory = jobDirectory(id);
    t.after(() => rm(directory, {recursive:true,force:true}));
    await initial.waitForWrites(id);
    clearInterval(initial.getInternal(id).healthTimer);
    clearInterval(initial.getInternal(id).previewTimer);
    await rm(path.join(directory, "metadata.json"));
    const state = path.join(directory, "me-runner-state.json");
    await writeFile(state, JSON.stringify({ status:"exited", token:"foreign", launcherPid:301, trainerPid:301 }));
    live.delete(301);
    for (let attempt=0; attempt<2; attempt++) {
      const manager = await new JobManager(options).initialize();
      assert.equal(manager.get(id).exitUnconfirmed, true);
      assert.equal(manager.locks.get("workspace:model"), id);
      assert.throws(() => manager.assertAvailable([], [{path:"data_src/aligned",mode:"write"}]), {status:409});
      await assert.rejects(manager.control(id,"force-kill"), {code:"JOB_NOT_RUNNING"});
      await manager.flushAll();
      if (!attempt) await rm(state);
      else {
        live.delete(302);
        await manager.refreshTrainerExits();
        assert.equal(manager.locks.has("workspace:model"),false);
        assert.equal(manager.get(id).state,"orphaned");
        assert.equal(manager.get(id).exitUnconfirmed,false);
      }
    }
  });

test("a broken active claim cannot be cleared by repeatedly reading the same stale terminal descriptor",
  { skip: !isolated }, async t => {
    const id = "disputed-" + Date.now(), directory = jobDirectory(id);
    await mkdir(directory,{recursive:true});
    await mkdir(path.dirname(claim(id)),{recursive:true});
    t.after(()=>rm(directory,{recursive:true,force:true}));
    await writeFile(path.join(directory,"metadata.json"), JSON.stringify({
      id, createdAt:new Date().toISOString(), state:"succeeded", commandId:"src.sort_faces",
    }));
    await writeFile(claim(id),"{");
    let boot = "a".repeat(32);
    const open = () => new JobManager({probeProcesses:async()=>({boot})}).initialize();
    for (let i=0; i<2; i++) {
      const manager = await open();
      assert.equal(manager.get(id).exitUnconfirmed,true);
      assert.throws(()=>manager.assertAvailable(["gpu"],[]),{status:409});
      await manager.flushAll();
    }
    boot = "b".repeat(32);
    assert.equal((await open()).get(id).exitUnconfirmed,false);
  });
