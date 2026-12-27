import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { Readable } from "node:stream";
import test from "node:test";
import { RuntimeServer } from "../server/app-server.mjs";
import { JobManager } from "../server/job-manager.mjs";
import { cancelPendingMeLaunch, createMeDetachedRunner, prepareMeLaunch } from "../server/me-detached-runner.mjs";
import { getCommandDefinition, prepareCommand } from "../server/command-registry.mjs";
import { jobDirectory, PATHS } from "../server/paths.mjs";

const isolated = Boolean(process.env.DFLSN_ISOLATED_TEST_ROOT)
  && PATHS.jobsRoot.startsWith(path.resolve(process.env.DFLSN_ISOLATED_TEST_ROOT) + path.sep);

test("CLI side lease blocks Web launch, and the first durable claim precedes the runner", {skip:!isolated}, async t => {
  const {DatabaseSync} = await import("node:sqlite");
  await mkdir(PATHS.runtimeRoot,{recursive:true});
  const lock=new DatabaseSync(path.join(PATHS.runtimeRoot,"media-src.sqlite"));
  t.after(()=>lock.close());
  const begin=()=>lock.exec("BEGIN EXCLUSIVE");
  let started=false;
  const manager=new JobManager({runnerFactory:async ({env})=>{
    const file=path.join(PATHS.runtimeRoot,"job-occupancy",env.DFL_WEB_JOB_ID+".json");
    const {record}=JSON.parse(await readFile(file,"utf8"));
    assert.ok(record.held && record.workspaceAccess.some(x=>x.path==="data_src/aligned"));
    begin(); lock.exec("ROLLBACK");
    started=true;
    return {pid:7654,onData(){},onExit(){},dispose(){}};
  }});
  t.after(async()=>{
    for(const job of manager.jobs.values()) {
      if(job.runner) await manager.handleExit(job,1,null);
      await manager.flushJob(job);
      await rm(job.directory,{recursive:true,force:true});
    }
  });
  const launch=()=>manager.start("src.sort_faces",{launchMode:"guided"});
  begin();
  try {
    await assert.rejects(launch,{code:"MEDIA_MUTATION_BUSY"});
    assert.equal(started,false);
    assert.equal(manager.jobs.size,0);
    assert.equal(manager.pathReservations.size,0);
  } finally {lock.exec("ROLLBACK");}
  const job=await launch();
  assert.ok(started);
  assert.equal(job.state,"running");
});

test("training and sorting reserve the actual inputs before preflight, retry and launch",
  { skip: !isolated }, async t => {
    let launches = 0;
    const manager = new JobManager({
      trainingEvaluationManager: { createOrReuseManifest: async () => { throw new Error("no evaluation"); } },
      runnerFactory: () => {
        launches++;
        return { pid: 7654, onData() {}, onExit() {}, dispose() {} };
      },
    });
    t.after(async () => {
      for (const job of manager.jobs.values()) {
        if (job.runner) await manager.handleExit(job, 1, null);
        await manager.flushJob(job);
        await rm(job.directory, { recursive: true, force: true });
      }
    });
    const server = new RuntimeServer({ jobManager: manager });
    const options = { launchMode: "guided", parameters: { cpuOnly: true, forceModelName: "access-test" } };
    const sort = await manager.start("src.sort_faces", { launchMode: "guided" });
    await assert.rejects(manager.start("train.me", options), { code: "RESOURCE_LOCKED" });
    assert.equal((await request(server, "/api/commands/train.me/preflight", options)).status, 409);
    await manager.handleExit(manager.getInternal(sort.id), 1, null);
    const train = await manager.start("train.me", options);
    assert.ok(train.workspaceAccess.some(item => item.path === "data_src/aligned" && item.mode === "read"));
    const stored = JSON.parse(await readFile(manager.getInternal(train.id).metadataFile, "utf8"));
    assert.deepEqual(stored.workspaceAccess, train.workspaceAccess);
    await assert.rejects(manager.retry(sort.id), { code: "RESOURCE_LOCKED" });
    const error = await request(server, "/api/jobs", { commandId: "src.sort_faces", launchMode: "guided" });
    assert.equal(error.body.error.code, "RESOURCE_LOCKED");
    assert.equal(launches, 2);
    const dry = await manager.start("src.sort_faces", { launchMode: "guided", parameters: { dryRun: true } });
    assert.equal(dry.workspaceAccess[0].mode, "read");
    await manager.handleExit(manager.getInternal(train.id), 1, null);
    await assert.rejects(manager.retry(sort.id), { code: "RESOURCE_LOCKED" });
    await manager.handleExit(manager.getInternal(dry.id), 1, null);
    await manager.retry(sort.id);
    assert.equal(launches, 4);
  });

test("dataset conflicts are symmetric and honor nested, custom, evaluation, pretraining and calibration paths",
  { skip: !isolated }, async () => {
    const manager = new JobManager();
    const check = ([id, parameters = {}, preflight]) => manager.checkAccess(getCommandDefinition(id), parameters, preflight);
    const srcSort = ["src.sort_faces"];
    const dstSort = ["dst.sort_faces"];
    const denoise = ["dst.denoise_frames"];
    const custom = { srcFaceset: "data_src/aligned-selected", dstFaceset: "holdout/dst.zip" };
    const cases = [
      [["train.me"], srcSort],
      [["train.tae"], dstSort],
      [["tune.tae"], srcSort],
      [["tune.tae"], dstSort],
      [["tune.tae", { ...custom, dstFaceset: "data_src/aligned/subset" }], srcSort],
      [["tune.tae", custom, { src: path.join(PATHS.workspaceRoot, "data_dst/aligned"), dst: custom.dstFaceset }], dstSort],
      [["train.tae", { ...custom, srcFaceset: "DATA_SRC/Aligned/Set/Pack.pak" }], srcSort],
      [["train.me", { ...custom, srcFaceset: "data_src" }], srcSort],
      [["train.me", { ...custom, evaluationSrcFaceset: "data_src/aligned/test" }], srcSort],
      [["train.tae", custom, { training: { pretraining: true, pretrainingDataDir: "data_src/aligned/pool.pak" } }], srcSort],
      [["train.me", { pretrain: true, pretrainingDataDir: "data_dst/aligned/pool.zip" }], dstSort],
      [["xseg.train"], dstSort],
      [["merge.me"], denoise],
      [["merge.tae"], denoise],
      [["merge.preview_me"], dstSort],
      [["merge.me", { dstFaceset: "data_src/aligned/part" }], srcSort],
      [["export.dfm_me", { exportMode: "extreme", calibrationDir: "data_src/aligned/custom" }], srcSort],
      [["export.dfm_tae", { exportMode: "extreme" }], dstSort],
      [["encode.quality"], denoise],
      [["dst.extract_faces"], denoise],
    ];
    for (const [a, b] of cases) {
      for (const [first, second] of [[a, b], [b, a]]) {
        const access = await check(first);
        manager.acquireLocks("owner", access.locks, access.paths);
        await assert.rejects(check(second), error => error.status === 409 && error.code === "RESOURCE_LOCKED"
          && error.details.conflicts.some(item => item.owner === "owner"), JSON.stringify([first, second]));
        manager.releaseLocks({ id: "owner", locks: access.locks });
        await check(second);
      }
    }
    for (const request of [
      ["train.me", custom], ["tune.tae", custom], ["merge.tae", { dstFaceset: "custom/dst" }],
      ["train.tae", {}, { training: { pretraining: true, pretrainingDataDir: "common/pretrain.pak" } }],
      ["export.dfm_me", { exportMode: "normal" }],
    ]) {
      const access = await check(request);
      manager.acquireLocks("owner", access.locks, access.paths);
      await check(srcSort);
      await check(dstSort);
      manager.releaseLocks({ id: "owner", locks: access.locks });
    }
    await assert.rejects(check(["train.me", { srcFaceset: "../invalid" }]), { code: "PARAMETER_INVALID" });
  });

test("identity preflight rejects identical physical datasets and preserves explicit pretraining pools",
  { skip: !isolated }, async t => {
    const fixture = await mkdtemp(path.join(PATHS.workspaceRoot, "shared-identity-"));
    t.after(() => rm(fixture, { recursive: true, force: true }));
    const pack = path.join(fixture, "faceset.pak");
    const weights = path.join(fixture, "test.safetensors");
    await writeFile(pack, "synthetic archive");
    await writeFile(weights, "synthetic weights");
    for (const command of ["train.me", "train.tae"]) {
      const tae = command === "train.tae";
      const parameters = { forceModelName: "identity-test", cpuOnly: true, srcFaceset: fixture,
        ...(tae && { vae_weights: weights }) };
      for (const dstFaceset of [path.relative(PATHS.workspaceRoot, fixture), pack,
        ...(process.platform === "win32" ? [fixture.toUpperCase()] : [])]) {
        await assert.rejects(prepareCommand(command, { launchMode: "guided", parameters: { ...parameters, dstFaceset } }),
          error => error.code === "PARAMETER_INVALID" && /SRC.*DST/.test(error.message));
      }
      const ready = await prepareCommand(command, { launchMode: "guided", parameters: {
        ...parameters, [tae ? "pretraining" : "pretrain"]: true, pretrainingDataDir: pack,
      } });
      assert.equal(ready.preflight.training.srcFaceset, pack);
      assert.equal(ready.preflight.training.dstFaceset, pack);
    }
  });

// Exercise the real session and route guards without opening a listening socket.
async function request(server, url, body) {
  if (body && (url === "/api/jobs" || url.endsWith("/retry"))) body = { ...body, requestId:crypto.randomUUID() };
  const input = Readable.from(body ? [Buffer.from(JSON.stringify(body))] : []);
  Object.assign(input, { url, method: body ? "POST" : "GET",
    headers: { cookie: `dfl_web_session=${server.sessionToken}`, "x-dfl-project":PATHS.activeProject.id, "x-dfl-instance":server.instanceId } });
  const response = {
    writeHead(status) { this.status = status; },
    end(data) { this.body = JSON.parse(data); },
  };
  await server.handleRequest(input, response);
  return response;
}

test("retry and start share workspace admission and release the reservation on failure", async () => {
  const calls = [];
  const submit = (id, options) => {
    calls.push({ id, options });
    assert.ok(server.workspaceMutation);
    if (options.cols === 41) throw Object.assign(new Error("failed"), { status: 409, code: "TEST_FAILURE" });
    return { id };
  };
  const server = new RuntimeServer({ jobManager: { list: () => [], start: submit, retry: submit } });
  for (const [key, value, code] of [
    ["qualityOperationReservation", { label: "quality" }, "QUALITY_TASK_BUSY"],
    ["workspaceMutation", "恢复模型", "WORKSPACE_MUTATION_BUSY"],
    ["projectRestartPending", true, "PROJECT_RESTART_PENDING"],
  ]) {
    server[key] = value;
    for (const url of ["/api/jobs", "/api/jobs/previous/retry"]) {
      const result = await request(server, url, { commandId: "train.me" });
      assert.equal(result.status, 409, url);
      assert.equal(result.body.error.code, code);
    }
    assert.equal((await request(server, "/api/jobs")).status, 200);
    server[key] = null;
  }
  assert.equal(calls.length, 0);
  const failed = await request(server, "/api/jobs/previous/retry", { cols: 41 });
  assert.equal(failed.body.error.code, "TEST_FAILURE");
  assert.equal(server.workspaceMutation, null);
  const retried = await request(server, "/api/jobs/previous/retry", {
    commandId: "train.me", parameters: { forceModelName: "ignore" }, cols: 100, rows: 32,
  });
  assert.equal(retried.status, 201);
  assert.deepEqual(calls.at(-1), { id: "previous", options: { cols: 100, rows: 32, submissionId:calls.at(-1).options.submissionId } });
  assert.equal(server.workspaceMutation, null);
});

test("TAE weight verification accepts a local file only and retries without installing it", { skip: !isolated }, async t => {
  const server = new RuntimeServer();
  const directory = await mkdtemp(path.join(PATHS.workspaceRoot, "verify-weights-"));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const file = path.join(directory, "selected.safetensors");
  const verify = value => request(server, "/api/tools/tae-weights/verify", { path: value });
  const missing = await verify(file);
  assert.equal(missing.status, 200);
  assert.equal(missing.body.data.status, "missing");
  assert.equal(missing.body.data.path, file);
  for (const bad of ["../secret.safetensors", "//server/share/base.safetensors", 42, ["wrong"], path.join(directory, "model.pt")]) {
    assert.equal((await verify(bad)).status, 400);
  }
  await writeFile(file, "tiny");
  const retry = await verify(file);
  assert.equal(retry.body.data.status, "invalid");
  assert.equal(retry.body.data.bytes, 4);
  assert.equal(await readFile(file, "utf8"), "tiny");
});

test("backup API sends the selected family and restore ID through the guarded model route", async () => {
  const calls = [];
  const server = new RuntimeServer({ jobManager: { list: () => [] }, modelBackupManager: {
    list: async (...args) => { calls.push(args); return { backups: [] }; },
    restore: async (...args) => { calls.push(args); return { restoredIteration: 10 }; },
  } });
  const backupId = "manual/iter-00000010-1234567890123456789";
  assert.equal((await request(server, "/api/models/test/backups?family=TAE")).status, 200);
  const restored = await request(server, "/api/models/test/backups/restore", { family: "TAE", backupId });
  assert.equal(restored.body.data.restoredIteration, 10);
  assert.deepEqual(calls, [["test", "TAE"], ["test", backupId, "TAE"]]);
});

test("restart cancels an unclaimed launch even if the first metadata write was interrupted",
  { skip: !isolated }, async t => {
    let directory, metadata;
    const trainingEvaluationManager = { initialize: async () => {},
      createOrReuseManifest: async () => { throw new Error("no evaluation"); } };
    const before = new JobManager({ trainingEvaluationManager,
      metadataWriter: async (file, value) => {
        directory = path.dirname(file);
        metadata = value;
        await writeFile(file, JSON.stringify(value));
        // Never launch a trainer in this test.
        throw new Error("service interrupted");
      },
    });
    await assert.rejects(before.start("train.me", { launchMode: "guided",
      parameters: { cpuOnly: true, forceModelName: "interrupted-start" } }), { code: "JOB_PERSIST_FAILED" });
    t.after(() => rm(directory, { recursive: true, force: true }));
    const descriptor = JSON.parse(await readFile(path.join(directory, "me-launch.pending.json"), "utf8"));
    assert.equal(descriptor.token, metadata.meSupervisorToken);
    assert.equal(metadata.state, "starting");
    for (let restart = 0; restart < 2; restart++) {
      const manager = new JobManager({ trainingEvaluationManager });
      await manager.initialize();
      const job = manager.get(metadata.id);
      assert.equal(job.state, "failed");
      assert.equal(job.exitUnconfirmed, false);
      assert.ok(job.endedAt);
      assert.equal(manager.locks.has("workspace:model"), false);
      await manager.flushAll();
      // Replay a crash after cancellation but before committing terminal metadata.
      if (!restart) await writeFile(path.join(directory, "metadata.json"), JSON.stringify(metadata));
    }
    await assert.rejects(readFile(path.join(directory, "me-launch.pending.json")), { code: "ENOENT" });
  });

test("a supervisor lost before its first state releases only an unclaimed launch after exit",
  { skip: !isolated }, async t => {
    let directory, live = true;
    const manager = new JobManager({
      isProcessAlive: pid => live && pid === 811,
      trainingEvaluationManager: { createOrReuseManifest: async () => { throw new Error("no evaluation"); } },
      meRunnerFactory: async launch => {
        directory = launch.directory;
        await prepareMeLaunch(directory, launch.token, launch);
        throw Object.assign(new Error("lost supervisor"), { supervisorPid: 811 });
      },
    });
    t.after(async () => {
      await manager.flushAll();
      if (directory) await rm(directory, { recursive: true, force: true });
    });
    await assert.rejects(manager.start("train.me", { launchMode: "guided",
      parameters: { cpuOnly: true, forceModelName: "no-first-state" } }), { code: "TRAINER_EXIT_UNCONFIRMED" });
    await manager.refreshTrainerExits();
    assert.ok(manager.locks.has("workspace:model"));
    live = false;
    await manager.refreshTrainerExits();
    assert.equal(manager.list()[0].state, "failed");
    assert.equal(manager.list()[0].exitUnconfirmed, false);
    assert.equal(manager.locks.has("workspace:model"), false);
  });

test("an unknown child without a matching pending descriptor stays guarded", async t => {
  const directory = await mkdtemp(path.join(os.tmpdir(), "unconfirmed-child-"));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const manager = new JobManager({ isProcessAlive: () => false });
  const job = { directory, meSupervisorToken: "ours", pendingProcessIds: [811] };
  assert.equal(await manager.trainerExitConfirmed(job), false, "legacy launch with missing files");
  await prepareMeLaunch(directory, "foreign", { args: [] });
  assert.equal(await manager.trainerExitConfirmed(job), false, "foreign pending launch");
  await writeFile(path.join(directory, "me-launch.json"), JSON.stringify({ token: "ours" }));
  assert.equal(await cancelPendingMeLaunch(directory, "foreign"), false, "already claimed");
  assert.equal(await manager.trainerExitConfirmed(job), false);
});

test("failed launch handshake and failed or stale supervisors do not release a running Trainer",
  { skip: !isolated }, async t => {
    for (const scenario of ["handshake", "failed", "stale"]) {
      const live = new Set([811, 812]);
      let directory;
      const manager = new JobManager({
        isProcessAlive: pid => live.has(pid),
        trainingEvaluationManager: { createOrReuseManifest: async () => { throw new Error("no evaluation"); } },
        meRunnerFactory: async launch => {
          directory = launch.directory;
          const state = { token: launch.token, supervisorPid: 811, trainerPid: 812, status: "failed", exitCode: 1 };
          if (scenario === "stale") {
            live.delete(811);
            state.trainerPid = 810;
            state.status = "running";
            await writeFile(path.join(directory, "trainer-heartbeat.json"), JSON.stringify({ pid: 812 }));
          }
          await writeFile(path.join(directory, "me-runner-state.json"), JSON.stringify(state));
          if (scenario === "handshake") throw Object.assign(new Error("lost handshake"), { supervisorPid: 811 });
          return { state, pid: state.trainerPid, onData() {}, onExit() {}, dispose() {} };
        },
      });
      t.after(async () => {
        await manager.flushAll();
        if (directory) await rm(directory, { recursive: true, force: true });
      });
      const start = manager.start("train.me", { launchMode: "guided",
        parameters: { cpuOnly: true, forceModelName: "failed-supervisor" } });
      if (scenario === "handshake") {
        await assert.rejects(start, { status: 409, code: "TRAINER_EXIT_UNCONFIRMED" });
        await rm(path.join(directory, "me-runner-state.json"));
      } else {
        const job = await start;
        await manager.handleExit(manager.getInternal(job.id), 1, null);
      }
      live.delete(811);
      await manager.refreshTrainerExits();
      assert.equal(manager.list()[0].exitUnconfirmed, true);
      assert.equal(manager.locks.has("workspace:model"), true);
      live.clear();
      await manager.refreshTrainerExits();
      assert.equal(manager.list()[0].exitUnconfirmed, false);
      assert.equal(manager.locks.has("workspace:model"), false);
    }
  });

for (const [commandId, restarts, status] of [
  ["train.me", 1, "running"], ["train.tae", 2, "running"],
  ["train.tae", 1, "failed"], ["train.me", 2, "exited"],
]) {
  test(`${commandId} keeps the Python PID across ${restarts} restart(s) with a stale ${status} supervisor`,
    { skip: !isolated, timeout: 10_000 }, async t => {
      const id = `reattach-${Date.now()}`;
      const directory = jobDirectory(id);
      await mkdir(directory, { recursive: true });
      t.after(() => rm(directory, { recursive: true, force: true }));
      const metadata = path.join(directory, "metadata.json");
      const state = path.join(directory, "me-runner-state.json");
      const heartbeat = path.join(directory, "trainer-heartbeat.json");
      const at = new Date(Date.now() - 60_000).toISOString();
      const stopping = status === "exited";
      const live = new Set([302]);
      const isProcessAlive = pid => live.has(pid);
      const createManager = () => new JobManager({
        isProcessAlive, trainingEvaluationManager: { initialize: async () => {} },
        meRunnerFactory: async options => {
          assert.equal(options.attach, true);
          const runner = await createMeDetachedRunner(options);
          runner.processAliveImpl = isProcessAlive;
          return runner;
        },
      });
      // A single restart recovers the heartbeat PID from active metadata. On
      // two restarts only the first recovery ever sees that independent PID.
      await writeFile(metadata, JSON.stringify({
        id, commandId, state: stopping ? "stopping" : "running", meSupervisorToken: "ours", pid: restarts === 1 ? 302 : 301,
        stopReason: stopping ? "safe-stop" : null, stopRequestedAt: stopping ? at : null,
        createdAt: at, startedAt: at, sequence: 0, parameters: { forceModelName: "model-a" },
        locks: ["workspace:model", "gpu"], workspaceAccess: [{ path: "data_src/aligned", mode: "read" }],
      }));
      if (restarts === 2) {
        await writeFile(state, "{");
        await writeFile(heartbeat, JSON.stringify({ pid: 302, at }));
        const first = createManager();
        await first.initialize();
        await first.flushAll();
        const stored = JSON.parse(await readFile(metadata, "utf8"));
        assert.equal(stored.exitUnconfirmed, true);
        assert.ok(stored.pendingProcessIds.includes(302));
      }
      await writeFile(heartbeat, "{");
      if (stopping) {
        // Even a matching close receipt cannot confirm a save before Python exits.
        await writeFile(path.join(directory, "control-ack.json"), JSON.stringify({
          operation: "close", status: "completed", requestedAt: at,
          checkpoint: path.join(PATHS.workspaceRoot, "model", "model-a", "me.pt"),
        }));
      }
      await writeFile(state, JSON.stringify({
        token: "ours", supervisorPid: 300, launcherPid: 301, status, updatedAt: at, exitCode: stopping ? 0 : 1,
      }));
      const manager = createManager();
      const finished = new Promise(resolve => manager.on("event", event => {
        if (event.jobId === id && event.type === "job.finished") resolve();
      }));
      await manager.initialize();
      await finished;
      await manager.waitForWrites(id);
      assert.equal(manager.get(id).exitUnconfirmed, true);
      assert.equal(manager.get(id).state, "orphaned");
      if (stopping) assert.equal(manager.get(id).stopReason, "safe-stop-unconfirmed");
      assert.ok(JSON.parse(await readFile(metadata, "utf8")).pendingProcessIds.includes(302));
      assert.equal(manager.locks.get("workspace:model"), id);
      assert.equal(manager.locks.get("gpu"), id);
      const writes = [{ path: "data_src/aligned", mode: "write" }];
      assert.throws(() => manager.assertAvailable([], writes), { code: "RESOURCE_LOCKED" });
      const server = new RuntimeServer({ jobManager: manager,
        modelBackupManager: { restore: () => assert.fail("must protect model") } });
      assert.equal((await request(server, "/api/models/model-a/backups/restore", {})).status, 409);
      assert.equal((await request(server, "/api/projects/next/activate", {})).status, 409);
      live.delete(302);
      await manager.refreshTrainerExits();
      assert.equal(manager.get(id).exitUnconfirmed, false);
      if (stopping) assert.equal(manager.get(id).stopReason, "safe-stop-unconfirmed");
      assert.equal(manager.locks.has("workspace:model"), false);
      assert.equal(manager.locks.has("gpu"), false);
      manager.assertAvailable([], writes);
      await manager.flushAll();
    });
}

for (const [commandId, brokenState] of [
  ["train.me", JSON.stringify({ token: "foreign", status: "exited", exitCode: 0 })],
  ["train.tae", "{"],
]) {
  test(`${commandId} orphan guards survive a second restart, block restore and release only on exit`,
    { skip: !isolated }, async t => {
      const id = `orphan-${Date.now()}`;
      const directory = jobDirectory(id);
      await mkdir(directory, { recursive: true });
      t.after(() => rm(directory, { recursive: true, force: true }));
      const metadata = path.join(directory, "metadata.json");
      const now = new Date().toISOString();
      await writeFile(metadata, JSON.stringify({
        id, commandId, category: "training", state: "stopping", meSupervisorToken: "ours",
        parameters: { forceModelName: "model-a" }, locks: ["workspace:model", "gpu"], sequence: 0,
        createdAt: now, startedAt: now, stopReason: "safe-stop", stopRequestedAt: now, pid: 301,
      }));
      await writeFile(path.join(directory, "me-runner-state.json"), brokenState);
      await writeFile(path.join(directory, "trainer-heartbeat.json"), JSON.stringify({ pid: 302, at: now }));
      const live = new Set([301, 302]);
      let manager;
      for (let restart = 0; restart < 2; restart++) {
        manager = new JobManager({ isProcessAlive: pid => live.has(pid),
          trainingEvaluationManager: { initialize: async () => {} } });
        await manager.initialize();
        const job = manager.get(id);
        assert.equal(job.state, "orphaned");
        assert.equal(job.exitUnconfirmed, true);
        assert.equal(job.endedAt, null);
        assert.equal(manager.locks.get("workspace:model"), id);
        assert.equal(JSON.parse(await readFile(metadata, "utf8")).exitUnconfirmed, true);
        const server = new RuntimeServer({ jobManager: manager,
          modelBackupManager: { list: async () => [], restore: () => assert.fail("must protect model") } });
        assert.equal((await request(server, "/api/models/model-a/backups")).status, 200);
        assert.equal((await request(server, "/api/models/model-a/backups/restore", {})).status, 409);
        assert.equal((await request(server, "/api/projects/next/activate", {})).status, 409);
        assert.equal((await request(server, `/api/jobs/${id}/retry`, {})).status, 409);
        await assert.rejects(manager.start(commandId, { launchMode: "guided", parameters: job.parameters }),
          { code: "TRAINER_EXIT_UNCONFIRMED" });
        // Keep unrelated history out of this archive operation.
        const others = manager.jobs;
        manager.jobs = new Map([[id, manager.getInternal(id)]]);
        assert.equal((await manager.archiveCompleted({preview:await manager.previewArchive()})).archived, 0);
        manager.jobs = others;
        live.delete(301);
        await manager.flushAll();
      }
      live.clear();
      await manager.refreshTrainerExits();
      assert.equal(manager.get(id).exitUnconfirmed, false);
      assert.ok(manager.get(id).endedAt);
      assert.equal(manager.get(id).stopReason, "safe-stop-unconfirmed");
      assert.equal(manager.locks.has("workspace:model"), false);
      const server = new RuntimeServer({ jobManager: manager,
        modelBackupManager: { restore: async () => "restored" } });
      assert.equal((await request(server, "/api/models/model-a/backups/restore", {})).status, 200);
      await manager.flushAll();
    });
}

test("workflow-owned outcomes are retained, and a signal cannot claim process success", {skip:!isolated}, async t => {
  const manager = new JobManager({
    runnerFactory: () => ({pid:7654, onData(){}, onExit(){}, dispose(){}}),
  });
  const job = await manager.start("src.sort_faces", { launchMode:"guided",parameters:{dryRun:true} });
  const internal = manager.getInternal(job.id);
  t.after(async () => {
    await manager.flushJob(internal);
    await rm(internal.directory, {recursive:true,force:true});
  });
  await manager.handleExit(internal,0,"SIGTERM");
  assert.equal(manager.get(job.id).state,"failed");
  const preview = await manager.previewArchive({preserveId:job.id});
  assert.equal((await manager.archiveCompleted({preserveId:job.id,preview})).archived,0);
  assert.ok(manager.get(job.id));
});

test("pre-launch manifest failure never creates an unknown job, restart twice remains writable", {skip:!isolated}, async t=>{
  const {prepareJobDirectory}=await import("../server/job-preparation.mjs");
  const {writeJsonFileAtomic}=await import("../server/atomic-json.mjs");
  const {randomUUID}=await import("node:crypto");
  const ids=[];
  t.after(async()=>{for(const id of ids)await rm(jobDirectory(id),{recursive:true,force:true});});
  for(const failAt of ["merge-source.json","metadata.json",null]){
    const id=randomUUID();
    ids.push(id);
    const pending=prepareJobDirectory({id,createdAt:new Date().toISOString(),commandId:"merge.me",sequence:0},
      {source:"synthetic"},async (file,...args)=>{
        if(path.basename(file)===failAt)throw new Error("simulated disk full");
        return writeJsonFileAtomic(file,...args);
      });
    if(failAt)await assert.rejects(pending,/disk full/);else await pending;
    for(let i=0;i<2;i++){
      const manager=new JobManager();
      await manager.initialize();
      if(failAt)assert.equal(manager.jobs.has(id),false);
      else assert.equal(manager.get(id).state,"failed");
      assert.equal(manager.unresolved.has(id),false);
      manager.assertAvailable([],[]);
    }
  }
});
