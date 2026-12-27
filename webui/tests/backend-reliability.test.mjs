import assert from "node:assert/strict";
import { EventEmitter, once } from "node:events";
import { connect } from "node:net";
import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import {
  LARGE_UPLOAD_REQUEST_TIMEOUT_MS,
  PROJECT_RESTART_RETRY_MS,
  RuntimeServer,
} from "../server/app-server.mjs";
import { JobManager } from "../server/job-manager.mjs";
import { loadJobRecord } from "../server/job-occupancy.mjs";
import { PATHS, jobDirectory } from "../server/paths.mjs";
import { readUtf8Tail } from "../server/job-logs.mjs";
import { OutputParser } from "../server/output-parser.mjs";
import { ProjectManager } from "../server/project-manager.mjs";
import {
  classifyServiceExit,
  PLANNED_RESTART_EXIT_CODE,
} from "../scripts/local-manager.mjs";

function createStoredJob(directory, overrides = {}) {
  return {
    id: "job-reliability",
    commandId: "test.command",
    label: "Reliability test",
    shortLabel: "Test",
    profile: "current",
    category: "test",
    launchMode: "guided",
    parameters: {},
    controls: [],
    locks: [],
    state: "running",
    pid: 123,
    exitCode: null,
    signal: null,
    sequence: 0,
    createdAt: new Date(0).toISOString(),
    startedAt: new Date(0).toISOString(),
    endedAt: null,
    stopReason: null,
    commandLine: "test",
    error: null,
    latestPrompt: null,
    latestMetric: null,
    latestProgress: null,
    previewVersion: null,
    latestEvaluationSnapshotId: null,
    evaluation: null,
    directory,
    metadataFile: path.join(directory, "metadata.json"),
    eventsFile: path.join(directory, "events.ndjson"),
    controlFile: path.join(directory, "control.jsonl"),
    previewFile: path.join(directory, "preview.png"),
    runner: null,
    parser: null,
    events: [],
    writeChain: Promise.resolve(),
    metadataWriteChain: Promise.resolve(),
    metadataTimer: null,
    metadataScheduledPromise: null,
    metadataScheduledResolve: null,
    metadataScheduledReject: null,
    currentEventBytes: 0,
    eventSegmentIndex: 0,
    previewTimer: null,
    stopTimer: null,
    artifactPollPending: false,
    evaluationSnapshotIds: new Set(),
    ...overrides,
  };
}

test("planned exit 75 restarts immediately without increasing crash history", () => {
  const now = 10_000;
  const failures = [8_000, 9_000];
  const planned = classifyServiceExit({
    code: PLANNED_RESTART_EXIT_CODE,
    signal: null,
    failures,
    now,
  });
  assert.equal(planned.plannedRestart, true);
  assert.equal(planned.delay, 0);
  assert.equal(planned.shouldStopSupervisor, false);
  assert.deepEqual(planned.failures, failures);

  const crashed = classifyServiceExit({ code: 1, signal: null, failures, now });
  assert.equal(crashed.plannedRestart, false);
  assert.equal(crashed.delay, 2000);
  assert.deepEqual(crashed.failures, [...failures, now]);
});

test("project registry serializes concurrent creates and commits one unique record", async (t) => {
  const root = await mkdtemp(path.join(os.tmpdir(), "dfl-project-race-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const options = {
    registryRoot: path.join(root, "registry"),
    registryFile: path.join(root, "registry", "projects.json"),
    managedRoot: path.join(root, "workspaces"),
    legacyWorkspace: path.join(root, "legacy"),
  };
  await mkdir(options.legacyWorkspace, { recursive: true });
  const first = new ProjectManager(options);
  const second = new ProjectManager(options);
  const results = await Promise.allSettled([
    first.create({ name: "Concurrent project", id: "concurrent-project" }),
    second.create({ name: "Concurrent project", id: "concurrent-project" }),
  ]);
  assert.equal(results.filter((result) => result.status === "fulfilled").length, 1);
  const rejection = results.find((result) => result.status === "rejected");
  assert.equal(rejection.reason.code, "PROJECT_EXISTS");
  const listed = await first.list();
  assert.equal(listed.projects.filter((project) => project.id === "concurrent-project").length, 1);
});

test("job logs rotate and reconnect reads remain bounded to the newest events", async (t) => {
  const root = await mkdtemp(path.join(os.tmpdir(), "dfl-job-log-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const manager = new JobManager({
    eventSegmentBytes: 1024,
    eventReadLimit: 5,
    eventReadBytes: 2048,
    metadataWriter: async () => {},
  });
  const job = createStoredJob(root);
  manager.jobs.set(job.id, job);
  for (let index = 1; index <= 20; index += 1) {
    manager.record(job, "terminal.output", {
      index,
      data: `${String(index).padStart(2, "0")}:${"x".repeat(280)}`,
    });
  }
  await manager.waitForWrites(job.id);
  const files = await readdir(root);
  assert.ok(files.some((name) => /^events\.\d{6}\.ndjson$/.test(name)));
  const events = await manager.eventsAfter(job.id, 0);
  assert.deepEqual(events.map((event) => event.sequence), [16, 17, 18, 19, 20]);
  assert.deepEqual(events.map((event) => event.payload.index), [16, 17, 18, 19, 20]);
});

test("raw typing cannot answer a later question or paste multiple lines into the PTY", async t => {
  const root = await mkdtemp(path.join(os.tmpdir(), "dfl-question-"));
  t.after(() => rm(root, {recursive:true,force:true}));
  const manager = new JobManager({metadataWriter:async()=>{}});
  const writes = [];
  const job = createStoredJob(root,{runner:{write:data=>writes.push(data)},parser:new OutputParser()});
  manager.jobs.set(job.id,job);
  await manager.sendInput(job.id,"a");
  manager.handleOutput(job,"[5] : ");
  const first = job.promptInfo.id;
  await manager.sendInput(job.id,"4",{promptId:first});
  await manager.sendInput(job.id,"\r",{promptId:first});
  manager.handleOutput(job,"[5] : ");
  const second = job.promptInfo.id;
  assert.notEqual(first,second);
  await assert.rejects(manager.sendInput(job.id,"\r"),{code:"STALE_PROMPT"});
  await assert.rejects(manager.sendInput(job.id,"2\r",{promptId:first}),{code:"STALE_PROMPT"});
  for (const input of ["1\r2","1\n2\n","1\r\n2\r\n","\r\r"])
    await assert.rejects(manager.sendInput(job.id,input,{promptId:second}),{code:"MULTILINE_INPUT"});
  await manager.sendInput(job.id,"6\r\n",{promptId:second});
  assert.deepEqual(writes,["a","4","\r","6\r"]);
  job.state = "waiting_input";
  job.promptInfo = {kind:"number"};
  await assert.rejects(manager.sendInput(job.id,"9\r"),{code:"STALE_PROMPT"});
  await manager.waitForWrites(job.id);
});

test("accepted confirmation survives metadata failure and duplicate delivery", async t => {
  const root = await mkdtemp(path.join(os.tmpdir(), "dfl-input-receipt-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const manager = new JobManager({ metadataWriter: async () => { throw new Error("disk full"); } });
  const warnings = [], writes = [];
  manager.on("warning", message => warnings.push(message));
  const job = createStoredJob(root, {
    runner: { write: data => writes.push(data) }, state: "waiting_input",
    promptInfo: { kind: "confirm", id: 1 }, confirmationToken: "1234abcd",
  });
  manager.jobs.set(job.id, job);
  const answer = { requestId: "same", promptId: 1, answer: true };
  const result = await manager.sendInput(job.id, undefined, answer);
  assert.equal(result.lastInputId, "same");
  assert.equal(result.promptInfo, null);
  await manager.sendInput(job.id, undefined, answer);
  await assert.rejects(manager.sendInput(job.id, undefined, { ...answer, requestId: "late" }),
    { code: "STALE_PROMPT" });
  assert.deepEqual(writes, ["y:1234abcd\r"]);
  assert.equal(warnings[0].error.message, "disk full");
  await job.writeChain;
});

test("metadata writes coalesce during output bursts and force-flush terminal state", async (t) => {
  const root = await mkdtemp(path.join(os.tmpdir(), "dfl-job-metadata-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const writes = [];
  const manager = new JobManager({
    metadataFlushMs: 30,
    metadataWriter: async (_target, value) => {
      writes.push({ state: value.state, sequence: value.sequence });
    },
  });
  const job = createStoredJob(root);
  manager.jobs.set(job.id, job);
  job.sequence = 1;
  await Promise.all(Array.from({ length: 8 }, () => manager.persist(job)));
  assert.equal(writes.length, 1);
  job.state = "succeeded";
  job.sequence = 2;
  await manager.persist(job, { force: true });
  assert.equal(writes.length, 2);
  assert.deepEqual(writes.at(-1), { state: "succeeded", sequence: 2 });
});

class StubJobManager extends EventEmitter {
  constructor(jobs = []) {
    super();
    this.jobs = jobs;
    this.flushCount = 0;
  }

  async initialize() {}

  list() {
    return this.jobs;
  }

  activeJobs() {
    return this.jobs.filter((job) => ["queued", "starting", "running", "waiting_input", "stopping"].includes(job.state));
  }

  async flushAll() {
    this.flushCount += 1;
  }
}

test("analysis stays cancellable on the original project until activation is safe", async () => {
  const rows = [{id:"analysis-1",status:"running",kind:"roles",label:"SRC 角色分组"}];
  let writes = 0;
  const server = new RuntimeServer({
    jobManager:new StubJobManager(),
    operationManager:{ list:()=>rows, cancel:async () => {rows.length=0;} },
    projectManager:{ activate:async id => {writes++; return {id,restartRequired:false};} },
  });
  const activate = () => server.handleApi({method:"POST"},{
    writeHead(){},setHeader(){},end(){},
  },new URL("http://127.0.0.1/api/projects/other/activate"));
  await assert.rejects(activate, e => e.code==="PROJECT_OPERATION_BUSY" && e.details.operationIds[0]==="analysis-1");
  assert.equal(writes,0);
  assert.equal(Boolean(server.projectRestartPending),false);
  await server.operationManager.cancel("analysis-1");
  await activate();
  assert.equal(writes,1);
});

test("bounded history retains active and selected jobs, invalidating a full view after archive or restart", () => {
  const manager = new JobManager();
  for (let i=0;i<1005;i++) {
    const id = "history-"+i;
    manager.jobs.set(id,{id, commandId:"src.extract_faces", state:i===0?"running":"succeeded",
      historyOnly:i>=3, createdAt:new Date(1700000000000+i).toISOString()});
  }
  const first=manager.recent("history-1");
  assert.equal(first.total,1005);
  assert.equal(first.jobs.length,122);
  assert.ok(first.jobs.some(row=>row.id==="history-0"));
  assert.ok(first.jobs.some(row=>row.id==="history-1"));
  const full=manager.history(null,"one");
  assert.equal(full.jobs.length,1005);
  assert.deepEqual(manager.history(full.version,"one").jobs.map(row=>row.id),["history-0","history-1","history-2"]);
  assert.equal(manager.history(full.version,"two").retained,false);
  manager.jobs.delete("history-2");
  const updated=manager.history(full.version,"one");
  assert.equal(updated.retained,false);
  assert.equal(updated.jobs.length,1004);
});

const stubOperationManager = () => ({
  initialize: async () => {},
  list: () => [],
  get: () => null,
  cancel: async () => null,
});

test("runtime grants loopback video imports a long request window", async (t) => {
  const jobManager = new StubJobManager();
  const server = new RuntimeServer({
    jobManager,
    operationManager: stubOperationManager(),
    trainingEvaluationManager: { initialize: async () => {} },
  });
  t.after(() => server.stop());
  await server.start({ host: "127.0.0.1", port: 0 });
  assert.equal(server.httpServer.requestTimeout, LARGE_UPLOAD_REQUEST_TIMEOUT_MS);
  assert.ok(server.httpServer.requestTimeout > 5 * 60 * 1000);
});

test("planned restart releases unused TCP connections and drains active HTTP responses", async (t) => {
  const server = new RuntimeServer({
    jobManager: new StubJobManager(),
    operationManager: stubOperationManager(),
    trainingEvaluationManager: { initialize: async () => {} },
  });
  let response, stopping;
  server.handleRequest = (_request, res) => {
    response = res;
    res.write("first");
  };
  const { port } = await server.start({ port: 0 });
  const accepted = once(server.httpServer, "connection");
  const idle = connect(port, "127.0.0.1");
  t.after(async () => {
    idle.destroy();
    response?.end();
    await (stopping ?? server.stop());
  });
  idle.resume();
  await accepted;
  const active = await fetch(`http://127.0.0.1:${port}/stream`);
  assert.equal(active.headers.get("connection"), "keep-alive");
  const closed = once(idle, "close", { signal: AbortSignal.timeout(3000) });
  stopping = server.stop({ plannedRestart: true });
  await closed;
  assert.equal(server.httpServer.listening, false);
  assert.equal(response.destroyed, false);
  const drained = once(response.socket, "close", { signal: AbortSignal.timeout(3000) });
  response.end("-last");
  assert.equal(await active.text(), "first-last");
  await drained;
  await stopping;
});

test("planned runtime restart refuses to abandon active jobs", async () => {
  const activeManager = new StubJobManager([{ id: "active-1", state: "running" }]);
  const activeServer = new RuntimeServer({ jobManager: activeManager });
  await assert.rejects(
    () => activeServer.stop({ plannedRestart: true }),
    (error) => error.code === "RUNTIME_RESTART_JOB_BUSY" && error.details.jobIds[0] === "active-1",
  );

  let exitCode = null;
  const idleManager = new StubJobManager();
  const idleServer = new RuntimeServer({
    jobManager: idleManager,
    requestProcessExit: (code) => {
      exitCode = code;
    },
  });
  idleServer.scheduleProjectRestart({ restartRequired: true });
  await new Promise((resolve) => setTimeout(resolve, 300));
  assert.equal(exitCode, PLANNED_RESTART_EXIT_CODE);
  assert.equal(idleManager.flushCount, 1);

  const meManager = new StubJobManager([{
    id: "me-running", commandId: "train.me", state: "running", runtimeIndependent: true,
  }]);
  const meServer = new RuntimeServer({ jobManager: meManager });
  await meServer.stop({ plannedRestart: true });
  assert.equal(meManager.flushCount, 1);

  const legacyMeServer = new RuntimeServer({ jobManager: new StubJobManager([{
    id: "old-me", commandId: "train.me", state: "running", runtimeIndependent: false,
  }]) });
  await assert.rejects(() => legacyMeServer.stop({ plannedRestart: true }), {
    code: "RUNTIME_RESTART_JOB_BUSY",
  });
});

test("scheduled project restart waits for active work and retries without warning spam", async () => {
  const jobs = new StubJobManager([{ id: "active-1", state: "running" }]);
  let warnings = 0;
  jobs.on("warning", () => {
    warnings += 1;
  });
  let exitCode = null;
  const server = new RuntimeServer({
    jobManager: jobs,
    operationManager: stubOperationManager(),
    projectRestartRetryMs: 500,
    requestProcessExit: (code) => {
      exitCode = code;
    },
  });
  server.scheduleProjectRestart({ restartRequired: true });
  await new Promise((resolve) => setTimeout(resolve, 300));
  assert.equal(exitCode, null);
  assert.equal(server.projectRestartPending, true);
  assert.equal(warnings, 1);

  jobs.jobs[0].state = "succeeded";
  await new Promise((resolve) => setTimeout(resolve, 550));
  assert.equal(exitCode, PLANNED_RESTART_EXIT_CODE);
  assert.equal(jobs.flushCount, 1);
  assert.equal(warnings, 1);
  assert.ok(PROJECT_RESTART_RETRY_MS >= 1_000);
});

test("planned runtime restart refuses to interrupt background operations", async () => {
  const operationManager = {
    ...stubOperationManager(),
    list: () => [{ id: "op-active", status: "running" }],
  };
  const server = new RuntimeServer({
    jobManager: new StubJobManager(),
    operationManager,
  });
  await assert.rejects(
    () => server.stop({ plannedRestart: true }),
    (error) => error.code === "RUNTIME_RESTART_OPERATION_BUSY"
      && error.details.operationIds[0] === "op-active",
  );
});

test("history cursors serve each terminal transition once, even with multiple viewers",()=>{
  const m=new JobManager();
  const before=m.history(null,"a");
  const job={id:"job-1",createdAt:new Date().toISOString(),state:"running"};
  m.jobs.set(job.id,job);
  const running=m.history(before.version,"a");
  assert.equal(running.retained,true);
  assert.equal(running.jobs[0].state,"running");
  job.state="succeeded"; job.historyOnly=true; m.jobs.touch(job);
  const done=m.history(running.version,"a");
  assert.equal(done.jobs[0].state,"succeeded");
  assert.equal(m.history(before.version,"a").jobs[0].state,"succeeded");
  assert.deepEqual(m.history(done.version,"a").jobs,[]);
  m.jobs.delete(job.id);
  m.jobs.set("job-2",{...job,id:"job-2"});
  assert.equal(m.history(done.version,"a").retained,false);
});


test("an expired history cursor resyncs without losing active jobs outside the delta window",async()=>{
  const {JobHistory}=await import("../server/job-history.mjs");
  const history=new JobHistory();
  const read=cursor=>history.snapshot(cursor,"server",job=>job.id,()=>[...history.keys()]);
  const running={id:"active",historyOnly:false};
  history.set(running.id,running);
  const expired=read(null);
  for(let i=0;i<4100;i++){
    const id=String(i);
    history.set(id,{id,historyOnly:true});
  }
  const full=read(expired.version);
  assert.equal(full.retained,false);
  assert.equal(full.jobs.length,4101);
  assert.equal(new Set(full.jobs).size,full.total);
  assert.deepEqual(read(full.version).jobs,["active"]);
  running.historyOnly=true;
  history.touch(running);
  const final=read(full.version);
  assert.deepEqual(final.jobs,["active"]);
  assert.deepEqual(read(final.version).jobs,[]);
  assert.equal(read(final.version+"0").retained,false);
  history.clear();
  assert.equal(read(final.version).retained,false);
  assert.equal(read(final.version).total,0);
});

test("a byte-limited log keeps a complete boundary line and removes partial UTF-8", async t => {
  const root = await mkdtemp(path.join(os.tmpdir(), "dfl-log-tail-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const file = path.join(root, "events.ndjson");
  const last = "中文\r\nlast\r\n";
  await writeFile(file, "first\r\n" + last);
  assert.equal(await readUtf8Tail(file, Buffer.byteLength(last)), last);
  assert.equal(await readUtf8Tail(file, Buffer.byteLength(last)-1), "last\r\n");
});

test("foreign, duplicate and broken log records cannot displace this job's recent output", async t => {
  const root = await mkdtemp(path.join(os.tmpdir(), "dfl-log-tail-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const manager = new JobManager({eventReadLimit: 3, metadataWriter:async()=>{}});
  const job = createStoredJob(root, {sequence:7});
  manager.jobs.set(job.id, job);
  const line = (sequence, jobId=job.id) => JSON.stringify({sequence,jobId,type:"terminal.output",payload:{data:String(sequence)}});
  await writeFile(path.join(root,"events.000001.ndjson"), [1,2,3,4,5].map(n=>line(n)).join("\r\n")+"\r\n");
  await writeFile(job.eventsFile,[line(6),line(6),line(7),line(7,"unrelated"),line(900),"{", "null",line(0,"other"),line(5)].join("\n"));
  assert.deepEqual((await manager.eventsAfter(job.id)).map(e=>[e.jobId,e.sequence]), [[job.id,5],[job.id,6],[job.id,7]]);
  assert.deepEqual((await manager.eventsAfter(job.id,5)).map(e=>e.sequence), [6,7]);
  assert.deepEqual(await manager.eventsAfter(job.id,7), []);
  // The duplicated cursor may be the only complete row after log rotation.
  await writeFile(path.join(root,"events.000002.ndjson"), [line(6),line(7)].join("\n"));
  await writeFile(job.eventsFile, line(5)+"\n{");
  assert.deepEqual((await manager.eventsAfter(job.id,5)).map(e=>e.sequence), [6,7]);
  job.state = "orphaned";
  assert.deepEqual((await manager.eventsAfter(job.id,5)).map(e=>e.sequence), [6,7]);
});


test("a missing or stale descriptor still serves matching output without confirming success", async t => {
  const root = await mkdtemp(path.join(os.tmpdir(), "dfl-log-recovery-"));
  t.after(() => rm(root, { recursive:true, force:true }));
  const manager = new JobManager({ metadataWriter:async()=>{} });
  const job = createStoredJob(root, { sequence:0, recoveryOnly:true, state:"orphaned", exitUnconfirmed:true });
  manager.jobs.set(job.id, job);
  const records = [
    {jobId:job.id, sequence:45, type:"terminal.output", payload:{data:"last known output"}},
    {jobId:"another", sequence:46, type:"terminal.output", payload:{data:"other task"}},
    {jobId:job.id, sequence:46, type:"job.finished", payload:{state:"succeeded"}}
  ].map(e => JSON.stringify(e)).join("\n");
  await writeFile(job.eventsFile,records);
  for (const [recoveryOnly,sequence] of [[true,0],[false,44]]) {
    Object.assign(job,{recoveryOnly,sequence});
    const events = await manager.eventsAfter(job.id,sequence);
    assert.equal(events.length,2);
    assert.equal(events[0].payload.data,"last known output");
    assert.equal(events[1].type,"terminal.incomplete");
    assert.deepEqual(await manager.eventsAfter(job.id,46),[]);
    assert.equal(job.state,"orphaned");
    assert.equal(job.exitUnconfirmed,true);
  }
  assert.equal(await readFile(job.eventsFile,"utf8"),records);
});



test("a torn or out-of-order legacy tail cannot release a workspace using an older receipt", {
  skip: !process.env.DFLSN_ISOLATED_TEST_ROOT,
}, async t => {
  const id = "torn-log-legacy";
  const folder = jobDirectory(id);
  assert.ok(PATHS.jobsRoot.startsWith(path.resolve(process.env.DFLSN_ISOLATED_TEST_ROOT)+path.sep));
  await mkdir(PATHS.jobsRoot,{recursive:true});
  await mkdir(folder);
  t.after(() => rm(folder, { recursive: true, force: true }));
  await writeFile(path.join(folder,"metadata.json"),"{",{flag:"wx"});
  const output = JSON.stringify({jobId:id,sequence:5,type:"terminal.output",payload:{data:"final line"}});
  const receipt = (sequence,jobId=id) => JSON.stringify({jobId,sequence,type:"job.finished",payload:{state:"succeeded"}});
  const file = path.join(folder,"events.ndjson");
  for (const [tail,held] of [[receipt(6)+"\r\n",false],[receipt(6),false],
    [receipt(6)+"\n{",true],[receipt(6)+"\n"+receipt(7,"other"),true],[receipt(4),true],[receipt(5),true]]) {
    await writeFile(file,output+"\n"+tail);
    const job = await loadJobRecord({id,claimed:false});
    assert.equal(job.recoveryOnly,true);
    assert.equal(job.exitUnconfirmed,held,tail);
    assert.equal(job.inputAllowed,false);
  }
});


test("the log byte budget is shared across segments and leaves complete recent lines on disk", async t => {
  const root = await mkdtemp(path.join(os.tmpdir(),"dfl-wide-tail-"));
  t.after(() => rm(root,{recursive:true,force:true}));
  const manager = new JobManager({metadataWriter:async()=>{}});
  const job = createStoredJob(root,{sequence:96});
  manager.jobs.set(job.id,job);
  const text = "汉".repeat(21000);
  for (let segment=0;segment<3;segment++) {
    const file = segment===2 ? job.eventsFile : path.join(root,"events.00000"+(segment+1)+".ndjson");
    const lines = Array.from({length:32},(_,i)=>JSON.stringify({
      jobId:job.id,sequence:segment*32+i+1,type:"terminal.output",payload:{data:text}
    }));
    await writeFile(file,lines.join("\n")+"\n");
  }
  const rows = await manager.eventsAfter(job.id);
  assert.ok(Buffer.byteLength(JSON.stringify(rows)) <= 4*1024*1024);
  assert.equal(rows.at(-1).sequence,96);
  assert.ok(rows.length>64 && rows.length<96);
  assert.ok(rows.every((row,i)=>row.sequence === 97-rows.length+i && row.payload.data===text));
  assert.deepEqual((await manager.eventsAfter(job.id,94)).map(row=>row.sequence),[95,96]);
  assert.equal((await readFile(path.join(root,"events.000001.ndjson"),"utf8")).trimEnd().split("\n").length,32);
});
