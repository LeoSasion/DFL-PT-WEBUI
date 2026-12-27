import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { readFile, realpath, writeFile } from "node:fs/promises";
import path from "node:path";
import { Readable } from "node:stream";
import test from "node:test";
import { RuntimeServer } from "../server/app-server.mjs";
import { JobManager } from "../server/job-manager.mjs";
import { workflowArchiveExclusions } from "../server/workflow-manager.mjs";
import { listUnconfirmedSubmissions } from "../server/job-submissions.mjs";
import { PATHS } from "../server/paths.mjs";

const tmp = process.env.DFLSN_ISOLATED_TEST_ROOT;
const isolated = tmp && path.basename(tmp).startsWith("dflsn-webui-tests-") &&
  await realpath(PATHS.workspaceRoot) === await realpath(path.join(tmp,"repo","workspace"));
const scope = server => ({ "x-dfl-project":"default","x-dfl-instance":server.instanceId });
const sort = () => ({ commandId:"src.sort_faces", requestId:crypto.randomUUID(), parameters:{dryRun:true},launchMode:"guided" });
const lookup = body => "/api/job-submissions/" + body.requestId;
async function request(server, url, body, headers = scope(server)) {
  const req = Readable.from(body ? [Buffer.from(JSON.stringify(body))] : []);
  Object.assign(req,{ url,method:body ? "POST":"GET",
    headers:{cookie:"dfl_web_session=" + server.sessionToken, ...headers} });
  const res = { writeHead(status){ this.status=status; },end(data){ Object.assign(this,JSON.parse(data)); } };
  await server.handleRequest(req,res);
  return res;
}

test("all writes require both marks, even with a valid replacement session", {skip:!isolated}, async () => {
  const server = new RuntimeServer({jobManager:{}});
  for (const endpoint of ["/api/jobs","/api/jobs/previous/retry","/api/jobs/archive-completed",
    "/api/workspace/import/dst","/api/desk/workflow","/api/projects","/api/operations"]) {
    for (const headers of [{},{...scope(server),"x-dfl-project":"other"},{...scope(server),"x-dfl-instance":"old"}]) {
      const reply = await request(server,endpoint,sort(),headers);
      assert.equal(reply.status,409);
      assert.equal(reply.error.code,"PROJECT_CHANGED");
    }
  }
  assert.equal((await request(server,"/api/jobs",{commandId:"src.sort_faces"})).error.code,"SUBMISSION_ID_INVALID");
});

test("same intent starts once including retry, restart, lost receipt and archive", {skip:!isolated}, async () => {
  let starts = 0;
  const create = () => new JobManager({ runnerFactory() {
    starts++;
    return { onData(){}, onExit(){}, dispose(){} };
  } });
  const manager = create(), server = new RuntimeServer({jobManager:manager});
  const body = sort();
  const [a,b,c] = await Promise.all([body,{...body}, {...body,parameters:{dryRun:false}}].map(v=>request(server,"/api/jobs",v)));
  assert.equal(a.status,201);
  assert.equal(b.data.id,a.data.id);
  assert.equal(c.error.code,"SUBMISSION_CONFLICT");
  assert.equal(starts,1);
  const {commandId,requestId,launchMode,parameters} = body;
  assert.equal((await request(server,"/api/jobs",{parameters,launchMode,requestId,commandId})).data.id,a.data.id);
  await manager.handleExit(manager.getInternal(a.data.id),1,null);
  const route = "/api/jobs/" + a.data.id + "/retry", retry = {requestId:crypto.randomUUID()};
  const [first,second] = await Promise.all([request(server,route,retry),request(server,route,retry)]);
  assert.equal(first.data.id,second.data.id);
  assert.equal(starts,2);
  assert.equal((await request(server,route,{...retry,cols:96})).error.code,"SUBMISSION_CONFLICT");
  await manager.handleExit(manager.getInternal(first.data.id),1,null);
  // Simulate abrupt termination after durable metadata but before receipt.
  const file = path.join(PATHS.runtimeRoot,"job-submissions",retry.requestId+".json");
  const intent = JSON.parse(await readFile(file,"utf8"));
  delete intent.jobId;
  await writeFile(file,JSON.stringify({...intent,status:"pending"}));
  const restarted = create();
  await restarted.initialize();
  const reloaded = new RuntimeServer({jobManager:restarted});
  assert.equal((await request(reloaded,lookup(retry))).data.jobId,first.data.id);
  assert.equal((await request(reloaded,route,retry)).data.id,first.data.id);
  assert.equal((await request(reloaded,"/api/jobs",body)).data.id,a.data.id);
  // Model the archive boundary without touching any other test's logs.
  restarted.jobs.delete(a.data.id);
  assert.equal((await request(reloaded,lookup(body))).data.status,"unavailable");
  assert.equal((await request(reloaded,"/api/jobs",body)).error.code,"SUBMISSION_UNKNOWN");
  assert.equal(starts,2);
});

test("unfinished ME and TAE merges keep their preview only while it is still required", () => {
  for (const arch of ["me","tae"]) {
    const sample={id:"merge.preview_"+arch,jobId:"preview"};
    const run={index:1,steps:[{id:sample.id},{id:"merge."+arch},{id:"encode.mp4"}],results:[sample]};
    assert.deepEqual(workflowArchiveExclusions({...run,status:"review"}),["preview"]);
    for (const status of ["running","checking","failed","interrupted"])
      assert.deepEqual(workflowArchiveExclusions({...run,status,jobId:"attempt"}),["attempt","preview"]);
    assert.deepEqual(workflowArchiveExclusions({...run,status:"ended",jobId:"attempt"}),[]);
    assert.deepEqual(workflowArchiveExclusions({...run,status:"running",index:2,jobId:"export",
      results:[sample,{id:"merge."+arch,jobId:"attempt"}]}),["export"]);
    assert.deepEqual(workflowArchiveExclusions({...run,status:"complete",jobId:"export"}),[]);
  }
});

test("archive commits only previewed IDs and retains damaged or pending evidence after restart", {skip:!isolated}, async () => {
  const manager = new JobManager({runnerFactory:()=>({onData(){},onExit(){},dispose(){}})});
  const server = new RuntimeServer({jobManager:manager});
  const endpoint = "/api/jobs/archive-completed";
  const preview = async () => (await request(server,endpoint)).data;
  async function complete() {
    const body = sort();
    const job = (await request(server,"/api/jobs",body)).data;
    await manager.handleExit(manager.getInternal(job.id),1,null);
    return {body,id:job.id,file:path.join(PATHS.runtimeRoot,"job-submissions",body.requestId+".json")};
  }
  const a = await complete();
  const first = await preview();
  assert.deepEqual(first.jobIds,[a.id]);
  const b = await complete();
  assert.equal((await request(server,endpoint,{})).error.code,"ARCHIVE_STALE");
  assert.equal((await request(server,endpoint,{...first,jobIds:[b.id]})).error.code,"ARCHIVE_STALE");
  assert.equal((await request(server,endpoint,first)).data.archived,1);
  assert.deepEqual((await preview()).jobIds,[b.id]);
  assert.equal((await request(server,endpoint,first)).error.code,"ARCHIVE_STALE");
  assert.equal((await request(server,lookup(a.body))).data.jobId,a.id);
  const c = await complete();
  const both = await preview();
  const record = JSON.parse(await readFile(b.file,"utf8"));
  delete record.jobId;
  await writeFile(b.file,JSON.stringify({...record,status:"pending"}));
  await writeFile(c.file,"{");
  assert.equal((await request(server,endpoint,both)).error.code,"ARCHIVE_STALE");
  assert.deepEqual((await preview()).jobIds,[]);
  assert.equal((await preview()).retained,2);
  const restarted = new JobManager();
  await restarted.initialize();
  const reloaded = new RuntimeServer({jobManager:restarted});
  for (const [job,status] of [[b,"accepted"],[c,"damaged"]]) {
    const result = (await request(reloaded,lookup(job.body))).data;
    assert.equal(result.status,status);
    assert.equal(result.jobId,job.id);
  }
});

test("a hard stop before job creation never replays, corrupt reservations are visible", {skip:!isolated}, async () => {
  const body = sort();
  const child = spawnSync(process.execPath,["--input-type=module","-e",`
    import { submitOnce } from './server/job-submissions.mjs';
    await submitOnce({submitJob:fn=>fn()},${JSON.stringify(body)},null,()=>process.exit(27));
  `],{windowsHide:true,encoding:"utf8",timeout:10000});
  assert.equal(child.status,27,child.stderr);
  const manager = { list:()=>[], start(){ assert.fail("must not retry"); } };
  const server = new RuntimeServer({jobManager:manager});
  assert.equal((await request(server,lookup(body))).data.status,"unknown");
  assert.equal((await request(server,"/api/jobs",body)).error.code,"SUBMISSION_UNKNOWN");
  const find = async () => (await listUnconfirmedSubmissions(manager)).find(r=>r.requestId===body.requestId);
  assert.equal((await find()).status,"unknown");
  const file = path.join(PATHS.runtimeRoot,"job-submissions",body.requestId+".json");
  await writeFile(file,"{");
  assert.equal((await find()).status,"damaged");
  assert.equal((await request(server,lookup(body))).data.status,"damaged");
  const original = {id:"original",submissionId:body.requestId,state:"succeeded"};
  manager.list = () => [original];
  const recovered = (await request(server,lookup(body))).data;
  assert.equal(recovered.status,"damaged");
  assert.equal(recovered.job.id,original.id);
  manager.list = () => [original,{...original,id:"second"}];
  assert.equal((await request(server,lookup(body))).data.jobId,undefined);
  assert.notEqual((await request(server,"/api/jobs",body)).status,201);
  assert.equal(await readFile(file,"utf8"),"{");
});

test("a failed stop retains the same process, rejects stale retries and never signals a recovered PID",
  {skip:!isolated}, async () => {
    let alive = true, failWrite = false, kills = 0;
    const manager = new JobManager({
      runnerFactory:()=>({pid:45678,onData(){},onExit(){},dispose(){},
        kill(){ if (++kills === 1) throw Error("temporary failure"); }}),
      isProcessAlive:()=>alive,
      metadataWriter:async (file,row) => {
        if (failWrite) throw Error("ENOSPC");
        await writeFile(file, JSON.stringify(row));
      },
    });
    const {id} = await manager.start("src.sort_faces",{launchMode:"guided"});
    failWrite = true;
    const failed = await manager.control(id,"force-kill");
    assert.equal(failed.state,"stopping");
    assert.match(failed.stopIssue,/未发送/);
    assert.equal(kills,0);
    assert.ok(manager.pathReservations.has(id));
    failWrite = false;
    const retry = await manager.control(id,"force-kill",failed.stopRetryId);
    assert.notEqual(retry.stopRetryId,failed.stopRetryId);
    assert.match(retry.stopIssue,/未确认/);
    await assert.rejects(manager.control(id,"force-kill",failed.stopRetryId),{code:"STOP_REVIEW_REQUIRED"});
    const sent = await manager.control(id,"force-kill",retry.stopRetryId);
    assert.equal(sent.stopRetryId,null);
    assert.equal(kills,2);
    await assert.rejects(manager.control(id,"force-kill"),{code:"STOP_REVIEW_REQUIRED"});
    // No exit callback arrives. The timeout permits review, never an automatic kill.
    for (let n=0;n<70 && !manager.get(id).stopRetryId;n++) await new Promise(resolve=>setTimeout(resolve,100));
    assert.match(manager.get(id).stopIssue,/退出回执/);
    assert.equal(kills,2);
    assert.ok(manager.pathReservations.has(id));
    await manager.waitForWrites(id);
    const restarted = new JobManager({isProcessAlive:pid=>pid===45678 && alive});
    await restarted.initialize();
    assert.equal(restarted.get(id).exitUnconfirmed,true);
    await assert.rejects(restarted.control(id,"force-kill"),{code:"JOB_NOT_RUNNING"});
    alive = false;
    await manager.refreshTrainerExits();
    assert.equal(manager.get(id).state,"orphaned");
    assert.equal(manager.pathReservations.has(id),false);
    await restarted.refreshTrainerExits();
    assert.equal(restarted.get(id).exitUnconfirmed,false);
    assert.equal(restarted.pathReservations.has(id),false);
    assert.equal(kills,2);
  });
