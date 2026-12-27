import { strict as assert } from "node:assert";
import { spawnSync } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { mkdir, open, readFile, readdir, realpath, rm, stat, writeFile } from "node:fs/promises";
import path from "node:path";
import test from "node:test";

const root = process.env.DFLSN_ISOLATED_TEST_ROOT;
test("delivery checks and preservation use isolated paired outputs", { skip: !root }, async t => {
  assert.match(path.basename(root), /^dflsn-webui-tests-/);
  const { PATHS } = await import("../server/paths.mjs");
  assert.equal(await realpath(PATHS.workspaceRoot), await realpath(path.join(root,"repo","workspace")));
  const { RuntimeServer } = await import("../server/app-server.mjs");
  const { handleDesk } = await import("../server/desk-api.mjs");
  const { currentFiles, listDeliveries, listPendingDeliveries, versionAsset, preserveDelivery, checkDelivery,
    verifySavedDelivery } = await import("../server/delivery-center.mjs");
  const { OperationManager } = await import("../server/operation-manager.mjs");
  const versions = path.join(PATHS.runtimeRoot,"deliveries");
  await mkdir(PATHS.runtimeRoot,{ recursive:true });
  await mkdir(versions);
  const targets = ["result.mp4","result_mask.mp4"].map(name => path.join(PATHS.workspaceRoot,name));
  t.after(async () => {
    await rm(versions,{ recursive:true,force:true });
    for (const target of targets) for (const suffix of ["",".media.json"]) await rm(target + suffix,{ force:true });
  });
  const receipts = [];
  for (const [index,target] of targets.entries()) {
    const made = spawnSync(PATHS.ffmpeg,["-v","error","-nostdin","-n","-f","lavfi","-i",
      index ? "color=gray:s=160x90:r=25" : "testsrc2=s=160x90:r=25","-t","1","-c:v","libx264",target],{encoding:"utf8"});
    assert.equal(made.status,0,made.error?.message ?? made.stderr);
    const digest = createHash("sha256").update(await readFile(target)).digest("hex");
    const sequenceSha256 = "c".repeat(64);
    receipts.push({ delivery:{ schemaVersion:2, id:"a".repeat(32), mode:"standard",
      videos:targets.map(item => path.basename(item)), referenceSha256:"d".repeat(64), sequenceSha256 },
      sequenceVerification:{ sequenceSha256 },
      deliveryMember:{name:path.basename(target),role:index ? "mask" : "video",sha256:digest},
      verification:{ outputSha256:digest } });
  }
  const sidecars = async () => {
    for (const [i,file] of targets.entries()) await writeFile(file+".media.json",JSON.stringify(receipts[i]));
  };
  const expected = (await currentFiles("mp4")).map(({name,bytes,modifiedAt,revision}) => ({name,bytes,modifiedAt,revision}));
  const manager = new OperationManager({ root:path.join(PATHS.runtimeRoot,"delivery-operations") });
  const jobs = [];
  const server = new RuntimeServer({ operationManager:manager, jobManager:{ list:() => jobs } });
  const submit = async (route,requestId = randomUUID(),fields = {}) => handleDesk(server,{ method:"POST" },null,
    { pathname:"/api/desk/"+route }, {
      readJsonBody:async () => ({ extension:"mp4", expected, projectId:PATHS.activeProject.id, requestId, label:"sample", ...fields }),
      sendJson:(_,status,payload) => { assert.equal(status,202); return payload.data; },
    });
  const finish = async route => manager.wait((await submit(route)).id);
  let saved;
  await t.test("damaged and missing versions stay visible, other versions can still be published and played", async () => {
    const ids = [randomUUID(),randomUUID(),randomUUID()];
    for (const id of ids) await mkdir(path.join(versions,id));
    const damaged = path.join(versions,ids[0],"receipt.json");
    await writeFile(damaged,"{");
    await writeFile(path.join(versions,ids[1],"receipt.json"),JSON.stringify({ id:ids[1], createdAt:new Date().toISOString(),
      extension:"mp4", label:"missing", bytes:2 }));
    await writeFile(path.join(versions,ids[1],"result.mp4"),"1");
    await writeFile(path.join(versions,ids[2],"receipt.json"),JSON.stringify({ createdAt:1, extension:"mp4" }));
    const request = randomUUID();
    const [first,repeated] = await Promise.all([submit("preserve",request),submit("preserve",request)]);
    assert.equal(first.id,repeated.id);
    saved = await manager.wait(first.id);
    assert.equal(saved.status,"succeeded",saved.error?.message);
    assert.equal(saved.result.batchVerified,false);
    assert.equal((await submit("preserve",request)).id,first.id);
    await assert.rejects(submit("preserve",request,{label:"changed"}),/操作编号/);
    manager.operations.delete(first.id);
    const replay = await submit("preserve",request);
    assert.match((await manager.wait(replay.id)).error.message,/已有副本/);
    const rows = await listDeliveries();
    assert.deepEqual(rows.map(x => x.status).sort(),["damaged","damaged","missing","ready"]);
    assert.equal(rows.find(x => x.status === "missing").file,"result_mask.mp4");
    assert.equal(await readFile(damaged,"utf8"),"{");
    assert.equal(rows.filter(x => x.urls.length).length,1);
    await assert.rejects(versionAsset(ids[1],"result.mp4"));
    assert.deepEqual(await readFile(await versionAsset(saved.result.id,"result.mp4")),await readFile(targets[0]));
    await writeFile(path.join(versions,ids[1],"result_mask.mp4"),"2");
    assert.equal((await listDeliveries()).find(x => x.id === ids[1]).status,"ready");
    assert.equal((await listDeliveries()).find(x => x.id === ids[1]).integrity,"unverified");
    const check = await manager.wait((await submit("check",randomUUID(),{ versionId:saved.result.id })).id);
    assert.equal(check.result.integrity,"verified");
    assert.equal(check.result.batchVerified,false);
  });
  await t.test("hard exit after one member preserves the plan, blocks changes, resumes once and verifies all four hashes", async () => {
    await sidecars();
    const id = randomUUID();
    const script = `(async()=>{
      const {preserveDelivery,currentFiles} = await import('./server/delivery-center.mjs');
      await preserveDelivery({extension:'mp4',requestId:process.argv[1],label:'sample'},
        {captured:await currentFiles('mp4'),report:({stage,detail})=>{
          if(stage==='复制成片与遮罩' && detail==='result.mp4.media.json') process.exit(74);
        }});
    })()`;
    const child = spawnSync(process.execPath, ["-e",script,id], { cwd:path.join(root,"repo","webui"),encoding:"utf8", timeout:20_000 });
    assert.equal(child.status,74,child.stderr);
    const pending = path.join(versions,"pending-"+id), first = path.join(pending,"result.mp4");
    const [row] = await listPendingDeliveries();
    assert.equal(row.id,id);
    assert.equal(row.completed,1);
    assert.equal(row.total,4);
    assert.equal(row.lastCompleted,"result.mp4");
    assert.deepEqual(row.urls,[]);
    await assert.rejects(versionAsset(id,"result.mp4"));
    const resume = {resumeId:id,planRevision:row.revision,confirm:true};
    await assert.rejects(submit("preserve",randomUUID(),{...resume,confirm:false}),/确认/);
    const attempt = async fields => manager.wait((await submit("preserve",randomUUID(),fields)).id);
    assert.equal((await attempt({...resume,planRevision:"a".repeat(64)})).status,"failed");
    const original = await readFile(first);
    const changed = Buffer.from(original);
    changed[3] ^= 1;
    await writeFile(first,changed);
    assert.equal((await attempt(resume)).status,"failed");
    assert.deepEqual(await readFile(first),changed);
    await writeFile(first,original);
    await writeFile(path.join(pending,".part-previous"),"partial");
    const result = await attempt(resume);
    assert.equal(result.status,"succeeded", result.error?.message);
    assert.equal(result.result.id,id);
    assert.deepEqual(await listPendingDeliveries(),[]);
    const dir = path.join(versions,id);
    const fragment=(await readdir(versions)).find(folder=>folder.startsWith("fragments-"+id+"-"));
    assert.equal(await readFile(path.join(versions,fragment,".part-previous"),"utf8"),"partial");
    assert.equal((await readdir(dir)).some(name=>name.startsWith(".part-")),false);
    assert.equal(Object.keys(result.result.members).length,4);
    for (const [name,member] of Object.entries(result.result.members)) {
      assert.equal(member.sha256,createHash("sha256").update(await readFile(path.join(dir,name))).digest("hex"));
    }
    assert.equal((await attempt(resume)).status,"failed");
    const verify = async () => manager.wait((await submit("check",randomUUID(),{versionId:id})).id);
    assert.equal((await verify()).result.integrity,"verified");
    // Simulate a newer file indistinguishable to the old length/mtime checks.
    await writeFile(path.join(dir,"result.mp4"),changed);
    const copy = JSON.parse(await readFile(path.join(dir,"receipt.json"),"utf8"));
    copy.members["result.mp4"].mtimeMs = (await stat(path.join(dir,"result.mp4"))).mtimeMs;
    await writeFile(path.join(dir,"receipt.json"), JSON.stringify(copy));
    assert.equal((await verify()).status,"failed");
    assert.equal((await listDeliveries()).find(item => item.id === id).integrity,"failed");
    await assert.rejects(versionAsset(id,"result_mask.mp4"));
    // Recalculating a local digest cannot repair conflicting native evidence.
    copy.members["result.mp4"].sha256 = createHash("sha256").update(changed).digest("hex");
    await writeFile(path.join(dir,"receipt.json"), JSON.stringify(copy));
    assert.equal((await verify()).status,"failed");
    assert.equal((await listDeliveries()).find(item => item.id === id).file,"receipt.json");
    await assert.rejects(versionAsset(id,"result.mp4"));
    assert.deepEqual(await readFile(targets[0]),original);
    const legacy = path.join(versions,"pending-"+randomUUID());
    await mkdir(legacy);
    await writeFile(path.join(legacy,"old.part"),"old");
    assert.equal((await listPendingDeliveries())[0].status,"damaged");
    assert.equal(await readFile(path.join(legacy,"old.part"),"utf8"),"old");
  });
  await t.test("a real decode, progress, persisted lookup and verified native copy", async () => {
    await sidecars();
    const progress = [];
    manager.onUpdate = op => {
      if (op.status === "running") progress.push([op.stage,op.detail,server.workspaceMutation]);
    };
    const checked = await finish("check");
    assert.equal(checked.status,"succeeded",checked.error?.message);
    assert.equal(checked.result.batchVerified,true);
    assert.equal(checked.result.video.frames,25);
    assert.equal(checked.result.mask.frames,25);
    const copy = await finish("preserve");
    assert.equal(copy.status,"succeeded",copy.error?.message);
    assert.equal(copy.result.batchVerified,true);
    assert.equal((await verifySavedDelivery(copy.result.id)).batchVerified,true);
    const reopened = new OperationManager({ root:manager.root });
    await reopened.initialize();
    assert.equal((await reopened.lookup(checked.id)).result.video.frames,25);
    assert.equal((await reopened.lookup(copy.id)).result.id,copy.result.id);
    assert.deepEqual(progress.filter(([stage]) => stage === "逐帧检查视频").map(([,name]) => name),["result.mp4","result_mask.mp4"]);
    assert.ok(progress.some(([stage]) => stage === "复制成片与遮罩"));
    assert.ok(progress.every(([, ,lock]) => !lock));
    await rm(path.join(versions,copy.result.id,"result.mp4.media.json"));
    assert.equal((await listDeliveries()).find(x => x.id === copy.result.id).status,"missing");
  });
  await t.test("legacy receipts prove only local bytes, role and source conflicts block both operations", async () => {
    const legacy = receipts.map(({verification}) => ({verification,delivery:{id:"a".repeat(32)}}));
    for (const [i,file] of targets.entries()) await writeFile(file+".media.json",JSON.stringify(legacy[i]));
    assert.equal((await finish("check")).result.batchVerified,false);
    const previous = (await finish("preserve")).result;
    assert.equal(previous.batchVerified,false);
    const receipt = path.join(versions,previous.id,"receipt.json");
    await writeFile(receipt,JSON.stringify({...previous,schema:2,batchVerified:true}));
    assert.equal((await verifySavedDelivery(previous.id)).batchVerified,false);
    // A consistent local hash ledger cannot turn a video receipt into a mask.
    await sidecars();
    const native = (await finish("preserve")).result;
    const dir = path.join(versions,native.id);
    const name = "result_mask.mp4.media.json";
    const changed = JSON.stringify({...receipts[1],deliveryMember:{...receipts[1].deliveryMember,role:"video"}});
    await writeFile(path.join(dir,name),changed);
    const info = await stat(path.join(dir,name));
    native.bytes += info.size - native.members[name].bytes;
    native.members[name] = {bytes:info.size,mtimeMs:info.mtimeMs,sha256:createHash("sha256").update(changed).digest("hex")};
    await writeFile(path.join(dir,"receipt.json"),JSON.stringify(native));
    await assert.rejects(verifySavedDelivery(native.id),/完整校验/);
    await assert.rejects(versionAsset(native.id,"result_mask.mp4"));
    for (const mutate of [
      row => {row.deliveryMember.role = "video";},
      row => {row.deliveryMember.name = "result.mp4";},
      row => {row.delivery.videos.reverse();},
      row => {row.delivery.referenceSha256 = "0".repeat(64);},
      row => {row.sequenceVerification.sequenceSha256 = "0".repeat(64);},
      row => {delete row.deliveryMember;},
      row => {row.outputAudio = [{}];},
    ]) {
      await sidecars();
      const row = structuredClone(receipts[1]);
      mutate(row);
      await writeFile(targets[1]+".media.json",JSON.stringify(row));
      for (const action of ["check","preserve"]) assert.match((await finish(action)).error.message,/批次/);
    }
    await sidecars();
  });
  await t.test("reject stale selection, mismatched batches and mismatched bytes", async () => {
    await assert.rejects(submit("check",randomUUID(),{expected:[{...expected[0],revision:"old"},expected[1]]}),/变动/);
    receipts[1].delivery.id = "b".repeat(32);
    await sidecars();
    assert.match((await finish("preserve")).error.message,/批次/);
    assert.match((await finish("check")).error.message,/批次/);
    receipts[1].delivery.id = receipts[0].delivery.id;
    const digest = receipts[1].verification.outputSha256;
    receipts[1].verification.outputSha256 = "0".repeat(64);
    await sidecars();
    assert.match((await finish("preserve")).error.message,/不匹配/);
    receipts[1].verification.outputSha256 = digest;
    await sidecars();
  });
  await t.test("large timeline receipts use the worker with the same role checks", async () => {
    const file=targets[1]+".media.json";
    const large={...receipts[1],frames:["x".repeat(300*1024)]};
    await writeFile(file,JSON.stringify(large));
    const result=await finish("preserve");
    assert.equal(result.status,"succeeded",result.error?.message);
    assert.equal((await verifySavedDelivery(result.result.id)).batchVerified,true);
    await writeFile(file,JSON.stringify({...large,deliveryMember:{...large.deliveryMember,role:"video"}}));
    assert.match((await finish("preserve")).error.message,/批次/);
    await sidecars();
  });
  await t.test("multi-block retention handles short writes, cancellation and a stalled writer", async t => {
    const source = targets[0]+".media.json";
    const data = JSON.stringify({...receipts[0],frames:["x".repeat(2*1024*1024+7)]});
    await writeFile(source,data);
    const handle = await open(source,"r");
    const proto = Object.getPrototypeOf(handle);
    await handle.close();
    const write = proto.write;
    const controller = new AbortController();
    let mode = "short", short = 0;
    t.mock.method(proto,"write",async function(buffer,offset,length,...args) {
      if (length === 1024*1024) {
        if (mode === "stall") return {bytesWritten:0};
        if (mode === "cancel") controller.abort();
        if (mode === "short") { short++; length = 12345; }
      }
      return write.call(this,buffer,offset,length,...args);
    });
    try {
      const copy = await preserveDelivery({extension:"mp4",expected});
      assert.equal(short,2);
      assert.equal(await readFile(path.join(versions,copy.id,path.basename(source)),"utf8"),data);
      assert.equal((await verifySavedDelivery(copy.id)).integrity,"verified");
      for (mode of ["stall","cancel"]) {
        const requestId = randomUUID();
        await assert.rejects(preserveDelivery({extension:"mp4",expected,requestId},{signal:controller.signal}),
          mode === "stall" ? /完整校验/ : {name:"AbortError"});
        const pending = (await listPendingDeliveries()).find(row=>row.id===requestId);
        assert.equal(pending.completed,1);
        assert.equal(pending.urls.length,0);
        assert.ok(!(await readdir(versions)).includes(requestId));
      }
      assert.equal(await readFile(source,"utf8"),data);
    } finally { await sidecars(); }
  });
  await t.test("cancellation and publication conflicts retain pending evidence without publishing", async () => {
    const count = (await listDeliveries()).filter(item => !item.pending).length;
    const pendingCount = (await listPendingDeliveries()).length;
    for (const route of ["check","preserve"]) {
      manager.onUpdate = op => {
        if (op.status === "running" && ["逐帧检查视频","复制成片与遮罩"].includes(op.stage)) void manager.cancel(op.id);
      };
      assert.equal((await finish(route)).status,"cancelled");
    }
    manager.onUpdate = op => {
      if (op.stage === "复核成片与遮罩" && !jobs.length) jobs.push({ commandId:"encode.mp4",state:"running" });
    };
    assert.match((await finish("preserve")).error.message,/编码/);
    await assert.rejects(submit("check"),/编码/);
    jobs.length = 0;
    const originalCommit = server.withWorkspaceMutation.bind(server);
    server.withWorkspaceMutation = async (...args) => {
      await writeFile(targets[1]+".media.json","{}");
      return originalCommit(...args);
    };
    manager.onUpdate = () => {};
    const failed = await finish("preserve");
    assert.match(failed.error.message,/变动/);
    server.withWorkspaceMutation = originalCommit;
    const pending = (await listPendingDeliveries()).find(row => row.id === failed.resultTarget.requestId);
    assert.equal(pending.completed,4);
    const retry = await submit("preserve",randomUUID(), { resumeId:pending.id, planRevision:pending.revision,confirm:true });
    assert.equal((await manager.wait(retry.id)).status,"failed");
    assert.equal((await listPendingDeliveries()).find(row => row.id === pending.id).revision,pending.revision);
    assert.equal((await listDeliveries()).filter(item => !item.pending).length,count);
    assert.equal((await readdir(versions)).filter(id => id.startsWith("pending-")).length,pendingCount+3);
    assert.ok((await listPendingDeliveries()).every(item => item.urls.length === 0));
  });
  await t.test("a late cancel cannot claim an already committed copy was cancelled", async () => {
    const task = await manager.start("delivery-preserve", async ({operationId,beginCommit}) => {
      beginCommit();
      assert.equal((await manager.cancel(operationId)).cancellable,false);
      return 42;
    });
    assert.equal((await manager.wait(task.id)).result,42);
  });
  await t.test("a short second audio track needs review even if the first one matches", async () => {
    const original = await readFile(targets[0]);
    const receipt = structuredClone(receipts[0]);
    const preserve = async () => preserveDelivery({extension:"mp4"},{captured:await currentFiles("mp4")});
    try {
      for (const seconds of ["1", "0.35"]) {
        const made = spawnSync(PATHS.ffmpeg,["-v","error","-nostdin","-y",
          "-f","lavfi","-i","testsrc2=s=160x90:r=25:d=1",
          "-f","lavfi","-i","anullsrc=r=48000:d=1",
          "-f","lavfi","-i","anullsrc=r=48000:d="+seconds,
          "-map","0:v","-map","1:a","-map","2:a","-c:v","libx264","-c:a","aac",targets[0]],{encoding:"utf8"});
        assert.equal(made.status,0,made.stderr);
        const sha = createHash("sha256").update(await readFile(targets[0])).digest("hex");
        receipts[0].deliveryMember.sha256 = receipts[0].verification.outputSha256 = sha;
        receipts[0].sourceAudio = [{},{}];
        receipts[0].outputAudio = [{},{}];
        receipts[0].audioPolicy = "aac-reencode-trimmed-at-video-origin";
        await sidecars();
        const report = await checkDelivery("mp4");
        assert.equal(report.integrity,seconds==="1" ? "verified" : "review");
        if (seconds!=="1") {
          assert.match(report.issues.join(" "),/音视频起点或时长/);
          assert.deepEqual(report.video.audioTimings.filter(t=>t.drift>report.tolerance).map(t=>t.track),[2]);
        }
      }
      assert.equal((await checkDelivery("mp4")).video.audioCount,2);
      // Both the receipt and local bytes can have a valid digest while
      // disagreeing about the number of tracks.
      receipts[0].sourceAudio = receipts[0].outputAudio = [{}];
      await sidecars();
      for (const action of [() => checkDelivery("mp4"),preserve])
        await assert.rejects(action(),/音轨数量/);
      receipts[0].sourceAudio = [{},{}];
      await sidecars();
      await assert.rejects(checkDelivery("mp4"),/批次/);
      delete receipts[0].outputAudio;
      await sidecars();
      assert.equal((await checkDelivery("mp4")).video.audioCount,2);
      receipts[0].sourceAudio = [{}];
      await sidecars();
      await assert.rejects(checkDelivery("mp4"),/音轨数量/);
      delete receipts[0].sourceAudio;
      receipts[0].audioPolicy = "none";
      await sidecars();
      await assert.rejects(preserve(),/音轨数量/);
    } finally {
      receipts[0] = receipt;
      await writeFile(targets[0],original);
      await sidecars();
    }
  });
  await t.test("duplicating video and receipt cannot become a mask, including legacy audio without receipts", async () => {
    await sidecars();
    await writeFile(targets[1],await readFile(targets[0]));
    await writeFile(targets[1]+".media.json",JSON.stringify(receipts[0]));
    const preserve = async () => preserveDelivery({extension:"mp4"},{captured:await currentFiles("mp4")});
    await assert.rejects(checkDelivery("mp4"),/批次/);
    await assert.rejects(preserve(),/批次/);
    for (const file of targets) await rm(file+".media.json");
    const made = spawnSync(PATHS.ffmpeg,["-v","error","-nostdin","-y","-i",targets[0],
      "-f","lavfi","-i","sine=frequency=440:duration=1","-c:v","copy","-c:a","aac",targets[1]],{encoding:"utf8"});
    assert.equal(made.status,0,made.stderr);
    await assert.rejects(checkDelivery("mp4"),/遮罩含有音轨/);
    await assert.rejects(preserve(),/遮罩含有音轨/);
  });
});
