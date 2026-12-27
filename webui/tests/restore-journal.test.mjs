import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs/promises";
import { syncBuiltinESMExports } from "node:module";
import path from "node:path";
import test from "node:test";
import { PATHS } from "../server/paths.mjs";
import { readState,saveState,stateFile } from "../server/project-state.mjs";
import { cleaningLog,trackAlignedEdit } from "../server/cleaning.mjs";
import { projectStamp,recordOrigin } from "../server/lineage.mjs";
import { recoverySpace } from "../server/delivery-center.mjs";
import { listPendingRestores,resolvePendingRestore } from "../server/quarantine-restore.mjs";
import { quarantineAlignedImages,restoreBatch,restoreAlignedImage,previewAlignedRestore } from "../server/asset-manager.mjs";

const tmp=process.env.DFLSN_ISOLATED_TEST_ROOT;
const enabled=tmp && /^dflsn-webui-tests-/.test(path.basename(tmp)) &&
  await fs.realpath(PATHS.workspaceRoot)===await fs.realpath(path.join(tmp,"repo","workspace"));
const directory=path.join(PATHS.workspaceRoot,"data_src","aligned");
const read=file=>fs.readFile(file,"utf8").catch(e=>e.code);
const pending={code:"RESTORE_PENDING"}, conflict={code:"RESTORE_CONFLICT"};
const confirm=row=>resolvePendingRestore({...row,confirm:true});
const log="cleaning-src.json";
const batches=async()=> (await recoverySpace()).flatMap(row=>row.batches);
async function inject(member,fn,run) {
  const orig=fs[member];
  fs[member]=(...args)=>fn(orig,...args);
  syncBuiltinESMExports();
  try {return await run();}
  finally {fs[member]=orig; syncBuiltinESMExports();}
}
function scenario(title,run) {
  test(title,{skip:!enabled},async t=>{
    const saved=await readState(log,[]);
    const names=["restore-a.jpg","restore-b.jpg"],active=names.map(name=>path.join(directory,name));
    const intent=await stateFile("restore-intent-src.json");
    assert.equal(await read(intent),"ENOENT");
    for (const file of active) await fs.writeFile(file,"synthetic-a",{flag:"wx"});
    const {token}=await quarantineAlignedImages("src",names);
    const root=path.join(PATHS.runtimeRoot,"quarantine","src",token);
    const source=names.map(name=>path.join(root,name));
    t.after(async()=>{
      await saveState(log,saved);
      await fs.rm(intent,{force:true});
      for (const file of active) await fs.rm(file,{force:true});
      await fs.rm(root,{recursive:true,force:true});
    });
    const preview=await restoreBatch({side:"src",token});
    const body={...preview,names,apply:true};
    await run({active,source,names,body,intent,token,go:()=>restoreBatch(body)});
  });
}

test("a new extraction invalidates an earlier quarantine preview before any install",{skip:!enabled},async t=>{
  const side="src", name="batch-a.jpg", a=path.join(directory,name), b=path.join(directory,"batch-b.jpg");
  const key="origin-srcFaces.json", frames="origin-srcFrames.json";
  const saved=await readState(key), oldFrames=await readState(frames), history=await readState(log,[]);
  t.after(async()=>{
    await saveState(key,saved);
    await saveState(frames,oldFrames);
    await saveState(log,history);
    for (const file of [a,b]) await fs.rm(file,{force:true});
  });
  async function extract(id,file) {
    const {srcFaces,srcFrames}=await projectStamp();
    const inputStamp={srcFaces,srcFrames};
    await fs.writeFile(file,id,{flag:"wx"});
    await recordOrigin({commandId:"src.extract_faces",id,state:"succeeded",inputStamp});
    assert.equal((await readState(key)).jobId,id);
  }
  await extract("extract-a",a);
  const {token}=await quarantineAlignedImages(side,[name]);
  const dir=path.join(PATHS.runtimeRoot,"quarantine",side,token);
  t.after(()=>fs.rm(dir,{recursive:true,force:true}));
  const first=await restoreBatch({side,token});
  const single=await previewAlignedRestore(side,token,name);
  const apply=preview=>restoreBatch({...preview,names:[name],apply:true});
  await extract("extract-b",b);
  await assert.rejects(apply(first),conflict);
  await assert.rejects(restoreAlignedImage(side,token,name,single),conflict);
  await assert.rejects(restoreAlignedImage(side,token,name,{revision:single.revision}),conflict);
  const current=await restoreBatch({side,token});
  assert.equal(current.originStatus,"different");
  assert.equal(current.source.jobId,"extract-a");
  assert.equal(current.target.jobId,"extract-b");
  assert.notEqual(first.previewRevision,current.previewRevision);
  await assert.rejects(apply(current),{code:"RESTORE_IMPORT_REQUIRED"});
  const next=await previewAlignedRestore(side,token,name);
  await assert.rejects(restoreAlignedImage(side,token,name,next),{code:"RESTORE_IMPORT_REQUIRED"});
  await assert.rejects(restoreAlignedImage(side,token,name,{...next,previewRevision:current.previewRevision,confirmImport:true}),conflict);
  assert.equal(await read(a),"ENOENT");
  assert.equal(await read(path.join(dir,name)),"extract-a");
  assert.equal(await read(b),"extract-b");
  assert.equal((await cleaningLog(side)).at(-1).kind,"quarantine");
  const result=await apply({...current,confirmImport:true});
  assert.equal(result.cleaning.verified,false);
  assert.equal(result.cleaning.source.jobId,"extract-a");
  assert.equal(await read(a),"extract-a");
  assert.equal(await read(path.join(dir,".retained-"+result.cleaning.id,name)),"extract-a");
});

scenario("legacy quarantine with image hashes but no extraction evidence requires a new review and stays unverified",async({go,names,token,source})=>{
  const rows=await readState(log);
  const entry=rows.at(-1);
  delete entry.origin;
  delete entry.manifestDigest;
  await saveState(log,rows);
  await assert.rejects(go(),conflict);
  const current=await previewAlignedRestore("src",token,names[0]);
  assert.equal(current.originStatus,"unknown");
  await assert.rejects(restoreAlignedImage("src",token,names[0],current),{code:"RESTORE_IMPORT_REQUIRED"});
  const result=await restoreAlignedImage("src",token,names[0],{...current,confirmImport:true});
  assert.equal(result.cleaning.verified,false);
  assert.equal(await read(path.join(path.dirname(source[0]),".retained-"+result.cleaning.id,names[0])),"synthetic-a");
});

scenario("a target-only change and a new edit ID invalidate both previews",async({active,go,names,token})=>{
  const single=await previewAlignedRestore("src",token,names[0]);
  const external=active[1]+".jpg";
  await fs.writeFile(external,"unrelated",{flag:"wx"});
  try {
    await assert.rejects(go(),conflict);
    await assert.rejects(restoreAlignedImage("src",token,names[0],single),conflict);
  } finally {await fs.unlink(external);}
  const rows=await readState(log);
  await saveState(log,[...rows,{...rows.at(-1),id:"changed",token:"changed"}]);
  await assert.rejects(go(),conflict);
  await assert.rejects(restoreAlignedImage("src",token,names[0],single),conflict);
});

scenario("insufficient usable storage blocks every copy before an intent",async({go,active,source,token,names})=>{
  const single=await previewAlignedRestore("src",token,names[0]);
  await inject("statfs",()=>({bavail:0n,bsize:4096n}),async()=>{
    assert.equal((await restoreBatch({side:"src",token})).storage.ready,false);
    await assert.rejects(go(),{code:"RESTORE_SPACE"});
    await assert.rejects(restoreAlignedImage("src",token,names[0],single),{code:"RESTORE_SPACE"});
  });
  assert.deepEqual(await listPendingRestores(),[]);
  assert.deepEqual(await Promise.all(active.map(read)),["ENOENT","ENOENT"]);
  assert.deepEqual(await Promise.all(source.map(read)),["synthetic-a","synthetic-a"]);
});

scenario("disk full staging image two retains a reviewed prefix and retry gets a new ID",async({go,source})=>{
  let copied=0;
  await assert.rejects(inject("copyFile",(copy,...args)=>{
    if (++copied===2) throw Object.assign(new Error(),{code:"ENOSPC"});
    return copy(...args);
  },go),pending);
  const [row]=await listPendingRestores();
  assert.equal(row.status,"original");
  assert.equal(row.staged,1);
  const stage=path.join(path.dirname(source[0]),".retained-"+row.id,".0.tmp");
  assert.equal(await read(stage),"synthetic-a");
  assert.equal((await batches()).find(batch=>batch.id===row.id && batch.kind==="staging").bytes,11);
  await confirm(row);
  assert.equal(await read(stage),"ENOENT");
  const result=await go();
  assert.notEqual(result.cleaning.id,row.id);
  assert.equal(result.restored,2);
  assert.equal((await batches()).find(batch=>batch.id===result.cleaning.id && batch.kind==="original").bytes,22);
});

scenario("an unjournaled temporary copy survives explicit review and is distinct from a retry",async({go,source})=>{
  await assert.rejects(inject("copyFile",async(copy,...args)=>{
    await copy(...args);
    throw Object.assign(new Error(),{code:"ENOSPC"});
  },go),pending);
  const [row]=await listPendingRestores();
  assert.equal(row.unknownStages,1);
  const stage=path.join(path.dirname(source[0]),".retained-"+row.id,".0.tmp");
  await confirm(row);
  const result=await go();
  const rows=await batches();
  assert.equal(rows.find(batch=>batch.id===row.id).kind,"unknown");
  assert.equal(rows.find(batch=>batch.id===result.cleaning.id).kind,"original");
  assert.equal(await read(stage),"synthetic-a");
});

test("recovery space covers native originals, frame and video rollback copies and incomplete archives",{skip:!enabled},async t=>{
  const root=PATHS.workspaceRoot;
  const history="faceset-"+"e".repeat(32),frameId="a".repeat(32),videoId="b".repeat(32);
  const native=path.join(root,"data_src","aligned_history",history);
  const frame=path.join(root,"data_src",".frame-extract-backup-"+frameId);
  const video=path.join(root,".video-export-backup-"+videoId);
  const token="20261219000000-abc1234567";
  const stage=path.join(PATHS.runtimeRoot,"video","staging","dst-"+token);
  const size=3*1024*1024;
  for (const folder of [native,frame,video,stage]) {
    await fs.mkdir(folder,{recursive:true});
    t.after(()=>fs.rm(folder,{recursive:true,force:true}));
  }
  await fs.mkdir(path.join(native,"originals"));
  await fs.writeFile(path.join(native,"originals","000000.bin"),Buffer.alloc(size));
  await fs.writeFile(path.join(native,"receipt.json"),JSON.stringify({id:history,schema:1,state:"committed",
    input_name:"aligned",operation:"test",entries:[{source:"a.jpg",backup:"originals/000000.bin"}]}));
  await fs.writeFile(path.join(frame,"00001.png"),Buffer.alloc(size));
  await fs.writeFile(path.join(video,"result.mp4"),Buffer.alloc(size));
  await fs.writeFile(path.join(stage,"00001.png"),"interrupted");
  const initial=await batches();
  assert.equal(initial.find(row=>row.id===token && row.side==="dst").kind,"staging");
  assert.equal(initial.find(row=>row.id===frameId).kind,"unknown");
  assert.equal(initial.find(row=>row.id===videoId).kind,"unknown");
  await fs.writeFile(path.join(frame,".complete.json"),JSON.stringify({id:frameId,count:1}));
  await fs.writeFile(path.join(video,"delivery.json"),JSON.stringify({id:videoId,schemaVersion:1,old:{"result.mp4":"a".repeat(64)}}));
  const rows=await batches();
  for (const [id,kind,side] of [[history,"original","src"],[frameId,"rollback","src"],[videoId,"rollback","dst"]]) {
    const row=rows.find(batch=>batch.id===id && batch.kind===kind);
    assert.ok(row,JSON.stringify(rows.filter(value=>value.id===id)));
    assert.equal(row.side,side);
    assert.ok(row.bytes>=size && row.location.includes(id) && !path.isAbsolute(row.location));
  }
  assert.equal(rows.find(row=>row.id===frameId).count,1);
});

scenario("changed bytes after preview block both batch and single-image restore before the first link",async({source,active,go,names,token})=>{
  const old=await fs.stat(source[1]);
  await fs.writeFile(source[1],"synthetic-b");
  await fs.utimes(source[1],old.atime,old.mtime);
  await assert.rejects(go(),conflict);
  await assert.rejects(restoreAlignedImage("src",token,names[1]),conflict);
  assert.deepEqual(await Promise.all(active.map(read)),["ENOENT","ENOENT"]);
  assert.deepEqual(await Promise.all(source.map(read)),["synthetic-a","synthetic-b"]);
});

scenario("a replacement at the public destination survives failure and explicit conflict review",async({active,source,go})=>{
  const temp=active[0]+".tmp";
  await fs.writeFile(temp,"other-update");
  await assert.rejects(inject("link",async(link,a,b)=>{
    await link(a,b);
    if (b===active[0]) await fs.rename(temp,b);
  },go),pending);
  const [row]=await listPendingRestores();
  assert.equal(row.status,"conflict");
  await confirm(row);
  assert.equal((await cleaningLog("src")).at(-1).verified,false);
  assert.equal(await read(active[0]),"other-update");
  assert.equal(await read(source[0]),"synthetic-a");
  await assert.rejects(confirm(row),pending);
});

scenario("a third party writing in place to the active name cannot mutate the isolated original",async({active,source,go})=>{
  await assert.rejects(inject("link",async(link,a,b)=>{
    await link(a,b);
    if (b===active[0]) await fs.writeFile(b,"external-in-place");
  },go),pending);
  const [row]=await listPendingRestores();
  assert.equal(row.status,"conflict");
  assert.equal(await read(active[0]),"external-in-place");
  assert.equal(await read(source[0]),"synthetic-a");
  await confirm(row);
  assert.equal(await read(source[0]),"synthetic-a");
});

scenario("a last-instant replacement at cleanup leaves an independent retained copy",async({active,source,go})=>{
  const temp=active[0]+".new";
  await fs.writeFile(temp,"external-late");
  await assert.rejects(inject("unlink",async(unlink,file)=>{
    if (path.basename(file)===".0.tmp") await fs.rename(temp,active[0]);
    await unlink(file);
  },go),pending);
  const [row]=await listPendingRestores();
  assert.equal(row.status,"conflict");
  await confirm(row);
  assert.equal(await read(active[0]),"external-late");
  const copy=path.join(path.dirname(source[0]),".retained-"+row.id,path.basename(source[0]));
  assert.equal(await read(copy),"synthetic-a");
  assert.equal(await read(source[1]),"synthetic-a");
});

scenario("unsupported volumes leave both originals in quarantine and no dangling intent",async({source,active,go})=>{
  await assert.rejects(inject("link",()=>{throw Object.assign(new Error(),{code:"EXDEV"});},go),{code:"RESTORE_UNSUPPORTED"});
  assert.deepEqual(await Promise.all(source.map(read)),["synthetic-a","synthetic-a"]);
  assert.deepEqual(await Promise.all(active.map(read)),["ENOENT","ENOENT"]);
  assert.deepEqual(await listPendingRestores(),[]);
});

for (const phase of ["intent","receipt","retire","finish"]) scenario("disk full during "+phase+" does not replay or duplicate a receipt",async({intent,source,active,go,token})=>{
  const fail=()=>{throw Object.assign(new Error(),{code:"ENOSPC"});};
  const call=phase==="finish" ? inject("unlink",(unlink,file)=>file===intent?fail():unlink(file),go)
    : inject("rename",(rename,a,b)=>(phase==="intent"?b===intent:phase==="retire"?a===source[1]:b===path.join(PATHS.runtimeRoot,log))?fail():rename(a,b),go);
  await assert.rejects(call,phase==="intent"?{code:"ENOSPC"}:pending);
  if (phase==="intent") {
    assert.deepEqual(await Promise.all(active.map(read)),["ENOENT","ENOENT"]);
    return;
  }
  const [row]=await listPendingRestores();
  assert.equal(row.status,phase==="receipt"?"applied":"recorded");
  await assert.rejects(trackAlignedEdit("src",active[0],"annotation",()=>assert.fail()),pending);
  await assert.rejects(confirm({...row,reviewId:"stale"}),pending);
  await confirm(row);
  await assert.rejects(confirm(row),pending);
  assert.deepEqual(await Promise.all(source.map(read)),["ENOENT","ENOENT"]);
  assert.deepEqual(await Promise.all(active.map(read)),["synthetic-a","synthetic-a"]);
  const receipts=(await cleaningLog("src")).filter(r=>r.token===token && r.kind==="restore");
  assert.equal(receipts.length,1);
  assert.equal(receipts[0].verified,true);
});

for (const stop of [1,2]) scenario("real worker exit after link "+stop+" records only the installed prefix",async({body,active,source,token})=>{
  const code=`
    import fs from "node:fs/promises";
    import {syncBuiltinESMExports} from "node:module";
    import {restoreBatch} from "./server/asset-manager.mjs";
    const link=fs.link;
    let n=0;
    fs.link=async(a,b)=>{await link(a,b);if(++n===Number(process.argv[1])) process.exit(83);};
    syncBuiltinESMExports();
    await restoreBatch(JSON.parse(process.argv[2]));
  `;
  const child=spawnSync(process.execPath,["--input-type=module","-e",code,String(stop),JSON.stringify(body)],{encoding:"utf8",timeout:15000});
  assert.equal(child.status,83,child.stderr);
  const [row]=await listPendingRestores();
  assert.equal(row.completed,stop);
  await confirm(row);
  const entry=(await cleaningLog("src")).at(-1);
  assert.equal(entry.token,token);
  assert.equal(entry.count,stop);
  for (let i=0;i<2;i++) {
    assert.equal(await read(active[i]),i<stop?"synthetic-a":"ENOENT");
    assert.equal(await read(source[i]),i<stop?"ENOENT":"synthetic-a");
  }
});
