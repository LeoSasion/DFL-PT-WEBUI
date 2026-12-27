import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { cp, mkdir, mkdtemp, readFile, readdir, writeFile, rename, symlink } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";
import { randomUUID } from "node:crypto";
const tmp = process.env.DFLSN_ISOLATED_TEST_ROOT;

async function fixture() {
  assert.match(path.basename(tmp),/^dflsn-webui-tests-/);
  const root = await mkdtemp(path.join(tmp,"frames-"));
  const web = path.join(root,"webui");
  for (const name of ["server","shared","tests"]) await cp(path.join(tmp,"repo","webui",name),path.join(web,name),{recursive:true});
  await symlink(path.join(tmp,"repo","webui","node_modules"),path.join(web,"node_modules"),"junction");
  await symlink(path.join(tmp,"repo","release"),path.join(root,"release"),"junction");
  const server = name=>import(pathToFileURL(path.join(web,"server",name+".mjs")));
  const {PATHS} = await server("paths");
  const side = "src";
  const current = path.join(PATHS.workspaceRoot,"data_"+side);
  const source = path.join(PATHS.archiveRoot,"frames",side,"20201212121212-0123456789");
  for (const folder of [source,current]) {
    await mkdir(folder,{recursive:true});
    for (const name of ["a.png","b.png","c.png"]) await writeFile(path.join(folder,name),folder+name);
    await writeFile(path.join(folder,"frames.timeline.json"),JSON.stringify({label:folder}));
  }
  const kill = (kind,id,method,suffix,n) => {
    const result=spawnSync(process.execPath,["tests/frame-fault.mjs",kind,side,id,method,suffix,String(n)],
      {windowsHide:true,encoding:"utf8",cwd:web,timeout:30000});
    assert.ifError(result.error);
    assert.doesNotMatch(result.stderr,/Error/);
    assert.ok(result.status===1 || result.signal==="SIGKILL");
  };
  return {PATHS,side,current,source,kill,server,token:path.basename(source)};
}
test("killed archive moves block the side, never list partial archives, and roll back by original id even after a second kill",
  {skip:!tmp},async()=>{
    const {current,source,side,server,token,kill} = await fixture();
    const { listFrameArchives,restoreFrameArchive } = await server("video-tool-manager");
    const { pendingFrames,checkFrames,recoverFrames } = await server("frame-transaction");
    const {checkRoleWrites} = await server("media-mutation");
    for (const [method,num,suffix=".png"] of [["rename",1,"frame-intent-src.json"],["link",1],["unlink",1],["unlink",4]]) {
      kill("frames",token,method,suffix,num);
      const [{id}] = await pendingFrames();
      await assert.rejects(checkRoleWrites(side),{code:"FRAME_PENDING"});
      await checkRoleWrites("dst");
      assert.deepEqual(await listFrameArchives(side),[]);
      await assert.rejects(restoreFrameArchive(side,token),{code:"FRAME_PENDING"});
      await assert.rejects(recoverFrames(side,"20231212121212-0123456789","rolled-back"),{status:409});
      const note = path.join(current,"other.png");
      await writeFile(note,"foreign");
      const snapshot = await readdir(current);
      await assert.rejects(checkFrames(side,id),{status:409});
      await assert.rejects(recoverFrames(side,id,"rolled-back"),{status:409});
      assert.deepEqual(await readdir(current),snapshot);
      await rename(note,note+"."+id+".kept");
      assert.equal((await checkFrames(side,id)).action,"rolled-back");
      if (num===4) kill("recover",id,"link",".png",1);
      const result = await recoverFrames(side,id,"rolled-back");
      assert.deepEqual(await recoverFrames(side,id,"rolled-back"),result);
      assert.deepEqual(await listFrameArchives(side),[{side,token,frameCount:3}]);
      for (const folder of [current,source]) {
        for (const name of ["a.png","b.png","c.png"]) assert.equal(await readFile(path.join(folder,name),"utf8"),folder+name);
        assert.equal(JSON.parse(await readFile(path.join(folder,"frames.timeline.json"))).label,folder);
      }
    }
    kill("frames",token,"rename","origin-srcFrames.json",1);
    const [{id}] = await pendingFrames();
    assert.equal((await checkFrames(side,id)).action,"committed");
    await recoverFrames(side,id,"committed");
    assert.deepEqual(await listFrameArchives(side),[{side,token:id,frameCount:3}]);
    assert.equal((await restoreFrameArchive(side,token,{requestId:id})).undoToken,id);
    await assert.rejects(restoreFrameArchive(side,id,{requestId:id}),{status:409});
    await checkRoleWrites(side);
    const legacy = path.join(path.dirname(source),"20110101010101-aaaaaaaaaa");
    await mkdir(legacy);
    await writeFile(path.join(legacy,"a.png"),"partial");
    await writeFile(path.join(legacy,"frame-origin.json"),JSON.stringify({origin:{version:"0".repeat(64)}}));
    assert.deepEqual(await listFrameArchives(side),[{side,token:id,frameCount:3}]);
    await assert.rejects(restoreFrameArchive(side,path.basename(legacy)),{status:409});
    assert.equal(await readFile(path.join(legacy,"a.png"),"utf8"),"partial");
  });
test("video upload and legacy intent use original id, exact undo evidence and durable outcomes",
  {skip:!tmp},async()=>{
    const {side,server,kill,PATHS} = await fixture();
    const {checkMaterial,recoverMaterial,materialReceipt,currentMaterial} = await server("material-guard");
    const file = path.join(PATHS.workspaceRoot,"data_src.mp4");
    const intent = path.join(PATHS.runtimeRoot,"material-intent-src.json");
    const active = ()=>readFile(file,"utf8");
    await writeFile(file,"old-video");
    for (const [method,suffix,n,action] of [
      ["rename","material-intent-src.json",1,"rolled-back"],
      ["link",".mp4",1,"rolled-back"],
      ["unlink",".mp4",1,"rolled-back"],
      ["link",".mp4",2,"committed"],
      ["unlink",".upload",1,"committed"],
      ["rename",".json",2,"committed"]
    ]) {
      const id = randomUUID();
      kill("material",id,method,suffix,n);
      const before = await readFile(intent);
      assert.equal((await checkMaterial(side,id)).action,action);
      assert.deepEqual(await readFile(intent),before);
      await assert.rejects(recoverMaterial(side,id,action==="committed"?"rolled-back":"committed"),{status:409});
      if (suffix===".mp4" && method==="unlink") {
        await writeFile(file,"foreign");
        await assert.rejects(checkMaterial(side,id),{status:409});
        await assert.rejects(recoverMaterial(side,id,action),{status:409});
        assert.equal(await active(),"foreign");
        await rename(file,file+".foreign");
      }
      const result = await recoverMaterial(side,id,action);
      assert.equal(result.status,action);
      assert.deepEqual(await recoverMaterial(side,id,action),result);
      assert.deepEqual(await materialReceipt(id),result);
      assert.equal(await active(),action==="committed"?"new-video":"old-video");
    }
    const id = randomUUID();
    const legacy = {requestId:id,side,kind:"import",name:"data_src.mp4",bytes:9,sha256:"f".repeat(64),
      expected:(await currentMaterial(side)).revision,undoToken:"20261222121212-9876543210",projectId:PATHS.activeProject.id};
    await writeFile(intent,JSON.stringify(legacy));
    assert.equal((await checkMaterial(side,id)).action,"rolled-back");
    await recoverMaterial(side,id,"rolled-back");
    assert.equal(await active(),"new-video");
  });

test("material restore crash before and after publication keeps the selected archive or its exact undo",
  {skip:!tmp},async()=>{
    const {side,server,kill,PATHS} = await fixture();
    const {checkMaterial,recoverMaterial,listWorkspaceMaterialArchives} = await server("material-guard");
    const file = path.join(PATHS.workspaceRoot,"data_src.mp4");
    await writeFile(file,"current");
    const original = path.join(PATHS.archiveRoot,"materials","20211212121212");
    await mkdir(original,{recursive:true});
    await writeFile(path.join(original,"data_src.mp4"),"legacy");
    for (const [method,n,action] of [["unlink",1,"rolled-back"],["link",2,"committed"]]) {
      const id = randomUUID();
      kill("material-restore",id,method,".mp4",n);
      assert.equal((await checkMaterial(side,id)).action,action);
      const result = await recoverMaterial(side,id,action);
      assert.equal(result.status,action);
      const [archive] = await listWorkspaceMaterialArchives(side);
      assert.equal(archive.token,action==="rolled-back"?path.basename(original):result.undoToken);
      assert.equal(await readFile(file,"utf8"),action==="rolled-back"?"current":"legacy");
    }
  });
