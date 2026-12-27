import assert from "node:assert/strict";
import test from "node:test";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { cp, copyFile, mkdir, mkdtemp, readFile, realpath, readdir, rename, symlink, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const run = promisify(execFile);
const tmp = process.env.DFLSN_ISOLATED_TEST_ROOT;
test("real VFR segments, role transfer and frame undo reach the production encoder with synthetic merge outputs",
  {skip:!tmp,timeout:180000},async()=>{
    assert.match(path.basename(tmp),/^dflsn-webui-tests-/);
    const repo = await realpath(path.join(tmp,"repo"));
    assert.equal(await realpath(fileURLToPath(new URL("../../",import.meta.url))),repo);
    const root = await mkdtemp(path.join(tmp,"video-roles-"));
    for (const folder of ["webui/server","webui/shared","webui/python"])
      await cp(path.join(repo,folder),path.join(root,folder),{recursive:true});
    for (const folder of [".venv","_internal","release","webui/node_modules"])
      await symlink(path.join(repo,folder),path.join(root,folder),"junction");
    const server = name=>import(pathToFileURL(path.join(root,"webui/server",name+".mjs")));
    const {PATHS} = await server("paths");
    const workspace = PATHS.workspaceRoot;
    assert.equal(await realpath(path.dirname(workspace)),await realpath(root));
    const dst = path.join(workspace,"data_dst"), src = path.join(workspace,"data_src");
    for (const dir of [dst,src]) await mkdir(path.join(dir,"aligned"),{recursive:true});
    const { extractVideoSegments:extract, inspectVideoTimeline, restoreFrameArchive } = await server("video-tool-manager");
    const extractVideoSegments = async (side,options) => extract(side,{...await inspectVideoTimeline(side),...options});
    const { assignRole, previewRoleRestore, restoreRoleAssignment } = await server("role-assignment-manager");
    const { roleDatasetSnapshot } = await server("asset-manager");
    const { projectStamp, lineageReceipts, assess, recordOrigin, checkEncodeSource } = await server("lineage");
    const ffmpeg = (...args)=>run(PATHS.ffmpeg,["-nostdin","-v","error",...args],{windowsHide:true});
    const json = async file=>JSON.parse(await readFile(file,"utf8"));
    const timeline = dir=>path.join(dir,"frames.timeline.json");
    const segments = (...pairs)=>pairs.map(([start,end])=>({start,end}));
    const overlap = segments([0,0.6],[0.4,1]);
    const adjacent = segments([0,0.5],[0.5,1]);
    const source = path.join(workspace,"data_src.mp4");
    await ffmpeg("-f","lavfi","-i","testsrc2=size=96x64:rate=10:duration=1","-c:v","libx264",source);
    await ffmpeg("-i",source,"-vf","select=not(eq(n\\,2)+eq(n\\,7))","-fps_mode","vfr",path.join(workspace,"data_dst.mp4"));
    await ffmpeg("-f","lavfi","-i","color=gray:size=96x64","-frames:v","1",path.join(root,"mask.png"));
    await writeFile(path.join(src,"aligned","guest.jpg"),"synthetic reviewed face");
    const initial = await extractVideoSegments("dst",{segments:adjacent});
    assert.equal(initial.frameCount,8);
    const first = await json(timeline(dst));
    const deltas = first.frames.slice(1).map((f,i)=>f.pts-first.frames[i].pts);
    assert.ok(new Set(deltas).size>1);
    const stamp = await projectStamp();
    await assert.rejects(extractVideoSegments("dst",{segments:overlap}),error=>
      error.code === "SEGMENT_TIMELINE_CONFLICT" && String(error.details.segments) === "1,2");
    assert.deepEqual(await projectStamp(),stamp);
    assert.equal((await extractVideoSegments("src",{segments:overlap})).frameCount,12);
    const role = async ()=>{
      const {names,fingerprint} = await roleDatasetSnapshot("src");
      return assignRole("src",{name:"guest",names,fingerprint,targetSide:"dst"});
    };
    await assert.rejects(role(),{code:"FRAME_TIMELINE_INVALID"});
    assert.deepEqual(await json(timeline(dst)),first);
    const sampled = await extractVideoSegments("src",{segments:adjacent,fps:4});
    assert.ok(sampled.frameCount > 0 && sampled.frameCount < 10);
    const original = await readFile(timeline(src));
    const bad = JSON.parse(original);
    bad.frames[0].pts++;
    await writeFile(timeline(src),JSON.stringify(bad));
    await assert.rejects(role(),{code:"FRAME_TIMELINE_INVALID"});
    assert.deepEqual(await json(timeline(dst)),first);
    await writeFile(timeline(src),original);
    const assignment = await role();
    assert.deepEqual(await readFile(timeline(dst)),original);
    assert.deepEqual(await readFile(timeline(src)),original);

    const state = async()=>assess(await projectStamp(),await lineageReceipts());
    async function generated(id) {
      // Fixed stand-ins only. Do not invoke a face extractor, neural model or merger.
      const inputStamp = await projectStamp();
      await writeFile(path.join(dst,"aligned",id+".jpg"),"synthetic face "+id);
      await recordOrigin({id:"face-"+id,state:"succeeded",commandId:"dst.extract_faces",inputStamp});
      const beforeMerge = await projectStamp();
      for (const folder of ["merged","merged_mask"]) {
        const output = path.join(dst,folder);
        await mkdir(output,{recursive:true});
        for (const file of await readdir(output)) await rename(path.join(output,file),path.join(root,id+folder+file));
        for (const row of (await json(timeline(dst))).frames)
          await copyFile(folder==="merged" ? path.join(dst,row.file) : path.join(root,"mask.png"),path.join(output,row.file));
      }
      await recordOrigin({id:"merge-"+id,state:"succeeded",commandId:"merge.me",inputStamp:beforeMerge});
      const result = await state();
      assert.equal(result.merged.status,"current",JSON.stringify({id,result}));
    }
    async function encode(count,mode="standard") {
      const version = await checkEncodeSource(await projectStamp());
      await run(process.execPath,[path.join(root,"webui/server/encode-mp4.mjs"),mode],
        {windowsHide:true,timeout:60000,env:{...process.env,DFL_ENCODE_SOURCE:version,PYTHONDONTWRITEBYTECODE:"1"}});
      const [video,mask] = await Promise.all(["result","result_mask"].map(name=>json(path.join(workspace,name+".mp4.media.json"))));
      for (const item of [video,mask]) {
        assert.equal(item.timingSource,"frame-manifest");
        assert.equal(item.verification.frameCount,count);
        assert.ok(item.verification.maxPtsErrorSeconds<=item.verification.ptsToleranceSeconds);
      }
      assert.equal(video.delivery.id,mask.delivery.id);
    }
    await generated("copied");
    await encode(sampled.frameCount);
    await restoreRoleAssignment(assignment.assignmentToken,await previewRoleRestore(assignment.assignmentToken));
    assert.deepEqual(await json(timeline(dst)),first);
    assert.equal((await state()).dstFrames.status,"current");
    await generated("before");
    const newer = await extractVideoSegments("dst",{segments:segments([0.1,0.6]),fps:3});
    assert.equal((await state()).dstFaces.status,"stale");
    await generated("newer");
    const archived = timeline(newer.recoverableArchive);
    const saved = await readFile(archived);
    const changed = JSON.parse(saved);
    changed.frames[0].imageSha256 = "0".repeat(64);
    const beforeConflict = await projectStamp();
    await writeFile(archived,JSON.stringify(changed));
    await assert.rejects(restoreFrameArchive("dst",newer.token),{code:"FRAME_TIMELINE_INVALID"});
    assert.deepEqual(await projectStamp(),beforeConflict);
    await writeFile(archived,saved);
    const restored = await restoreFrameArchive("dst",newer.token);
    assert.equal(restored.originVerified,true);
    assert.deepEqual(await json(timeline(dst)),first);
    assert.equal((await state()).dstFrames.status,"current");
    assert.equal((await state()).dstFaces.status,"stale");
    await generated("restored");
    await encode(8,"quality");
    const {currentFiles,preserveDelivery,verifySavedDelivery,checkDelivery,listPendingDeliveries} = await server("delivery-center");
    const captured = await currentFiles("quality");
    assert.equal(captured.length,8);
    const checked = await checkDelivery("quality",{captured});
    assert.equal(checked.streams.length,4);
    assert.ok(checked.batchVerified);
    const options={extension:"quality",label:"整套回放"};
    const controller=new AbortController();
    await assert.rejects(preserveDelivery(options,{captured,signal:controller.signal,
      report:({stage,detail})=>{
        if(stage==="复制成片与遮罩" && detail==="result.mp4") controller.abort();
      }}),{name:"AbortError"});
    const [partial]=await listPendingDeliveries();
    assert.equal(partial.completed,4);
    assert.equal(partial.total,8);
    assert.deepEqual(partial.urls,[]);
    const copy = await preserveDelivery({...options,resumeId:partial.id,planRevision:partial.revision},{captured});
    assert.equal(copy.id,partial.id);
    assert.deepEqual(await listPendingDeliveries(),[]);
    assert.equal(Object.keys(copy.members).length,8);
    const retained = await verifySavedDelivery(copy.id);
    assert.equal(retained.urls.length,4);
    assert.equal(retained.batchVerified,true);
    const file=path.join(workspace,"result_mask.nut.media.json");
    const sidecar=await json(file);
    await rename(file,path.join(root,"sidecar.orig"));
    await assert.rejects(currentFiles("quality"),/缺少导出记录/);
    sidecar.delivery.id = "1".repeat(32);
    await writeFile(file,JSON.stringify(sidecar));
    await assert.rejects(async()=>preserveDelivery({extension:"quality"},{captured:await currentFiles("quality")}),/批次/);
    // Each pair is internally consistent. Only a joint check can see the mix.
    const normal = path.join(workspace,"result.nut.media.json");
    const other = await json(normal);
    other.delivery.id = sidecar.delivery.id;
    await writeFile(normal,JSON.stringify(other));
    assert.equal((await checkDelivery("nut")).batchVerified,true);
    assert.equal((await checkDelivery("mp4")).batchVerified,true);
    await assert.rejects(checkDelivery("quality"),/批次/);
    await assert.rejects(currentFiles("quality",checked.inputs),/成片已变动/);
    assert.equal((await verifySavedDelivery(copy.id)).integrity,"verified");
  });
