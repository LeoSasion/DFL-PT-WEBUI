import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { mkdir, realpath, rename, writeFile } from "node:fs/promises";
import { randomUUID } from "node:crypto";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(root), /^dflsn-webui-tests-/);
assert.equal(await realpath(fileURLToPath(new URL("../../",import.meta.url))),await realpath(path.join(root,"repo")));
const {PATHS} = await import("../server/paths.mjs");
const workspace = PATHS.workspaceRoot;
assert.equal(await realpath(workspace),await realpath(path.join(root,"repo","workspace")));
const dst = path.join(workspace,"data_dst");
const versions = path.join(PATHS.runtimeRoot,"deliveries");
// Preview streams must be able to close while an export is in progress,
// just as they can when the production encoder runs in another process.
const execute = promisify(execFile);
const run = async (command,args)=>{
  const { stdout } = await execute(command,args,{encoding:"utf8",windowsHide:true,timeout:90000});
  return stdout.trim();
};
const ffmpeg = (...args)=>run(PATHS.ffmpeg,["-nostdin","-n","-v","error",...args]);
export async function prepareDelivery() {
  await rename(dst,path.join(root,"fixture-dst"));
  await rename(path.join(workspace,"data_dst.mp4"),path.join(root,"fixture-dst.mp4"));
  for (const dir of ["merged","merged_mask","aligned"]) await mkdir(path.join(dst,dir),{recursive:true});
  await ffmpeg("-f","lavfi","-i","testsrc2=size=384x216:rate=15:duration=2","-c:v","libx264",path.join(workspace,"data_dst.mp4"));
  await ffmpeg("-i",path.join(workspace,"data_dst.mp4"),path.join(dst,"%06d.png"));
  await ffmpeg("-f","lavfi","-i","color=gray:size=384x216:rate=15:duration=2",path.join(dst,"merged_mask","%06d.png"));
}
export async function exportBatch(index,mode="quality") {
  await ffmpeg("-i",path.join(workspace,"data_dst.mp4"),"-vf","hue=h="+index*40,path.join(dst,"merged","%06d.png").replace("%06d",index+"-%06d"));
  const script = `import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from core.video_delivery import deliver
root = Path(sys.argv[2])
for src in (root / 'data_dst' / 'merged').glob(sys.argv[6]+'-*.png'):
    src.replace(src.with_name(src.name.split('-')[1]))
print(deliver(root,sys.argv[5],sys.argv[3],sys.argv[4])['id'])`;
  return (await run(PATHS.python,["-I","-B","-c",script,PATHS.dflRoot,workspace,PATHS.ffmpeg,PATHS.ffprobe,mode,String(index)])).split(/\r?\n/).at(-1);
}
export async function interruptCopy() {
  const id=randomUUID();
  const script=`(async()=>{
    const {preserveDelivery,currentFiles}=await import('./server/delivery-center.mjs');
    await preserveDelivery({extension:'quality',requestId:process.argv[1],label:'part'},
      {captured:await currentFiles('quality'),report:({stage,detail})=>{
        if(stage==='复制成片与遮罩' && detail==='result.mp4') process.exit(74);
      }});
  })()`;
  await assert.rejects(run(process.execPath, ["-e",script,id]), {code:74});
  await writeFile(path.join(versions,"pending-"+id,".part-"+randomUUID()),Buffer.alloc(262144,7),{flag:"wx"});
  return id;
}
export {workspace,versions};
