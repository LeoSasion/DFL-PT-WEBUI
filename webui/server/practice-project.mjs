import { createHash } from "node:crypto";
import { lstat, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { PATHS } from "./paths.mjs";
import { runHelperProcess } from "./helper-process.mjs";
import { inspectWorkspaceImages } from "./workspace-image-inventory.mjs";
import { projectStamp, verifyFrameSet } from "./lineage.mjs";

// The four public fictional-portrait clips from the repository tutorial.
// Never take a source path or a network URL from a project or the client.
const directory = "docs/tutorials/me-e2e-20261212/media";
const hashes = {
  "src-demo.mp4":"632833ed690f5be9f98fea76f27a06ae21bea348960e5866d29d4752cb2f4c10",
  "dst-demo.mp4":"ec124eb73de8d6680292a6db0f0c78c8d43cd2d0a5be3909f5b0caa4d22573e1",
  "result.mp4":"b1299f6c8d6c38f93fba795be9a14c38103f16326c9021a0997cbec05dcc53f4",
  "result_mask.mp4":"45ef5cb7cc38707dd478433c37a1dec174bd9c35c9cf2f0a2f50478e838e8d26",
};

export async function practiceClip(name) {
  try {
    if (!Object.hasOwn(hashes,name)) throw new Error();
    let folder = PATHS.repositoryRoot;
    for (const part of directory.split("/")) {
      folder = path.join(folder,part);
      if (!(await lstat(folder)).isDirectory()) throw new Error();
    }
    const file = path.join(folder,name);
    const info = await lstat(file);
    if (!info.isFile() || info.size > 512*1024) throw new Error();
    const content = await readFile(file);
    if (createHash("sha256").update(content).digest("hex") !== hashes[name]) throw new Error();
    return content;
  } catch {
    throw Object.assign(new Error("本机教程样片缺失或校验失败，请使用完整安装包，或新建空项目。"),
      {status:422,code:"PRACTICE_MEDIA_INVALID"});
  }
}

export async function verifyPracticeAssets() {
  return Object.fromEntries(await Promise.all(Object.keys(hashes).map(async name=>[name,await practiceClip(name)])));
}

export async function preparePractice(root, clips) {
  const receipts = {};
  for (const side of ["src","dst"]) {
    const directory = path.join(root,"data_"+side);
    const video = directory+".mp4";
    await writeFile(video, clips[side+"-demo.mp4"], {flag:"wx"});
    const {code,stdout} = await runHelperProcess(PATHS.python,[
      "-B",path.join(PATHS.dflRoot,"core","media_timeline.py"),
      "--source",video,"--output",directory,"--ffmpeg",PATHS.ffmpeg,"--ffprobe",PATHS.ffprobe,
    ],{label:"练习项目提帧",timeoutMs:30000,env:{...process.env,DFL_NVDEC:"0",PYTHONIOENCODING:"utf-8"}});
    if (code!==0 || JSON.parse(stdout).frameCount!==12)
      throw Object.assign(new Error("练习项目提帧失败，请检查本地 Python 和 FFmpeg。"),{status:422,code:"PRACTICE_EXTRACT_FAILED"});
    receipts[side] = await verifyFrameSet(side,directory,video);
  }
  const stamp = await projectStamp(await inspectWorkspaceImages(root), new Map(), root);
  for (const side of ["src","dst"]) {
    const key=side+"Frames", video=side+"Video", timeline=side+"Timeline";
    if (!stamp[key] || !stamp[video] || !stamp[timeline] || !receipts[side]) throw new Error("练习项目提帧记录缺失");
    const record={source:directory,timelineSha256:receipts[side],version:stamp[key],
      inputs:{[video]:stamp[video],[timeline]:stamp[timeline]}};
    await writeFile(path.join(root,".webui","origin-"+key+".json"),JSON.stringify(record),{flag:"wx"});
  }
}
