import path from "node:path";
import { lstat, mkdir, mkdtemp, rename, rmdir, unlink, open } from "node:fs/promises";
import { PATHS, jobDirectory } from "./paths.mjs";

// Nothing in the staging area can launch. The index sees either no directory
// or a complete, explicitly unstarted descriptor. Never infer this state from
// an empty directory left by an older version or from missing worker evidence.
export async function prepareJobDirectory(descriptor, inventory, write) {
  const directory = jobDirectory(descriptor.id);
  await mkdir(PATHS.jobsRoot,{recursive:true});
  if (!(await lstat(PATHS.runtimeRoot)).isDirectory() || !(await lstat(PATHS.jobsRoot)).isDirectory())
    throw new Error("任务目录无效");
  const stage = await mkdtemp(path.join(PATHS.runtimeRoot,"preparing-job-"));
  const owned = [];
  const put = async (name, data) => {
    const file = path.join(stage,name);
    // The entire private directory is published in one rename. Never need a
    // second rename or a replacement write inside that unpublished directory.
    if (write) {
      await write(file,data,{flush:true});
      owned.push(file);
      return;
    }
    const handle = await open(file,"wx");
    owned.push(file);
    try {
      await handle.writeFile(JSON.stringify(data)+"\n");
      await handle.sync();
    } finally { await handle.close(); }
  };
  try {
    if (inventory) await put("merge-source.json",inventory);
    await put("metadata.json",{...descriptor, state:"failed", endedAt:descriptor.createdAt,
      error:"任务准备中断，未启动进程", inputAllowed:false, pid:null});
    await rename(stage,directory);
  } catch (error) {
    for (const file of owned) await unlink(file).catch(()=>{});
    await rmdir(stage).catch(()=>{});
    throw error;
  }
}
