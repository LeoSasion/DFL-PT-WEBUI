import { createHash } from "node:crypto";
import { open } from "node:fs/promises";
import { inspectAlignedDirectory, inspectAlignedFile, resolveAlignedImage,
  lstatIfPresent, sameFileIdentity } from "./asset-files.mjs";

function unchanged(a,b) {
  return a && b && b.isFile() && sameFileIdentity(a,b) && a.size===b.size
    && a.mtimeNs===b.mtimeNs && a.ctimeNs===b.ctimeNs;
}

// Resolve the parent once. Each name still has to pass containment and
// identity checks before reading bytes from the same open file descriptor.
async function matches(file,info,expected,signal) {
  const handle=await open(file,"r");
  try {
    if (!unchanged(info,await handle.stat({bigint:true}))) return false;
    const hash=createHash("sha256");
    if (info.size<=1024n*1024n) hash.update(await handle.readFile({signal}));
    else for await (const chunk of handle.createReadStream({autoClose:false,signal})) hash.update(chunk);
    return hash.digest("hex")===expected;
  } finally { await handle.close(); }
}

export async function verifyEditedFiles(side, latest, quarantined, {signal,report,concurrency=4}) {
  if (!latest.size) return true;
  const root=await inspectAlignedDirectory(side);
  if (!root) return false;
  const files=[];
  let failed=false, error, completed=0, lastReport=0;
  const entries=latest.entries();
  async function verify(iterator,check) {
    try {
      while (!failed) {
        signal?.throwIfAborted();
        const next=iterator.next();
        if (next.done) return;
        if (!await check(...next.value)) failed=true;
      }
    } catch (e) { failed=true; error??=e; }
  }
  async function pool(iterator,check) {
    const workers=Math.min(latest.size,[1,2,4,8].includes(concurrency)?concurrency:4);
    await Promise.all(Array.from({length:workers},()=>verify(iterator,check)));
    if (error) throw error;
    signal?.throwIfAborted();
  }
  const progress=stage=>report?.({stage,current:completed,total:latest.size});
  await progress("正在校验清洗文件");
  await pool(entries,async(name,expected)=>{
    const file=resolveAlignedImage(side,encodeURIComponent(name));
    let info;
    try { info=await inspectAlignedFile(file,root.directoryRealPath); }
    catch (e) {
      // Older restore rows omit names. Verify a file if it reappears.
      if (e.code!=="IMAGE_MISSING" || !quarantined.has(name)) throw e;
    }
    if (info && !await matches(file,info,expected,signal)) return false;
    files.push([file,info]);
    completed++;
    if (report && Date.now()-lastReport>250) {
      lastReport=Date.now();
      await progress("正在校验清洗文件");
    }
    return true;
  });
  if (failed) return false;
  await progress("正在复核文件身份");
  // A writer may replace an early file while the last image is being read.
  await pool(files.values(),async(file,info)=>{
    const now=await lstatIfPresent(file,{bigint:true});
    return info ? unchanged(info,now) : !now;
  });
  const current=await inspectAlignedDirectory(side);
  return !failed && current?.directoryRealPath===root.directoryRealPath
    && sameFileIdentity(current.directoryInfo,root.directoryInfo);
}
