import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import { syncBuiltinESMExports } from "node:module";
import { deflateSync, crc32 } from "node:zlib";
import { execFileSync } from "node:child_process";

const tmp = process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.ok(tmp && path.basename(tmp).startsWith("dflsn-webui-tests-"));
assert.equal(await fs.realpath(process.cwd()), await fs.realpath(path.join(tmp,"repo","webui")));
const out = process.env.DFL_RECOVERY_OUTPUT;
assert.ok(path.isAbsolute(out));
// Count logical bytes of all transaction metadata writes including atomic temporary files.
// Neither implementation creates extra copies of image data. SQLite lock files are excluded.
let bytes = 0, peak = 0;
const sizes = new Map();
for (const method of ["writeFile","rename","unlink"]) {
  const work = fs[method];
  fs[method] = async (file, ...rest) => {
    if (file.endsWith(".png")) return work(file,...rest);
    const value = await work(file,...rest);
    const prev = sizes.get(file) ?? 0;
    sizes.delete(file);
    if (method === "writeFile") {
      const size = Buffer.byteLength(rest[0]);
      bytes += size - prev;
      sizes.set(file,size);
    } else if (method === "rename") {
      bytes -= sizes.get(rest[0]) ?? 0;
      sizes.set(rest[0],prev);
    } else bytes -= prev;
    peak = Math.max(peak,bytes);
    return value;
  };
}
syncBuiltinESMExports();
const { PATHS } = await import("../server/paths.mjs");
const { restoreFrameArchive, listFrameArchives } = await import("../server/video-tool-manager.mjs");
const { writeFile, readFile, rename, mkdir } = fs;
const current = path.join(PATHS.workspaceRoot,"data_src");
const archive = token => path.join(PATHS.archiveRoot,"frames","src",token);
const id = "20201122000000-9876543210";
const frames = 10000;
// Every image has a different RGB pixel encoding its group and frame number.
// Fixed-size uncompressed deflate keeps the per-item cost comparable.
function uint32(n) {
  const b=Buffer.alloc(4);
  b.writeUInt32BE(n);
  return b;
}
function chunk(type,bytes) {
  const block=Buffer.concat([Buffer.from(type),bytes]);
  return Buffer.concat([uint32(bytes.length),block,uint32(crc32(block))]);
}
const header=Buffer.concat([Buffer.from("89504e470d0a1a0a","hex"),
  chunk("IHDR",Buffer.concat([uint32(1),uint32(1),Buffer.from([8,2,0,0,0])]))]);
const end=chunk("IEND",Buffer.alloc(0));
function payload(prefix,i) {
  const pixel=Buffer.from([0,prefix.charCodeAt(0),i>>8,i&255]);
  return Buffer.concat([header,chunk("IDAT",deflateSync(pixel,{level:0})),end]);
}
async function visit(folder,prefix,create) {
  if (create) await mkdir(folder,{recursive:true});
  let i = 0;
  await Promise.all(Array.from({length:8},async () => {
    while (i < frames) {
      const index = ++i;
      const file = path.join(folder,String(index).padStart(6,"0")+".png");
      const data = payload(prefix,index);
      if (create) await writeFile(file,data,{flag:"wx"});
      else assert.ok((await readFile(file)).equals(data));
    }
  }));
}
await rename(current,current+"-fixture");
await visit(current,"A",true);
await visit(archive(id),"B",true);
await mkdir(path.join(current,"aligned"));
const aligned = path.join(current,"aligned","keep.jpg");
await writeFile(aligned,"unchanged");
sizes.clear();
peak = bytes = 0;
global.gc?.();
const heapBefore = process.memoryUsage().heapUsed;
async function run(token,old,next) {
  const start = performance.now();
  const result = await restoreFrameArchive("src",token);
  const ms = performance.now()-start;
  const maxRssKiB = process.resourceUsage().maxRSS;
  assert.equal(result.restoredFrameCount,frames);
  assert.deepEqual((await listFrameArchives("src")).map(row=>[row.token,row.frameCount]),[[result.undoToken,frames]]);
  await visit(current,next,false);
  await visit(archive(result.undoToken),old,false);
  execFileSync(PATHS.python,["-I","-B","-c",`
import cv2, numpy as np, pathlib, sys
for folder, group in zip(sys.argv[1::2],sys.argv[2::2]):
    files = list(pathlib.Path(folder).glob("*.png"))
    assert len(files) == 10000
    for image in files:
        i = int(image.stem)
        data = np.frombuffer(image.read_bytes(),dtype=np.uint8)
        pixel = cv2.imdecode(data,cv2.IMREAD_UNCHANGED)
        assert pixel.shape == (1,1,3)
        assert pixel[0,0].tolist() == [i&255,i>>8,ord(group)]
`,current,next,archive(result.undoToken),old],{windowsHide:true,timeout:120000});
  assert.equal(await readFile(aligned,"utf8"),"unchanged");
  return {ms,maxRssKiB,bytes,peak,token:result.undoToken};
}
const replace = await run(id,"A","B");
const restore = await run(replace.token,"B","A");
global.gc?.();
const heapAfter = process.memoryUsage().heapUsed;
const data = {before:process.env.DFL_RECOVERY_BEFORE==="1",date:new Date(),frames,payloadBytes:payload("A",1).length,
  heapBefore,heapAfter,decoded:4*frames,
  node:process.version,platform:process.platform,replace,restore,peakMetadataBytes:peak,
  maxRssKiB:process.resourceUsage().maxRSS,verifiedPayloads:4*frames,alignedUnchanged:true};
await writeFile(out,JSON.stringify(data,null,2)+"\n");
console.log(data);
