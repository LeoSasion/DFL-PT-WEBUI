import fs from "node:fs/promises";
import path from "node:path";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { syncBuiltinESMExports } from "node:module";
import { PATHS } from "../server/paths.mjs";
import { WorkflowManager } from "../server/workflow-manager.mjs";
import { listUnconfirmedSubmissions } from "../server/job-submissions.mjs";
import { editsMatch, hasEditToken } from "../server/cleaning.mjs";

const tmp = process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(tmp), /^dflsn-webui-tests-/);
assert.equal(await fs.realpath(PATHS.workspaceRoot), await fs.realpath(path.join(tmp, "repo", "workspace")));
const dir = PATHS.runtimeRoot;
await fs.mkdir(dir, { recursive:true });
const write = (name,payload) => fs.writeFile(path.join(dir,name),JSON.stringify(payload,null,2));
const hash = v => createHash("sha256").update(String(v)).digest("hex");
let seq=0;
function randomUUID(){
  const s=hash("uuid"+seq++);
  return [s.slice(0,8),s.slice(8,12),"4"+s.slice(13,16),"a"+s.slice(17,20),s.slice(20,32)].join("-");
}
const stats = samples => {
  const sorted=samples.toSorted((a,b)=>a-b);
  return {median: +((sorted[9]+sorted[10])/2).toFixed(3),p95:sorted[18],max:sorted[19],samples};
};
const review=process.env.DFL_REVIEW_BENCHMARK==="1";
const result={history:[],submissions:[]};
const jobId='synthetic',start=hash('source'),time='2026-12-20T00:00:00Z';
let version=start, rows=[], pages=[];
await write("origin-srcFaces.json",{version,jobId,inputs:{srcFrames:"frames"}});
const wf=new WorkflowManager({}, {stamp:async()=>({srcFrames:"frames",srcFaces:version})});
const id=randomUUID();
for(const n of (review ? [10000,50000] : [10000,32896,32897,50000])){
 while(pages.length*128+rows.length<n) {
  if(rows.length===128){
   const key=rows.at(-1).id; await write('cleaning-src-page-'+key+'.json',rows); pages.push(key); rows=[];
  }
  const index=pages.length*128+rows.length, rid=randomUUID(), after=hash(index)+'/'+rid;
  rows.push({id:rid,kind:'annotation',token:randomUUID(),side:'src',time,jobId,count:1,name:String(index).padStart(6,'0')+'_0.jpg',original:hash('o'+index),updated:hash('e'+index),before:{count:50000,version},after:{count:50000,version:after},verified:true});
  version=after;
 }
 await write('cleaning-src.json',pages.length?{schema:2,pages,rows}:rows);
 const t0=performance.now();
 const view=await wf.read({summary:true});
 const pending=view.cleaning[0];
 assert.equal(pending.pendingCount??pending.pending.length,n);
 const bytes=Buffer.byteLength(JSON.stringify(view));
 const readWorkflowMs=+(performance.now()-t0).toFixed(3);
 const checks=[],reads=[];
 const orig=fs.readFile;
 let ioN=0,ioBytes=0;
 fs.readFile=async (file,...args)=>{
   const content=await orig(file,...args);
   if(String(file).includes("cleaning-src-page-")){ioN++;ioBytes+=Buffer.byteLength(content);}
   return content;
 };
 syncBuiltinESMExports();
 try {
   if(review){
     const samples=[], opened=[], sizes=[];
     for(let page=1;page<=40;page++){
       ioN=ioBytes=0;
       const t=performance.now();
       const offset=page*30;
       const data=await wf.read({summary:true,side:"src",last:rows.at(-1).id,revision:0,offset});
       JSON.stringify(data);
       samples.push(+(performance.now()-t).toFixed(3));
       const row=data.cleaning[0];
       assert.equal(row.pending.length,30);
       assert.equal(row.pending[0].name,String(offset).padStart(6,"0")+"_0.jpg");
       assert.equal(row.pendingCount,n);
       opened.push(ioN);sizes.push(ioBytes);
     }
     const sorted=samples.toSorted((a,b)=>a-b);
     console.log("REVIEW "+JSON.stringify({n,bytes,readWorkflowMs,p50:+((sorted[19]+sorted[20])/2).toFixed(3),p95:sorted[37],
       maxFiles:Math.max(...opened),maxBytes:Math.max(...sizes),samples}));
   }
   assert.equal(await hasEditToken("src",id),false);
   const [first]=JSON.parse(await orig(path.join(dir,"cleaning-src-page-"+pages[0]+".json"),"utf8"));
   assert.equal(await hasEditToken("src",first.token),true);
   for(let j=0;j<20;j++){
     ioN=0;
     const t=performance.now();
     assert.equal(await hasEditToken("src",id),false);
     checks.push(+(performance.now()-t).toFixed(3));
     reads.push(ioN);
   }
 } finally {fs.readFile=orig; syncBuiltinESMExports()}
 result.history.push({n,readWorkflowMs,bytes,checkTokenMs:stats(checks),reads});
}
const subdir=path.join(dir,"job-submissions");await fs.mkdir(subdir);
const add=async status=>{const requestId=randomUUID();await write('job-submissions/'+requestId+'.json',{requestId,jobId:status==="accepted"?randomUUID():undefined,status,commandId:'dst.extract_faces',projectId:'default',createdAt:time,digest:hash(requestId)});};
await add("pending");
let k=1;
for(const count of [50,500,2000]){
 for(;k<count;k++)await add("accepted");
 let timings=[];
 await listUnconfirmedSubmissions({list:()=>[]});
 for(let j=0;j<20;j++){
  const t=performance.now();const out=await listUnconfirmedSubmissions({list:()=>[]});
  assert.equal(out.length,1);assert.equal(out[0].status,'unknown');
  timings.push(+(performance.now()-t).toFixed(1));
 }
 result.submissions.push({count,ms:stats(timings)});
}
console.log("HISTORY "+JSON.stringify(result));
if(review){
  const root=path.join(PATHS.workspaceRoot,"data_src","aligned");
  const chain=[];
  let index=0;
  async function createFiles(){
    while(index<10000){
      const i=index++, name="review-"+String(i).padStart(6,"0")+".jpg";
      const data=Buffer.alloc(16384,i%254);
      await fs.writeFile(path.join(root,name),data,{flag:"wx"});
      chain[i]={name,kind:"annotation",original:hash(i),updated:createHash("sha256").update(data).digest("hex")};
    }
  }
  await Promise.all(Array.from({length:12},createFiles));
  const fanout=process.env.DFL_REVIEW_SWEEP==="1" ? [1,2,4,8] : [undefined];
  for(const concurrency of fanout){
    const samples=[];
    for(let j=0;j<5;j++){
      const t=performance.now();
      assert.equal(await editsMatch("src",chain,{concurrency}),true);
      samples.push(+(performance.now()-t).toFixed(2));
    }
    console.log("VERIFY "+JSON.stringify({concurrency,files:chain.length,median:samples.toSorted((a,b)=>a-b)[2],samples}));
  }
  await fs.writeFile(path.join(root,chain.at(-1).name),"external replacement");
  assert.equal(await editsMatch("src",chain),false);
  console.log("VERIFY changed last file rejected");
}
