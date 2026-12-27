import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { PATHS } from "../server/paths.mjs";
import { RuntimeServer } from "../server/app-server.mjs";

import { count,id,seed } from "./history-fixture.mjs";
const ms=t=>+(performance.now()-t).toFixed(2);
async function trial() {
  const start=performance.now(), server=new RuntimeServer();
  const {port}=await server.start({port:0});
  const ready=ms(start);
  const headers={"X-DFL-Project":PATHS.activeProject.id,"X-DFL-Instance":server.instanceId};
  async function list(windowed){
    const response=await fetch("http://127.0.0.1:"+port+"/api/jobs",{headers:windowed?{...headers,"X-DFL-Job-Window":"recent"}:headers});
    assert.equal(response.status,200);
    const raw=await response.text(), {data}=JSON.parse(raw);
    const jobs=Array.isArray(data)?data:data.jobs;
    assert.equal(data.total??jobs.length,count);
    assert.equal(jobs[0].id,id(count-1));
    return {jobs,bytes:Buffer.byteLength(raw)};
  }
  const page=await list(true), first=ms(start), t=performance.now();
  const full=await list(false), fullRead=ms(t);
  assert.equal(full.jobs.length,count);
  assert.equal(new Set(full.jobs.map(j=>j.id)).size,count);
  assert.equal(full.jobs.at(-1).id,id(0));
  assert.equal((await server.jobManager.eventsAfter(id(0)))[0].jobId,id(0));
  const rssMiB=+(process.memoryUsage().rss/1048576).toFixed(2);
  const stop=performance.now();
  if(process.env.DFL_JOBS_REFERENCE!=="1") await server.stop();
  return {ready,first,fullRead,rssMiB,bytes:page.bytes,rows:page.jobs.length,...(process.env.DFL_JOBS_REFERENCE!=="1" && {shutdown:ms(stop)})};
}
if(process.argv[2]==="trial") process.stdout.write(JSON.stringify(await trial())+"\n",()=>process.exit(0));
else {
  const n=Number(process.env.DFL_JOBS_RUNS??7), samples=[];
  assert.ok(Number.isInteger(n)&&n>0&&n<=40);
  await seed();
  for(let i=0;i<n;i++){
    const child=spawnSync(process.execPath,[process.argv[1],"trial"],{encoding:"utf8",timeout:110000});
    assert.equal(child.status,0,child.stderr.slice(-2000));
    samples.push(JSON.parse(child.stdout.trim().split("\n").at(-1)));
    console.log("trial",i+1,samples.at(-1));
  }
  const metrics=Object.fromEntries(Object.keys(samples[0]).map(key=>{
    const values=samples.map(row=>row[key]).sort((a,b)=>a-b);
    return [key,{median:(values[(n-1)>>1]+values[n>>1])/2,p95:values[Math.ceil(.95*n)-1]}];
  }));
  console.log("JOB_BENCH",JSON.stringify({reference:process.env.DFL_JOBS_REFERENCE==="1",n,metrics}));
}
