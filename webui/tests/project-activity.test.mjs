import assert from "node:assert/strict";
import test from "node:test";
import { mkdir, mkdtemp, readFile, rm, writeFile, link, symlink } from "node:fs/promises";
import path from "node:path";
import os from "node:os";
import { ProjectManager } from "../server/project-manager.mjs";
import { pendingWorkflow, workflowSummary } from "../server/project-activity.mjs";
import { checkedWorkflow } from "../shared/workflow-record.mjs";

const run = {id:"flow-123", status:"review", name:"A", index:1, results:[{id:"src.extract_frames"}],
  steps:[{id:"src.extract_frames"},{id:"src.extract_faces",parameters:{notPublic:"private"}}]};

test("workflow summary limits fields and distinguishes an unknown read from no pending flow", async () => {
  for (const status of ["review","failed","interrupted"]) {
    const result = await pendingWorkflow({readRun:async()=>({...run,status})});
    assert.equal(result.status,status);
    assert.equal(result.step,"src.extract_faces");
    assert.ok(!JSON.stringify(result).includes("private"));
  }
  assert.deepEqual(await pendingWorkflow({readRun:async()=>{throw Error();}}),{status:"unknown"});
  assert.deepEqual(await pendingWorkflow({readRun:async()=>({...run,index:-1})}),{status:"unknown"});
  assert.equal(await pendingWorkflow({readRun:async()=>null}),null);
  assert.equal(await pendingWorkflow({readRun:async()=>({...run,status:"ended"})}),null);
  assert.throws(()=>workflowSummary({...run,id:"../x"}));
});

test("damaged nested templates or delivery data are not renderable as workflows", () => {
  const record = {revision:1,templates:[],run};
  for (const templates of [[null],[{name:"x",steps:[null]}],[{name:"x",steps:[{id:"bad"}]}]])
    assert.throws(()=>checkedWorkflow({...record,templates},"default"),{code:"WORKFLOW_INVALID"});
  for (const issues of [undefined,null,"oops",{},[null],[123]]) {
    const broken = {...run,results:[{delivery:{issues}}]};
    assert.throws(()=>checkedWorkflow({...record,run:broken},"default"),{code:"WORKFLOW_INVALID"});
    assert.throws(()=>workflowSummary(broken),{code:"WORKFLOW_INVALID"});
  }
  assert.equal(checkedWorkflow(record,"default"),record);
});

test("project summaries isolate mismatched IDs, unsafe files and failed reads without activating a project", async t => {
  const root = await mkdtemp(path.join(os.tmpdir(),"dfl-activity-"));
  t.after(()=>rm(root,{recursive:true,force:true,maxRetries:3}));
  const manager = new ProjectManager({registryFile:path.join(root,"registry","projects.json"),
    registryRoot:path.join(root,"registry"), managedRoot:path.join(root,"workspaces"), legacyWorkspace:path.join(root,"default")});
  await mkdir(manager.legacyWorkspace);
  for (const id of ["good","corrupt","mismatch","oversized","hardlink","redirect","other"]) {
    const {workspaceRoot} = await manager.create({id,name:id});
    const file = path.join(workspaceRoot,".webui","workflow.json");
    if (id==="hardlink") {
      const other = path.join(root,"linked.json");
      await writeFile(other,JSON.stringify({run}));
      await link(other,file);
    } else if (id==="redirect") {
      const other = path.join(root,"jobs");
      await mkdir(other);
      await symlink(other,path.join(workspaceRoot,".webui","jobs"),"junction");
    } else if (id!=="other") await writeFile(file,id==="corrupt" ? "{" : id==="oversized" ? " ".repeat(1024*1024+1)
      : JSON.stringify({projectId:id==="mismatch" ? "wrong" : id, revision:1,templates:[],run}));
  }
  const before = await readFile(manager.registryFile);
  const list = await manager.list();
  const activity = id => list.projects.find(row=>row.id===id).activity;
  assert.equal(activity("good").workflow.name,"A");
  for (const id of ["corrupt","mismatch","oversized","hardlink","redirect"])
    assert.deepEqual(activity(id),{status:"unknown"});
  assert.equal(activity("other").workflow,null);
  assert.equal(list.activeId,"default");
  assert.deepEqual(await readFile(manager.registryFile),before);
});
