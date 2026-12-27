import fs from "node:fs/promises";
import path from "node:path";
import assert from "node:assert/strict";
import { PATHS } from "../server/paths.mjs";
const temp=process.env.DFLSN_ISOLATED_TEST_ROOT;
assert.match(path.basename(temp),/^dflsn-webui-tests-/);
assert.equal(await fs.realpath(PATHS.workspaceRoot),await fs.realpath(path.join(temp,"repo","workspace")));
export const count=10000, id=i=>"1234abcd-abcd-4321-b123-"+String(i).padStart(12,"0");
export async function seed(){
  await fs.mkdir(PATHS.jobsRoot,{recursive:true});
  let cursor=0;
  async function write(){
    while(cursor<count) {
      const i=cursor++, directory=path.join(PATHS.jobsRoot,id(i));
      const createdAt=new Date(1700000000000+i).toISOString();
      await fs.mkdir(directory);
      await fs.writeFile(path.join(directory,"metadata.json"),JSON.stringify({id:id(i),commandId:"src.extract_faces",
        label:"SRC 提取 "+i,createdAt,startedAt:createdAt,endedAt:createdAt,state:"succeeded",
        exitCode:0,sequence:1,parameters:{detector:"s3fd"},locks:[],workspaceAccess:[]}),{flag:"wx"});
      await fs.writeFile(path.join(directory,"events.ndjson"),JSON.stringify({sequence:1,type:"job.finished",jobId:id(i),payload:{state:"succeeded",exitCode:0}})+"\n");
    }
  }
  await Promise.all(Array.from({length:12},write));
}
