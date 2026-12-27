import { lstat } from "node:fs/promises";
import path from "node:path";
import { workflowStep, deliveryExtensions } from "../shared/workflow-steps.mjs";
import { PATHS } from "./paths.mjs";
import { inspectStorage } from "./system-diagnostics.mjs";

// Only count bytes we know must be copied. A raw RGB estimate is not a
// lower bound for compressed frames and must never decide admission.
export async function requireStepSpace(id, storage=inspectStorage, root=PATHS.workspaceRoot) {
  const rule=workflowStep(id);
  if (!rule) return;
  let requiredBytes=0;
  for(const ext of deliveryExtensions(rule)) {
    for(const base of ["result","result_mask"]) for(const suffix of ["",".media.json"]) {
      const name=base+"."+ext+suffix;
      const info=await lstat(path.join(root,name)).catch(error=>{
        if(error.code!=="ENOENT")throw error;
      });
      if(info?.isFile())requiredBytes+=info.size;
    }
  }
  const sample=await storage(root,{requiredBytes});
  if(sample.ready!==true) {
    const detail=sample.shortfallBytes ? "，还差 "+Math.ceil(sample.shortfallBytes/2**20)+" MiB" : "";
    throw Object.assign(new Error("可用磁盘空间低于预留值或不足以保留旧版"+detail),{
      status:409,code:"WORKSPACE_STORAGE_INSUFFICIENT",storage:sample,
    });
  }
  return sample;
}
