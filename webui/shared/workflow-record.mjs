import { workflowStep } from "./workflow-steps.mjs";

const object = value => Boolean(value && typeof value==="object" && !Array.isArray(value));
const text = value => typeof value==="string" && value.trim().length>0 && value.length<=48;
const states = new Set(["ready","launching","running","checking","review","interrupted","failed","complete","ended"]);
const steps = list => Array.isArray(list) && list.length>=1 && list.length<=8 && list.every(step =>
  typeof step?.id==="string" && workflowStep(step.id) && (step.parameters===undefined || object(step.parameters)));
const result = row => object(row) && (row.jobId==null || typeof row.jobId==="string") &&
  (row.versions===undefined || object(row.versions)) &&
  (row.delivery==null || object(row.delivery) && Array.isArray(row.delivery.issues)
    && row.delivery.issues.every(issue=>typeof issue==="string"));

export function validWorkflowRun(run,{historyOnly=false}={}) {
  if (!object(run) || !states.has(run.status) || !Number.isSafeInteger(run.index) || run.index<0
      || !Array.isArray(run.results) || run.results.length!==run.index || !run.results.every(result)
      || run.name!==undefined && !text(run.name)
      || [run.id,run.jobId,run.attemptId,run.message].some(value=>value!=null && typeof value!=="string")) return false;
  // Legacy extraction receipts can still participate in cleaning history.
  // Never render them as executable workflows without the step list.
  if (historyOnly && run.steps===undefined && run.status==="review" && run.results.length) return true;
  return steps(run.steps) && run.index<=run.steps.length && (run.status==="complete")===(run.index===run.steps.length);
}

export function checkedWorkflow(record,projectId,options) {
  if (!object(record) || record.projectId!=null && record.projectId!==projectId
      || !Number.isSafeInteger(record.revision) || record.revision<0
      || !Array.isArray(record.templates) || record.templates.length>24
      || record.templates.some(item=>!text(item?.name) || !steps(item.steps))
      || record.run!==null && !validWorkflowRun(record.run,options))
    throw Object.assign(new Error("流程记录无法核实，请核对项目和原任务后重新读取。"),
      {code:"WORKFLOW_INVALID",status:409});
  return record;
}
