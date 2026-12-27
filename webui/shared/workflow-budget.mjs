import { workflowStep, deliveryExtensions } from "./workflow-steps.mjs";

// Compressed size depends on content. Display a reference, never substitute
// this estimate for the server's exact reservation of existing files.
export function workflowBudget(step, data) {
  const rule=workflowStep(step.id);
  const frames=step.id.endsWith(".extract_frames");
  if(!frames && !["merged","preview","encoded"].includes(rule?.output))return null;
  const clip=data.materials?.[frames ? step.id.slice(0,3) : "dst"];
  const [num,den]=String(clip?.frameRate).split("/").map(Number);
  const fps=Number(step.parameters?.fps)||num/(den||1);
  let count=frames ? 0 : data.datasets?.[rule.output==="encoded"?"merged":"dstFrames"]?.count;
  if(!count)count=Math.ceil(clip?.durationSeconds*fps);
  if(rule.output==="preview" && step.parameters?.frameCount)count=Math.min(count,step.parameters.frameCount);
  const extensions=deliveryExtensions(rule);
  const bytes=count*clip?.width*clip?.height*(frames?3:4)*Math.max(1,extensions.length);
  const versions=new Set(extensions.flatMap(ext=>["result."+ext,"result_mask."+ext]));
  const previous=(data.outputs||[]).reduce((sum,item)=>sum+(versions.has(item.name)?Number(item.bytes)||0:0),0);
  return {raw:Number.isSafeInteger(bytes)&&bytes>0?bytes:null,previous};
}
