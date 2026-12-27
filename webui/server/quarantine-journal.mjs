import { randomUUID } from "node:crypto";
import { lstat, readdir, unlink } from "node:fs/promises";
import path from "node:path";
import { PATHS } from "./paths.mjs";
import { readState, stateFile } from "./project-state.mjs";
import { writeJsonFileAtomic } from "./atomic-json.mjs";
import { AssetError, IMAGE_NAME, QUARANTINE_TOKEN, lstatIfPresent, verifyAlignedDirectory } from "./asset-files.mjs";
import { batchDir, fingerprint, mapImages, revision } from "./quarantine-restore.mjs";
import { beginCleaning, reviewQuarantine } from "./cleaning.mjs";
import { withAlignedMutation } from "./media-mutation.mjs";
import { invalidateViews } from "./view-cache.mjs";

const intentName=side=>"quarantine-intent-"+side+".json";
const manifestName=({side,token})=>"cleaning-"+side+"-"+token+".json";
const pending=()=>new AssetError("隔离结果待核对，请前往空间与恢复核对后继续","QUARANTINE_PENDING",409);
const write=async(name,data)=>writeJsonFileAtomic(await stateFile(name),data,{flush:true});
const identity=info=>[info.dev,info.ino].join("/");
const folderKey=async dir=>identity(await lstat(dir,{bigint:true}));
const getLabel=async side=>(await readState("roles.json",{}))[side] ?? null;
const same=(a,b)=>revision(a)===revision(b);

// Commit the complete plan once. A restart can classify every member by
// inspecting both names, even if the last rename never returned to JS.
export async function planQuarantine(side,token,names,role) {
  const dir=await verifyAlignedDirectory(side);
  const batch=await batchDir(side,token);
  const baseline=await beginCleaning(side,dir,"quarantine",names);
  // fingerprint returns the final lstat from the same verified read. Do not
  // open or stat each image a second time to capture its Windows timestamps.
  const items=await mapImages(names,async name=>({name,...await fingerprint(path.join(dir,name),true)}));
  if (role && !same(await getLabel(side),role.previousLabel)) throw pending();
  const plan={schema:1,projectId:PATHS.activeProject.id,side,token,id:randomUUID(),time:new Date().toISOString(),
    directoryId:await folderKey(dir),batchId:await folderKey(batch),...baseline,...role,items};
  plan.digest=revision(plan);
  await write(intentName(side),plan);
  return plan;
}

async function load(side) {
  const absent=Symbol();
  const value=await readState(intentName(side),absent);
  if (value===absent) return null;
  const {digest,...plan}=value;
  const {items,id,token}=plan;
  if (digest!==revision(plan) || plan.schema!==1 || plan.projectId!==PATHS.activeProject.id || side!==plan.side
      || typeof token!=="string" || !QUARANTINE_TOKEN.test(token) || !/^[a-f0-9-]{36}$/.test(id)
      || !Array.isArray(items) || !items.length || new Set(items.map(item=>item.name)).size!==items.length
      || items.some(item=>typeof item.name!=="string" || !IMAGE_NAME.test(item.name) || !/^[a-f0-9]{64}$/.test(item.sha)
        || !/^\d+\/\d+$/.test(item.key))) throw pending();
  return value;
}

export async function finishQuarantine(plan) {
  if ((await load(plan.side))?.digest!==plan.digest) throw pending();
  await unlink(await stateFile(intentName(plan.side)));
  invalidateViews();
}

export function matchesPlan(info,item,moved=false) {
  return info?.isFile() && identity(info)===item.key && String(info.mtimeNs)===item.mtime &&
    Number(info.size)===item.bytes && (moved || String(info.ctimeNs)===item.ctime);
}

async function inspect(plan) {
  const {id,side,token,items,label,previousLabel}=plan;
  const batch=await batchDir(side,token),dir=await verifyAlignedDirectory(side);
  if (!dir || await folderKey(dir)!==plan.directoryId || await folderKey(batch)!==plan.batchId) throw pending();
  const probe=async(file,item,moved)=>{
    const info=await lstatIfPresent(file,{bigint:true});
    if (!info) return null;
    if (!info.isFile()) return "unsafe";
    const actual=await fingerprint(file);
    return matchesPlan(info,item,moved) && actual.key===item.key && actual.sha===item.sha ? true : revision(actual);
  };
  const progress=await mapImages(items,async item=>[
    await probe(path.join(dir,item.name),item,false),
    await probe(path.join(batch,item.name),item,true),
  ]);
  const moved=items.filter((_,i)=>progress[i][0]===null && progress[i][1]===true);
  const names=moved.map(item=>item.name);
  const manifest=Object.fromEntries(moved.map(item=>[item.name,item.sha]));
  const existing=await readState(manifestName(plan));
  const review=await reviewQuarantine(plan,names);
  const current=label && await getLabel(side);
  const complete=names.length===items.length;
  const labeled=Boolean(label && same(current,label));
  const entries=(await readdir(batch)).filter(name=>IMAGE_NAME.test(name)).sort();
  const conflict=!review.intact || !same(entries,[...names].sort()) ||
    progress.some(([src,dst])=>!(src===true && dst===null || src===null && dst===true)) ||
    (existing!==null && !same(existing,manifest)) ||
    (review.recorded && (!existing || review.last.manifestDigest!==revision(existing))) ||
    (label && (labeled ? !complete : !same(current,previousLabel) || complete && review.recorded));
  const status=review.last?.resolvedIntentId===id ? "archived" : conflict ? "conflict"
    : review.recorded ? "recorded" : names.length ? "applied" : "original";
  return {status,review,names,manifest,labeled,complete,reviewId:revision([plan.digest,status,progress,entries,
    current,existing,review.after,review.last?.id])};
}

async function publishLabel(plan,check) {
  if (!plan.label || !check.complete || check.labeled) return;
  const roles=await readState("roles.json",{});
  if (!same(roles[plan.side] ?? null,plan.previousLabel)) throw pending();
  await write("roles.json",{...roles,[plan.side]:plan.label});
}

async function settle(plan,check,receipt) {
  let cleaning;
  if (check.status==="conflict") {
    await write("quarantine-unverified-"+plan.id+".json",plan);
    cleaning=await check.review.record(true);
  } else if (["applied","recorded"].includes(check.status)) {
    if (!check.review.recorded) await write(manifestName(plan),check.manifest);
    cleaning=await check.review.record(false,revision(check.manifest));
    if ((await inspect(plan)).status!=="recorded") throw pending();
  }
  if (receipt) await write("quarantine-resolved-"+plan.id+".json",receipt);
  await finishQuarantine(plan);
  return cleaning;
}

// Roll back ordinary move/label errors only before durable receipt publication.
// A failed receipt or cleanup is always reconciled under its original ID.
export async function commitQuarantine(plan) {
  const check=await inspect(plan);
  if (check.status!=="applied" || !check.complete) throw pending();
  try { await publishLabel(plan,check); }
  catch(error) {
    if (!same(await getLabel(plan.side),plan.previousLabel)) throw pending();
    throw error;
  }
  try { return await settle(plan,check); }
  catch { throw pending(); }
}

export async function listPendingQuarantines() {
  const rows=[];
  for (const side of ["src","dst"]) {
    try {
      const plan=await load(side);
      if (!plan) continue;
      const {status,names,reviewId,complete}=await inspect(plan);
      rows.push({kind:"quarantine",side,id:plan.id,token:plan.token,time:plan.time,status,reviewId,
        completed:names.length,total:plan.items.length,name:names[0] ?? plan.items[0].name,
        roleName:plan.label?.name,assignRole:Boolean(plan.label && complete && ["applied","recorded"].includes(status))});
    } catch { rows.push({side,kind:"quarantine",status:"damaged"}); }
  }
  return rows;
}

export async function resolvePendingQuarantine({side,id,status,reviewId,confirm}) {
  return withAlignedMutation(side,async()=>{
    const plan=await load(side);
    if (confirm!==true || typeof reviewId!=="string" || !/^[a-f0-9-]{36}$/.test(id)) throw pending();
    if (!plan) {
      const prior=await readState("quarantine-resolved-"+id+".json");
      if (prior && prior.projectId===PATHS.activeProject.id && prior.side===side && prior.id===id &&
          prior.reviewId===reviewId && prior.status===status) return {...prior,alreadyResolved:true};
      throw pending();
    }
    if (id!==plan.id) throw pending();
    const check=await inspect(plan);
    if (check.status!==status || check.reviewId!==reviewId) throw pending();
    if (status==="applied") await publishLabel(plan,check);
    const receipt={projectId:plan.projectId,side,id,status,reviewId,resolved:true,token:plan.token};
    await settle(plan,check,receipt);
    return receipt;
  },{resolve:"quarantine"});
}
