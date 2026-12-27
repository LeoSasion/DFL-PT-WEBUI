import { lstat, readdir, readFile } from "node:fs/promises";
import path from "node:path";
import { PATHS } from "./paths.mjs";
import { stateFile } from "./project-state.mjs";
import { readBatchReceipt } from "./media-recovery.mjs";
import { cleaningLog } from "./cleaning.mjs";
import { IMAGE_NAME, QUARANTINE_TOKEN } from "./asset-files.mjs";
import { hasCompleteRolePlan } from "./role-assignment-manager.mjs";

const sides = ["src","dst"];
const relative = file => path.relative(PATHS.workspaceRoot,file).split(path.sep).join("/");
const stats = () => ({count:0,bytes:0,skipped:0});
const stat = file => lstat(file,{bigint:true}).catch(error=>{
  if (error.code!=="ENOENT") throw error;
});
async function receipt(file) {
  const info=await stat(file);
  if (!info?.isFile() || info.size>4n*1024n*1024n) return null;
  try { return JSON.parse(await readFile(file,"utf8")); }
  catch { return null; }
}

// Group logical sizes by directory and batch. Receipts describe provenance,
// not a fresh byte-for-byte verification. Never follow a path from a receipt.
export async function recoverySpace() {
  await stateFile("delivery-index.json");
  const entries=[];
  function group(name) {
    const row={name,...stats(),batches:[]};
    entries.push(row);
    const batches=new Map();
    return function account(folder,side,id,kind,info) {
      const location=relative(folder), key=location+"|"+kind;
      if (!batches.has(key)) {
        const batch={location,side,id,kind,...stats()};
        batches.set(key,batch);
        row.batches.push(batch);
      }
      for (const item of [row,batches.get(key)]) {
        if (info.isFile()) { item.count++; item.bytes+=Number(info.size); }
        else item.skipped++;
      }
    };
  }
  async function walk(folder,visit) {
    const stack=[folder];
    while (stack.length) {
      const file=stack.pop(), info=await stat(file);
      if (!info) continue;
      if (info.isDirectory()) {
        for (const child of await readdir(file)) stack.push(path.join(file,child));
      } else await visit(file,info);
    }
  }
  const children=async dir=>(await stat(dir))?.isDirectory() ? readdir(dir) : [];
  const runtime=PATHS.runtimeRoot;
  const restores = new Map();
  const deliveryLinks=new Set(),fragmentLinks=new Set();
  let distinctDeliveryBytes=0,distinctFragmentBytes=0;
  for (const side of sides) restores.set(side,await receipt(path.join(runtime,"restore-intent-"+side+".json")));
  for (const name of ["archive","quarantine","alignment-backups","alignment-restores","role-assignments","deliveries"]) {
    const add=group(name), root=path.join(runtime,name);
    const records=new Map(),tokens=new Map();
    await walk(root,async(file,info)=>{
      const parts=path.relative(root,file).split(path.sep);
      let depth=name==="archive"?3:["deliveries","role-assignments"].includes(name)?1:2;
      depth=Math.min(depth,parts.length-1);
      const folder=path.join(root,...parts.slice(0,depth)), id=path.basename(folder);
      let side=sides.includes(parts[depth-2]) ? parts[depth-2] : null;
      let kind="unknown";
      if (name==="deliveries" && info.isFile()) {
        const key=info.dev+"/"+info.ino;
        if (!deliveryLinks.has(key)) distinctDeliveryBytes+=Number(info.size);
        deliveryLinks.add(key);
        if (/^\.part-.+|\.part$/i.test(parts.at(-1))) {
          if (!fragmentLinks.has(key)) distinctFragmentBytes+=Number(info.size);
          fragmentLinks.add(key);
          const retained=/^fragments-([a-f0-9-]{36})-[\w-]+$/.exec(id);
          return add(folder,"dst",retained?.[1] ?? id.replace(/^pending-/,""),"fragment",info);
        }
      }
      if (name==="quarantine" && side && QUARANTINE_TOKEN.test(id)) {
        if (!records.has(folder)) records.set(folder,await receipt(path.join(runtime,"cleaning-"+side+"-"+id+".json")));
        const hashes=records.get(folder),intent=restores.get(side);
        const retained=parts.length===4 && /^\.retained-([a-f0-9-]{36})$/.exec(parts[2]);
        const image=parts.at(-1);
        // Count direct originals once. Never offer staging or retained copies.
        if ((parts.length===3 || retained) && IMAGE_NAME.test(image) && info.isFile()) {
          if (!tokens.has(folder)) tokens.set(folder,{side,token:id,count:0,total:hashes ? Object.keys(hashes).length : null});
          if (!retained) tokens.get(folder).count++;
        }
        if ((retained || parts.length===3) && IMAGE_NAME.test(image) && /^[a-f0-9]{64}$/.test(hashes?.[image])) kind="original";
        if (retained) {
          const stage=/^\.(\d+)\.tmp$/.exec(image);
          if (stage && intent?.id===retained[1] && intent.token===id &&
            intent.targetKeys?.[stage[1]]===[info.dev,info.ino].join("/") &&
            intent.items?.[stage[1]]?.bytes===Number(info.size)) kind="staging";
          return add(path.dirname(file),side,retained[1],info.isFile()?kind:"unknown",info);
        }
      } else if (name==="role-assignments" && depth===1) {
        if (!records.has(folder)) {
          const row=await receipt(path.join(folder,"manifest.json"));
          records.set(folder,{row,verifiedPlan:hasCompleteRolePlan(row)});
        }
        const {row,verifiedPlan}=records.get(folder);
        if (row?.token===id && sides.includes(row.targetSide)) {
          side=row.targetSide;
          if (verifiedPlan && ((parts.length===2 && parts[1]==="manifest.json") ||
              (parts[1]==="previous" && row.previous.includes(parts[2])))) kind="rollback";
        } else if (/^stage-[a-f0-9]{16}$/.test(id)) kind="staging";
      } else if (name==="deliveries" && depth===1) {
        side="dst";
        const pending=id.startsWith("pending-");
        if (!records.has(folder)) records.set(folder,await receipt(path.join(folder,pending?"plan.json":"receipt.json")));
        const row=records.get(folder), member=parts.at(-1);
        if (parts.length===2 && row?.id===(pending?id.slice(8):id)) {
          if (pending) kind="staging";
          else if (["receipt.json","plan.json"].includes(member) ||
            /^result(?:_mask)?\.(mp4|mov|avi|nut)(\.media\.json)?$/.test(member)
            && (row.members ? row.members[member]?.bytes===Number(info.size) : member.includes("."+row.extension))) kind="original";
        }
      } else if (side && QUARANTINE_TOKEN.test(id)) {
        kind=name==="alignment-restores" ? "rollback" : "original";
      }
      add(folder,side,id,info.isFile()?kind:"unknown",info);
    });
    if (name==="deliveries") Object.assign(entries.at(-1),{distinctBytes:distinctDeliveryBytes,distinctFragmentBytes});
    if (name==="quarantine") {
      const groups=new Map([...tokens.values()].map(group=>[group.side+group.token,group]));
      for (const side of sides) {
        const history=await cleaningLog(side).catch(()=>null);
        for (const row of history ?? []) {
          if (!QUARANTINE_TOKEN.test(row?.token)) continue;
          const key=side+row.token;
          if (row.kind==="quarantine") {
            if (!groups.has(key)) groups.set(key,{side,token:row.token,count:0,total:row.count});
            const group=groups.get(key);
            group.time=row.time;
            group.role=row.role;
            group.originalId=row.id;
          } else if (row.kind==="restore" && groups.has(key)) {
            const group=groups.get(key);
            (group.receipts ??= []).push({id:row.id,count:row.count,time:row.time,verified:row.verified,
              first:row.names?.[0],last:row.names?.at(-1),offset:row.offset});
          }
        }
        for (const group of groups.values()) if (group.side===side) {
          group.restored=(group.receipts ?? []).reduce((n,row)=>n+row.count,0);
          group.uncertain=!history || group.total!=null && group.total!==group.count+group.restored;
        }
      }
      entries.at(-1).tokens=[...groups.values()].sort((a,b)=>Number(!a.count)-Number(!b.count) || b.token.localeCompare(a.token));
    }
  }
  const history=group("history"), frames=group("frame-backups"), video=group("video-backups");
  const segments=path.join(runtime,"video");
  if ((await stat(segments))?.isDirectory()) {
    const staging=path.join(segments,"staging");
    for (const child of await children(staging)) {
      const folder=path.join(staging,child);
      const match=/^(src|dst)-(\d{14}-[a-f0-9]{10})$/.exec(child);
      await walk(folder,(file,info)=>frames(folder,match?.[1] ?? null,match?.[2] ?? child,
        match && info.isFile() ? "staging" : "unknown",info));
    }
  }
  async function collectHistory(side,dir) {
    for (const id of await children(dir)) {
      const folder=path.join(dir,id);
      let originals;
      if (/^faceset-[a-f0-9]{32}$/.test(id) && (await stat(folder))?.isDirectory()) {
        const source=dir.replace(/_(history|trash)$/,"");
        const file=path.join(folder,"receipt.json");
        const record=await readBatchReceipt(file,id,source,await stat(file)).catch(()=>null);
        if (record) originals=new Set(record.receipt.entries.map(item=>item.backup));
      }
      await walk(folder,(file,info)=>{
        const member=path.relative(folder,file).split(path.sep).join("/");
        const kind=!originals || !info.isFile() ? "unknown"
          : originals.has(member) || member==="receipt.json" ? "original"
          : member.startsWith("staging/") ? "staging" : "unknown";
        history(folder,side,id,kind,info);
      });
    }
  }
  for (const side of sides) {
    const parent=path.join(PATHS.workspaceRoot,"data_"+side);
    await collectHistory(side,parent+"_history");
    await collectHistory(side,parent+"_trash");
    if (!(await stat(parent))?.isDirectory()) continue;
    for (const child of await readdir(parent)) {
      const folder=path.join(parent,child);
      if (/^(aligned|aligned_debug|aligned_xseg)_(history|trash)$/.test(child)) await collectHistory(side,folder);
      if (child==="aligned") {
        for (const person of await children(folder))
          if (/^.+_(history|trash)$/.test(person)) await collectHistory(side,path.join(folder,person));
      }
      if (!child.startsWith(".frame-extract-backup-")) continue;
      const id=child.slice(".frame-extract-backup-".length);
      const marker=path.join(folder,".complete.json");
      const record=(await stat(folder))?.isDirectory() && await receipt(marker);
      const completed=record?.id===id && record.count>0 && record.count===(await readdir(folder)).length-1;
      await walk(folder,(file,info)=>{
        if (file===marker && info.isFile()) return;
        frames(folder,side,id,completed && info.isFile() ? "rollback" : "unknown",info);
      });
    }
  }
  const marker=path.join(PATHS.workspaceRoot,".video-delivery-pending.json");
  const pending=await stat(marker) ? (await receipt(marker))?.id ?? true : false;
  for (const child of await readdir(PATHS.workspaceRoot)) {
    const folder=path.join(PATHS.workspaceRoot,child);
    if (child.startsWith(".video-export-backup-")) {
      const id=child.slice(".video-export-backup-".length);
      const plan=(await stat(folder))?.isDirectory() && await receipt(path.join(folder,"delivery.json"));
      const complete=plan?.id===id && plan.schemaVersion===1 && pending!==true && pending!==id;
      await walk(folder,(file,info)=>{
        const member=path.basename(file);
        const known=member==="delivery.json" || /^[a-f0-9]{64}$/.test(plan?.old?.[member]);
        video(folder,"dst",id,complete && known && info.isFile() ? "rollback" : "unknown",info);
      });
    } else if (/^\.(video-(delivery|recovery)|extract)-[a-z0-9_]+$/.test(child)) {
      const extraction=child.startsWith(".extract-");
      await walk(folder,(file,info)=>(extraction?frames:video)(folder,extraction?null:"dst",child,
        info.isFile()?"staging":"unknown",info));
    }
  }
  return entries;
}
