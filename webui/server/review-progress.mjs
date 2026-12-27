import { createHash, randomUUID } from "node:crypto";
import { AssetError } from "./asset-files.mjs";
import { PATHS } from "./paths.mjs";
import { readState, saveState } from "./project-state.mjs";
import { inspectWorkspaceImages } from "./workspace-image-inventory.mjs";

const digest = value => createHash("sha256").update(JSON.stringify(value)).digest("hex");
const invalid = () => new AssetError("复核范围无效，请重新分析", "REVIEW_INVALID");
const conflict = () => new AssetError("复核记录或素材已变化，请重新读取", "REVIEW_CHANGED", 409);

export function frameVersion({ versions }) {
  return digest([versions.dstFrames, versions.merged, versions.mergedMask]);
}

function scopeFile(scope) {
  const { kind, side, version, threshold, mode, total } = scope;
  if (!/^[0-9a-f]{64}$/.test(version) || !Number.isSafeInteger(total) || total <= 0) throw invalid();
  if (kind === "frames") return "review-frames.json";
  if (!["src","dst"].includes(side) || !Number.isFinite(threshold)) throw invalid();
  // UI sliders have fixed hundredth steps. Never merge thresholds by rounding.
  const step = Math.round(threshold * 100);
  if (step / 100 !== threshold) throw invalid();
  if (kind === "roles" && step >= 30 && step <= 85) return "review-roles-" + side + "-" + step + ".json";
  if (kind === "similarity" && ["paired","batch"].includes(mode) && step >= 72 && step <= 98)
    return ["review",kind,side,mode,step].join("-") + ".json";
  throw invalid();
}

async function load(scope) {
  const file = scopeFile(scope);
  const key = digest([1, PATHS.activeProject.id, file, scope.version, scope.total]);
  const stored = await readState(file);
  if (stored !== null && (!Array.isArray(stored?.rows) || stored.revision !== digest([stored.key,stored.rows])))
    throw new AssetError("项目复核记录损坏，请检查记录文件", "REVIEW_CORRUPT", 500);
  const rows = stored?.key === key ? stored.rows : [];
  return { file, key, rows, revision:digest([key,rows]) };
}

function validMark(scope, value) {
  if (scope.kind === "frames") return Number.isSafeInteger(value) && value >= 0 && value < scope.total;
  if (typeof value !== "string" || !/^\d{1,15}(\+\d{1,15})?$/.test(value)) return false;
  const parts = value.split("+").map(Number);
  const paired = scope.mode === "paired";
  return parts.join("+") === value && parts.length === (paired ? 2 : 1)
    && (!paired || parts[0] < parts[1])
    && parts.every(n => n < scope.total && n % (paired ? 250 : 500) === 0);
}

// Only an analyzed window can be confirmed. Tickets contain no paths or
// descriptors and expire on restart. Confirmed selections survive a restart.
const tickets = new Map();
export function issueRoleWindow(scope, offset, names, result) {
  const indexes = new Map(names.map((name,i) => [name,offset+i]));
  const allowed = result.groups.flatMap(group => group.members.map(member => indexes.get(member.name)));
  const protectedIndexes = result.invalid.map(item => indexes.get(item.name));
  const all = [...allowed,...protectedIndexes];
  if (all.length !== names.length || new Set(all).size !== names.length || all.includes(undefined)) throw invalid();
  const ticket = randomUUID();
  tickets.set(ticket,{ scope:scopeFile(scope), side:scope.side, version:scope.version, offset, allowed, protectedIndexes });
  if (tickets.size > 32) tickets.delete(tickets.keys().next().value);
  return { ticket, allowed };
}

export function protectedRoleSelection(side,{names,fingerprint},ticket,selected,sameSide) {
  const row=tickets.get(ticket);
  if(!row || row.side!==side || row.version!==fingerprint || row.offset!==0 ||
     row.allowed.length+row.protectedIndexes.length!==names.length) throw conflict();
  const valid=new Set(row.allowed.map(i=>names[i]));
  if(!Array.isArray(selected)||!selected.length||selected.some(name=>!valid.has(name)))throw invalid();
  return sameSide ? [...selected,...row.protectedIndexes.map(i=>names[i])] : selected;
}

function confirmBatch(scope, rows, change) {
  const window = tickets.get(change.ticket);
  if (!window || window.scope !== scopeFile(scope) || window.version !== scope.version) throw conflict();
  const { offset, allowed, protectedIndexes } = window;
  const keep = change.keep;
  const valid = new Set(allowed);
  if (!Array.isArray(keep) || keep.some(index => !valid.has(index)) || new Set(keep).size !== keep.length) throw invalid();
  const next = rows.filter(row => row.offset !== offset);
  next.push({ offset, keep:keep.sort((a,b)=>a-b), protectedIndexes });
  return next.sort((a,b)=>a.offset-b.offset);
}

// Called under the server workspace write reservation. Re-read the live
// inventory and compare the exact revision shown by the requesting browser.
export async function reviewProgress({ scope, change }, snapshot) {
  if (!scope) throw invalid();
  const { file, key, rows, revision } = await load(scope);
  if (!change) return { rows, revision };
  if (change.revision !== revision) throw conflict();
  if (scope.kind === "frames") {
    const inventory = await inspectWorkspaceImages(PATHS.workspaceRoot);
    if (scope.version !== frameVersion(inventory) || scope.total !== inventory.datasets.dstFrames.count) throw conflict();
  } else {
    const live = await snapshot(scope.side);
    if (scope.version !== live.fingerprint || scope.total !== live.names.length) throw conflict();
  }
  let next;
  if (scope.kind === "roles") {
    next = confirmBatch(scope, rows, change);
  } else {
    const { mark, checked } = change;
    if (!validMark(scope,mark) || typeof checked !== "boolean") throw invalid();
    next = rows.filter(row => row !== mark);
    if (checked) next.push(mark);
    if (scope.kind === "frames") next.sort((a,b)=>a-b);
  }
  const result = { rows:next, revision:digest([key,next]) };
  await saveState(file,{ key,...result });
  return result;
}

export async function reviewedRoleNames(side, snapshot, review, sameSide) {
  if (!review) throw new AssetError("请先复核每一批人物候选", "ROLE_SELECTION_INVALID");
  const { names, fingerprint } = snapshot;
  const { rows, revision } = await load({ kind:"roles", side, version:fingerprint, total:names.length, threshold:review.threshold });
  if (revision !== review.revision || rows.length !== Math.ceil(names.length / 2000)) throw conflict();
  const selected = [];
  for (const [i,row] of rows.entries()) {
    if (row.offset !== i * 2000) throw conflict();
    const indices = [...row.keep,...row.protectedIndexes];
    if (new Set(indices).size !== indices.length || indices.some(index => !Number.isSafeInteger(index)
        || index < row.offset || index >= row.offset + 2000 || index >= names.length)) throw conflict();
    for (const index of sameSide ? indices : row.keep) selected.push(names[index]);
  }
  if (!rows.some(row => row.keep.length)) throw invalid();
  return selected;
}
