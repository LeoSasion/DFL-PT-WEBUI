// Drafts stay in this browser session and are bounded across workspace/side pairs.
export function createRoleReviewStore(limit = 6) {
  const drafts = new Map();
  return {
    get(key) {
      const draft = drafts.get(key);
      return draft ? { ...draft, selected: [...draft.selected] } : null;
    },
    set(key, draft) {
      if (!key) return;
      drafts.delete(key);
      drafts.set(key, { ...draft, selected: [...draft.selected] });
      while (drafts.size > limit) drafts.delete(drafts.keys().next().value);
    },
    delete(key) { drafts.delete(key); },
  };
}

export function roleReviewRecovery(error, phase) {
  if (error?.code === "ROLE_RECOVERY_REQUIRED") return "recovery";
  if (phase === "refresh") return "refresh";
  if (phase === "save" || ["ROLE_DATASET_CHANGED","REVIEW_CHANGED"].includes(error?.code)) return "analyze";
  if (phase === "analyze" && /准备视觉依赖/.test(error?.message ?? "")) return "dependencies";
  if (["WORKSPACE_JOB_BUSY", "WORKSPACE_MUTATION_BUSY", "ROLE_ASSIGNMENT_BUSY", "PROJECT_RESTART_PENDING"].includes(error?.code)) return null;
  // A lost mutation response does not establish that it failed. Refresh recovery
  // history before offering another write; never automatically repeat assignment.
  return phase === "analyze" ? "analyze" : "refresh";
}

// Keep only user intent in tab storage. Never persist analysis tickets,
// thumbnails, descriptors, server approvals or executable requests.
const prefix="dfl-role-draft-v1:";
const unavailable=new Set();
export const roleDraftKey=(workspace,side)=>workspace ? prefix+JSON.stringify([workspace,side]) : null;

export function readRoleDraft(key,side) {
  if (!key) return null;
  let raw;
  try { raw=sessionStorage.getItem(key); }
  catch { return null; }
  try {
    if (!raw) return null;
    const row=JSON.parse(raw);
    if (row.key!==key || row.side!==side || !["src","dst"].includes(row.targetSide) ||
      !Number.isSafeInteger(row.offset) || row.offset<0 || row.offset%2000 ||
      !Number.isFinite(row.threshold) || row.threshold<0.3 || row.threshold>0.85 ||
      Math.round(row.threshold*100)/100!==row.threshold ||
      typeof row.roleName!=="string" || row.roleName.length>60 ||
      !/^[a-f0-9]{64}$/.test(row.fingerprint) ||
      !(row.revision===null || /^[a-f0-9]{64}$/.test(row.revision)) ||
      !(row.windowDigest===null || typeof row.windowDigest==="string" && /^[a-f0-9]{64}$/.test(row.windowDigest)) ||
      !Array.isArray(row.selected) || row.selected.length>2000 ||
      new Set(row.selected).size!==row.selected.length ||
      row.selected.some(name=>typeof name!=="string" || !name || name.length>255)) return {invalid:true};
    return row;
  } catch { return {invalid:true}; }
}

export function persistRoleDraft(key,draft) {
  if (!key) return false;
  try {
    if (draft) {
      if (!sessionStorage.getItem(key) && Object.keys(sessionStorage).filter(k=>k.startsWith(prefix)).length>=6)
        throw new Error("Draft storage full");
      sessionStorage.setItem(key,JSON.stringify(draft));
    } else sessionStorage.removeItem(key);
    unavailable.delete(key);
    return true;
  } catch {
    unavailable.add(key);
    return false;
  }
}

export function hasRoleDraft(workspace) {
  return ["src","dst"].some(side=>{
    const key=roleDraftKey(workspace,side);
    return unavailable.has(key) || Boolean(readRoleDraft(key,side));
  });
}

export function matchesRoleDraft(draft,groups) {
  const known=new Set(groups.groups.flatMap(group=>group.members.map(member=>member.name)));
  return groups.side===draft.side && groups.fingerprint===draft.fingerprint && groups.threshold===draft.threshold &&
    (!draft.windowDigest || groups.windowDigest===draft.windowDigest) &&
    groups.offset===draft.offset && (groups.batch?.revision ?? null)===draft.revision &&
    draft.selected.every(name=>known.has(name));
}
