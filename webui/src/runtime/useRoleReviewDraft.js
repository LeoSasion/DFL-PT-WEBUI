import { useCallback, useEffect, useState } from "react";
import { createRoleReviewStore, persistRoleDraft, readRoleDraft, roleDraftKey } from "../domain/role-review.js";

const store = createRoleReviewStore();
const empty = (key, side) => ({ key, threshold:0.5, data:null, selected:[], roleName:"", targetSide:side });
function load(key,side) {
  return store.get(key) ?? {...empty(key,side),savedDraft:readRoleDraft(key,side)};
}

export function useRoleReviewDraft(workspaceKey, side) {
  const key = roleDraftKey(workspaceKey,side);
  const [draft, setDraft] = useState(() => load(key,side));
  const [failed,setFailed]=useState(false);
  const current = draft.key === key ? draft : empty(key, side);
  useEffect(() => { setFailed(false); setDraft(load(key,side)); }, [key, side]);
  useEffect(() => {
    if (draft.key!==key || !key) return;
    store.set(key,draft);
    if (draft.savedDraft) return;
    const {data,roleName,selected,targetSide,analyzedAtThreshold,uncertain}=draft;
    const payload=draft.edited && data ? {
      key,side,roleName,targetSide,selected,threshold:analyzedAtThreshold,
      fingerprint:data.fingerprint,offset:data.offset ?? 0,revision:data.batch?.revision ?? null,
      windowDigest:data.windowDigest ?? null,uncertain:Boolean(uncertain),
    } : null;
    setFailed(!persistRoleDraft(key,payload));
  }, [draft,key,side]);
  const update = useCallback(patch => setDraft(previous => {
    const base = previous.key === key ? previous : empty(key, side);
    return { ...base, ...(typeof patch === "function" ? patch(base) : patch) };
  }),[key,side]);
  return [current,update,failed];
}
