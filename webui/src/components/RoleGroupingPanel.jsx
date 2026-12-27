import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useI18n } from "../i18n.jsx";
import { runtimeApi } from "../runtime/api.js";
import { LoadingProgress } from "./ProgressFeedback.jsx";
import { useDialogFocus } from "./Overlays.jsx";
import { useRoleReviewDraft } from "../runtime/useRoleReviewDraft.js";
import { matchesRoleDraft, roleReviewRecovery } from "../domain/role-review.js";

function RoleConfirmation({ open, busy, error, name, side, targetSide, count, total, keepCount, protectedCount, impact, onClose, onConfirm, onRecover, recoveryLabel }) {
  const { t } = useI18n();
  const { dialogRef, initialFocusRef } = useDialogFocus(open, () => { if (!busy) onClose(); });
  if (!open) return null;
  return <div className="modal-backdrop"><section className="modal-card role-confirmation" role="dialog" aria-modal="true" aria-labelledby="role-confirm-title" ref={dialogRef}>
    <header><h2 id="role-confirm-title">{t("确认角色去向")}</h2></header>
    <div className="role-confirm-body"><strong>{name} → {targetSide.toUpperCase()}</strong><p>{t("保留 {count} 张",{count})}</p>
      {protectedCount>0 && <p>{t("已选 {count} 张",{count:keepCount})} · {t("无法分析的 {count} 张留在原侧",{count:protectedCount})}</p>}
      {impact && <>
        <p>{t("目标侧将归档 {count} 个文件，共 {bytes} 字节",{count:impact.files, bytes:impact.bytes.toLocaleString()})}</p>
        <p>{impact.paths.join("、")}</p>
      </>}
      <p>{side === targetSide ? t("本侧其他 {count} 张将移入恢复区。",{count:total-count}) : t("将复制所选人脸、原视频和源帧到另一侧；目标侧原素材及受影响的成片会先归档，可恢复。来源侧保持不变。")}</p>
    </div>
    {error ? <div className="role-help" role="alert"><p>{error}</p>{onRecover ? <button className="button secondary" type="button" disabled={busy} onClick={onRecover}>{recoveryLabel}</button> : null}</div> : null}
    <footer><button ref={initialFocusRef} type="button" className="button secondary" disabled={busy} onClick={onClose}>{t("返回复核")}</button><button type="button" className="button primary" disabled={busy} onClick={onConfirm}>{busy ? t("正在分配…") : t("确认分配")}</button></footer>
  </section></div>;
}


function RoleRestoreConfirmation({ record, busy, error, onClose, onConfirm }) {
  const { t } = useI18n();
  const { dialogRef,initialFocusRef } = useDialogFocus(Boolean(record),() => { if (!busy) onClose(); });
  if (!record) return null;
  return <div className="modal-backdrop"><section className="modal-card role-confirmation" role="dialog" aria-modal="true" aria-labelledby="role-restore-title" ref={dialogRef}>
    <header><h2 id="role-restore-title">{t("恢复人物分配")}</h2></header>
    <div className="role-confirm-body"><strong>{record.name ?? t("恢复记录")} · {record.targetSide.toUpperCase()}</strong>
      {record.createdAt ? <p>{new Date(record.createdAt).toLocaleString()}</p> : null}
      <p>{record.token}</p>
      {record.pending ? <p>{t("旧件")} {record.previous.join("、") || "—"} · {t("已安装")} {record.installed.join("、") || "—"}</p> : <>
        <p>{t("目标侧将归档 {count} 个文件，共 {bytes} 字节",{count:record.current.files,bytes:record.current.bytes.toLocaleString()})} · {record.current.paths.join("、") || "—"}</p>
        <p>{t("将恢复 {count} 个文件，共 {bytes} 字节",{count:record.archive.files,bytes:record.archive.bytes.toLocaleString()})} · {record.archive.paths.join("、") || "—"}</p>
      </>}
      <p>{record.pending ? t("撤回本次安装，恢复旧件。遇到冲突会停止。") : t("恢复分配前的目标素材？当前目标素材会先归档，仍可撤回。")}</p>
      {error ? <p role="alert">{error}</p> : null}
    </div>
    <footer><button ref={initialFocusRef} type="button" className="button secondary" disabled={busy} onClick={onClose}>{t("取消")}</button><button type="button" className="button primary" disabled={busy} onClick={onConfirm}>{busy ? t("恢复中…") : t("确认恢复")}</button></footer>
  </section></div>;
}

const RoleMember=memo(function RoleMember({member,chosen,disabled,toggle,side,onNavigateDataset}) {
  const { t } = useI18n();
  return <article className={chosen ? "is-selected" : ""}>
    <button type="button" disabled={disabled} aria-pressed={chosen} aria-label={member.name} onClick={()=>toggle(member.name)}>
      <img src={member.imageUrl} alt={member.name} loading="lazy" decoding="async" />
      <span>{chosen ? t("待保留") : t("未选择")}</span>
    </button><div><strong title={member.name}>{member.name}</strong><small>{member.score.toFixed(3)}</small></div>
    <button type="button" aria-label={t("查看 {name}",{name:member.name})} onClick={() => onNavigateDataset(side, member)}>{t("查看")}</button>
  </article>;
});

export function RoleGroupingPanel({ side, workspaceKey, refreshVersion, onError, onNotice, onNavigateDataset, onOpenCommand, onWorkspaceChange, onBusyChange, nextStep, onNext, onPendingReview, reportPending }) {
  const { t } = useI18n();
  const [review, updateReview, draftFailed] = useRoleReviewDraft(workspaceKey, side);
  const { threshold, data, selected, roleName, targetSide, savedDraft } = review;
  const setSelected = update => updateReview(previous => ({ edited:true,selected:typeof update === "function" ? update(previous.selected) : update }));
  const toggleMember=useCallback(name=>updateReview(({selected})=>({
    edited:true, selected:selected.includes(name) ? selected.filter(item=>item!==name) : [...selected,name],
  })),[updateReview]);
  const [phase, setPhase] = useState(null);
  const busy = Boolean(phase);
  const [failure, setFailure] = useState(null);
  const [impact, setImpact] = useState(null);
  const [confirming, setConfirming] = useState(false);
  const [restoreTarget, setRestoreTarget] = useState(null);
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [start,setStart] = useState(0);
  const pageSize = 100;
  const visibleGroups = useMemo(()=>{
    let count=0;
    return data?.groups.flatMap((group,index)=>{
      const left = Math.max(0,start-count);
      const right = start+pageSize-count;
      count += group.members.length;
      return right>left && left<group.members.length ? [{group,index,members:group.members.slice(left,right)}] : [];
    }) ?? [];
  },[data,start]);
  const pendingRole = history.find(row => row.pending && (row.targetSide === side || row.targetSide === targetSide));
  const invalid = review.stale || (data && review.analyzedAtThreshold !== threshold);
  const requiresCheck = Boolean(review.uncertain || pendingRole || failure?.phase === "refresh");
  useEffect(() => {
    // A local read only covers role records. Only a full desk check can
    // clear the project-wide warning after other kinds of edit failures.
    if (requiresCheck) reportPending?.(true);
  }, [requiresCheck, reportPending]);
  const generation = useRef(0);
  const inFlight = useRef(false);
  const error = failure ? t(failure.error.message) : "";
  const analysisCancelled = failure?.phase === "analyze" && failure.error.code === "OPERATION_CANCELLED";
  const canResumeAnalysis = failure?.phase === "analyze" && failure.error.code === "OPERATION_OBSERVATION_LOST"
    && failure.error.operation?.id && failure.error.cause?.status !== 404;
  const reviewAgain = failure?.error.code === "ROLE_TARGET_CHANGED" ||
    (failure?.phase === "assign" && failure.error.code === "ROLE_MEDIA_BUSY");
  const recovery = reviewAgain ? "preview" : canResumeAnalysis ? "resume" : failure ? roleReviewRecovery(failure.error,failure.phase) : null;
  useEffect(() => { onBusyChange?.(busy); return () => onBusyChange?.(false); }, [busy, onBusyChange]);
  useEffect(() => {
    generation.current += 1;
    setFailure(null); setImpact(null); setConfirming(false); setRestoreTarget(null); setResult(null); setHistory([]);
    let cancelled = false;
    void runtimeApi.roleAssignments().then(records => { if (!cancelled) setHistory(records); }).catch(error => {
      if (!cancelled) setFailure({error,phase:"refresh"});
    });
    return () => { cancelled = true; generation.current += 1; };
  }, [side, workspaceKey, refreshVersion]);
  const chosen = useMemo(() => new Set(selected), [selected]);
  const batch = data?.batch;
  const saved = batch?.rows.find(row=>row.offset===data.offset);
  const memberIndices = useMemo(()=>batch ? new Map(data.groups.flatMap(group=>group.members)
    .map((member,i)=>[member.name,batch.allowed[i]])) : null,[batch,data]);
  const currentSelection = useMemo(()=>memberIndices
    ? selected.map(name=>memberIndices.get(name)).sort((a,b)=>a-b) : [],[memberIndices,selected]);
  const dirty = batch && JSON.stringify(currentSelection)!==JSON.stringify(saved?.keep ?? []);
  const pageCount = batch ? Math.ceil(data.total/2000) : 1;
  const keepCount = batch ? batch.rows.reduce((n,row)=>n+row.keep.length,0) : selected.length;
  const protectedCount = batch?.rows.reduce((n,row)=>n+row.protectedIndexes.length,0) ?? data?.invalidCount ?? 0;
  const assignedCount = keepCount + (side===targetSide ? protectedCount : 0);
  const ready = batch ? batch.rows.length===pageCount && !dirty : !data?.truncated;
  const canAssign = !busy && !invalid && !requiresCheck && ready && keepCount>0 && !!roleName.trim();
  const report = (error, phase) => {
    setFailure({error,phase});
    if (phase !== "analyze" || error.code !== "OPERATION_CANCELLED") onError?.(error);
  };
  const refreshLists = async current => {
    const [workspace, records] = await Promise.allSettled([runtimeApi.workspace(),runtimeApi.roleAssignments()]);
    if (current !== generation.current) return;
    if (workspace.status === "fulfilled") onWorkspaceChange?.(workspace.value);
    if (records.status === "fulfilled") setHistory(records.value);
    const rejected = [workspace,records].find(value => value.status === "rejected");
    if (rejected) setFailure({error:rejected.reason,phase:"refresh"});
    else if (review.uncertain) updateReview({ uncertain:false, stale:Boolean(data) });
  };
  const run = async (nextPhase, action) => {
    if (inFlight.current) return;
    inFlight.current = true;
    const current = generation.current;
    setPhase(nextPhase); setFailure(null);
    try { await action(current); }
    catch (error) {
      if (current === generation.current) {
        report(error,nextPhase);
        if (nextPhase==="restore" && error.status===409) setRestoreTarget(null);
        if (error.code === "ROLE_TARGET_CHANGED" || error.code === "ROLE_MEDIA_BUSY") {
          setImpact(null); setConfirming(false);
        } else if (nextPhase === "save" || error.code === "REVIEW_CHANGED" || error.code === "ROLE_DATASET_CHANGED" || error.code === "ROLE_SELECTION_INVALID") {
          setConfirming(false);
          updateReview({ stale: true });
        } else if (["assign", "restore"].includes(nextPhase) &&
            (error.code === "ROLE_RECOVERY_REQUIRED" || !error.status || error.status >= 500)) {
          setConfirming(false); setRestoreTarget(null);
          updateReview({ uncertain: true });
        }
        if (error.code === "ROLE_RECOVERY_REQUIRED") {
          setConfirming(false); setRestoreTarget(null);
          await refreshLists(current);
        }
      }
    }
    finally { inFlight.current = false; setPhase(null); }
  };
  const acceptGroups = groups => {
    setStart(0);
    const same = !invalid && groups.fingerprint === data?.fingerprint;
    const known = new Set(groups.groups.flatMap(group => group.members.map(member => member.name)));
    const confirmed = groups.batch?.rows.find(row=>row.offset===groups.offset);
    const kept = new Set(confirmed?.keep);
    const retained = groups.batch ? [...known].filter((_,i)=>kept.has(groups.batch.allowed[i]))
      : same ? selected.filter(name => known.has(name)) : [];
    if (!same && selected.length && !groups.batch) onNotice?.(t("候选已变化，已清除失效的选择，请重新复核。"), "warning");
    updateReview({ data:groups, selected:retained, analyzedAtThreshold:groups.threshold ?? threshold, stale:false, savedDraft:null });
    setResult(null);
  };
  const resumeDraft=()=>run("draft",async current=>{
    const groups=await runtimeApi.alignedRoles(side,{threshold:savedDraft.threshold,offset:savedDraft.offset});
    if (generation.current!==current) return;
    if (!matchesRoleDraft(savedDraft,groups)) {
      updateReview({savedDraft:{...savedDraft,invalid:true}});
      return;
    }
    updateReview({data:groups,selected:savedDraft.selected,roleName:savedDraft.roleName,targetSide:savedDraft.targetSide,
      threshold:savedDraft.threshold,analyzedAtThreshold:savedDraft.threshold,edited:true,savedDraft:null,
      stale:false,uncertain:Boolean(savedDraft.uncertain)});
    setStart(0);
  });
  const discardDraft=()=>{
    if (!window.confirm(t("放弃本标签页的人物复核草稿？已确认的批次仍保留在项目中。"))) return;
    updateReview({data:null,selected:[],roleName:"",targetSide:side,edited:false,savedDraft:null,stale:false});
    setFailure(null);
  };
  const analyze = (offset=0) => run("analyze",async current => {
    if (invalid && selected.length && !review.stale && !window.confirm(t("重新分析会清除本批未保存的选择，继续吗？"))) return;
    const groups = await runtimeApi.alignedRoles(side,{threshold,offset});
    if (current === generation.current) acceptGroups(groups);
  });
  const saveBatch = () => run("save",async current => {
    const updated = await runtimeApi.reviewProgress(batch.scope,{
      revision:batch.revision,ticket:batch.ticket,keep:currentSelection,
    });
    if (current===generation.current) updateReview({data:{...data,batch:{...batch,...updated}}});
  });
  const resumeAnalysis = () => {
    const id = failure.error.operation.id;
    return run("analyze", async current => {
      const groups = await runtimeApi.resumeOperation(id);
      if (current === generation.current) acceptGroups(groups);
    });
  };
  const toggleGroup = group => setSelected(previous => {
    const next = new Set(previous);
    const remove = group.members.every(member => next.has(member.name));
    for (const member of group.members) { if (remove) next.delete(member.name); else next.add(member.name); }
    return [...next];
  });
  const startConfirmation = () => {
    if (!canAssign) return;
    setImpact(null);
    if (side===targetSide) { setFailure(null); setConfirming(true); return; }
    return run("preview",async current => {
      const preview = await runtimeApi.previewRole(side,targetSide);
      if (current !== generation.current) return;
      if (preview?.targetSide!==targetSide || !preview.targetRevision || !Array.isArray(preview.paths)
          || !Number.isSafeInteger(preview.files) || !Number.isSafeInteger(preview.bytes)) {
        throw new Error(t("无法核对目标侧，请重试。"));
      }
      setImpact(preview); setConfirming(true);
    });
  };
  const retain = () => {
    if (!data || !canAssign) return;
    return run("assign",async current => {
      const selection = batch ? {review:{threshold,revision:batch.revision}} : {names:selected,ticket:data.ticket};
      const assigned = await runtimeApi.assignRole(side,{...selection,fingerprint:data.fingerprint,targetSide,targetRevision:impact?.targetRevision,name:roleName.trim()});
      if (current !== generation.current) return;
      setResult(assigned); setConfirming(false);
      updateReview({edited:false,...(side===targetSide && {data:null,selected:[]})});
      onNotice?.(t("角色已分配到 {side}，共 {count} 张。",{side:assigned.targetSide.toUpperCase(),count:assigned.keptCount}));
      await refreshLists(current);
    });
  };
  const previewRestore=record=>run("restorePreview",async current=>{
    const preview=await runtimeApi.previewRoleRestore(record.token);
    if (current!==generation.current) return;
    if (preview?.token!==record.token || preview.targetSide!==record.targetSide) throw new Error(t("回执与请求不一致"));
    if (preview.alreadyRestored) {
      setResult(null); onNotice?.(t("角色分配已恢复")); await refreshLists(current); return;
    }
    if (!preview.restoreRevision || Boolean(preview.pending)!==Boolean(record.pending) ||
      (!record.pending && (!Array.isArray(preview.current?.paths)||!Array.isArray(preview.archive?.paths)))) throw new Error(t("无法核对目标侧，请重试。"));
    setRestoreTarget({...record,...preview});
  });
  const restore = () => {
    if (!restoreTarget) return;
    const token = restoreTarget.token;
    return run("restore",async current => {
      const receipt=await runtimeApi.restoreRoleAssignment(token,restoreTarget.restoreRevision);
      if (receipt?.token!==token || receipt.targetSide!==restoreTarget.targetSide ||
          (restoreTarget.pending ? !receipt.rolledBack : !receipt.undoToken)) throw new Error(t("回执与请求不一致"));
      if (current !== generation.current) return;
      setRestoreTarget(null); setResult(null);
      updateReview({uncertain:false,...(restoreTarget.targetSide===side && data && {stale:true})});
      onNotice?.(t("角色分配已恢复"));
      await refreshLists(current);
    });
  };
  const refresh = () => run("refresh",refreshLists);
  const recover = () => {
    if (recovery === "preview") { void startConfirmation(); }
    else if (recovery === "resume") { void resumeAnalysis(); }
    else if (recovery === "recovery") {
      if (failure.error.details?.quarantineToken) onNavigateDataset(side, {recovery:true});
      else onPendingReview();
    }
    else if (recovery === "dependencies") onOpenCommand("runtime.prepare_vision");
    else if (recovery === "analyze") { setConfirming(false); void analyze(); }
    else if (recovery === "refresh") { setConfirming(false); setRestoreTarget(null); void refresh(); }
  };
  const recoveryLabel = recovery === "preview" ? t("重新核对分配范围") : recovery === "resume" ? t("读取分析结果") : recovery === "recovery" ? t(failure.error.details?.quarantineToken ? "打开恢复区" : "待核对事项") : recovery === "dependencies" ? t("准备视觉依赖") : recovery === "analyze" ? t("重新分析人物") : t("刷新恢复记录");
  const phaseLabel = ["preview","restorePreview"].includes(phase) ? t("正在核对目标侧素材…") : phase === "save" ? t("正在保存复核进度…") : phase === "assign" ? t("正在分配人物，请稍候…") : phase === "restore" ? t("正在恢复人物素材…") : phase === "refresh" ? t("正在刷新项目状态…") : t("正在分析人物…");
  return <div className="similarity-workbench role-workbench">
    <header className="similarity-toolbar">
      <div><strong>{t("按角色分组")}</strong><span>{t("归拢同一角色的不同表情与角度，海报和路人单独复核。")}</span></div>
      <label><span>{t("分组严格度")}</span>
        <input aria-label={t("分组严格度")} type="range" min="0.3" max="0.85" step="0.01" value={threshold}
          disabled={busy} onChange={(event) => { updateReview({threshold:Number(event.target.value)}); }} />
        <strong>{threshold.toFixed(2)}</strong><small>{t("左：更宽松 · 右：更严格")}</small>
      </label>
      <button type="button" className="button primary" disabled={busy || !!savedDraft || (dirty && !invalid)} onClick={() => void analyze()}>{t("分析角色")}</button>
    </header>
    <p className="role-help">{t("可选整组，再逐张取消误分图片。分配前会重新核对素材。")}
      <span>{batch ? t("逐批分组，确认后保存到项目。全部批次确认后才能汇总分配。") : t("复核草稿仅在本标签页保留，刷新后可重新核对。")}</span>
    </p>
    {savedDraft && <div className="role-help desk-line" role="status">
      <strong>{t(savedDraft.invalid ? "复核草稿与当前素材或进度不符，不能恢复。":"发现未保存的人物复核草稿。恢复时将重新分析，不会自动分配。")}</strong>
      {!savedDraft.invalid && <><small>{side.toUpperCase()} · {savedDraft.roleName} · {t("已选 {count} 张",{count:savedDraft.selected.length})}</small>
        <button disabled={busy} onClick={resumeDraft}>{t("恢复复核草稿")}</button></>}
      <button disabled={busy} onClick={discardDraft}>{t("放弃复核草稿")}</button>
    </div>}
    {review.edited && data && <div className="role-help desk-line" role="status">
      <strong>{t(draftFailed ? "草稿未能暂存，刷新或切换项目会丢失本批修改。" : dirty ? "本批修改未保存到项目，已暂存于本标签页。" : "人物复核草稿已暂存，尚未分配。")}</strong>
      <button disabled={busy} onClick={discardDraft}>{t("放弃复核草稿")}</button>
    </div>}
    {invalid && <p className="role-help" role="alert">{t(review.stale
      ? "素材或候选已变化，旧选择不能分配，请重新分析人物。"
      : "严格度已调整，当前仍显示原候选。请重新分析或调回原值。")}</p>}
    {requiresCheck && <div className="role-help" role="alert">
      {pendingRole ? <>{t("人物分配中断")} · {pendingRole.targetSide.toUpperCase()} · {pendingRole.token}</>
        : t("操作结果需要重新读取，请刷新状态后继续。")}
      {recovery !== "recovery" && <button type="button" className="text-button" onClick={onPendingReview}>{t("待核对事项")}</button>}
      {recovery !== "refresh" && <button type="button" className="text-button" disabled={busy} onClick={refresh}>{t("刷新恢复记录")}</button>}
    </div>}
    {result ? <div className="role-result" role="status"><strong>{result.name} · {result.targetSide.toUpperCase()} · {result.keptCount} {t("张")}</strong>
      <button type="button" className="button secondary" onClick={() => onNavigateDataset(result.targetSide,null)}>{t("查看数据集")}</button>
      {!busy && !requiresCheck && nextStep && <button type="button" className="button secondary" disabled={nextStep.pending}
        onClick={onNext}>{t("下一步：{step}", { step: t(nextStep.label) })}</button>}
      {result.assignmentToken ? <button type="button" className="text-button" disabled={busy||requiresCheck} onClick={() => previewRestore({token:result.assignmentToken,name:result.name,targetSide:result.targetSide})}>{t("恢复此次分配")}</button> : <button type="button" className="text-button" onClick={() => onNavigateDataset(side,{recovery:true})}>{t("打开恢复区")}</button>}
    </div> : null}
    {busy ? <LoadingProgress compact inline={phase === "analyze"} rememberDuration={phase !== "analyze"} label={phaseLabel} /> : null}
    {error ? <div role={analysisCancelled ? "status" : "alert"} className={`role-help role-recovery${analysisCancelled ? " is-cancelled" : ""}`}><p>{analysisCancelled ? t("分析已取消，可重新开始。") : failure.phase === "refresh" ? t("操作结果需要重新读取，请刷新状态后继续。") : error}</p>{failure.phase === "refresh" ? <small>{error}</small> : null}
      {failure.error.details?.token || failure.error.details?.quarantineToken ? <small>{t("恢复记录：{token}",{token:failure.error.details.token ?? failure.error.details.quarantineToken})}</small> : null}
      {recovery ? <button type="button" className="button secondary" disabled={busy || (recovery==="preview" && !canAssign)} onClick={recover}>{recoveryLabel}</button> : null}
    </div> : null}
    {data ? <>
      <div className="similarity-summary">
        <div><span>{t("已分析")}</span><strong>{data.analyzedCount}</strong></div>
        <div><span>{t("角色候选")}</span><strong>{data.groups.length}</strong></div>
        <div><span>{t("待保留")}</span><strong>{selected.length}</strong></div>
        <p>{t("无法分析 {count} 张；单人组也需复核。", { count: data.invalidCount || 0 })}</p>
      </div>
      {(data.invalidCount > 0 || !data.groups.length) && <p className="role-help" role="status">
        {t("请在数据集中核对未分组或无法分析的图片。")}
        <button className="text-button" type="button" onClick={() => onNavigateDataset(side)}>{t("查看数据集")}</button>
      </p>}
      {batch && <div className="desk-line role-help">
        <button disabled={busy||invalid||dirty||!data.offset} onClick={()=>analyze(data.offset-2000)}>{t("上一批")}</button>
        <select aria-label={t("人物分析范围")} value={data.offset} disabled={busy||invalid||dirty}
          onChange={event=>analyze(Number(event.target.value))}>
          {Array.from({length:pageCount},(_,i)=>{
            const row = batch.rows.find(r=>r.offset===i*2000);
            return <option key={i} value={i*2000}>{i*2000+1}–{Math.min(data.total,(i+1)*2000)} / {data.total}
              {row ? " · "+t("已复核")+" · "+t("保留 {count} 张",{count:row.keep.length}) : ""}</option>;
          })}
        </select>
        <button disabled={busy||invalid||dirty||data.offset+2000>=data.total} onClick={()=>analyze(data.offset+2000)}>{t("下一批")}</button>
        <button disabled={busy||invalid||Boolean(saved&&!dirty)} onClick={saveBatch}>
          {saved&&!dirty ? t("本批已复核") : t("确认本批保留 {count} 张",{count:selected.length})}</button>
        {dirty && <button disabled={busy||invalid} onClick={()=>acceptGroups(data)}>{t("撤销本批修改")}</button>}
        <small role="status">{t("已复核 {done}/{total} 批",{done:batch.rows.length,total:pageCount})}
          {protectedCount>0 && " · "+t("无法分析的 {count} 张留在原侧",{count:protectedCount})}</small>
      </div>}
      {data.analyzedCount>pageSize && <div className="desk-line role-help">
        <button disabled={busy||!start} onClick={()=>setStart(start-pageSize)}>{t("上一页")}</button>
        <span>{start+1}–{Math.min(start+pageSize,data.analyzedCount)} / {data.analyzedCount}</span>
        <button disabled={busy||start+pageSize>=data.analyzedCount} onClick={()=>setStart(start+pageSize)}>{t("下一页")}</button>
        <small>{t("选择整组包含本批其他页的同组图片。")}</small>
      </div>}
      <div className="similarity-groups" key={data.offset+"-"+start}>
      {data.invalid?.length > 0 && <details className="role-help">
        <summary>{t("查看无法分析的图片与原因")}</summary>
        {data.invalid.map(item => <div key={item.name}>
          <button type="button" className="text-button" onClick={() => onNavigateDataset(side, item)}>{item.name}</button>
          {" · "}{t(item.reason)}
        </div>)}
      </details>}
      {visibleGroups.map(({group, index, members}) => <section key={group.id}>
        <header><div><strong>{t("角色候选 {id}", { id: index + 1 })}</strong><span>{t("{count} 张", { count: group.memberCount })}</span></div>
          <button type="button" disabled={busy || invalid} aria-pressed={group.members.every((item) => chosen.has(item.name))} onClick={() => toggleGroup(group)}>{t("选择整组")}</button></header>
        <div className="similarity-members role-members">{members.map(member => <RoleMember key={member.name} member={member}
          chosen={chosen.has(member.name)} disabled={busy||invalid} toggle={toggleMember} side={side} onNavigateDataset={onNavigateDataset}/>)}</div>
      </section>)}</div>
      <footer className="similarity-action-dock role-action-dock">
        <label>{t("角色名称")}<input maxLength={60} value={roleName} disabled={busy} placeholder={t("例如：访谈嘉宾")} onChange={event => updateReview({roleName:event.target.value,edited:true})} /></label>
        <label>{t("分配用途")}<select disabled={busy} value={targetSide} onChange={event => updateReview({targetSide:event.target.value,edited:true})}><option value="src">{t("源人物 SRC")}</option><option value="dst">{t("目标人物 DST")}</option></select></label>
        <span aria-live="polite"><strong>{t("保留 {count} 张",{count:assignedCount})}</strong><small>{!ready ? t("等待全部批次确认") : targetSide === side ? t("隔离 {count} 张",{count:Math.max(0,(data.total ?? data.analyzedCount)-assignedCount)}) : t("复制到另一侧，原目标先归档")}</small></span>
        <button type="button" className="button primary" disabled={!canAssign} onClick={startConfirmation}>{t("复核并分配")}</button>
      </footer>
    </> : !busy && !error ? <p className="role-help">{t("先完成切脸，再点击分析。分组是候选结果，不确定的图片可留待复核。")}</p> : null}
    {!busy && history.length ? <details className="role-assignment-history" open={history.some(row=>row.pending)}>
      <summary>{t("角色分配恢复历史")} · {history.length}</summary>
      {history.map(record => <div key={record.token}>
        <span>{record.name ?? t("恢复记录")} · {record.targetSide.toUpperCase()} · {new Date(record.createdAt).toLocaleString()}
          {record.pending && <> · {t("人物分配中断")}</>} · {record.token}
          {record.manual && <strong> · {t("身份依据缺失或冲突，需手动核对。")} .webui/role-assignments/{record.token}/</strong>}</span>
        <button type="button" className="button secondary" disabled={busy || record.manual || review.uncertain} onClick={() => previewRestore(record)}>{t("恢复")}</button>
      </div>)}</details> : null}
    <RoleConfirmation open={confirming} busy={busy} error={error} name={roleName} side={side} targetSide={targetSide} count={assignedCount} protectedCount={protectedCount} keepCount={keepCount} impact={impact} total={data?.total ?? data?.analyzedCount ?? 0} onClose={() => setConfirming(false)} onConfirm={() => void retain()} onRecover={recovery ? recover : null} recoveryLabel={recoveryLabel}/>
    <RoleRestoreConfirmation record={restoreTarget} busy={busy} error={error} onClose={() => setRestoreTarget(null)} onConfirm={() => void restore()} />
  </div>;
}

export function RoleSelectionView({ side, onSideChange, workspace, ...props }) {
  const [busy, setBusy] = useState(false);
  const { t } = useI18n();
  return <section className="role-selection-view"><header className="role-selection-heading"><div><h2>{t("选择人物")}</h2><p>{t("SRC 提供人脸；DST 是需要替换人物的视频。")}</p></div>
    <div className="side-switch" role="group" aria-label={t("分析哪一侧素材")}>{["src","dst"].map(value => <button key={value} type="button" disabled={busy} aria-pressed={value===side} className={value===side?"is-active":""} onClick={() => onSideChange(value)}>{value.toUpperCase()}{workspace?.roles?.[value]?.name ? ` · ${workspace.roles[value].name} · ${t(workspace.roles[value].current ? "已复核" : "待复核")}` : ""}</button>)}</div>
  </header><RoleGroupingPanel key={`${workspace?.root}:${side}`} workspaceKey={workspace?.root} side={side} onBusyChange={setBusy} {...props}/></section>;
}
