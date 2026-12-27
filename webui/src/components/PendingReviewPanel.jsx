import { useEffect, useRef, useState } from "react";
import { useI18n } from "../i18n.jsx";
import { runtimeApi } from "../runtime/api.js";
import "./pending-review.css";
import { WorkflowLink } from "./WorkflowActivity.jsx";

const groups = { materials:"视频原片", frames:"直接帧", roles:"角色分配", edits:"单图编辑", media:"素材批次", jobs:"任务提交", deliveries:"成片副本" };
const editKind = { quarantine:"批量隔离", restore:"隔离恢复", annotation:"手工标注", alignment:"对齐修复", "alignment-restore":"恢复对齐" };
const editActions = {
  archived:["已保留冲突记录", "确认已有回执"],
  applied:["文件已写入，缺少回执", "补回执"],
  original:["当前文件与原件一致", "核对未写入"],
  conflict:["当前内容无法核实", "保留当前文件，标为未核实"],
  recorded:["已有回执，待确认", "确认已有回执"],
};
const pageSize = 6;

function reviewRows(data, projectId) {
  if (!data || data.projectId !== projectId || !Array.isArray(data.issues)
    || !data.issues.every(issue => typeof issue === "string")) throw new Error("待核对记录不完整");
  return Object.keys(groups).flatMap(group => {
    if (["materials","frames"].includes(group) && data[group] === undefined) return [];
    if (!Array.isArray(data[group])) throw new Error("待核对记录不完整");
    return data[group].map((item,index) => {
      const id = group === "jobs" || group === "materials" ? item.requestId : item.id;
      if (item.status === "damaged" || item.state === "damaged")
        return { ...item, id:typeof id === "string" ? id : "", group, key:group + "-bad-" + index };
      if (typeof id !== "string" || !id) throw new Error("待核对记录不完整");
      return { ...item, group, id, key:group + item.side + id };
    });
  });
}

export function PendingReviewPanel({ reportPending, projectId, revision, blocked, refresh, onOpenDataset, onMedia, onOpenJob, onOpenFlow, onOpenMaterial, onOpenCopy }) {
  const { t } = useI18n();
  const [list, setList] = useState(null), [page, setPage] = useState(0);
  const [selected, setSelected] = useState(null), [pending, setPending] = useState(false);
  const [proposal,setProposal] = useState(null);
  const [error, setError] = useState(""), [message, setMessage] = useState("");
  const sequence = useRef(0), writing = useRef(false);

  async function read() {
    const id = ++sequence.current;
    setSelected(null); setPending(true);
    try {
      const data = await runtimeApi.pendingReview();
      const rows = reviewRows(data, projectId);
      if (sequence.current !== id) return;
      reportPending?.(Boolean(rows.length || data.issues.length));
      setList({ rows, issues:data.issues, workflow:data.workflow }); setError("");
      setPage(value => Math.min(value, Math.max(0, Math.ceil(rows.length/pageSize) - 1)));
    } catch {
      if (sequence.current === id) setError("未能读取当前项目的待核对事项，请重新检查。");
    } finally {
      if (sequence.current === id) setPending(false);
    }
  }
  useEffect(() => {
    if (!writing.current) void read();
    return () => { sequence.current++; };
  }, [projectId, revision]);

  async function checkJob(row) {
    const id = ++sequence.current;
    setPending(true); setMessage("");
    try {
      const result = await runtimeApi.checkSubmission(row.id);
      if (id !== sequence.current) return;
      if (result.job) onOpenJob(result.job.id);
      else setMessage(result.status === "pending" ? "服务正在处理，请稍后再查" :
        "无法确认原任务，请核对终端、任务队列和现有产物");
    } catch (error) { if (id === sequence.current) setMessage(error.message); }
    finally { if (id === sequence.current) setPending(false); }
  }

  async function checkVideo(row) {
    const id = ++sequence.current;
    setSelected(null); setPending(true); setMessage("");
    try {
      const result = await runtimeApi.checkVideoRecovery(row);
      if (id!==sequence.current) return;
      if (result.id!==row.id || result.side!==row.side) throw new Error("回执与请求不一致");
      if (!result.action) { await read(); return; }
      setProposal(result); setSelected(row);
    } catch (error) { if (id===sequence.current) setMessage(error.message); }
    finally { if (id===sequence.current) setPending(false); }
  }

  async function resolve(row) {
    if (row !== selected || pending || writing.current || blocked || error) return;
    writing.current = true;
    setPending(true); setMessage(""); setSelected(null);
    try {
      if (["frames","materials"].includes(row.group)) {
        const result = await runtimeApi.resolveVideoRecovery(row,proposal.action);
        if ((result.id??result.requestId)!==row.id || result.side!==row.side || result.status!==proposal.action)
          throw new Error("回执与请求不一致");
        setMessage(result.status==="committed" ? "已核对提交结果。" : "已恢复操作前的状态。");
      } else if (row.group === "roles") {
        const result = await runtimeApi.restoreRoleAssignment(row.id,row.restoreRevision);
        if (result?.rolledBack !== true || result.token !== row.id || result.targetSide !== row.side)
          throw new Error("回执与请求不一致");
        setMessage("角色分配已恢复");
      } else {
        const result = await runtimeApi.resolveEdit(row);
        if (result?.resolved !== true || result.id !== row.id || result.side !== row.side || result.status !== row.status)
          throw new Error("回执与请求不一致");
        setMessage(row.kind==="quarantine" ? "已核对隔离记录，图片未改动。" : row.kind==="restore" ? "已核对恢复记录，保留原件。" : "已核对编辑记录，图片未改动。");
      }
    } catch {
      setMessage("操作结果未确认。请对照下方重读结果，勿重复提交。");
    }
    await read();
    writing.current = false;
    await refresh();
  }

  const disabled = pending || Boolean(error);
  const rows = list?.rows ?? [];
  return <div className="pending-review" role="region" aria-label={t("待核对事项")}>
    <div className="desk-line">
      <strong>{t("待核对事项")}</strong>
      <button disabled={pending} onClick={() => { setMessage(""); void read(); }}>{t("重新检查待核对事项")}</button>
      {rows.length > 0 && <small>{t("{start}–{end} / {count} 条", {
        start:page * pageSize + 1, end:Math.min(rows.length, (page + 1) * pageSize), count:rows.length,
      })}</small>}
      {rows.length > pageSize && [-1,1].map(offset => <button key={offset}
        disabled={pending || page + offset < 0 || (page + offset) * pageSize >= rows.length}
        onClick={() => { setSelected(null); setPage(page + offset); }}>{t(offset < 0 ? "上一页" : "下一页")}</button>)}
    </div>
    {pending && <p role="status">{t("正在核对记录…")}</p>}
    {message && <p role="status">{t(message)}</p>}
    {error && <p role="alert">{t(error)} {list && t("以下保留上次读取的记录。")}</p>}
    {list?.issues.length > 0 && <details><summary role="alert">{t("部分记录无法安全读取，已跳过")}</summary>
      {list.issues.map((issue,index) => <div key={index}>{t(issue)}</div>)}</details>}
    {list?.workflow && !disabled && <WorkflowLink workflow={list.workflow} onOpen={onOpenFlow}/>}
    {list && !list.workflow && !disabled && !list.issues.length && !rows.length && <p>{t("当前项目没有待核对事项。")}</p>}
    {rows.slice(page * pageSize, (page + 1) * pageSize).map(row => {
      const edit = row.group === "edits";
      const role = row.group === "roles";
      const video = row.group==="frames" || row.group==="materials";
      const restore = edit && row.kind === "restore";
      const quarantine = edit && row.kind === "quarantine";
      const side = ["src","dst"].includes(row.side) ? row.side : "";
      const action = role && side && !row.manual ? ["人物分配中断","恢复原角色素材"]
        : edit && side && Object.hasOwn(editActions,row.status) && editActions[row.status];
      const damaged = row.status === "damaged" || row.state === "damaged" || (edit && !action);
      const label = edit ? editKind[row.kind] : row.commandId || row.operation || row.label || row.extension;
      const hint = damaged ? "记录损坏，请保留现场并核对文件。"
        : video ? "视频操作结果待核对"
        : role && row.manual ? "记录或文件存在冲突，请保留现场并核对文件。" : action ? action[0]
        : row.group === "jobs" ? "请按原请求编号核对任务，勿重复启动。"
        : row.group === "media" ? (row.lockPending ? "批次锁待核对" : "请先预览恢复范围。")
        : "请到「成片对比与检查」核对保留进度。";
      return <div key={row.key} className="pending-review-row">
        <div><b>{[side.toUpperCase(),!restore && !quarantine && t(groups[row.group]),t(label)].filter(Boolean).join(" · ")}</b>
          <div>{row.name || row.location}{(restore || quarantine) && row.total && " · " + row.completed + " / " + row.total}</div><small>{row.id}</small>
          {role && <small>.webui/role-assignments/{row.id}/previous/</small>}
          {row.group === "materials" && side && <small>.webui/material-intent-{side}.json</small>}
          {row.group === "frames" && side && <small>.webui/frame-intent-{side}.json</small>}
          {row.retained && <small>{row.retained}</small>}
          {quarantine && row.roleName && <small>{t(row.assignRole ? "确认后记录角色「{roleName}」" : "不确认角色「{roleName}」，请重新复核",row)}</small>}
          {(restore || quarantine) && row.token && <small>.webui/quarantine/{side}/{row.token}/</small>}
          {restore && (row.staged>0 || row.unknownStages>0) && <small>
            {t("已核实暂存 {staged} 份，无法核验 {unknownStages} 份",row)}
          </small>}</div>
        <div><span data-state={damaged || row.status === "conflict" ? "stale" : undefined}>{t(hint)}</span>
          {row.group === "deliveries" && row.total != null && <small>{row.completed ?? "—"} / {row.total}</small>}
          {role && <small>{t("旧件")} {row.previous.join(", ") || "—"} · {t("已安装")} {row.installed.join(", ") || "—"}
            {row.conflicts.length > 0 && <> · {t("冲突")} {row.conflicts.join(", ")}</>}</small>}
        </div>
        <div className="desk-line">
          {edit && !quarantine && side && row.name && (!restore || row.completed > 0) && <button onClick={() => onOpenDataset(side, {name:row.name})}>{t("查看图片")}</button>}
          {action && <button disabled={disabled || blocked} aria-expanded={selected === row}
            onClick={() => setSelected(selected === row ? null : row)}>{t(action[1])}</button>}
          {row.group === "media" && !damaged && <button disabled={disabled} onClick={() => onMedia(row.id)}>{t("查看恢复范围")}</button>}
          {row.group === "materials" && side && <button disabled={disabled} onClick={() => onOpenMaterial(side)}>{t("查看恢复历史")}</button>}
          {video && side && !damaged && <button disabled={disabled} onClick={()=>void checkVideo(row)}>{t("按原编号核对")}</button>}
          {row.group === "jobs" && row.id && <button disabled={disabled} onClick={() => void checkJob(row)}>{t("查询原任务")}</button>}
          {row.group === "deliveries" && row.id && <button disabled={disabled} onClick={()=>onOpenCopy(projectId,row.id)}>{t("定位成片副本")}</button>}
        </div>
        {selected === row && video && <div className="pending-review-confirm desk-line">
          <span>{proposal.name || t("原有 {count} 帧", {count:proposal.archivedFrameCount})} · {t(proposal.action==="committed"
            ? "已核实新文件，保留当前结果并完成登记。" : "撤回本次安装，恢复旧件。遇到冲突会停止。")}</span>
          <button disabled={disabled || blocked} onClick={()=>void resolve(row)}>{t("确认核对")}</button>
          <button onClick={()=>setSelected(null)}>{t("取消")}</button>
        </div>}
        {selected === row && action && <div className="pending-review-confirm desk-line">
          <span>{row.name} · {t(action[1])} · {role ? t("撤回本次安装，恢复旧件。遇到冲突会停止。") : quarantine && ["applied","recorded"].includes(row.status)
            ? t("仅记录已隔离的 {completed} 张，未移动的图片留在原处。",row)
            : restore && ["applied","recorded"].includes(row.status)
            ? t("已恢复的原件将独立留存，未恢复的图片仍在隔离区。")
            : restore && row.status==="original" && row.staged>0
              ? t("保留隔离原件，仅移除本次已核实的临时副本。")
              : t("仅更新记录，不改动图片。")}</span>
          <button disabled={disabled || blocked} onClick={() => void resolve(row)}>{t("确认核对")}</button>
          <button onClick={() => setSelected(null)}>{t("取消")}</button>
        </div>}
      </div>;
    })}
  </div>;
}
