import { useEffect, useRef, useState } from "react";
import { useI18n } from "../i18n.jsx";
import { runtimeApi } from "../runtime/api.js";
import { FlowPanel } from "./FlowPanel.jsx";
import { DeliveryPanel } from "./DeliveryPanel.jsx";
import { MediaRecoveryPanel } from "./MediaRecoveryPanel.jsx";
import { PendingReviewPanel } from "./PendingReviewPanel.jsx";
import RestoreReview, { canRestore } from "./RestoreReview.jsx";

const labels = { archive: "素材与拆帧归档", quarantine: "隔离区", "alignment-backups": "对齐备份",
  history:"素材变更历史", "frame-backups":"拆帧回滚与暂存", "video-backups":"成片回滚与暂存",
  "alignment-restores": "对齐恢复副本", "role-assignments": "角色分配记录", deliveries: "保留的成片" };
export const size = n => n >= 2**30 ? (n/2**30).toFixed(2)+" GB" : (n/2**20).toFixed(2)+" MB";

const categories = {staging:"未完成暂存",fragment:"中断残片（保留）",unknown:"无法核验",original:"原件",rollback:"已完成回滚副本"};
function SpaceInventory({rows,projectId,onOpenCopy}) {
  const { t } = useI18n();
  const batches=rows.flatMap(row=>row.batches ?? []);
  const [limit,setLimit]=useState(30);
  const [filter,setFilter]=useState("");
  const visible=batches.filter(row=>(row.location+" "+row.id).toLowerCase().includes(filter.trim().toLowerCase()));
  if (!batches.length) return null;
  return <details>
    <summary>{t("按侧和批号查看逻辑字节与路径")}</summary>
    <p>{t("按清单和目录区分用途，未重新校验文件内容。路径相对于当前项目。")}</p>
    <label>{t("筛选路径或批号")} <input type="search" value={filter}
      onChange={event=>{setFilter(event.target.value);setLimit(30);}}/></label>
    {Object.entries(categories).map(([kind,title])=>{
      const items=visible.filter(row=>row.kind===kind);
      if (!items.length) return null;
      return <details key={kind} open={kind==="staging" || kind==="unknown"}>
        <summary>{t(title)} · {size(items.reduce((sum,row)=>sum+row.bytes,0))} · {items.length}</summary>
        {items.slice(0,limit).map(row=><div className="desk-line" key={row.location}>
          <strong>{row.side?.toUpperCase() || "—"} · {row.id}</strong>
          <span>{t("{count} 个文件", row)} · {row.bytes.toLocaleString()} B {row.skipped ? t("（跳过链接）") : ""}</span>
          <small>{row.location}</small>
          {row.location.startsWith(".webui/deliveries/") && /^[a-f0-9-]{36}$/.test(row.id.replace(/^pending-/,"")) &&
            <button onClick={()=>onOpenCopy(projectId,row.id.replace(/^pending-/,""))}>{t("定位成片副本")}</button>}
        </div>)}
        {items.length>limit && <button onClick={()=>setLimit(limit+30)}>{t("显示更多")}</button>}
      </details>;
    })}
    {!visible.length && <p>{t("没有匹配的恢复记录")}</p>}
  </details>;
}

function RecoveryPanel({ reportPending, data, post, execute, history, onOpenDataset, onOpenJob, onOpenFlow, refresh, busy, writeBlocked, exportJob, onRecoveryTool, onOpenRoles, receiptIds, onOpenCopy }) {
  const { t, language } = useI18n();
  const separator = language === "zh" ? "、" : ", ";
  const [rows, setRows] = useState(null);
  const [filter,setFilter]=useState("");
  const [limit,setLimit]=useState(12);
  const groups=(rows?.find(row=>row.name==="quarantine")?.tokens ?? [])
    .filter(g=>[g.side,g.token,g.role,g.originalId,...(g.receipts ?? []).map(r=>r.id)].join(" ").toLowerCase().includes(filter.trim().toLowerCase()));
  const [batch, setBatch] = useState();
  const [confirmImport, setConfirmImport] = useState(false);
  const [mediaFocus, setMediaFocus] = useState(receiptIds);
  const [revision, setRevision] = useState(0);
  const mediaCenter = useRef(null);
  const scan = async () => {
    setBatch(null);
    const totals = await runtimeApi.desk("space");
    setRows(totals);
  };
  const preview=(group,offset=0)=>execute(async()=>{
    setBatch(null);
    setConfirmImport(false);
    const {side,token}=group;
    setBatch(await post("restore",{side,token,offset}));
  });
  useEffect(() => { void execute(scan); }, []);
  return <>
    <PendingReviewPanel key={data.projectId} projectId={data.projectId} blocked={busy || writeBlocked} onOpenFlow={onOpenFlow} onOpenMaterial={history} onOpenCopy={onOpenCopy}
      {...{ revision, onOpenDataset, onOpenJob, reportPending }} refresh={async () => { await refresh(); await scan(); }} onMedia={id => {
        setMediaFocus([id]);
        mediaCenter.current?.scrollIntoView({ block:"start" });
      }} />
    <div ref={mediaCenter}>
      <MediaRecoveryPanel projectId={data.projectId} receiptIds={mediaFocus} blocked={busy || writeBlocked}
        refresh={async () => { setRevision(value => value + 1); await refresh(); await scan(); }} />
    </div>
    <div className="desk-line">
      <strong>{t("恢复记录")}</strong>
      <button onClick={() => execute(scan)} disabled={busy}>{t("重新统计")}</button>
      {["src","dst"].map(side => <button key={side} onClick={() => history(side)}>{t("{side} 视频归档", { side:side.toUpperCase() })}</button>)}
    </div>
    {rows && <div className="desk-line">{rows.map(row => <span key={row.name}>{t(labels[row.name] ?? row.name)} · {t("{count} 个文件", row)} · {size(row.bytes)}
      {row.skipped ? t("（跳过链接）") : ""}</span>)}</div>}
    {rows?.filter(row=>row.name==="deliveries" && row.count && row.distinctBytes!=null).map(row=>
      <p key={row.name}>{t("交付目录按文件去重 {bytes} B，含中断残片 {parts} B。",{
        bytes:row.distinctBytes.toLocaleString(),parts:row.distinctFragmentBytes.toLocaleString(),
      })}</p>)}
    {rows && <SpaceInventory rows={rows} projectId={data.projectId} onOpenCopy={onOpenCopy}/>}
    <div className="desk-line">
      <span>{t("视频")} · {size(Object.values(data.materials).reduce((n,x) => n+(x?.bytes || 0),0))}</span>
      {Object.entries(data.datasets).map(([key,v]) => <span key={key}>{t(({srcFrames:"SRC 帧",dstFrames:"DST 帧",srcFaces:"SRC 人脸",dstFaces:"DST 人脸",merged:"合成",mergedMask:"遮罩"})[key] ?? key)} · {size(v.bytes)}</span>)}
      <span>{t("当前成片")} · {size(data.outputs.reduce((n,x) => n+x.bytes,0))}</span>
    </div>
    {["src","dst"].map(side => <div key={side} className="desk-line">
      <strong>{side.toUpperCase()}</strong>
      <button onClick={() => onRecoveryTool("video",side)}>{t("帧归档")}</button>
      <button onClick={() => onRecoveryTool("extract",side)}>{t("对齐备份")}</button>
      <button onClick={() => onOpenRoles(side)}>{t("角色恢复")}</button>
      <button onClick={() => onOpenDataset(side,{recovery:true})}>{t("查看隔离区")}</button>
    </div>)}
    <p>{t("按文件逻辑大小统计，共享硬链接可能重复计数。隔离区每次最多恢复 500 张，每段单独预检和确认。")}</p>
    <div className="desk-line">{["src","dst"].map(side => <button key={side} onClick={() => onOpenDataset(side)}>{t("{side} 数据集", { side:side.toUpperCase() })}</button>)}
      <label>{t("查找隔离批号")} <input type="search" value={filter} onChange={event=>{
        setFilter(event.target.value);setLimit(12);setBatch(null);
      }}/></label>
    </div>
    {groups.slice(0,limit).map(g=><div className="desk-line" key={g.side+g.token}>
      {g.count>0 ? <button disabled={busy || writeBlocked} onClick={()=>preview(g)}>{g.side.toUpperCase()} · {t("预检 {token}",g)}</button>
        : <b>{g.side.toUpperCase()} · {g.token}</b>}
      <span>{g.role} {t("待恢复 {count} 张",g)} {g.total!=null && t("原批共 {total} 张",g)}</span>
      {g.uncertain && <span role="alert">{t("文件数与回执无法核对，请检查隔离记录。")}</span>}
      {g.receipts?.length>0 && <details><summary>{t("恢复回执 · {restored} 张",g)}</summary>
        {g.receipts.map(r=><p key={r.id} style={{overflowWrap:"anywhere"}}>{r.id} · {r.time} · {t("{count} 张",r)}
          {" · "}{r.first} … {r.last} · {t(r.verified ? "已核实" : "无法核验")}</p>)}
      </details>}
    </div>)}
    {groups.length>limit && <button onClick={()=>setLimit(limit+12)}>{t("显示更多")}</button>}
    {filter && !groups.length && <p>{t("没有匹配的恢复记录")}</p>}
    {batch && <details open><summary>{batch.side.toUpperCase()} · {batch.token} · {t("{count} 张", { count:batch.files.length })}</summary>
      <div className="desk-line">
        {batch.ranges.map(range=><button key={range.start} disabled={busy || writeBlocked || batch.offset===range.start}
          aria-pressed={batch.offset===range.start} onClick={()=>preview(batch,range.start)}>
          {t("预检 {start}–{end} · {count} 张",{...range,start:range.start+1})}
        </button>)}
      </div>
      <details><summary>{t("本段文件清单")} · {batch.files[0]} … {batch.files.at(-1)}</summary>
        <p style={{overflowWrap:"anywhere"}}>{batch.files.join(separator)}</p>
      </details>
      <p>{t("恢复会保留一份独立原件，需要额外磁盘空间。")}</p>
      <RestoreReview preview={batch} confirmed={confirmImport} onChange={setConfirmImport}/>
      <button disabled={busy || writeBlocked || !batch.files.length || !canRestore(batch,confirmImport)} onClick={() => execute(async () => {
          setBatch(null);
          try { await post("restore",{ side:batch.side, token:batch.token, offset:batch.offset, previewRevision:batch.previewRevision,
            apply: true, names: batch.files, confirmImport }); }
          finally { setRevision(value=>value+1); await refresh(); await scan(); }
        })}>{t("确认恢复本批到 {side}，不覆盖同名项", { side:batch.side.toUpperCase() })}</button>
    </details>}
    {!exportJob && data.videoDeliveryPending && <p role="alert">{t("上次交付待核对，请在工作区顶部选择「检查未完成的导出」。")}</p>}
  </>;
}

export default function ProjectDesk({ tab, data, ...props }) {
  const { t } = useI18n();
  const [busy, setBusy] = useState(false), [error, setError] = useState("");
  const running = useRef(false);
  const post = (route, body) => runtimeApi.desk(route, { ...body, projectId: data.projectId });
  const execute = async action => {
    if (running.current) return;
    running.current = true;
    setBusy(true); setError("");
    try { await action(); }
    catch (err) { setError(err.message); }
    finally { running.current = false; setBusy(false); }
  };
  const Panel = tab === "项目流程" ? FlowPanel : tab === "空间与恢复" ? RecoveryPanel : DeliveryPanel;
  const partial = error?.match(/^已恢复 (\d+) 张后中断，请刷新恢复区核对。([\s\S]*)$/);
  return <section aria-label={t(tab)}>
    {error && <p role="alert">{partial
      ? t("已恢复 {count} 张后中断，请刷新恢复区核对。", { count:partial[1] }) + t(partial[2])
      : t(error)} {t("请先刷新核对结果，再决定是否重试。")}</p>}
    {busy && <p role="status">{t("正在处理，请稍候…")}</p>}
    <Panel {...{ busy, execute, post, data, ...props }} />
  </section>;
}
