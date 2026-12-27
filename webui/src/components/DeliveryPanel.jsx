import { useState, useEffect, useRef } from "react";
import { useI18n } from "../i18n.jsx";
import { runtimeApi } from "../runtime/api.js";
import { withRequestDeadline } from "../runtime/request-deadline.js";
import { outputFormats, outputStatusLabels } from "../domain/output-review.js";

import { useDeliveryOperation } from "../runtime/useDeliveryOperation.js";

function inputs(files) {
  return files.map(({name,bytes,modifiedAt,revision,recordRevision}) => ({name,bytes,modifiedAt,revision,recordRevision}));
}

function PreviousExports({projectId,disabled,execute,save,copies}) {
  const {t}=useI18n();
  const [rows,setRows]=useState(null), [selected,setSelected]=useState(null), [fresh,setFresh]=useState(false);
  const read=()=>execute(async()=>{
    setFresh(false); setSelected(null);
    const results=await runtimeApi.desk("delivery-backups?"+new URLSearchParams({projectId}));
    setRows(results); setFresh(true);
  });
  return <>
    <div className="desk-line">
      <button disabled={disabled} onClick={read}>{t("查找重导前的成片")}</button>
      {rows && <span>{t("历史备份 {count} 批",{count:rows.length})}</span>}
    </div>
    {rows && !fresh && <p role="alert">{t("请重新读取历史备份后再操作。")}</p>}
    {rows?.map(row=>{
      const saved=copies.find(copy=>copy.backup?.id===row.id && copy.backup.revision===row.revision);
      return <details key={row.id}>
        <summary>{row.createdAt && new Date(row.createdAt).toLocaleString()} · {t("重导批号")} <code>{row.id}</code> · {
          row.damaged ? t("损坏或不可读") : row.extension==="quality" ? "NUT + MP4" : row.extension.toUpperCase()}</summary>
        <code>.video-export-backup-{row.id}</code>
        {row.damaged ? <p role="alert">{t("历史成片清单、批次或文件已变化，请保留现场并重新读取。")}</p> : <>
          <p>{row.files.join(" · ")} · {row.bytes.toLocaleString()} B</p>
          <p>{t("将核对旧清单、内容、批次与角色，另存到独立副本。当前成片和历史备份保持不变。")}</p>
          {saved ? <p>{t(saved.pending ? "未完成副本" : "成片版本")} · <code>{saved.id}</code></p>
            : <button disabled={disabled || !fresh} onClick={()=>{
              if (selected!==row) return setSelected(row);
              setSelected(null);
              save({backup:{id:row.id,revision:row.revision},extension:row.extension,confirm:true,label:t("历史成片")+" "+row.id});
            }}>{t(selected===row ? "确认核对并另存" : "另存历史成片")}</button>}
          {!saved && selected===row && <button onClick={()=>setSelected(null)}>{t("取消")}</button>}
        </>}
      </details>;
    })}
  </>;
}

export function DeliveryPanel({ data, busy, execute, deliveryId, writeBlocked, exportJob, copyFocus }) {
  const { t, language } = useI18n();
  const [saved,setSaved] = useState([]), [ext,setExt] = useState(null);
  const [label,setLabel] = useState(""), [check,setCheck] = useState(null);
  const [versionsCurrent,setVersionsCurrent] = useState(false);
  const [ids,setIds] = useState(null), [error,setError] = useState("");
  const a = useRef(null), b = useRef(null);
  const focus=useRef(null);
  const copyId=copyFocus && copyFocus.projectId===data.projectId ? copyFocus.id : null;
  const [requested,setRequested]=useState(copyId);
  const pending = exportJob || data.videoDeliveryPending;
  const current = pending ? [] : outputFormats(data.outputs, data.lineage).filter(row => row.files.length === 2)
    .map(({extension, files, status}) => ({ extension, id:extension, files, status,
      label:extension.toUpperCase() + " · " + t(outputStatusLabels[status]),
      urls:files.map(f => f.url+"?v="+encodeURIComponent(f.revision ?? f.modifiedAt)) }));
  const bundle = ["nut","mp4"].map(type => current.find(row=>row.extension===type));
  if (bundle.every(Boolean)) current.push({id:"quality", extension:"quality",
    files:bundle.flatMap(row=>row.files), urls:bundle.flatMap(row=>row.urls),
    status:bundle.find(row=>row.status==="stale")?.status ?? bundle.find(row=>row.status!=="current")?.status ?? "current",
    label:t("整套交付 · NUT 母版与 MP4 播放版")});
  const inventory = JSON.stringify(current.map(row => [row.extension, row.status, inputs(row.files)]));
  useEffect(() => { setExt(null); setIds(null); setError(""); }, [inventory]);
  const chosen = current.find(v => v.extension === ext) || current[0];
  const listRead = useRef(0);
  async function loadVersions(signal, expectedId) {
    const turn = ++listRead.current;
    setVersionsCurrent(false);
    const route = copyFocus ? "versions?"+new URLSearchParams({projectId:data.projectId}) : "versions";
    const read = () => withRequestDeadline(active => runtimeApi.desk(route,undefined,{signal:active}),
      { signal, timeoutMs:expectedId ? 4000 : 10000 });
    const missing = rows => expectedId && !rows.some(item=>item.id===expectedId && !item.pending);
    // A committed copy can outlive a lost, stalled or out-of-date listing.
    // Recheck once without resubmitting or hiding a damaged copy.
    let rows;
    try { rows = await read(); }
    catch (err) {
      if (!expectedId || signal?.aborted || !err.retryable) throw err;
    }
    if (signal?.aborted || turn !== listRead.current) return;
    if (!rows || missing(rows)) rows = await read();
    if (signal?.aborted || turn !== listRead.current) return;
    if (missing(rows)) throw new Error("当前项目未查到此副本，请核对项目和原编号。");
    setSaved(rows);
    setVersionsCurrent(true);
  }
  const delivery = useDeliveryOperation({ data, deliveryId, copyId, complete:async (row,result,signal,submitted) => {
    if (row.resultTarget.versionId) {
      await loadVersions(signal);
      return;
    }
    const {extension,expected} = row.resultTarget;
    // A background history lookup may refer to an older format. It must not
    // redirect the current players away from the best pair on first open.
    const selected = (row.id === deliveryId || chosen?.extension === extension)
      && current.some(item => item.extension === extension &&
        JSON.stringify(inputs(item.files)) === JSON.stringify(expected ?? result.inputs));
    if (row.kind === "delivery-check") {
      if (!result.video || !result.mask || !Array.isArray(result.issues)) throw new Error("操作结果尚未确认，请检查后台进度后再重试。");
      setCheck({ version:JSON.stringify(expected ?? result.inputs),report:result });
    } else {
      if (!result.id || (submitted && result.id !== (row.resultTarget.resumeId ?? row.resultTarget.requestId)))
        throw new Error("操作结果尚未确认，请检查后台进度后再重试。");
      if (!saved.some(v => v.id === result.id && v.status === "ready"))
        await loadVersions(signal,submitted ? result.id : undefined);
      if (signal.aborted) return;
      if (row.resultTarget.backup && !copyFocus) setRequested(result.id);
      setLabel(value => value.trim() === result.label ? "" : value);
    }
    if (selected && chosen?.extension !== extension) { setExt(extension); setIds(null); setError(""); }
  }});
  const { operation, watching } = delivery;
  const targetId=requested ?? (deliveryId && operation?.id===deliveryId && operation.kind==="delivery-preserve"
    ? operation.resultTarget.resumeId ?? operation.resultTarget.requestId : null);
  const focused=targetId && saved.find(row=>row.id===targetId);
  useEffect(()=>{
    if (focused && versionsCurrent) {
      focus.current?.focus();
      focus.current?.scrollIntoView({block:"center"});
    }
  },[targetId,focused,versionsCurrent]);
  const read = async () => {
    await loadVersions();
    await delivery.reconnect();
  };
  useEffect(() => { void execute(read); }, []);
  useEffect(() => {
    if (["cancelled","failed","interrupted"].includes(operation?.status) &&
        (operation.kind === "delivery-preserve" || operation.resultTarget?.versionId)) {
      const request = new AbortController();
      void loadVersions(request.signal).catch(err => { if (!request.signal.aborted) setError(err.message); });
      return () => request.abort();
    }
  }, [operation?.id, operation?.status]);
  const start = route => execute(async () => {
    if (route === "check") setCheck(null);
    await delivery.submit(route,{ extension:chosen.extension, expected:inputs(chosen.files),
      ...(route === "preserve" ? { label:label.trim() } : {}) });
  });
  const version = chosen && JSON.stringify(inputs(chosen.files));
  const report = version === check?.version ? check?.report : null;
  const copies = saved.filter(row => !row.pending);
  const damaged = copies.filter(row => row.status !== "ready");
  const sources = [...current.filter(v => v.extension!=="quality"),...saved.filter(row => row.status === "ready")].flatMap(v => v.urls.map((url,i) => ({ id:v.id+"-"+i, url,
    label:[v.label,v.createdAt && new Date(v.createdAt).toLocaleString(language === "zh" ? "zh-CN" : "en-US",{hour12:false}),
      v.extension==="quality" ? (i<2 ? "NUT" : "MP4") : v.createdAt && v.extension?.toUpperCase(),
      t(i%2 ? "遮罩" : "成片")].filter(Boolean).join(" · ") })));
  const preview = chosen?.extension === "quality" ? "mp4" : chosen?.extension;
  const savedPair = row => (row.extension==="quality" ? [2,3] : [0,1]).map(i=>row.id+"-"+i);
  const firstCopy=copies.find(row=>row.status==="ready");
  const pair = preview ? [preview+"-0",preview+"-1"] : firstCopy ? savedPair(firstCopy) : [];
  const players = ids?.every(id => sources.some(row => row.id === id)) ? ids : pair;
  const comparing = players.some((id,i) => id !== pair[i]);
  const target = chosen?.extension === "quality" ? "NUT + MP4" : chosen?.extension.toUpperCase();
  const selectFormat = extension => {
    a.current?.pause(); b.current?.pause();
    setIds(null); setExt(extension); setError("");
  };
  const sync = play => {
    const left = a.current, right = b.current;
    if (!left?.readyState || !right?.readyState) return;
    if (Math.abs(right.currentTime-left.currentTime)>0.08) right.currentTime = left.currentTime;
    right.playbackRate = left.playbackRate;
    if (play && !left.paused && right.paused) right.play().catch(err => {
      if (err.name === "AbortError" || left !== a.current || right !== b.current || left.paused) return;
      left.pause();
      setError("右侧播放失败，请检查视频格式。");
    });
  };
  return <>
    <div className="desk-line"><strong>{t("成片版本")}</strong><button disabled={busy} onClick={() => execute(read)}>{t("读取已保留版本")}</button></div>
    {targetId && versionsCurrent && !focused && <p role="alert">{t("当前项目未查到此副本，请核对项目和原编号。")} {targetId}</p>}
    <PreviousExports projectId={data.projectId} disabled={busy || writeBlocked || delivery.blocked || !versionsCurrent || !!pending}
      copies={saved} execute={execute} save={fields=>execute(()=>delivery.submit("preserve",fields))}/>
    {saved.filter(row => row.pending).map(row => {
      const source = current.find(item => item.extension === row.extension);
      return <div key={row.id} className="desk-line" data-state="incomplete" tabIndex={-1} ref={row===focused ? focus : null}>
        <strong>{t("未完成副本")}</strong><span>{row.label} · {row.extension?.toUpperCase()}</span>
        <code>.webui/deliveries/pending-{row.id}</code>
        {row.backup && <small>{t("重导批号")} · {row.backup.id}</small>}
        {row.status === "pending" ? <>
          <span>{t("已核对 {completed}/{total} 件", row)} {row.lastCompleted}</span>
          <button disabled={(!source && !row.backup) || !!pending || busy || writeBlocked || delivery.blocked || !versionsCurrent}
            onClick={() => execute(() => delivery.submit("preserve", { resumeId:row.id, planRevision:row.revision,
              confirm:true, label:row.label, extension:row.extension, ...(row.backup ? {backup:row.backup} : {expected:inputs(source.files)}) }))}>
            {t("核对来源并继续保留")}
          </button>
          {!source && !row.backup && <small>{t("请先核对当前成片与遮罩是否齐全。")}</small>}
        </> : <small>{t("计划缺失或损坏，已保留现有文件，请人工核对。")}</small>}
      </div>;
    })}
    {copies.length > 0 && <details open={damaged.length > 0 || Boolean(focused && !focused.pending)}>
      <summary>{t("已保留 {count} 个版本，异常 {issues} 个",{count:copies.length,issues:damaged.length})}</summary>
      {damaged.length > 0 && <p role="alert">{t("异常文件已原样保留。请按编号核对目录，修复后重新读取。")}</p>}
      {copies.map(row => <div key={row.id} className="desk-line" tabIndex={-1} ref={row===focused ? focus : null}>
        <span data-state={row.integrity === "verified" && row.batchVerified ? "current" : "incomplete"}>{t(row.status === "ready" ? "文件齐全" : row.status === "missing" ? "缺件" : "损坏或不可读")}</span>
        <span>{row.label} · {row.extension?.toUpperCase()} {row.file}</span>
        <code>.webui/deliveries/{row.id}</code>
        {row.backup && <small>{t("原导出批号")} · {row.backup.batch} · {t("重导批号")} · {row.backup.id}</small>}
        {row.status === "ready" && <button onClick={()=>{
          a.current?.pause(); b.current?.pause(); setError(""); setIds(savedPair(row));
          a.current?.scrollIntoView({block:"center"});
        }}>{t("预览副本与遮罩")}</button>}
        {row.status === "ready" && <small>{t(row.batchVerified ? "批次与角色已核对" :
          row.integrity === "recorded" ? "批次与角色待核对" : "缺少批次证明")}</small>}
        {row.status === "ready" && (["recorded","verified"].includes(row.integrity) ? <>
          <small>{t(row.integrity === "verified" ? "本地内容已核对" : "本地内容待核对")}</small>
          <button disabled={busy || writeBlocked || delivery.blocked || !versionsCurrent}
            onClick={() => execute(() => delivery.submit("check", { versionId:row.id }))}>{t("核对保留副本")}</button>
        </> : <small>{t("旧版无内容摘要，请人工核对。")}</small>)}
      </div>)}
    </details>}
    {operation && <div className="desk-line" role="status">
      <strong>{t(operation.label)}</strong><code>{operation.id}</code>
      <span>{t(operation.status === "succeeded" ? "处理完成" : operation.status === "cancelled" ? "已取消" :
        ["failed","interrupted"].includes(operation.status) ? "需要检查结果" : operation.stage)} {operation.status === "running" && operation.detail}</span>
      {watching && operation.percent != null && <span>{Math.floor(operation.percent)}%</span>}
      {watching && <button disabled={busy || delivery.cancelling} onClick={delivery.retry}>{t("检查进度")}</button>}
      {watching && operation.cancellable && ["queued","running"].includes(operation.status) &&
        <button disabled={busy || delivery.cancelling || Boolean(delivery.error)} onClick={delivery.cancel}>{t("取消操作")}</button>}
    </div>}
    {delivery.error && <p role="alert">{t(delivery.error)}</p>}
    {chosen ? <>
      <div className="desk-line"><strong>{t("检查与留存目标")} · {target}</strong>
        <select disabled={busy || watching} aria-label={t("当前成片")} value={chosen.extension} onChange={e => selectFormat(e.target.value)}>
        {current.map(v => <option key={v.id} value={v.id}>{v.label}</option>)}</select>
        <button disabled={busy || writeBlocked || delivery.blocked} onClick={() => start("check")}>{t("检查帧数、时长和音轨")}</button>
        <input aria-label={t("成片版本名称")} placeholder={t("版本名称")} maxLength={60} value={label} onChange={e => setLabel(e.target.value)}/>
        <button disabled={busy || writeBlocked || delivery.blocked || !versionsCurrent || !label.trim()} onClick={() => start("preserve")}>{t(chosen.extension==="quality"?"整套保留 8 件（至少 {size} MB）":"保留视频与遮罩副本（至少 {size} MB）", { size:(chosen.files.reduce((n,f) => n+f.bytes,0)/2**20).toFixed(2) })}</button>
      </div>
      {chosen.extension==="quality" && <p>{t("包含两种格式的成片、遮罩和 4 份记录。校验不通过或批次不同将停止。")}</p>}
      {chosen.status === "stale" && <p role="alert">{t("素材或成片已变动，请核对来源后再使用。")}</p>}
      {check && !report && <p role="alert">{t("本次检查对应其他版本，请核对当前选择。")}</p>}
      {report && !report.batchVerified && <p role="alert">{t("没有配对批次证明，请人工核对视频与遮罩来源。")}</p>}
      {report && <div role="status"><strong>{target} · {t(report.integrity === "verified" ? "交付完整性通过" : "交付待复核")}</strong>
        {(report.streams??[report.video,report.mask]).map(r => <p key={r.name}>
          {r.name} · {r.width} × {r.height} · {t("{count} 帧", { count:r.frames })} · {t("{seconds} 秒", { seconds:r.duration?.toFixed(3) || t("未知") })} · {r.audioCount > 1 ? t("{count} 条音轨", { count:r.audioCount }) : t(r.audio ? "有音轨" : "无音轨")}
          {r.audioTimings?.map(row => row.drift > report.tolerance || row.startDelta > report.tolerance
            ? <span key={row.track}>
              {row.drift > report.tolerance && <> · {t("第 {track} 条音轨时长 {seconds} 秒", { track:row.track, seconds:row.duration.toFixed(3) })}</>}
              {row.startDelta > report.tolerance && <> · {t("第 {track} 条音轨起点相差 {seconds} 秒", { track:row.track, seconds:row.startDelta.toFixed(3) })}</>}
            </span> : null)}
        </p>)}
        {report.issues.map(issue => t(issue)).join(language === "zh" ? "、" : ", ") || t("帧数、尺寸与音轨时间检查通过")} · {t("时间容差 {seconds} 秒。内容同步仍需人工试听。", { seconds:report.tolerance.toFixed(3) })}</div>}
    </> : pending ? <p role="status">{t(exportJob
      ? "导出任务尚未结束或退出未确认，暂停读取当前成片。已保留版本仍可独立查看。"
      : "上次交付待核对，暂停读取当前成片。已保留版本仍可独立查看。")}</p>
      : <p>{t("还没有成对的视频与遮罩。已有历史副本可以独立查看。")}</p>}
    {!busy && !versionsCurrent && <p role="alert">{t("请先读取已保留版本，核对副本后再操作。")}</p>}
    {sources.length>0 && <>
      {chosen && <div className="desk-line">
        {comparing ? <><span>{t("自选对比，检查与留存仍针对 {format}",{format:target})}</span>
          <button onClick={() => selectFormat(chosen.extension)}>{t("回到当前成片与遮罩")}</button></>
          : <span>{t("当前预览")} · {preview.toUpperCase()} · {t("成片")} / {t("遮罩")}</span>}
      </div>}
      <p>{t("从左侧播放、暂停或拖动时间轴，两侧按秒联动。右侧静音。部分母版格式需要用本地播放器查看。")}</p>
      <div className="desk-pair">{[a,b].map((ref,i) => {
        const chosen = sources.find(v => v.id === players[i]) || sources[i];
        return <div key={i}><select aria-label={t(i ? "右侧版本" : "左侧版本")} value={chosen.id} onChange={e => {
          a.current?.pause(); b.current?.pause(); setError(""); setIds(players.map((x,j) => j===i ? e.target.value : x));
        }}>{sources.map(v => <option key={v.id} value={v.id}>{v.label}</option>)}</select>
        <video ref={ref} key={chosen.url} controls={!i} muted={!!i} preload="metadata" src={chosen.url}
          aria-label={t(i ? "右侧 {name}" : "左侧 {name}", { name:chosen.label })}
          onLoadedMetadata={() => sync(true)}
          onRateChange={!i ? () => sync(false) : undefined}
          onError={() => setError("无法播放所选格式，请切换版本或用本地播放器查看。")}
          onPlay={!i ? () => sync(true) : undefined} onPause={!i ? () => b.current?.pause() : undefined}
          onSeeked={!i ? () => sync(false) : undefined} onTimeUpdate={!i ? () => sync(false) : undefined}/></div>;
      })}</div>
      {error && <p role="alert">{t(error)}</p>}
    </>}
  </>;
}
