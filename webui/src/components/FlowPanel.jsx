import { useEffect, useRef, useState } from "react";
import { useI18n } from "../i18n.jsx";
import { runtimeApi } from "../runtime/api.js";
import { withRequestDeadline } from "../runtime/request-deadline.js";
import { deliveryExtensions, stageLabels, steps, workflowStep } from "../../shared/workflow-steps.mjs";
import { workflowBudget } from "../../shared/workflow-budget.mjs";
import { checkedWorkflow } from "../../shared/workflow-record.mjs";
import { MergeFrameReview } from "./MergeFrameReview.jsx";
import { DeliveryFormat, deliveryChoices } from "./DeliveryFormat.jsx";

const titles = { ready:"就绪", launching:"正在提交", running:"执行中", checking:"检查产物", failed:"失败",
  interrupted:"上次执行中断", review:"等待人工复核", complete:"完成", ended:"已结束" };
const stageLabel = (id, t) => t(stageLabels[workflowStep(id)?.output]) + (id.includes(".") && /^(merge|encode)/.test(id) ?
  " · " + id.split(".")[1].replace("preview_", "").replace("tae","TAEQI2.1").toUpperCase() : "");
const preset = side => ["extract_frames","extract_faces"].map(type => ({ id: side + "." + type }));
const readWorkflow = signal => withRequestDeadline(
  activeSignal => runtimeApi.desk("workflow", undefined, { signal: activeSignal }), { signal },
);

const editLabels = { quarantine:"隔离", restore:"恢复", annotation:"保存 XSeg 标注",
  alignment:"对齐修复", "alignment-restore":"恢复对齐修复前的图片" };

export function workflowImpact(id, data) {
  const rule = workflowStep(id);
  const side = id.split(".")[0];
  const count = key => data.datasets?.[key]?.count ?? "？";
  switch (rule?.output) {
    case "preview": return ["小样将写入独立任务目录，正式合成帧不变。"];
    case "merged": return ["data_dst/merged · " + count("merged"), "data_dst/merged_mask · " +
      count("mergedMask"), "将更新合成帧和遮罩，请先在项目成果保留已有成片。"];
    case "encoded": {
      const names = deliveryExtensions(rule).flatMap(ext => ["result."+ext,"result_mask."+ext]);
      const existing = data.outputs?.filter(file => names.includes(file.name)).length;
      return [names.join("、"), "将更新成片、遮罩和配套记录。请先在项目成果保留需要的版本。", existing];
    }
    default: {
      const faces = rule?.output.endsWith("Faces");
      return ["data_"+side+(faces?"/aligned":"")+" · "+count(rule.output),
        faces ? "将更新人脸素材。请先核对标注，并保留需要的原件。" : "将更新原帧和时间轴。请先核对现有素材。"];
    }
  }
}

function CleaningReview({ review, focused, changePage, busy, onConfirm, canAct, onOpenDataset }) {
  const { t, language } = useI18n();
  const { side, pending, history, approved, status } = review;
  const focus = useRef(null);
  useEffect(() => { if (focused) focus.current?.focus(); }, [focused]);
  const last = review.pendingLast ?? pending.at(-1);
  const offset=review.pendingOffset ?? 0;
  const [confirming, setConfirming] = useState(null);
  if (status==="damaged") return <p role="alert" ref={focus} tabIndex={-1}>
    {t("{side} 清洗记录异常，请核对恢复区。其他素材仍可查看。",{side:side.toUpperCase()})}
    {review.damagedPage && <> · <code>{review.damagedPage}</code></>}
  </p>;
  const rows = list => list.map(row => <li key={row.id}>
    {new Date(row.time).toLocaleString(language)} · {t(editLabels[row.kind] ?? "未知")}
    {row.name && <> · <code>{row.name}</code></>}
    {" "}{t("{count} 张", row)} · {row.before.count} → {row.after.count} · {row.token}
    {row.id === approved && <strong> · {t("已核对")}</strong>}
    <details><summary>{t("清洗前后版本")}</summary>
      <code>{row.before.version || "∅"} → {row.after.version || "∅"}</code>
    </details>
  </li>);
  return <>
    <details open={focused && !last}><summary ref={focus}>{t("{side} 清洗记录（最近 {count} 批）", { side:side.toUpperCase(), count:history.length })}</summary>
      <ol>{rows([...history].reverse())}</ol>
    </details>
    {last ? <div role="group" aria-label={t("核对清洗批次")}>
      <strong>{t("{side} 待核对 · {before} → {after} 张", {
        side:side.toUpperCase(), before:(review.pendingFirst ?? pending[0].before).count, after:last.after.count,
      })}</strong>
      <p>{t("提取任务")} · {last.jobId}</p>
      {review.pendingCount > pending.length && <div className="desk-line">
        <span>{t("本次核对全部 {count} 条，当前显示 {start}–{end}", {
          count:review.pendingCount,start:offset+1,end:offset+pending.length })}</span>
        <button disabled={busy || offset===0} onClick={()=>changePage(review,offset-30)}>{t("上一页")}</button>
        <button disabled={busy || offset+pending.length>=review.pendingCount}
          onClick={()=>changePage(review,offset+pending.length)}>{t("下一页")}</button>
      </div>}
      <ol start={offset+1}>{rows(pending)}</ol>
      <div className="desk-line">
        <button onClick={() => onOpenDataset(side)}>{t("人工筛选")}</button>
        {confirming === last.id ? <>
          <span role="alert">{t("仅更新本次提取的人脸版本。抽检仍对应原始版本，旧下游产物需重新生成。")}</span>
          <button disabled={!canAct} onClick={() => onConfirm(last)}>{t("确认采用清洗后版本")}</button>
          <button onClick={() => setConfirming(null)}>{t("取消")}</button>
        </> : <button disabled={!canAct} onClick={() => setConfirming(last.id)}>{t("核对清洗批次")}</button>}
      </div>
    </div> : status !== "current" && <p role="alert">{review.blockedByOutput
      ? t("已有步骤使用了清洗前的人脸。请结束原流程，核对清洗批次后重新生成小样。")
      : t("{side} 素材缺失或变动无法核实。请检查上游、恢复区和提取任务。", { side:side.toUpperCase() })}</p>}
  </>;
}

export function FlowPanel({ cleaningFocus, flowId, data, post, execute, busy, writeBlocked, jobs, onOpenJob, onOpenDataset, refresh, deliveryFormat }) {
  const { t, language } = useI18n();
  const label = id => stageLabel(id, t);
  const [state, setState] = useState(null), [draftName, setDraftName] = useState(null);
  const [presetName, setPresetName] = useState("SRC 素材准备");
  const name = draftName ?? t(presetName);
  const [items, setItems] = useState(preset("src")), [model, setModel] = useState("");
  const formats=items.filter(item=>item.id.startsWith("encode."));
  const presetFormat=deliveryFormat.value ?? "encode.mp4";
  const quickChoice=formats.length===1 && deliveryChoices.includes(formats[0].id) ? formats[0] : null;
  const [preview, setPreview] = useState(), [action, setAction] = useState("");
  const [offline, setOffline] = useState(null);
  const [verification,setVerification]=useState(null);
  const [cancelError,setCancelError]=useState("");
  const cancelVerification=async()=>{
    setCancelError("");
    try { await runtimeApi.cancelOperation(verification.id); }
    catch (error) { setCancelError(error.message); }
  };
  const run = state?.run;
  const active = ["launching","running","checking"].includes(run?.status);
  const finished = !run || ["complete","ended"].includes(run.status);
  const read = async () => {
    let next;
    try {
      next = checkedWorkflow(await readWorkflow(),data.projectId);
    }
    catch (error) { setOffline("请重新读取流程状态"); throw error; }
    setState(next); setAction(""); setOffline(null);
  };
  useEffect(() => { void execute(read); }, []);
  useEffect(() => {
    if (!active || busy) return;
    const controller = new AbortController();
    const { signal } = controller;
    let timer;
    const poll = async () => {
      try {
        const next = checkedWorkflow(await readWorkflow(signal),data.projectId);
        if (!signal.aborted) { setOffline(null); setState(next); }
      } catch (err) {
        if (signal.aborted) return;
        setOffline({ message: err.message });
        timer = setTimeout(poll, 3000);
      }
    };
    timer = setTimeout(poll, 1500);
    return () => { controller.abort(); clearTimeout(timer); };
  }, [active, state, busy, data.projectId]);
  const needsPreview = run && !active && !finished && workflowStep(run.steps[run.index]?.id)?.confirm;
  const previewId = needsPreview && run.results.at(-1)?.jobId?.trim();
  useEffect(() => {
    setPreview(null);
    if (previewId) void execute(async () => setPreview(await runtimeApi.mergePreview(previewId)));
  }, [previewId]);
  const changePage = (review,offset) => execute(async()=>{
    const query=new URLSearchParams({side:review.side,offset,last:review.pendingLast.id,revision:state.revision});
    try {
      const next=await withRequestDeadline(signal=>runtimeApi.desk("workflow?"+query,undefined,{signal}));
      if (next.projectId!==state.projectId) throw new Error("流程状态已更新，请重新读取");
      setState(checkedWorkflow(next,data.projectId));
    } catch (error) {setOffline("请重新读取流程状态"); throw error;}
  });
  const send = (op, template, cleaning) => execute(async () => {
    setAction("");
    try {
      const recipe = op === "save" ? { name, steps: items.map(item => ({
        ...item, parameters: item.id.startsWith("merge.") ? { ...item.parameters, forceModelName:model, previewJobId:undefined } : item.parameters,
      })) } : undefined;
      const review=cleaning && state.cleaning.find(r=>r.side===cleaning.side);
      const background=review && (review.pendingCount>30 || review.pending.reduce((n,row)=>n+row.count,0)>30);
      const next=await post("workflow", { revision:state.revision, action:op, recipe, name:template, confirm:true,
        side:cleaning?.side, jobId:cleaning?.jobId, cleaningId:cleaning?.id, ...(background && {background:true}) });
      if (background && next.kind==="verify-cleaning") {
        setCancelError("");
        setVerification(next);
        try { await runtimeApi.resumeOperation(next.id,{onProgress:setVerification,pollIntervalMs:250}); }
        catch (error) { if (error.code!=="OPERATION_CANCELLED") throw error; }
        await read();
      } else setState(checkedWorkflow(next,data.projectId));
      if (cleaning) await refresh?.();
    } catch (e) { setOffline("请重新读取流程状态"); throw e; }
    finally { setVerification(null); }
  });
  const load = (name, list, isPreset = false) => {
    if (isPreset) setPresetName(name);
    setDraftName(isPreset ? null : name); setItems(list); setModel(list.find(x => x.parameters?.forceModelName)?.parameters.forceModelName || "");
  };
  const selected = state?.templates.find(item => item.name === action.slice(6));
  const changed = state && flowId && flowId!==run?.id;
  const canAct = state && !busy && !offline && !writeBlocked && !changed;
  const canResume = !run?.resumeBlocked && !state?.cleaning?.some(item => item.blocked)
    && (!needsPreview || Boolean(previewId && preview?.jobId === previewId));
  const size = bytes => bytes==null ? t("待核对") : bytes < 2**30 ? (bytes/2**20).toFixed(2)+" MiB" : (bytes/2**30).toFixed(2)+" GiB";
  const insufficient = action !== "end" && data.storage?.ready===false;
  return <>
    <div className="desk-line"><strong role="status">{run ? run.name + " · " + t(titles[run.status]) + " · " + t("已完成 {done}/{total}", { done:run.index, total:run.steps.length }) : t("项目流程")}</strong>
      <button disabled={busy} onClick={() => execute(read)}>{t("重新读取")}</button>
      {run?.jobId && !run.resumeBlocked && <button onClick={() => onOpenJob(run.jobId)}>{t("查看任务与终端")}</button>}
    </div>
    {run?.id && <small>{t("流程编号")} <code>{run.id}</code>
      {run.jobId && <> · {t("原任务编号")} <code>{run.jobId}</code></>}</small>}
    {changed && <p role="alert">{t("原流程已变化。请返回首页重新核对，当前页不会接续。")}</p>}
    {run?.resumeBlocked && !finished && <p role="alert">{t("无法确认原任务，请核对任务列表和已有产物。不会自动重新提交。")}</p>}
    {verification && <div className="desk-line">
      <span role="status">{t(verification.stage)} {verification.total>0 &&
        t("已核对 {current} / {total} 个文件",verification)}</span>
      {verification.total>0 && <progress value={verification.current} max={verification.total}/>}
      {verification.cancellable && <button disabled={verification.status==="cancelling"}
        onClick={cancelVerification}>{t("取消校验")}</button>}
      {cancelError && <span role="alert">{t(cancelError)}</span>}
    </div>}
    {offline && <p role="alert">{typeof offline === "string" ? t(offline) :
      t(offline.message) + " · " + t("正保留上次进度，将自动重新读取。")}</p>}
    {run && <ol>{run.steps.map((step,i) => {
      const result = run.results[i];
      return <li key={i}>{label(step.id)} · {t(result ? "已完成" : i === run.index ? titles[run.status] : "待执行")}
        {result?.audit && <> · {t("质量抽检 {sampled} / {total} 张", result.audit)}
          {result.cleaning && <> · {t("核对后 {count} 张", result.cleaning)}</>}
          <button onClick={() => onOpenDataset(step.id.slice(0,3))}>{t("人工筛选")}</button></>}
        {result?.delivery && <> · <strong data-state={result.delivery.integrity === "verified" ? "current" : "incomplete"}>
          {t(result.delivery.integrity === "verified" ? "交付完整性通过" : "交付待复核")}</strong>
          {result.delivery.extension === "quality" && <> · {t("四个视频与四份回执")}</>}
          {!result.delivery.batchVerified && <> · {t("缺少批次证明")}</>}
          {" · "}{result.delivery.issues.map(issue => issue.split(" · ").map(part => t(part)).join(" · "))
          .join(language === "zh" ? "、" : ", ") || t("未发现音轨、帧数或时长异常")}</>}
      </li>;
    })}</ol>}
    {run?.message && <p role="alert">{t(run.message)}</p>}
    {run?.attemptId && ["interrupted","failed"].includes(run.status) &&
      <small>{t("步骤提交编号")} <code>{run.attemptId}</code></small>}
    {state && cleaningFocus?.cleaningId && <p role="status">
      {cleaningFocus.side.toUpperCase()} · <code>{cleaningFocus.cleaningId}</code> · {t(
        state.cleaning.some(row => row.side === cleaningFocus.side && row.approved === cleaningFocus.cleaningId)
          ? "本批已核对" : "本批未匹配当前批准记录，请核对最新流程状态。")}
    </p>}
    {state && !active && cleaningFocus && !state.cleaning.some(row => row.side === cleaningFocus.side) &&
      <p role="status">
        {t("没有可核对的清洗批次，请检查本侧人脸和提取记录。")}
        <button type="button" onClick={() => onOpenDataset(cleaningFocus.side)}>{cleaningFocus.side.toUpperCase()} · {t("查看数据集")}</button>
      </p>}
    {!active && state?.cleaning?.map(review => <CleaningReview key={review.side} review={review}
      focused={review.side === cleaningFocus?.side} changePage={changePage} busy={busy || offline!=null}
      canAct={canAct} onOpenDataset={onOpenDataset}
      onConfirm={row => send("confirm-cleaning", undefined, row)} />)}
    {needsPreview && !previewId && <p role="alert">{t("小样记录不完整，请结束流程并重新生成小样")}</p>}
    {previewId && !preview && <button disabled={busy} onClick={() => execute(async () => setPreview(await runtimeApi.mergePreview(previewId)))}>{t("重新读取小样")}</button>}
    {previewId && preview?.jobId === previewId && <MergeFrameReview key={previewId} items={preview.items} frameStart={preview.preview.frameStart}/>}
    {!finished && !active && <div className="desk-line">
      <button disabled={!canAct || !canResume} onClick={() => setAction("resume")}>
        {t(previewId ? "已复核小样，继续正式合成" : "复核后从当前步继续")}</button>
      <button disabled={!canAct} onClick={() => setAction("end")}>{t("结束流程")}</button>
    </div>}
    {state?.templates.map(item => <div key={item.name} className="desk-line">
      <strong>{item.name}</strong>{item.steps.map(s => label(s.id)).join(" → ")}
      <button onClick={() => load(item.name,item.steps)}>{t("载入编辑")}</button>
      <button disabled={!finished || !canAct} onClick={() => setAction("start:"+item.name)}>{t("准备执行")}</button>
    </div>)}
    {action && <div role="group" aria-label={t("确认流程操作")}>
      <p role="alert">{t(action === "end" ? "结束当前流程，保留已有产物。" :
        "将按以下顺序执行，可能替换当前目录中的对应输出。请先保留所需版本，终端如有提示请手动处理。")}</p>
      {action !== "end" && <p role={insufficient?"alert":undefined}>{insufficient ? t("磁盘余量不足，请释放空间后刷新。") :
        t("扣除预留后可用 {size}。各步骤按原始像素估算，实际占用受压缩、暂存和归档影响。",{size:size(data.storage?.usableBytes)})}</p>}
      {action !== "end" && (selected?.steps ?? run.steps.slice(run.index)).map(step => {
        const impact = workflowImpact(step.id,data);
        const budget=workflowBudget(step,data);
        return <div key={step.id} className="workflow-impact">
          <strong>{label(step.id)}</strong>
          {impact.map((part,i) => <span key={i}> · {typeof part === "number" ? t("已有 {count} 项",{count:part}) : t(part)}</span>)}
          {budget && <small> · {t("未压缩参考 {size}",{size:size(budget.raw)})}
            {budget.previous>0 && t("，另需保留原成片 {size}",{size:size(budget.previous)})}</small>}
          <details><summary>{t("参数与目标")}</summary><pre>{JSON.stringify(step.parameters??{},null,2)}</pre></details>
        </div>;
      })}
      <div className="desk-line"><button disabled={!canAct || insufficient || (action === "resume" && !canResume)} onClick={() => send(selected ? "start" : action,selected?.name)}>{t("确认执行")}</button>
      <button onClick={() => setAction("")}>{t("取消")}</button></div>
    </div>}
    <details open={!state?.templates.length}><summary>{t("编辑流程模板")}</summary>
      {(!formats.length || quickChoice) && <DeliveryFormat value={quickChoice?.id ?? presetFormat} onChange={id=>{
        deliveryFormat.select(id);
        if (quickChoice && quickChoice.id!==id) setItems(items.map(item=>item===quickChoice ? {id} : item));
      }}/>}
      <div className="desk-line">{["src","dst"].map(side => <button key={side} onClick={() => load(side.toUpperCase()+" 素材准备",preset(side),true)}>{t("{side} 素材准备", { side:side.toUpperCase() })}</button>)}
        {["tae","me"].map(f => <button key={f} onClick={() => load("合成与交付 "+(f === "tae" ? "TAEQI2.1" : "ME"),
          ["merge.preview_"+f,"merge."+f,quickChoice?.id ?? presetFormat].map(id => ({id})),true)}>{t("{family} 合成与交付", { family:f === "tae" ? "TAEQI2.1" : "ME" })}</button>)}
      </div>
      <div className="desk-line"><input aria-label={t("模板名称")} maxLength={48} value={name} onChange={e => setDraftName(e.target.value)}/>
        {items.some(x => x.id.startsWith("merge.")) && <select value={model} aria-label={t("合成模型")} onChange={e => setModel(e.target.value)}>
          <option value="">{t("选择合成模型")}</option>{data.models.filter(m => m.ready && items.some(x => x.id.endsWith(m.type.toLowerCase()))).map(m =>
            <option key={m.name}>{m.name}</option>)}</select>}</div>
      {items.map((s,i) => <div className="desk-line" key={i}>
        <span>{i+1}</span><select aria-label={t("第{n}步",{ n:i+1 })} value={s.id} onChange={e => {
          if (deliveryChoices.includes(e.target.value)) deliveryFormat.select(e.target.value);
          setItems(items.map((x,j) => j===i ? {id:e.target.value} : x));
        }}>
          {Object.keys(steps).map(id => <option value={id} key={id}>{label(id)}</option>)}</select>
        {s.id.startsWith("merge.preview_") && [["frameStart","起始帧",1,100000000],["frameCount","小样帧数",5,20]].map(([key,title,initial,max]) =>
          <label key={key}>{t(title)} <input type="number" min="1" max={max} value={s.parameters?.[key] ?? initial}
            onChange={e => setItems(items.map((x,j) => j===i ? {...x,parameters:{...x.parameters,[key]:Number(e.target.value)}} : x))}/></label>)}
        {!workflowStep(s.id).confirm && <select aria-label={t("第{n}步参数",{ n:i+1 })} value="" onChange={e => {
          const params = jobs.find(job => job.id === e.target.value)?.parameters ?? {};
          if (params.forceModelName) setModel(params.forceModelName);
          setItems(items.map((x,j) => j===i ? {...x, parameters:params} : x));
        }}><option disabled value="">{t(s.parameters ? "已载入参数" : "默认参数")}</option><option value="default">{t("使用默认参数")}</option>
          {jobs.filter(j => j.commandId === s.id && j.launchMode === "guided").map(j => <option key={j.id} value={j.id}>{t("沿用 {time}",{ time:j.createdAt })}</option>)}</select>}
        <button onClick={() => setItems(items.filter((_,j) => i!==j))}>{t("移除此步")}</button>
      </div>)}
      <div className="desk-line"><button disabled={items.length>=8} onClick={() => setItems([...items,{id:presetFormat}])}>{t("添加步骤")}</button>
        <button disabled={!canAct || active || !name.trim() || !items.length} onClick={() => send("save")}>
          {t(state?.templates.some(item => item.name === name.trim()) ? "更新同名模板" : "保存模板")}</button></div>
      <p>{t("先导入视频。拆帧后可自动提取人脸，抽检最多 500 张。正式合成沿用本次小样参数。中断后不会自动重试。")}</p>
    </details>
  </>;
}
