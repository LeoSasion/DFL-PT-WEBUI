import { useEffect, useRef, useState } from "react";
import { useI18n } from "../i18n.jsx";
import { runtimeApi } from "../runtime/api.js";
import "./media-recovery.css";

const labels = {
  resize_replace:"缩放替换",
  sort:"排序", "metadata-save":"保存元数据", "metadata-restore":"恢复元数据", "recover-filenames":"恢复文件名",
  extract_overwrite:"重新提取", denoise:"帧降噪", xseg_apply:"应用 XSeg 遮罩", xseg_remove_labels:"移除手绘标注",
  xseg_remove_mask:"移除遮罩", xseg_fetch_overwrite:"提取标注副本", xseg_fetch_delete:"归档标注原件",
  pack_overwrite:"打包", pack_delete:"打包后归档", unpack_archive:"解包", repair:"对齐修复快照", undo:"撤销上次恢复",
};
const states = { committed:"已提交", rolled_back:"已恢复", failed_before_commit:"提交前失败", preparing:"准备中",
  prepared:"已准备", removing:"正在移出原件", publishing:"正在写入", recovering:"恢复待核对", rollback_failed:"恢复中断", snapshot:"快照" };
const pageSize = 6;
export function MediaRecoveryPanel({ projectId, receiptIds, blocked, refresh }) {
  const { t, language } = useI18n();
  const [list, setList] = useState(null), [side, setSide] = useState("all"), [page, setPage] = useState(0);
  const [taskOnly, setTaskOnly] = useState(Boolean(receiptIds?.length));
  const [pending, setPending] = useState(false), [error, setError] = useState(""), [message, setMessage] = useState("");
  const [review, setReview] = useState(null), [unknown, setUnknown] = useState(false);
  const sequence = useRef(0), writing = useRef(false);
  const selection = (row, withdrawAdded) => ({ projectId, key:row.key, withdrawAdded });
  const title = row => row.side.toUpperCase() + " · " + t(labels[row.operation] ?? row.operation);
  const counts = row => t("原件 {originalCount} · 新增 {addedCount}", row);
  const time = row => new Date(row.time).toLocaleString(language === "zh" ? "zh-CN" : "en-US");
  async function fetchPreview(row, withdraw, id) {
    const data = await runtimeApi.previewMediaRecovery(selection(row, withdraw));
    if (id === sequence.current) setReview({ ...data, choice:data.scopeLocked ? data.withdrawAdded : withdraw });
  }
  async function run(fn) {
    const id = ++sequence.current;
    setPending(true); setError(""); setReview(null); setMessage("");
    try { await fn(id); }
    catch (err) { if (id === sequence.current) setError(err.message); }
    finally { if (id === sequence.current) setPending(false); }
  }
  async function load(id, auto = false) {
    const data = await runtimeApi.mediaRecovery(projectId);
    if (id !== sequence.current) return;
    setList(data); setPage(0); setUnknown(false);
    const first = auto && data.rows.find(row => receiptIds?.includes(row.id));
    if (first) await fetchPreview(first, false, id);
  }
  useEffect(() => {
    void run(id => load(id, true));
    return () => { sequence.current++; };
  }, [projectId, receiptIds]);

  const preview = (row, choice = false) => run(id => fetchPreview(row, choice, id));
  function openBatch(batch) {
    // A blocking batch may belong to another task or another page.
    setTaskOnly(false);
    setSide("all");
    setPage(Math.floor(list.rows.indexOf(batch) / pageSize));
    void preview(batch);
  }
  function restore() {
    if (writing.current || !review || blocked || unknown || pending) return;
    writing.current = true;
    void run(async id => {
      setUnknown(true);
      const result = await runtimeApi.restoreMediaRecovery({ ...selection(review.row, review.choice),
        revision:review.revision, confirm:true });
      if (id !== sequence.current) return;
      setMessage(result.undoToken ? t("已恢复，可从撤销记录找回原版本。") : t("已完成本批恢复。"));
      await load(id);
      await refresh();
    }).finally(() => { writing.current = false; });
  }
  const rows = (list?.rows ?? []).filter(row => (!taskOnly || receiptIds.includes(row.id)) && (side === "all" || row.side === side));
  const row = review?.row;
  const needsChoice = row && row.state !== "rolled_back" && (!row.originalCount || review.withdrawAdded) && !review.choice;
  const related = row?.group ? list.rows.filter(other => other.group === row.group && row.key !== other.key) : [];
  return <div className="media-recovery" aria-label={t("素材恢复中心")}>
    <div className="desk-line">
      <strong>{t("素材恢复中心")}</strong>
      <select aria-label={t("素材侧别")} value={side} disabled={pending} onChange={event => {
        setSide(event.target.value); setPage(0); setReview(null);
      }}>
        <option value="all">{t("所有侧别")}</option><option value="src">SRC</option><option value="dst">DST</option>
      </select>
      {receiptIds?.length > 0 && <button disabled={pending} aria-pressed={taskOnly} onClick={() => {
        setTaskOnly(!taskOnly); setPage(0); setReview(null);
      }}>{t("仅本次任务")}</button>}
      <button disabled={pending} onClick={() => run(id => load(id))}>{t("刷新恢复记录")}</button>
      {list && <span>{t("共 {count} 条记录", { count:rows.length })}</span>}
    </div>
    {pending && <p role="status">{t("正在核对恢复记录…")}</p>}
    {error && <p role="alert">{t(error)}</p>}
    {unknown && !pending && <p role="alert">{t("请先刷新恢复记录，核对这次操作的结果。")}</p>}
    {message && <p role="status">{message}</p>}
    {!!list?.issues.length && <details><summary role="alert">{t("部分记录无法安全读取，已跳过")}</summary>
      {list.issues.map((issue,i) => <div key={i}>{issue}</div>)}</details>}
    {list && !rows.length && <p>{t("没有匹配的恢复记录")}</p>}
    {rows.slice(page * pageSize, (page + 1) * pageSize).map(item => <div className="media-recovery-row" key={item.key}>
      <div><b>{title(item)}</b><small>{item.name || item.location}</small></div>
      <div>{counts(item)}<small>{time(item)}</small></div>
      <span>{t(states[item.state] ?? item.state)}</span>
      <button aria-expanded={row?.key === item.key} disabled={pending || unknown}
        onClick={() => row?.key === item.key ? setReview(null) : preview(item)}>{t(row?.key === item.key ? "收起" : "预览")}</button>
    </div>)}
    {rows.length > pageSize && <div className="desk-line">
      <button disabled={pending || !page} onClick={() => { setReview(null); setPage(page - 1); }}>{t("上一页")}</button>
      <span>{page + 1} / {Math.ceil(rows.length / pageSize)}</span>
      <button disabled={pending || (page + 1) * pageSize >= rows.length} onClick={() => { setReview(null); setPage(page + 1); }}>{t("下一页")}</button>
    </div>}
    {row && <div className="media-recovery-preview">
      <strong>{title(row)} · {t("恢复预览")}</strong> <span>{counts(row)}</span>
      <p>{row.location} / {row.id}</p>
      {row.originals.length > 0 && <div>{t("原件")} · {row.originals.join(", ")}{row.originalCount > row.originals.length && " …"}</div>}
      {row.added.length > 0 && <div>{t("新增文件")} · {row.added.join(", ")}{row.addedCount > row.added.length && " …"}</div>}
      {row.kind === "repair" && <p>{review.currentRevision
        ? t("将保留当前版本供撤销，再用快照替换同名图片。") : t("该图片当前缺失，将从快照恢复。")}
        <br/>{review.currentRevision?.slice(0,12) ?? "—"} → {review.backupRevision.slice(0,12)}</p>}
      {related.map(item => <button key={item.key} onClick={() => openBatch(item)}>{t("关联批次")} · {item.location}</button>)}
      {review.completed ? <p>{t("该批次已恢复，无需再次操作。")}</p> : <>
        {review.lockPending && <p>{t("发现本批遗留锁，恢复时将再次核对持有进程。")}</p>}
        {review.scopeLocked && <p>{t("继续上次恢复，沿用已确认的范围。")}</p>}
        {row.kind === "batch" && <p>{t("本次恢复涉及当前目录的 {count} 个文件名。", {count:review.affectedCount})}</p>}
        {row.addedCount > 0 && row.state !== "rolled_back" && <label>
          <input type="checkbox" checked={review.choice} disabled={review.scopeLocked}
            onChange={event => preview(row, event.target.checked)} />
          {t("同时撤回未编辑的新增文件，保留归档副本")}
        </label>}
        {needsChoice && <p role="alert">{t("此批次需明确选择撤回新增文件才能继续。")}</p>}
        {!!review.conflicts.length && <div role="alert">{t("存在冲突，已阻止恢复。")}
          {review.dependencies?.map(item => {
            const batch = list.rows.find(entry => entry.id === item.id && entry.side === row.side);
            return <div key={item.id}>
              <p>{t("请先核对后续批次，涉及 {count} 个同名文件。", item)} {item.files.join(", ")} · {item.id}</p>
              {batch && <button type="button" onClick={() => openBatch(batch)}>{t("预览后续批次")} · {title(batch)}</button>}
            </div>;
          })}
          {review.conflicts.filter(reason => !review.dependencies?.some(item => reason === "Restore later batch first: " + item.id))
            .slice(0, 8).map((reason,i) => <div key={i}>{t(reason)}</div>)}</div>}
        <button className="media-recovery-apply" disabled={blocked || pending || unknown || needsChoice || review.conflicts.length > 0}
          onClick={restore}>{t(row.state === "rolled_back" ? "确认解除本批遗留锁" : review.choice ? "确认恢复并撤回新增文件" : "确认恢复原件")}</button>
      </>}
    </div>}
  </div>;
}
