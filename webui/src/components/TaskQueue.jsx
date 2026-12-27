import { canTerminate } from "../../shared/terminal-prompts.mjs";
import { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { IconArrowLeft, IconArrowRight, IconRefresh, IconTerminal2, IconX } from "@tabler/icons-react";
import { useI18n } from "../i18n.jsx";
import { jobPresentation } from "../domain/job-presentation.js";
import { canReconfigure, createJobFilter, jobRecoveryHint, jobReviewTarget, jobSettings, restoredOutput, reusableParameters } from "../domain/desk-review.js";
import { PositionJump } from "./PositionJump.jsx";
import { useDialogFocus } from "./Overlays.jsx";

const filters = { all: "全部", active: "进行中", attention: "需处理", finished: "已结束" };
const pageSize = 10;
const terminalIcon = <IconTerminal2 size={15}/>;
const reviewIcon = <IconArrowRight size={15}/>;

const QueueRow = memo(function QueueRow({ job, commands, models, inventoryLoading, online, busy,
  termination, setTermination, stop, onLog, onConfigure, onReview }) {
  const { t, language } = useI18n();
  const [expandedId, setExpandedId] = useState(null);
  const detailsOpen = expandedId === job.id;
  if (expandedId && !detailsOpen) setExpandedId(null);
  const command = commands.find(item => item.id === job.commandId);
  const status = jobPresentation(job);
  const hint = jobRecoveryHint(job);
  const parameters = reusableParameters(job, commands, models);
  const target = jobReviewTarget(job);
  const output = restoredOutput(job, command);
  const settings = jobSettings(job, command, t);
  const created = job.createdAt ? new Date(job.createdAt).toLocaleString(language === "zh" ? "zh-CN" : "en-US") : "";
  const needsInventory = command?.id === "train.me" && canReconfigure(job) && !parameters;
  return <article className={detailsOpen ? "is-expanded" : undefined}>
    <div>
      <strong>{job.label}{job.parameters?.forceModelName ? " · " + job.parameters.forceModelName : ""}</strong>
      <span className={"queue-state is-" + (job.exitUnconfirmed ? "amber" : status.tone)}>
        {job.exitUnconfirmed ? t("退出未确认") : t(status.label)}
      </span>
      <small>{created + " · " + job.id}</small>
      {job.error && <p className="queue-error">{String(job.error)}</p>}
      {job.stopIssue && <p role="alert" className="queue-error">{t(job.stopIssue)}</p>}
      {hint && <p>{t(hint)}</p>}
      {online && needsInventory && <p role="status" className="queue-error">{inventoryLoading
        ? t("正在核对模型清单…") : t("模型清单不可用，请点击刷新后再重新配置。")}</p>}
      {output && <p>{t("保存位置")} · <code>{output}</code></p>}
      {settings.length > 0 && <div className="queue-settings">
        <button type="button" aria-expanded={detailsOpen} onClick={() => setExpandedId(detailsOpen ? null : job.id)}>
          {t("任务参数") + " · " + settings.length}
        </button>
        {detailsOpen && <dl>{settings.map(row => <div key={row.id}><dt>{row.label}</dt><dd>{row.display}</dd></div>)}</dl>}
      </div>}
    </div>
    <div className="queue-actions">
      {stop && canTerminate(job) && (termination?.id === job.id && termination.retryId === job.stopRetryId ? <>
        <span>{t("终止不会撤销已写入的文件。")}</span>
        <button type="button" className="button secondary" onClick={() => setTermination(null)}>{t("返回")}</button>
        <button type="button" className="button danger" disabled={busy || !online}
          onClick={() => void stop(job.id, job.stopRetryId)}>{t("确认终止")}</button>
      </> : <button type="button" className="button secondary" disabled={busy || !online}
        onClick={() => setTermination({id:job.id,retryId:job.stopRetryId})}>{t(job.stopRetryId ? "核对后重试终止" : "终止任务")}</button>)}
      {target && onReview && <button type="button" className="button secondary queue-review"
        disabled={!online || busy} onClick={() => onReview(target)}>{t(target.label)}{reviewIcon}</button>}
      <button type="button" className="button secondary" onClick={() => onLog(job.id)}>{terminalIcon}{t("打开终端")}</button>
      {(parameters || needsInventory) && <button type="button" className="button secondary" disabled={!online || busy || !parameters}
        onClick={() => onConfigure(job.commandId, parameters)}>{t("重新配置")}</button>}
    </div>
  </article>;
});

export function TaskQueue({ jobs, total, onLoadHistory, commands, models, inventoryLoading, online, onRefresh, onLog, onTerminate, onConfigure, onReview, onClose, inputRef }) {
  const { t } = useI18n();
  const localInput = useRef(null);
  const search = inputRef ?? localInput;
  const [text, setText] = useState("");
  const [query, setQuery] = useState("");
  const searchFrame = useRef(null);
  const [filter, setFilter] = useState("all");
  const [page, setPage] = useState(0);
  const [termination, setTermination] = useState(null);
  const [stopError, setStopError] = useState(null);
  const [pending, setPending] = useState(null);
  const busy = pending !== null;
  const refreshLabel = pending === "refresh" ? t("正在刷新…") : t("刷新");
  const stop = useCallback(async (id, retryId) => {
    setPending("stop");
    setTermination(null);
    setStopError(null);
    try { await onTerminate(id, retryId); }
    catch (error) { setStopError(error.message); }
    finally { setPending(null); }
  }, [onTerminate]);
  const cancelSearch = useCallback(() => {
    if (searchFrame.current != null) cancelAnimationFrame(searchFrame.current);
    searchFrame.current = null;
  }, []);
  useEffect(() => cancelSearch, [cancelSearch]);
  const changeSearch = (value, immediate = false, composing = false) => {
    setText(value);
    setTermination(null);
    if (composing) { cancelSearch(); return; }
    setPage(0);
    // Commit the first character, pasted text and IME choices immediately.
    // Coalesce subsequent keystrokes on large lists until the next frame.
    if (!value || !text || immediate || jobs.length <= 200 || value.length - text.length > 1) {
      cancelSearch();
      setQuery(value);
    } else if (searchFrame.current == null) {
      searchFrame.current = requestAnimationFrame(() => {
        searchFrame.current = null;
        if (search.current) setQuery(search.current.value);
      });
    }
  };
  const filterJobs = useMemo(() => createJobFilter(t), [t]);
  const { matched, counts } = useMemo(() => filterJobs(jobs, filter, query), [filterJobs, jobs, filter, query]);
  const last = Math.max(0, Math.ceil(matched.length / pageSize) - 1);
  const current = Math.min(last, page);
  const offset = current * pageSize;
  const results = useRef(null);
  // Reuse only completed rows on deliberate page turns. Map IDs at the
  // click, never by the index of a live, filtered or reordered list.
  const [slots, setSlots] = useState(null);
  const turnPage = next => {
    if (next === current) return;
    const list = results.current;
    const reusable = new Map();
    if (!list.contains(document.activeElement) && !list.querySelector(":active")) {
      for (const [i, job] of matched.slice(next * pageSize, (next + 1) * pageSize).entries()) {
        if (job.state === "succeeded" && !job.exitUnconfirmed) reusable.set(job.id, "page-" + i);
      }
    }
    if (!query.trim()) filterJobs.release();
    list.scrollTop = 0;
    setSlots(reusable);
    setTermination(null);
    setPage(next);
  };
  useLayoutEffect(() => {
    results.current.scrollTop = 0;
  }, [filter, query]);
  useLayoutEffect(() => {
    if (termination) setTermination(null);
  }, [current, filter, query]);
  const read = async (action, load) => {
    setPending(action);
    try { await load(); } finally { setPending(null); }
  };
  return <section className={"task-queue" + (jobs.length > pageSize ? " is-paged" : "")}>
    <header>
      <h3>{t("任务队列与恢复")}</h3>
      {total > jobs.length && onLoadHistory && <button type="button" className="button secondary"
        title={t("当前只搜索已加载记录，载入后可搜索全部历史")} disabled={busy || !online}
        onClick={() => read("history", onLoadHistory)}>
        {pending === "history" ? t("正在读取…") : t("载入全部历史")} · {jobs.length} / {total}
      </button>}
      <button type="button" className="button secondary queue-refresh" aria-label={refreshLabel}
        onClick={() => read("refresh", onRefresh)} disabled={busy}>
        <IconRefresh size={15}/><span>{refreshLabel}</span>
      </button>
      {onClose && <button type="button" className="icon-button quiet" aria-label={t("关闭")} onClick={onClose}><IconX size={18}/></button>}
    </header>
    <div className="queue-filters">
      <input ref={search} type="search" aria-label={t("搜索任务记录")} placeholder={t("搜索任务、模型、编号或错误")}
        value={text} onCompositionEnd={event => changeSearch(event.currentTarget.value, true)}
        onChange={event => changeSearch(event.target.value, event.nativeEvent.inputType === "insertFromPaste", event.nativeEvent.isComposing)}/>
      <div role="group" aria-label={t("按任务状态筛选")}>
        {Object.entries(filters).map(([key, label]) => <button key={key} type="button" aria-pressed={filter === key}
          onClick={() => { setFilter(key); setPage(0); }}>{t(label)} <span>{counts[key]}</span></button>)}
      </div>
    </div>
    <div className="queue-results" ref={results} aria-busy={text !== query} inert={text !== query}>
      {stopError && <p role="alert" className="queue-error">{t(stopError)}</p>}
      {!online && <p role="status" className="queue-offline">{t("服务离线，当前显示上次同步的任务状态。")}</p>}
      {!matched.length && <div className="finder-empty">{!online && !jobs.length ? t("等待本地服务同步任务。")
        : jobs.length ? <>{t("没有匹配项，请重置筛选或更换关键词。")}
          <button type="button" className="text-button" onClick={() => {
            setFilter("all"); changeSearch(""); search.current?.focus();
          }}>{t("重置筛选")}</button></> : t("还没有任务会话")}</div>}
      {matched.slice(offset, offset + pageSize).map(job => <QueueRow
        key={(job.state === "succeeded" && !job.exitUnconfirmed && slots?.get(job.id)) || "job-" + job.id} job={job}
        commands={commands} models={models} inventoryLoading={inventoryLoading || pending === "refresh"}
        online={online} busy={busy} termination={termination} setTermination={setTermination}
        stop={onTerminate ? stop : null} onLog={onLog} onConfigure={onConfigure} onReview={onReview}/>)}
    </div>
    <footer>
      <span role="status">{matched.length ? (offset + 1) + "–" + Math.min(offset + pageSize, matched.length) + " / " + matched.length : "0"}</span>
      {last > 0 && <div className="review-location queue-pager" inert={text !== query}>
        <button type="button" aria-label={t("上一页")} disabled={!current} onClick={() => turnPage(current - 1)}>
          <IconArrowLeft size={15}/><span>{t("上一页")}</span>
        </button>
        <PositionJump current={current + 1} total={last + 1} label={t("任务页码")}
          submitLabel={t("跳转到指定页")} onSeek={number => turnPage(number - 1)}/>
        <button type="button" aria-label={t("下一页")} disabled={current >= last} onClick={() => turnPage(current + 1)}>
          <span>{t("下一页")}</span><IconArrowRight size={15}/>
        </button>
      </div>}
    </footer>
  </section>;
}

export function TaskQueueDialog({ onClose, ...props }) {
  const { t } = useI18n();
  const { dialogRef, initialFocusRef } = useDialogFocus(true, onClose);
  return <div className="modal-backdrop" onMouseDown={event => { if (event.target === event.currentTarget) onClose(); }}>
    <section className="modal-card queue-dialog" role="dialog" aria-modal="true" aria-label={t("任务队列与恢复")} ref={dialogRef}>
      <TaskQueue {...props} inputRef={initialFocusRef} onClose={onClose}/>
    </section>
  </div>;
}
