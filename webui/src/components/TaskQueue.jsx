import { useRef, useState } from "react";
import { IconArrowRight, IconRefresh, IconTerminal2, IconX } from "@tabler/icons-react";
import { useI18n } from "../i18n.jsx";
import { jobPresentation } from "../domain/job-presentation.js";
import { canReconfigure, filterJobs, jobRecoveryHint, jobReviewTarget, jobSettings, restoredOutput, reusableParameters } from "../domain/desk-review.js";
import { useDialogFocus } from "./Overlays.jsx";

const filters = { all: "全部", active: "进行中", attention: "需处理", finished: "已结束" };
const pageSize = 10;

export function TaskQueue({ jobs, commands, models, inventoryLoading, online, onRefresh, onLog, onConfigure, onReview, onClose, inputRef }) {
  const { t, language } = useI18n();
  const localInput = useRef(null);
  const search = inputRef ?? localInput;
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState("all");
  const [page, setPage] = useState(0);
  const [busy, setBusy] = useState(false);
  const { matched, counts } = filterJobs(jobs, filter, query, t);
  const last = Math.max(0, Math.ceil(matched.length / pageSize) - 1);
  const current = Math.min(last, page);
  const offset = current * pageSize;
  const reload = async () => {
    setBusy(true);
    try { await onRefresh(); } finally { setBusy(false); }
  };
  return <section className="task-queue">
    <header>
      <h3>{t("任务队列与恢复")}</h3>
      <button type="button" className="button secondary" onClick={reload} disabled={busy}>
        <IconRefresh size={15}/>{busy ? t("正在刷新…") : t("刷新")}
      </button>
      {onClose && <button type="button" className="icon-button quiet" aria-label={t("关闭")} onClick={onClose}><IconX size={18}/></button>}
    </header>
    <div className="queue-filters">
      <input ref={search} type="search" aria-label={t("搜索任务记录")} placeholder={t("搜索任务、模型、编号或错误")}
        value={query} onChange={event => { setQuery(event.target.value); setPage(0); }}/>
      <div role="group" aria-label={t("按任务状态筛选")}>
        {Object.entries(filters).map(([key, label]) => <button key={key} type="button" aria-pressed={filter === key}
          onClick={() => { setFilter(key); setPage(0); }}>{t(label)} <span>{counts[key]}</span></button>)}
      </div>
    </div>
    <div className="queue-results" key={JSON.stringify([query, filter, current])}>
      {!online && <p role="status" className="queue-offline">{t("服务离线，当前显示上次同步的任务状态。")}</p>}
      {!matched.length && <div className="finder-empty">{!online && !jobs.length ? t("等待本地服务同步任务。")
        : jobs.length ? <>{t("没有匹配项，请重置筛选或更换关键词。")}
          <button type="button" className="text-button" onClick={() => {
            setFilter("all"); setQuery(""); setPage(0); search.current?.focus();
          }}>{t("重置筛选")}</button></> : t("还没有任务会话")}</div>}
      {matched.slice(offset, offset + pageSize).map(job => {
        const status = jobPresentation(job);
        const hint = jobRecoveryHint(job);
        const command = commands.find(item => item.id === job.commandId);
        const parameters = reusableParameters(job, commands, models);
        const needsInventory = command?.id === "train.me" && canReconfigure(job) && !parameters;
        const target = jobReviewTarget(job);
        const output = restoredOutput(job, command);
        const settings = jobSettings(job, command, t);
        return <article key={job.id}>
          <div>
            <strong>{job.label}{job.parameters?.forceModelName ? " · " + job.parameters.forceModelName : ""}</strong>
            <span className={"queue-state is-" + (job.exitUnconfirmed ? "amber" : status.tone)}>
              {job.exitUnconfirmed ? t("退出未确认") : t(status.label)}
            </span>
            <small>{job.createdAt && new Date(job.createdAt).toLocaleString(language === "zh" ? "zh-CN" : "en-US")} · {job.id}</small>
            {job.error && <p className="queue-error">{String(job.error)}</p>}
            {hint && <p>{t(hint)}</p>}
            {online && needsInventory && <p role="status" className="queue-error">{inventoryLoading || busy
              ? t("正在核对模型清单…") : t("模型清单不可用，请点击刷新后再重新配置。")}</p>}
            {output && <p>{t("保存位置")} · <code>{output}</code></p>}
            {settings.length > 0 && <details className="queue-settings">
              <summary>{t("任务参数")} · {settings.length}</summary>
              <dl>{settings.map(row => <div key={row.id}><dt>{row.label}</dt><dd>{row.display}</dd></div>)}</dl>
            </details>}
          </div>
          <div className="queue-actions">
            {target && onReview && <button type="button" className="button secondary queue-review"
              disabled={!online || busy} onClick={() => onReview(target)}>{t(target.label)}<IconArrowRight size={15}/></button>}
            <button type="button" className="button secondary" onClick={() => onLog(job.id)}><IconTerminal2 size={15}/>{t("打开终端")}</button>
            {(parameters || needsInventory) && <button type="button" className="button secondary" disabled={!online || busy || !parameters}
              onClick={() => onConfigure(job.commandId, parameters)}>{t("重新配置")}</button>}
          </div>
        </article>;
      })}
    </div>
    <footer>
      <span role="status">{matched.length ? (offset + 1) + "–" + Math.min(offset + pageSize, matched.length) + " / " + matched.length : "0"}</span>
      <button type="button" className="text-button" disabled={!current} onClick={() => setPage(current - 1)}>{t("上一页")}</button>
      <button type="button" className="text-button" disabled={current >= last} onClick={() => setPage(current + 1)}>{t("下一页")}</button>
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
