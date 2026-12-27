// WorkspaceView is already route-split. A nested lazy boundary delayed the
// very first history request until a second client chunk had mounted.
import Desk from "./ProjectDesk.jsx";
import { stageLabels } from "../../shared/workflow-steps.mjs";
import { jobHoldsWorkspace, terminalJobStates } from "../../shared/task-states.mjs";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  IconAlertTriangle,
  IconArchive,
  IconBoxModel2,
  IconCheck,
  IconChevronRight,
  IconFile,
  IconHistory,
  IconMovie,
  IconPlayerPlay,
  IconRefresh,
  IconRestore,
  IconServer,
  IconUpload,
  IconX,
} from "@tabler/icons-react";
import { runtimeApi } from "../runtime/api.js";
import { useI18n } from "../i18n.jsx";
import { LoadingProgress } from "./ProgressFeedback.jsx";
import { OutputGallery } from "./OutputGallery.jsx";
import { DeliveryFormat } from "./DeliveryFormat.jsx";
import { useDialogFocus } from "./Overlays.jsx";
import { useWorkspaceRead } from "../runtime/useWorkspaceRead.js";
import { matchingArchives, videoSelectionIssue } from "../domain/desk-review.js";
import { isReadyFaceModel } from "../domain/training-context.js";

function formatBytes(bytes = 0) {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  const index = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  const value = bytes / (1024 ** index);
  return `${value >= 100 || index === 0 ? value.toFixed(0) : value.toFixed(1)} ${units[index]}`;
}

function formatDuration(seconds) {
  if (!Number.isFinite(seconds)) return "—";
  const rounded = Math.round(seconds);
  const hours = Math.floor(rounded / 3600);
  const minutes = Math.floor((rounded % 3600) / 60);
  const remaining = rounded % 60;
  return [hours, minutes, remaining]
    .map((value, index) => index === 0 ? String(value) : String(value).padStart(2, "0"))
    .join(":");
}

function MaterialSteps({ side, material, frames, faces, role, busy, onOpenCommand, onOpenDataset, onOpenRoles }) {
  const { t, language } = useI18n();
  const hasFrames = frames > 0;
  const hasFaces = faces > 0;
  if (!material && !hasFrames && !hasFaces && !role) return null;
  const name = side.toUpperCase();
  const count = value => Number.isFinite(value) ? value.toLocaleString(language === "zh" ? "zh-CN" : "en-US") : "—";
  const steps = [
    { label: t("视频帧"), value: count(frames), action: t("配置提帧"),
      disabled: !material || busy, next: !hasFrames && !hasFaces,
      open: () => onOpenCommand(`${side}.extract_frames`) },
    { label: t("对齐人脸"), value: count(faces), action: t(hasFaces ? "查看人脸" : "配置切脸"),
      disabled: !hasFaces && (!hasFrames || busy), next: hasFrames && !hasFaces,
      open: () => hasFaces ? onOpenDataset(side) : onOpenCommand(`${side}.extract_faces`) },
    { label: t("人物"), value: role?.name || "—",
      state: role ? t(role.current ? "已复核" : "待复核") : null,
      action: t("选择 {side} 人物", { side: name }), disabled: !hasFaces, next: hasFaces && !role?.current,
      open: () => onOpenRoles(side) },
  ];
  return <div className="material-steps" role="group" aria-label={t("{side} 素材处理", { side: name })}>
    {steps.map(step => <button type="button" key={step.label} disabled={step.disabled} onClick={step.open}
      className={step.next && !step.disabled ? "is-next" : undefined}>
      <span>{step.label}</span>
      <strong title={String(step.value)}>{step.value}</strong>
      {step.state && <small className={role.current ? "is-current" : "is-stale"}>{step.state}</small>}
      <span>{step.action}<IconChevronRight size={14} aria-hidden="true" /></span>
    </button>)}
  </div>;
}

function MaterialSlot({
  side,
  material,
  frames,
  faces,
  role,
  onOpenCommand,
  onOpenDataset,
  onOpenRoles,
  busy,
  uploading,
  historyBusy,
  progress,
  archiveCount,
  archivesLoading,
  archivesError,
  onImport,
  onOpenHistory,
}) {
  const { language, t } = useI18n();
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);
  const [selectionError, setSelectionError] = useState(null);
  const [previewFailed, setPreviewFailed] = useState(null);
  const choose = files => {
    if (busy) return;
    const issue = videoSelectionIssue(files);
    setSelectionError(issue);
    if (!issue) onImport(side, files[0], Boolean(material));
  };
  const label = side === "src" ? t("SRC 源视频") : t("DST 目标视频");
  const materialVersion = encodeURIComponent(material?.revision ?? `${material?.modifiedAt ?? ""}:${material?.bytes ?? 0}`);
  return (
    <section className={dragging ? "material-slot is-dragging" : "material-slot"}
      aria-label={label}
      onDragOver={event => {
        event.preventDefault();
        if (event.dataTransfer.types.includes("Files")) {
          event.dataTransfer.dropEffect = busy ? "none" : "copy";
          setDragging(!busy);
        }
      }}
      onDragLeave={event => { if (!event.currentTarget.contains(event.relatedTarget)) setDragging(false); }}
      onDrop={event => {
        event.preventDefault();
        setDragging(false);
        if (event.dataTransfer.files.length) choose(event.dataTransfer.files);
      }}>
      <input
        ref={inputRef}
        className="visually-hidden"
        type="file"
        tabIndex={-1}
        disabled={busy}
        aria-label={t("选择 {side} 视频文件", { side: side.toUpperCase() })}
        accept=".mp4,.mov,.avi,.mkv,.m4v,.webm"
        onChange={(event) => {
          if (event.target.files?.length) choose(event.target.files);
          event.target.value = "";
        }}
      />
      <div className="material-slot-heading">
        <div>
          <span className="workspace-section-icon"><IconMovie size={18} /></span>
          <h3>{label}</h3>
        </div>
        <span className={`readiness-dot ${material ? "is-ready" : "is-missing"}`}>
          {material ? t("已导入") : t(frames > 0 || faces > 0 ? "无原视频" : "缺少素材")}
        </span>
      </div>
      {material ? (
        <div className="material-overview">
          {previewFailed === materialVersion ? <div className="material-preview-error" role="status">
            {t("浏览器无法播放此素材。可重试预览或检查本地文件。")}
            <button type="button" className="text-button" onClick={() => setPreviewFailed(null)}>{t("重试预览")}</button>
          </div> : <video
            key={materialVersion}
            className="material-preview"
            controls
            muted
            playsInline
            preload="metadata"
            poster={faces > 0 ? `/api/assets/${side}/poster?v=${materialVersion}` : undefined}
            src={`/api/workspace/materials/${side}?v=${materialVersion}`}
            aria-label={t("{side} 素材预览", { side: side.toUpperCase() })}
            onError={() => setPreviewFailed(materialVersion)}
          />}
          <div className="material-details">
            <strong title={material.name}>{material.name}</strong>
            <dl>
              <div><dt>{t("时长")}</dt><dd>{formatDuration(material.durationSeconds)}</dd></div>
              <div><dt>{t("分辨率")}</dt><dd>{material.width ? `${material.width} × ${material.height}` : "—"}</dd></div>
              <div><dt>{t("大小")}</dt><dd>{formatBytes(material.bytes)}</dd></div>
              <div><dt>{t("修改时间")}</dt><dd>{new Date(material.modifiedAt).toLocaleString(language === "zh" ? "zh-CN" : "en-US")}</dd></div>
            </dl>
          </div>
        </div>
      ) : (
        <button type="button" className="material-empty" disabled={busy} onClick={() => inputRef.current?.click()}>
          <strong><IconUpload size={18} />{t("导入 {side} 视频", { side: side.toUpperCase() })}</strong>
          <span>{t(side === "src" ? "选择提供人脸的视频" : "选择需要替换人物的视频")}</span>
          <small>{t("也可拖入单个视频，确认后导入 {side}。", { side: side.toUpperCase() })}</small>
        </button>
      )}
      {selectionError && <p role="alert" className="material-selection-error">{t(selectionError)}</p>}
      <div className="material-slot-actions">
        {material && <button
          className="button secondary material-import"
          type="button"
          onClick={() => inputRef.current?.click()}
          disabled={busy}
        >
          <IconUpload size={15} />{uploading ? t("正在导入…") : t("更换")}
        </button>}
        <button
          className="button secondary material-history-trigger"
          type="button"
          aria-haspopup="dialog"
          aria-busy={archivesLoading}
          onClick={() => onOpenHistory(side)}
          disabled={historyBusy}
        >
          <IconHistory size={15} />
          {archivesLoading ? t("恢复历史读取中…") : archivesError ? t("恢复历史读取失败")
            : archiveCount == null ? t("查看恢复历史") : t("恢复历史（{count}）", { count: archiveCount })}
        </button>
      </div>
      {material && !busy && <p className="drop-hint">{t("也可拖入单个视频，确认后导入 {side}。", { side: side.toUpperCase() })}</p>}
      <MaterialSteps {...{ side, material, frames, faces, role, busy, onOpenCommand, onOpenDataset, onOpenRoles }} />
      {uploading ? (
        <LoadingProgress
          compact
          className="material-upload-progress"
          label={t("正在上传 {side} 视频", { side: side.toUpperCase() })}
          detail={progress?.percent >= 100 ? t("上传完成，正在校验并登记素材") : t("按文件真实传输量计算")}
          value={progress?.percent < 100 ? progress?.percent : undefined}
          current={progress?.loaded}
          total={progress?.total}
          operationKey={`material-upload:${side}`}
        />
      ) : null}
    </section>
  );
}

function archiveFormat(archive) {
  const extension = String(archive?.originalName ?? "").split(".").pop();
  return extension && extension !== archive?.originalName ? extension.toUpperCase() : "—";
}

function MaterialHistoryDrawer({ side, archives, loading, error, restoring, restoreDisabled, active, onClose, onRestore, onRetry }) {
  const { language, t } = useI18n();
  const { dialogRef, initialFocusRef } = useDialogFocus(active, () => { if (!restoring) onClose(); });
  const [query, setQuery] = useState("");
  const matches = matchingArchives(archives, query);

  return (
    <div
      className="material-history-backdrop"
      inert={!active}
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !restoring) onClose();
      }}
    >
      <aside
        className="material-history-drawer"
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="material-history-title"
      >
        <header>
          <div>
            <span>{side.toUpperCase()}</span>
            <h3 id="material-history-title">{t("素材恢复历史")}</h3>
          </div>
          <button
            ref={initialFocusRef}
            className="icon-button quiet"
            type="button"
            aria-label={t("关闭恢复历史")}
            onClick={onClose}
            disabled={restoring}
          >
            <IconX size={17} />
          </button>
        </header>
        <div className="history-search">
          <p>{t("恢复归档前，当前素材会自动移入恢复历史，可继续撤回。")}</p>
          {archives?.length > 0 && <label>
            <input type="search" value={query} placeholder={t("搜索文件名、日期或归档编号")}
              aria-label={t("搜索恢复历史")} onChange={event => setQuery(event.target.value)}/>
            <span>{matches.length} / {archives.length}</span>
          </label>}
          {error && <div className="workspace-read-error" role="alert">
            <strong>{t("恢复历史读取失败")}</strong><p>{t(error.message)}</p>
            {archives?.length > 0 && <p>{t("当前显示上次结果。")}</p>}
            <button type="button" className="button secondary" onClick={async () => { if (await onRetry()) initialFocusRef.current?.focus(); }} disabled={loading}>{t("重新读取")}</button>
          </div>}
        </div>
        {loading && !archives?.length ? (
          <div className="material-history-state" role="status">{t("正在读取恢复历史…")}</div>
        ) : archives?.length ? (
          <div className="material-history-list">
            {!matches.length && <div className="material-history-state">{t("未找到匹配的归档。")}</div>}
            {matches.map((archive) => {
              if (archive.invalid) return <article key={archive.token}>
                <IconAlertTriangle size={17}/><div><strong>{t("归档异常，已暂停恢复")}</strong><small>{archive.token}</small></div>
              </article>;
              const busy = restoring === archive.token;
              return (
                <article key={archive.token}>
                  <span className="material-history-icon"><IconMovie size={17} /></span>
                  <div>
                    <strong>{new Date(archive.archivedAt).toLocaleString(language === "zh" ? "zh-CN" : "en-US")}</strong>
                    <small title={archive.originalName}>{archive.originalName}</small>
                    <small>{archiveFormat(archive)} · {formatBytes(archive.bytes)}</small>
                    <small>{archive.sha256 ? "SHA-256 · "+archive.sha256.slice(0,16) : t("旧版无内容摘要，请人工核对。")}</small>
                  </div>
                  <button
                    className="button secondary"
                    type="button"
                    onClick={() => onRestore(archive)}
                    disabled={restoreDisabled || Boolean(restoring || error || loading)}
                  >
                    <IconRestore size={15} />{busy ? t("恢复中…") : t("恢复")}
                  </button>
                </article>
              );
            })}
          </div>
        ) : (
          !error && <div className="material-history-state">{t("还没有可恢复的素材历史")}</div>
        )}
        {restoring ? (
          <LoadingProgress
            inline
            compact
            label={t("正在恢复素材…")}
            detail={t("当前素材会先创建可撤回归档")}
          />
        ) : null}
      </aside>
    </div>
  );
}

function ModelBackupDrawer({ model, backups, loading, error, restoreDisabled, active, onClose, onRestore, onRetry }) {
  const { language, t } = useI18n();
  const { dialogRef, initialFocusRef } = useDialogFocus(active, onClose);
  return <div className="material-history-backdrop" inert={!active} onMouseDown={event => {
    if (event.target === event.currentTarget) onClose();
  }}><aside className="material-history-drawer" ref={dialogRef} role="dialog" aria-modal="true" aria-labelledby="model-backup-title">
    <header><div><span>{model.type === "TAE" ? "TAEQI2.1" : "ME"}</span><h3 id="model-backup-title">{t("模型恢复点 · {name}", { name: model.name })}</h3></div>
      <button ref={initialFocusRef} className="icon-button quiet" type="button" aria-label={t("关闭恢复历史")} onClick={onClose}><IconX size={17} /></button></header>
    <p>{t("默认保留最近三代自动恢复点。手动备份单独保留。请在训练停止后恢复，原件可核验时创建手动备份，损坏时隔离待查。")}</p>
    {error ? <div className="material-history-state workspace-read-error" role="alert"><p>{t(error.message)}</p>
      <button className="button secondary" type="button" onClick={onRetry} disabled={loading}>{t("重新读取")}</button></div>
      : loading ? <div className="material-history-state" role="status">{t("正在读取恢复点…")}</div>
        : backups?.length ? <div className="material-history-list">{backups.map(backup => <article key={backup.id}>
          <span className="material-history-icon"><IconBoxModel2 size={17} /></span><div>
            <strong>{t("迭代 {count}", { count: backup.iteration })}</strong>
            {backup.evaluationSnapshotId && <small className="model-backup-time">
              {t("评测留存")} · <code>{backup.evaluationSnapshotId}</code></small>}
            <small className="model-backup-time">{backup.kind === "automatic" ? t("自动备份") : backup.kind === "legacy" ? t("旧版备份") : t("手动备份")}
              <time dateTime={backup.createdAt}>{new Date(backup.createdAt).toLocaleString(language === "zh" ? "zh-CN" : "en-US")}</time>
            </small>
          </div><button className="button secondary" type="button" disabled={restoreDisabled} onClick={() => onRestore(backup)}>
            <IconRestore size={15}/>{t("恢复")}</button></article>)}</div>
          : <div className="material-history-state">{t("还没有经过校验的模型恢复点")}</div>}
  </aside></div>;
}

function ImportPreview({ file }) {
  const { t } = useI18n();
  const [url, setUrl] = useState(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const localUrl = URL.createObjectURL(file);
    setUrl(localUrl);
    return () => URL.revokeObjectURL(localUrl);
  }, [file]);
  return failed ? <p>{t("浏览器无法预览此视频，导入时仍会检查文件。")}</p>
    : <video className="import-preview" aria-label={t("待导入视频预览")} controls muted playsInline
        preload="metadata" src={url ?? undefined} onError={() => setFailed(true)}/>;
}

function WorkspaceActionDialog({ action, busy, error, onClose, onConfirm, onRefresh, progress }) {
  const { language, t } = useI18n();
  const { dialogRef, initialFocusRef } = useDialogFocus(Boolean(action), () => { if (!busy) onClose(); });
  if (!action) return null;
  const title = action.kind === "import" ? (action.replacing ? t("更换视频素材") : t("导入视频素材"))
    : action.kind === "restore" ? t("恢复视频素材")
      : action.kind === "recover-save" ? t("继续模型保存")
      : action.kind === "restore-model" ? t("恢复模型") : t("归档已结束任务");
  const uncertain = error && (!error.status || error.status >= 500 || error.status === 408 || error.status < 400);
  return <div className="modal-backdrop workspace-action-backdrop"><section className="modal-card workspace-action-dialog" role="dialog" aria-modal="true" aria-labelledby="workspace-action-title" ref={dialogRef}>
    <header><h2 id="workspace-action-title">{title}</h2></header>
    <div className="workspace-action-body">
      {action.kind === "archive" ? <>
        <p>{t("把 {count} 个已结束任务的日志移入归档？素材、模型和成片会保留。",{count:action.preview.jobIds.length})}</p>
        {action.preview.retained > 0 && <p>{t("另有 {count} 个任务保留在列表中，流程占用或回执待核对的任务不会归档。",{count:action.preview.retained})}</p>}
        <details><summary>{t("查看本次归档的任务编号")}</summary>
          <div style={{maxHeight:"25vh",overflow:"auto"}}>{action.preview.jobIds.map(id => <div key={id}>{id}</div>)}</div>
        </details>
      </>
        : action.kind === "recover-save" ? <><strong>{action.name}</strong>
          <p>{t("请先停止模型任务。将核对权重和记录，匹配后完成上次保存。发现冲突会保留现场。")}</p>
          <small>SHA-256 · {action.journal.slice(0,16)}</small></>
        : action.kind === "restore-model" ? <><strong>{action.model}</strong>
          <p>{t("将模型恢复到迭代 {count}？可核验的原件先另存手动备份，损坏的原件会隔离待查。", { count:action.backup.iteration })}</p>
          {action.backup.evaluationSnapshotId && <small>{t("评测留存")} · {action.backup.evaluationSnapshotId}</small>}
          <small>{action.backup.kind === "automatic" ? t("自动备份") : action.backup.kind === "legacy" ? t("旧版备份") : t("手动备份")} · {action.backup.id}</small></> : <>
        <strong>{action.side === "src" ? t("SRC 源视频") : t("DST 目标视频")}</strong>
        <p className="workspace-action-filename">{action.file?.name ?? action.archive?.originalName}</p>
        {action.archive && <small>{action.archive.token} · {action.archive.sha256 ? "SHA-256 · "+action.archive.sha256.slice(0,16) : t("旧版无内容摘要，请人工核对。")}</small>}
        <small>{formatBytes(action.file?.size ?? action.archive?.bytes)}{action.archive?.archivedAt ? ` · ${new Date(action.archive.archivedAt).toLocaleString(language === "zh" ? "zh-CN" : "en-US")}` : ""}</small>
        {action.file && !busy && <ImportPreview file={action.file}/>}
        {action.impact && <div className="material-impact">
          {action.impact.name && <strong>{t("当前视频")} · {action.impact.name} · {formatBytes(action.impact.bytes)}</strong>}
          <span>{t("已有 {frames} 帧 · {faces} 张对齐人脸", action.impact)}</span>
        </div>}
        <p>{action.kind === "import" && !action.replacing
          ? t("视频将导入当前项目。导入后请继续提帧、切脸和人物复核。")
          : t("当前视频会先移入可恢复历史。已有视频帧、人脸、模型和成片不会自动更新，请按流程重新处理。")}</p>
      </>}
      {error ? <div className="workspace-read-error" role="alert"><p>{t(error.message)}</p>{uncertain ? <p>{t("操作结果尚未确认。先刷新工作区和恢复历史，再决定下一步。")}</p> : null}</div> : null}
      {busy && progress ? <LoadingProgress inline compact label={progress.percent >= 100
        ? t("上传完成，正在校验并登记素材") : t("正在上传 {side} 视频", { side: action.side.toUpperCase() })}
        value={progress.percent < 100 ? progress.percent : undefined} current={progress.loaded} total={progress.total}/>
        : busy ? <LoadingProgress inline compact label={t("正在处理，请稍候…")} rememberDuration={false}/> : null}
    </div>
    <footer><button ref={initialFocusRef} type="button" className="button secondary" disabled={busy} onClick={onClose}>{t("取消")}</button>
      <button type="button" className="button primary" disabled={busy} onClick={uncertain ? onRefresh : onConfirm}>{uncertain ? t("刷新并核对结果") : busy ? t("处理中…") : t("确认操作")}</button></footer>
  </section></div>;
}

const statusText = { current: "最新", unknown: "来源未知", stale: "需复查", incomplete: "不完整", empty: "未生成" };
function ProjectDesk({ data, deskRequest, onDeskHandled, blockedReason, ...props }) {
  const { t } = useI18n();
  const [tab, setTab] = useState("");
  const [focus, setFocus] = useState(null);
  const desk = useRef(null);
  useEffect(() => {
    if (deskRequest?.root !== data.root || !deskRequest) return;
    setFocus(deskRequest);
    setTab(deskRequest.cleaning || deskRequest.workflow ? "项目流程" : deskRequest.receiptIds || deskRequest.pending ? "空间与恢复" : "成片对比与检查");
    onDeskHandled(null);
    desk.current?.scrollIntoView({ block:"start" });
  }, [deskRequest, data.root, onDeskHandled]);
  return <div className="project-desk" ref={desk}>
    <div className="desk-line">
      {data.lineage ? Object.entries(data.lineage).map(([key, row]) => {
        if (row.status === "empty" && key.startsWith("encoded-")) return null;
        return <span key={key} data-state={row.status} title={row.changed ? t("{stage}已变动", { stage:t(stageLabels[row.changed] || row.changed) }) : ""}>
          {t(stageLabels[key] || key.slice(8).toUpperCase())} · {t(statusText[row.status])}</span>;
      }) : <span>{t("暂时无法读取来源记录")}</span>}
    </div>
    <div className="desk-line">
      {["项目流程","空间与恢复","成片对比与检查"].map(name => <button key={name} type="button" aria-expanded={tab === name}
        onClick={() => { setFocus(null); setTab(tab === name ? "" : name); }}>{t(name)}</button>)}
      <small aria-live="polite">
        {tab && blockedReason ? blockedReason : t("来源按文件信息判断，正式编码会重新校验。")}
      </small>
    </div>
    {tab && <Desk key={data.root + tab + (focus?.nonce ?? "")} {...props} data={data} tab={tab}
      copyFocus={focus?.copy} onOpenCopy={(projectId,id)=>{
        if (projectId!==data.projectId) return;
        setFocus({copy:{projectId,id}}); setTab("成片对比与检查"); desk.current?.scrollIntoView({block:"start"});
      }} flowId={focus?.flowId} onOpenFlow={flowId=>{
        setFocus({flowId}); setTab("项目流程"); desk.current?.scrollIntoView({block:"start"});
      }} cleaningFocus={focus?.cleaning} deliveryId={focus?.id} receiptIds={focus?.receiptIds} />}
  </div>;
}

function ReadinessItem({ label, value, ready, optional }) {
  return (
    <div className={`readiness-item ${ready ? "is-ready" : optional ? "is-optional" : "is-missing"}`}>
      <span>{ready ? <IconCheck size={15} /> : optional ? <span aria-hidden="true">○</span> : <IconAlertTriangle size={15} />}</span>
      <div>
        <strong>{label}</strong>
        <small>{value}</small>
      </div>
    </div>
  );
}

export function WorkspaceView({ serviceOnline, onError, onNotice, onArchived, jobs, onOpenJob, onOpenRoles, selectedModel, onSelectModel,
  workspace, loading, workspaceError, refresh, exportJob,
  onOpenCommand, onOpenDataset, onOpenOutputs, onRecoveryTool, guide, deliveryFormat,
  recoveryRequest, onRecoveryHandled, reportPending, deskRequest, onDeskHandled }) {
  const { language, t } = useI18n();
  const srcHistory = useWorkspaceRead(() => runtimeApi.materialArchives("src"));
  const dstHistory = useWorkspaceRead(() => runtimeApi.materialArchives("dst"));
  const histories = { src: srcHistory, dst: dstHistory };
  const [importing, setImporting] = useState(null);
  const [importProgress, setImportProgress] = useState(null);
  const [archiving, setArchiving] = useState(false);
  const [historySide, setHistorySide] = useState(null);
  const [restoringArchive, setRestoringArchive] = useState(null);
  const [backupModel, setBackupModel] = useState(null);
  const [backupInventory, setBackupInventory] = useState(null);
  const [backupLoading, setBackupLoading] = useState(false);
  const [backupError, setBackupError] = useState(null);
  const backupRequestId = useRef(0);
  const [action, setAction] = useState(null);
  const [actionError, setActionError] = useState(null);
  const [actionBusy, setActionBusy] = useState(false);
  const mutationRef = useRef(false);
  const closeHistory = useCallback(() => setHistorySide(null), []);
  const closeAction = () => { if (!mutationRef.current) { setAction(null); setActionError(null); } };
  const activeJobCount = (jobs ?? []).filter(jobHoldsWorkspace).length;
  const isSelectedModel = model => selectedModel?.name === model.name && selectedModel?.type === model.type;
  const completedJobCount = (jobs ?? []).filter(job => !job.exitUnconfirmed && terminalJobStates.has(job.state)).length;
  const receiptKey = "dfl.material." + workspace?.projectId;
  const [pendingVideo,setPendingVideo] = useState(null);
  useEffect(() => {
    try { setPendingVideo(sessionStorage.getItem(receiptKey)); } catch { /* keep the in-memory ID */ }
  },[receiptKey]);
  const rememberVideo = id => {
    setPendingVideo(id);
    try {
      if (id) sessionStorage.setItem(receiptKey,id);
      else sessionStorage.removeItem(receiptKey);
    } catch { /* keep the in-memory ID */ }
  };
  const materialBusy = actionBusy || activeJobCount > 0 || loading || Boolean(workspaceError) || !!pendingVideo;
  // Opening a workflow scrolls past the workspace header. Keep the reason
  // for read-only actions visible beside the desk tabs as well.
  const blockedReason = !serviceOnline ? t("本地服务离线")
    : workspaceError ? t("工作区刷新失败，当前显示上次读取的内容。")
    : pendingVideo ? t("视频操作结果待核对")
    : activeJobCount > 0 ? t("任务仍占用工作区，暂不可写入。")
    : loading ? t("正在扫描工作区，暂不可写入。") : null;

  const readModelBackups = useCallback(async model => {
    const requestId = ++backupRequestId.current;
    setBackupLoading(true);
    setBackupError(null);
    try {
      const result = await runtimeApi.modelBackups(model.name, { family: model.type });
      if (requestId === backupRequestId.current) setBackupInventory(result.backups);
    } catch (error) {
      if (requestId === backupRequestId.current) setBackupError(error);
    } finally {
      if (requestId === backupRequestId.current) setBackupLoading(false);
    }
  }, []);
  const openModelBackups = useCallback(model => {
    setBackupModel(model);
    setBackupInventory(null);
    void readModelBackups(model);
  }, [readModelBackups]);
  const modelsRef = useRef(null);
  useEffect(() => {
    if (!serviceOnline || !recoveryRequest || workspace?.root !== recoveryRequest.root) return;
    const matches = workspace.models.filter(model => model.restorePending
      && (!recoveryRequest.family || model.type === recoveryRequest.family)
      && (!recoveryRequest.name || model.name === recoveryRequest.name));
    onRecoveryHandled(null);
    if (!recoveryRequest.pendingSave && matches.length === 1) openModelBackups(matches[0]);
    else modelsRef.current?.focus();
  }, [serviceOnline, recoveryRequest, workspace, onRecoveryHandled, openModelBackups]);
  const closeModelBackups = () => { backupRequestId.current += 1; setBackupModel(null); };

  const refreshEverything = useCallback(async () => {
    return Promise.all([refresh(), srcHistory.refresh(), dstHistory.refresh()]);
  }, [refresh, srcHistory.refresh, dstHistory.refresh]);

  useEffect(() => {
    if (serviceOnline) void refreshEverything();
  }, [refreshEverything, serviceOnline]);

  // While a request is in flight, navigation inside the app may continue but
  // unloading the document would interrupt upload and discard its response.
  useEffect(() => {
    if (!actionBusy) return undefined;
    const preventUnload = event => { event.preventDefault(); event.returnValue = ""; };
    window.addEventListener("beforeunload", preventUnload);
    return () => window.removeEventListener("beforeunload", preventUnload);
  }, [actionBusy]);

  const prepareAction = next => {
    if (mutationRef.current) return;
    setActionError(null);
    const current = next.side && workspace.materials[next.side];
    setAction(next.side ? { ...next, expected:current?.revision ?? "empty", impact: {
      name: current?.name, bytes: current?.bytes,
      frames: workspace.datasets[next.side + "Frames"]?.count ?? "—",
      faces: workspace.datasets[next.side + "Faces"]?.count ?? "—",
    } } : next);
  };
  const handleImport = (side, file, replacing) => {
    if (materialBusy) return;
    prepareAction({ kind:"import", side, file, replacing });
  };
  const handleRestoreArchive = archive => {
    if (!historySide || materialBusy) return;
    prepareAction({ kind:"restore", side:historySide, archive });
  };
  const handleArchive = async () => {
    if (!completedJobCount || mutationRef.current) return;
    mutationRef.current = true;
    setActionBusy(true);
    try {
      const preview = await runtimeApi.previewJobArchive();
      if (preview.jobIds.length) setAction({ kind:"archive", preview });
      else onNotice(t("当前没有可归档任务，请核对流程和提交回执"));
      setActionError(null);
    } catch (error) {
      onError(error);
    } finally {
      mutationRef.current = false;
      setActionBusy(false);
    }
  };
  const handleConfirm = async () => {
    if (!action || mutationRef.current) return;
    if ((action.side || action.kind === "recover-save") && materialBusy) {
      setActionError({ message: "工作区状态已变化，请关闭后重新核对。", status: 409 });
      return;
    }
    mutationRef.current = true;
    setActionBusy(true);
    setActionError(null);
    const confirmation = action.side && {requestId:crypto.randomUUID(),expected:action.expected,
      archiveRevision:action.archive?.revision};
    try {
      if (confirmation) rememberVideo(confirmation.requestId);
      if (action.kind === "import") {
        setImporting(action.side);
        setImportProgress({ loaded:0, total:action.file.size, percent:0 });
        const receipt = await runtimeApi.importVideo(action.side, action.file, {
          ...confirmation,
          replace:action.replacing,
          onProgress:setImportProgress,
        });
        confirmVideo(receipt,confirmation.requestId);
      } else if (action.kind === "restore") {
        setRestoringArchive(action.archive.token);
        const receipt = await runtimeApi.restoreMaterialArchive(action.side, action.archive.token, confirmation);
        confirmVideo(receipt,confirmation.requestId);
        setHistorySide(null);
      } else if (action.kind === "recover-save") {
        const result = await runtimeApi.recoverModelSave(action.name, action.journal);
        onNotice?.(t("已完成保存，第 {count} 步。", { count:result.recoveredIteration }));
      } else if (action.kind === "restore-model") {
        const receipt = await runtimeApi.restoreModelBackup(action.model, action.backup.id, { family: action.family });
        const message = receipt?.rollbackId ? "模型已恢复到迭代 {count}，恢复前的版本已另存。"
          : receipt?.quarantinedPrimary ? "模型已恢复到迭代 {count}。原件已隔离，需人工核对，无法直接撤销。"
          : "模型已恢复到迭代 {count}。未确认原件是否可恢复，请检查恢复记录。";
        onNotice?.(t(message, { count:action.backup.iteration }));
        closeModelBackups();
      } else {
        setArchiving(true);
        const result = await runtimeApi.archiveCompletedJobs(action.preview);
        onArchived(result);
      }
      // Reads have their own errors. A committed write remains a success even
      // when its refreshed inventory is temporarily unavailable.
      await refreshEverything();
      setAction(null);
    } catch (error) {
      if (confirmation && error.status >= 400 && error.status < 500 && error.status !== 408)
        rememberVideo(null);
      setActionError(error);
    } finally {
      mutationRef.current = false;
      setActionBusy(false);
      setImporting(null);
      setImportProgress(null);
      setRestoringArchive(null);
      setArchiving(false);
    }
  };
  const confirmVideo = (receipt,id) => {
    if (receipt?.requestId !== id || receipt.status !== "committed" || receipt.projectId !== workspace.projectId)
      throw new Error("视频操作结果待核对");
    rememberVideo(null);
    onNotice?.(t("视频操作已提交") + " · " + receipt.name + (receipt.undoToken ? " · " + t("恢复历史") + " " + receipt.undoToken : ""));
  };
  const checkUncertainResult = async () => {
    if (pendingVideo) {
      if (mutationRef.current) return;
      mutationRef.current = true;
      setActionBusy(true);
      try {
        const receipt = await runtimeApi.materialReceipt(pendingVideo);
        await refreshEverything();
        if (receipt.requestId === pendingVideo && ["pending","rolled-back"].includes(receipt.status)) {
          rememberVideo(null);
          onNotice?.(t(receipt.status==="pending" ? "请在空间与恢复按原编号核对。" : "已恢复操作前的状态。"));
        } else if (receipt.requestId === pendingVideo && receipt.status === "unknown") {
          rememberVideo(null);
          onNotice?.(t("未查到提交记录，请核对当前视频和恢复历史后再选择。"));
        } else confirmVideo(receipt,pendingVideo);
        setHistorySide(null);
        setAction(null);
      } catch (error) {
        if (action) setActionError(error);
        else onError(error);
      } finally {
        mutationRef.current = false;
        setActionBusy(false);
      }
      return;
    }
    closeAction();
    await refreshEverything();
    // Refresh jobs too, in case archiving completed before its response was lost.
    if (action?.kind === "archive") onArchived({ archived:0, uncertain:true });
  };

  if (!serviceOnline) {
    return (
      <section className="workspace-manager workspace-offline">
        <IconAlertTriangle size={24} />
        <h2>{t("工作区服务离线")}</h2>
        <p>{t("启动本地 Runtime 后即可检查和导入素材。")}</p>
      </section>
    );
  }

  if (!workspace && workspaceError) {
    return <section className="workspace-manager workspace-read-error workspace-read-failed" role="alert">
      <IconAlertTriangle size={24}/><h2>{t("工作区读取失败")}</h2><p>{t(workspaceError.message)}</p>
      <p>{t("尚未读取到素材清单，不能据此判断素材是否存在。")}</p>
      <button type="button" className="button secondary" disabled={loading} onClick={() => void refreshEverything()}>{loading ? t("正在读取…") : t("重新读取")}</button>
    </section>;
  }

  if (!workspace) {
    return (
      <section className="workspace-manager workspace-loading">
        <LoadingProgress
          label={t("正在扫描工作区…")}
          detail={t("正在核对素材、数据集、模型与输出文件")}
        />
      </section>
    );
  }

  const data = workspace;
  const readiness = [
    {
      label: t("视频帧"),
      value: `SRC ${data.datasets.srcFrames?.count ?? 0} / DST ${data.datasets.dstFrames?.count ?? 0}`,
      ready: data.readiness.frames,
    },
    {
      label: t("aligned 人脸"),
      value: `SRC ${data.datasets.srcFaces?.count ?? 0} / DST ${data.datasets.dstFaces?.count ?? 0}`,
      ready: data.readiness.faces,
    },
    {
      label: t("XSeg 模型（可选）"),
      value: data.readiness.xseg ? t("已检测") : t("按遮罩需求配置"),
      ready: data.readiness.xseg,
      optional: true,
    },
    {
      label: t("ME / TAEQI2.1 模型"),
      value: data.models.filter((model) => ["ME", "TAE"].includes(model.type)).length
        ? `ME ${data.models.filter(model => model.type === "ME").length} · TAEQI2.1 ${data.models.filter(model => ["TAE"].includes(model.type)).length}`
        : t("未检测"),
      ready: data.readiness.me || data.readiness.tae,
    },
    {
      label: t("merged 序列"),
      value: `${data.datasets.merged?.count ?? 0} / ${data.datasets.mergedMask?.count ?? 0}`,
      ready: data.readiness.merged,
    },
  ];
  const storage = data.storage;
  const storageWarning = Boolean(
    storage?.error
    || storage?.ready === false
    || (Number.isFinite(storage?.freeBytes)
      && Number.isFinite(storage?.reserveBytes)
      && storage.freeBytes < storage.reserveBytes),
  );

  return (
    <section className="workspace-manager">
      <header className="workspace-manager-header">
        <h2>{t("工作区管理")}</h2>
        {(exportJob || data.videoDeliveryPending || data.outputs?.length > 0) && <button type="button" className="button secondary"
          onClick={onOpenOutputs}><IconMovie size={16} />
          {exportJob ? t("查看导出任务") : data.videoDeliveryPending ? t("检查未完成的导出") : t("查看项目成果")}<IconChevronRight size={14} />
        </button>}
        <button className="button secondary" type="button" onClick={() => void refreshEverything()} disabled={loading}>
          <IconRefresh size={15} />{loading ? t("扫描中") : t("刷新")}
        </button>
      </header>
      {guide}
      {data.pendingMaterials?.map(({side,requestId}) => <div key={side} className="workspace-read-error" role="alert">
        <span>{side.toUpperCase()} · {t("视频操作结果待核对")} · {requestId || t("记录异常")}</span>
        <p>{t("请在空间与恢复按原编号核对。")}</p>
        <code>.webui/material-intent-{side}.json</code>
      </div>)}
      {pendingVideo && !action && <div className="workspace-read-error" role="alert">
        <span>{t("视频操作结果待核对")} · {pendingVideo}</span>
        <button type="button" className="button secondary" disabled={actionBusy}
          onClick={checkUncertainResult}>{t("刷新并核对结果")}</button>
      </div>}
      {workspaceError ? <div className="workspace-read-error" role="alert"><strong>{t("工作区刷新失败，当前显示上次读取的内容。")}</strong><p>{t(workspaceError.message)}</p></div> : null}
      {activeJobCount > 0 ? <p className="workspace-mutation-hint">{t("任务运行期间暂不可更换或恢复视频，等待任务结束后即可操作。")}</p> : null}
      {loading && !importing ? (
        <LoadingProgress
          compact
          className="workspace-refresh-progress"
          label={t("正在刷新工作区清单…")}
          detail={t("现有内容保持可见")}
          operationKey="workspace-refresh"
        />
      ) : null}

      <div className={`workspace-storage-strip${storageWarning ? " is-warning" : ""}`}>
        <IconServer size={17} />
        <strong>{t("磁盘可用空间")}</strong>
        {!storage || storage.error ? (
          <span>{t("磁盘信息暂不可用")}</span>
        ) : (
          <>
            <b>{formatBytes(storage?.freeBytes)}</b>
            <span>{t("安全余量 {reserve} · 可用于任务 {usable}", {
              reserve: formatBytes(storage?.reserveBytes),
              usable: formatBytes(storage?.usableBytes),
            })}</span>
          </>
        )}
        {storageWarning && !storage?.error ? <em>{t("可用空间低于安全余量")}</em> : null}
      </div>

      <ProjectDesk {...{ data, jobs, onOpenDataset, onOpenJob, onError, refresh, onRecoveryTool, onOpenRoles, reportPending, deskRequest, onDeskHandled }}
        writeBlocked={!serviceOnline || materialBusy} blockedReason={blockedReason} exportJob={exportJob} deliveryFormat={deliveryFormat}
        history={side => { setHistorySide(side); void histories[side].refresh(); }} />
      <div className="workspace-layout">
        <div className="workspace-primary">
          <div className="material-grid">
            {["src", "dst"].map(side => <MaterialSlot
              key={side}
              side={side}
              material={data.materials[side]}
              frames={data.datasets[`${side}Frames`]?.count}
              faces={data.datasets[`${side}Faces`]?.count}
              role={data.roles?.[side]}
              onOpenCommand={onOpenCommand}
              onOpenDataset={onOpenDataset}
              onOpenRoles={onOpenRoles}
              busy={materialBusy || data.pendingMaterials?.some(item => item.side === side)}
              historyBusy={actionBusy}
              uploading={importing === side}
              progress={importing === side ? importProgress : null}
              archiveCount={histories[side].data?.length}
              archivesLoading={histories[side].loading}
              archivesError={histories[side].error}
              onImport={handleImport}
              onOpenHistory={() => { setHistorySide(side); void histories[side].refresh(); }}
            />)}
          </div>

          <section className="readiness-section">
            <div className="workspace-section-heading">
              <h3>{t("流水线就绪度")}</h3>
              <small>{t("必需项 {ready} / {total} 就绪", { ready: readiness.filter((item) => !item.optional && item.ready).length, total: readiness.filter(item => !item.optional).length })}</small>
            </div>
            <div className="readiness-grid">
              {readiness.map((item) => <ReadinessItem key={item.label} {...item} />)}
            </div>
          </section>
        </div>

        <aside className="workspace-models" tabIndex={-1} ref={modelsRef}>
          <div className="workspace-section-heading">
            <h3>{t("模型")}</h3>
            <IconBoxModel2 size={17} />
          </div>
          {data.pendingSaves?.map(item => <div className="workspace-model" key={"pending:"+item.name}>
            <strong>{item.name}</strong>
            <p role="status">{t("保存未完成，模型暂不可用。")}</p>
            {item.journal ? <button type="button" className="button secondary" disabled={materialBusy}
              onClick={() => prepareAction({kind:"recover-save",...item})}>{t("继续模型保存")}</button>
              : <small>{t("保存记录不完整，请保留模型目录和临时文件。")}</small>}
          </div>)}
          {data.models.length ? data.models.map(model => (
            <div className={`workspace-model ${isSelectedModel(model) ? "is-primary" : ""}`} key={`${model.type}-${model.name}`}>
              <div>
                <span className={`model-type is-${model.type.toLowerCase()}`}>{model.type === "TAE" ? "TAEQI2.1" : model.type}</span>
                <strong title={model.name}>{model.name}</strong>
              </div>
              <dl>
                <div><dt>{t("文件")}</dt><dd>{model.fileCount}</dd></div>
                <div><dt>{t("大小")}</dt><dd>{formatBytes(model.bytes)}</dd></div>
                <div><dt>{t("更新")}</dt><dd>{new Date(model.modifiedAt).toLocaleString(language === "zh" ? "zh-CN" : "en-US")}</dd></div>
              </dl>
              {model.restorePending && <p role="status">{t("上次恢复未完成，请先在工作区重试恢复。")}</p>}
              {isReadyFaceModel(model) && onSelectModel && <button type="button" className="text-button" disabled={materialBusy}
                aria-pressed={isSelectedModel(model)} onClick={() => onSelectModel(model)}>{t(isSelectedModel(model) ? "正在使用" : "使用模型")}</button>}
              {["ME", "TAE"].includes(model.type) ? <button className="button secondary" type="button" onClick={() => openModelBackups(model)} disabled={actionBusy}>
                <IconHistory size={15}/>{t("查看模型恢复点")}</button> : null}
            </div>
          )) : !data.pendingSaves?.length && (
            <div className="workspace-list-empty">{t("尚未检测到模型")}</div>
          )}
        </aside>
      </div>

      <section className="workspace-outputs">
        <OutputGallery workspace={data} jobs={jobs} exportJob={exportJob} onError={onError} onNotice={onNotice} onOpenJob={onOpenJob}>
          {!exportJob && <div className="export-recommended">
            <DeliveryFormat value={deliveryFormat.value ?? "encode.mp4"} onChange={deliveryFormat.select}/>
            <button className="button secondary" onClick={()=>{
              deliveryFormat.select(deliveryFormat.value ?? "encode.mp4");
              onOpenOutputs();
            }}>{t("检查导出条件")}</button>
          </div>}
        </OutputGallery>
        <div className="workspace-archive-row">
          <p>{t("归档只移动已结束任务的日志目录，不会删除素材、模型或输出。")}</p>
          <button className="button secondary" type="button" onClick={handleArchive} disabled={actionBusy || !completedJobCount}>
            <IconArchive size={15} />{archiving ? t("归档中…") : t("归档已完成任务")}
          </button>
        </div>
        {archiving ? (
          <LoadingProgress compact label={t("正在归档已结束任务…")} detail={t("素材、模型与输出不会被删除")} operationKey="workspace-archive-jobs" />
        ) : null}
      </section>
      {historySide ? (
        <MaterialHistoryDrawer
          side={historySide}
          archives={histories[historySide].data}
          loading={histories[historySide].loading}
          error={histories[historySide].error}
          onRetry={() => histories[historySide].refresh()}
          active={!action}
          restoring={restoringArchive}
          restoreDisabled={materialBusy || data.pendingMaterials?.some(item => item.side === historySide)}
          onClose={closeHistory}
          onRestore={(archive) => void handleRestoreArchive(archive)}
        />
      ) : null}
      {backupModel ? <ModelBackupDrawer model={backupModel} backups={backupInventory} loading={backupLoading}
        error={backupError} restoreDisabled={!serviceOnline || materialBusy} active={!action}
        onClose={closeModelBackups} onRestore={backup => prepareAction({ kind:"restore-model", model:backupModel.name, family:backupModel.type, backup })}
        onRetry={() => void readModelBackups(backupModel)}/> : null}
      <WorkspaceActionDialog progress={importProgress} action={action} busy={actionBusy} error={actionError} onClose={closeAction} onConfirm={() => void handleConfirm()} onRefresh={() => void checkUncertainResult()}/>
    </section>
  );
}
