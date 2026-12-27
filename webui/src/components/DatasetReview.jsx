import { useEffect, useState } from "react";
import { runtimeApi } from "../runtime/api.js";
import { withRequestDeadline } from "../runtime/request-deadline.js";
import RestoreReview, { canRestore } from "./RestoreReview.jsx";
import { IconArrowLeft, IconArrowRight, IconAdjustmentsHorizontal } from "@tabler/icons-react";
import { useI18n } from "../i18n.jsx";
import { useDialogFocus } from "./Overlays.jsx";
import { PositionJump } from "./PositionJump.jsx";
import "./dataset-review.css";

export function DatasetReview({ item, current, total, disabled, onSeek, children }) {
  const { t } = useI18n();
  const previous = t("查看上一张人脸");
  const next = t("查看下一张人脸");
  return <div className="dataset-review">
    <div className="review-location">
      <button type="button" aria-label={previous} title={previous} disabled={disabled || !(current > 1)}
        onClick={() => onSeek(current - 1)}><IconArrowLeft size={16}/></button>
      <PositionJump current={current} total={total} disabled={disabled}
        label={t("图片序号")} submitLabel={t("跳转到图片")} onSeek={number => onSeek(number, true)}/>
      <button type="button" aria-label={next} title={next} disabled={disabled || !current || current >= total}
        onClick={() => onSeek(current + 1)}><IconArrowRight size={16}/></button>
    </div>
    <div className="review-name" aria-live="polite" aria-atomic="true">
      <strong title={item?.name}>{item?.name}</strong>
      {item?.token ? <span title={item.token}>{t("恢复编号")} · {item.token}</span>
        : item?.sourceFilename && <span title={item.sourceFilename}>{t("原帧")} · {item.sourceFilename}</span>}
    </div>
    <span className="review-key-hint">{t("聚焦缩略图后用方向键浏览")}</span>
    {children}
  </div>;
}

export function ViewerWidth({ width, onChange }) {
  const { t } = useI18n();
  return <details className="dataset-layout-controls">
    <summary><IconAdjustmentsHorizontal size={16}/>{t("调整查看面板")}</summary>
    <label>{t("查看面板宽度")}<input type="range" min="280" max="680" step="20" value={width}
      aria-label={t("查看面板宽度")} onChange={event => {
        const value = Number(event.target.value);
        onChange(value);
        try { localStorage.setItem("dfl.dataset-detail-width", String(value)); } catch { /* Session only. */ }
      }} /><output>{width} px</output></label>
  </details>;
}

export function FaceMoveDialog({ action, busy, onClose, onConfirm }) {
  const { t } = useI18n();
  const { dialogRef, initialFocusRef } = useDialogFocus(true, () => { if (!busy) onClose(); });
  const { item, side } = action;
  const restore = Boolean(item.token);
  const [preview,setPreview] = useState(null);
  const [error,setError] = useState("");
  const [confirmed,setConfirmed] = useState(false);
  useEffect(()=>{
    if (!item.token) return;
    const controller = new AbortController();
    void withRequestDeadline(signal => runtimeApi.previewAlignedRestore(side,item.token,item.name,
      {signal,revision:action.revisionHash}), {signal:controller.signal,timeoutMs:30_000})
      .then(value=>{ if (!controller.signal.aborted) setPreview(value); })
      .catch(reason=>{ if (!controller.signal.aborted) setError(reason.message); });
    return ()=>controller.abort();
  },[action]);
  const title = t(restore ? "恢复这张人脸？" : "隔离这张人脸？");
  return <div className="modal-backdrop"><section className="modal-card face-move-dialog"
    role="dialog" aria-modal="true" ref={dialogRef} aria-label={title}>
    <h2>{title}</h2>
    <div><img src={item.imageUrl} alt={item.name} />
      <div><strong>{side.toUpperCase()} · {item.name}</strong>
        {item.token && <small>{t("恢复编号")} · {item.token}</small>}
        <p>{restore ? t("恢复到原侧 aligned 目录。遇到同名文件会停止，不会覆盖。")
          : t("只将这张图片移到本侧恢复区。可随时恢复，原视频和视频帧保持不变。")}</p>
      </div>
    </div>
    {restore && (error ? <p role="alert">{t(error)}</p> : preview
      ? <RestoreReview preview={preview} confirmed={confirmed} onChange={setConfirmed}/>
      : <p role="status">{t("正在核对恢复目标…")}</p>)}
    <footer>
      <button type="button" ref={initialFocusRef} className="button secondary" disabled={busy} onClick={onClose}>{t("取消")}</button>
      <button type="button" className="button primary" disabled={busy || restore && !canRestore(preview,confirmed)}
        onClick={()=>onConfirm({previewRevision:preview?.previewRevision,confirmImport:confirmed})}>
        {busy ? t("处理中…") : t(restore ? "确认恢复" : "确认隔离")}
      </button>
    </footer>
  </section></div>;
}
