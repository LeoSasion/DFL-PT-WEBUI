import { useI18n } from "../i18n.jsx";
import { useDialogFocus } from "./Overlays.jsx";

export function QuarantineConfirmation({ action, busy, onClose, onConfirm }) {
  const { t } = useI18n();
  const { dialogRef, initialFocusRef } = useDialogFocus(Boolean(action), () => { if (!busy) onClose(); });
  if (!action) return null;
  const audit = action.review?.kind === "quality-audit";
  return <div className="modal-backdrop"><section className="modal-card role-confirmation similarity-confirmation" role="dialog" aria-modal="true" aria-labelledby="similarity-confirm-title" ref={dialogRef}>
    <header><h2 id="similarity-confirm-title">{audit ? t("确认隔离审计样本") : t("确认隔离相似候选")}</h2></header>
    <div className="role-confirm-body">
      <strong>{action.side.toUpperCase()} · {t("{count} 张待处理", { count: action.names.length })}</strong>
      <p>{audit ? t("只移动下列文件，可以在对应数据集的隔离区恢复。") : t("仅移动本次复核选中的非代表图；每组代表图保留，全部共用一个恢复令牌。")}</p>
      <p>{t("素材有变化时会停止操作，请重新分析。")}</p>
      <details open={audit}><summary>{t("查看所选文件")}</summary><ul>{action.names.map(name => <li key={name}>{name}</li>)}</ul></details>
    </div>
    <footer>
      <button ref={initialFocusRef} type="button" className="button secondary" disabled={busy} onClick={onClose}>{t("返回复核")}</button>
      <button type="button" className="button primary" disabled={busy} onClick={onConfirm}>{busy ? t("正在隔离…") : t("确认隔离")}</button>
    </footer>
  </section></div>;
}
