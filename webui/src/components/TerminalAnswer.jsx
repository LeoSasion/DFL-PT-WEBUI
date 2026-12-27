import { useEffect, useSyncExternalStore } from "react";
import { terminalAnswers, questionKey } from "../runtime/terminal-input.js";
import { IconSend } from "@tabler/icons-react";
import { useI18n } from "../i18n.jsx";
import { confirmations } from "../../shared/terminal-prompts.mjs";

export function TerminalAnswer({ answerKey, job, connected, canInteract, onInput, onError }) {
  const { t } = useI18n();
  const row = useSyncExternalStore(terminalAnswers.subscribe, () => terminalAnswers.read(answerKey));
  const info = job.promptInfo;
  const protectedAction = info?.kind === "confirm";
  const optional = ["xseg_fetch_delete", "pack_delete", "resize_replace"].includes(info?.action);
  const pending = Boolean(row?.pending);
  const disabled = !canInteract || pending;
  const draft = !protectedAction && row?.question === questionKey(job) ? row.draft ?? "" : "";
  // The receipt can arrive while the console is hidden or on another task.
  useEffect(() => {
    terminalAnswers.reconcile(answerKey, job);
  }, [answerKey, job, row]);
  const send = async (input, answer) => {
    if (disabled) return;
    try {
      await terminalAnswers.submit(answerKey, job, () => onInput(input, { promptId: info?.id, answer }));
    } catch (reason) {
      onError(reason);
    }
  };

  if (row?.requestId) return <div className="terminal-decision terminal-receipt" role="alert">
    <strong>{connected ? t("输入回执未确认。请核对上方输出和当前问题，页面不会重发。")
      : t("输入回执未确认。重连后会核对原编号，不会重发。")}</strong>
    <button className="button secondary" disabled={!connected} type="button"
      onClick={() => terminalAnswers.reviewed(answerKey)}>{t("已核对终端记录")}</button>
  </div>;

  if (protectedAction) return <div className="terminal-decision" role="group" aria-label={t("原件保护")}>
    <strong>{t(confirmations[info.action])} · {job.label}</strong>
    <button className="button secondary" type="button" disabled={disabled} onClick={() => send(undefined, false)}>
      {optional ? t("保留原图") : t("取消操作")}
    </button>
    <button className="button danger" type="button" disabled={disabled} onClick={() => send(undefined, true)}>
      {t("确认{action}", {action:t(confirmations[info.action])})}
    </button>
  </div>;

  return <form className="terminal-prompt-row" onSubmit={event => {
    event.preventDefault();
    if (canInteract) void send(draft + "\r");
  }}>
    {draft && !pending && <small className="terminal-draft-hint" role="status">{t("回答仅保留在本标签页，刷新或问题变化后清空。请勿输入密钥。")}</small>}
    <span className="prompt-mark" aria-hidden="true">&gt;</span>
    <input aria-label={t("CLI 输入")} value={draft} disabled={disabled} autoComplete="off" maxLength={8192}
      onChange={event => terminalAnswers.edit(answerKey, job, event.target.value)}
      onKeyDown={event => { if (event.nativeEvent.isComposing && event.key === "Enter") event.preventDefault(); }}
      placeholder={!connected ? t("终端正在恢复连接，请核对最新问题后再发送")
        : job.state === "stopping" ? t("正在安全停止，已暂停终端输入")
        : !canInteract ? t("只读终端") : row?.changed ? t("问题已变化，旧草稿已清除。请核对上方问题。")
        : job.latestPrompt ?? t("在此输入 CLI 回答，Enter 发送")} />
    <button className="button primary prompt-send" type="submit" disabled={disabled}>
      <IconSend size={15} />{pending ? t("发送中") : t("发送")}
    </button>
    {info?.kind === "boolean" && <div className="quick-replies" aria-label={t("快捷回答")}>
      <button type="button" onClick={() => send("y\r")} disabled={disabled}>{t("是")}</button>
      <button type="button" onClick={() => send("n\r")} disabled={disabled}>{t("否")}</button>
    </div>}
  </form>;
}
