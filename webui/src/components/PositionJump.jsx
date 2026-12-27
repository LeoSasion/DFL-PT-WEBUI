import { useState } from "react";
import { IconArrowForwardUp } from "@tabler/icons-react";
import { useI18n } from "../i18n.jsx";
import "./PositionJump.css";

export function PositionJump({ current, total, disabled, onSeek, label, submitLabel }) {
  const { t } = useI18n();
  const [draft, setDraft] = useState(null);
  const value = draft ?? current ?? "";
  const valid = /^\d+$/.test(value) && Number(value) > 0 && Number(value) <= total;
  return <form className="review-position" onBlur={event => {
    if (!event.currentTarget.contains(event.relatedTarget)) setDraft(null);
  }} onSubmit={event => {
    event.preventDefault();
    if (!disabled && valid) {
      onSeek(Number(value));
      setDraft(null);
    }
  }}>
    <input type="text" inputMode="numeric" required pattern="[0-9]+" value={value}
      disabled={disabled} aria-invalid={draft !== null && !valid}
      aria-label={label} title={t("输入 1 到 {total} 的序号", { total })}
      onFocus={event => event.target.select()}
      onKeyDown={event => {
        if (event.key === "Escape" && draft !== null) {
          event.stopPropagation();
          setDraft(null);
          event.target.select();
        }
      }}
      onChange={event => setDraft(event.target.value)} />
    <span>/ {total}</span>
    <button type="submit" disabled={disabled || !valid}
      aria-label={submitLabel} title={submitLabel}><IconArrowForwardUp size={17}/></button>
  </form>;
}
