import { useMemo } from "react";
import { recoveryBatchIds } from "../domain/terminal-sessions.js";
import { useI18n } from "../i18n.jsx";
import { useTerminalEvents } from "../runtime/useTerminalEvents.js";
import { activeJobStates } from "../domain/job-presentation.js";

export function RecoveryAction({ job, store, onOpen }) {
  const { t } = useI18n();
  const finished = job && !activeJobStates.has(job.state) && !job.exitUnconfirmed;
  const { events } = useTerminalEvents(store, finished ? job.id : null);
  // IDs only select rows. The service never accepts a path from the terminal.
  const ids = useMemo(() => recoveryBatchIds(events), [events]);
  if (!finished) return null;
  return ids.length ? <button type="button" onClick={() => onOpen(ids)}>{t("恢复预览")}</button> : null;
}
