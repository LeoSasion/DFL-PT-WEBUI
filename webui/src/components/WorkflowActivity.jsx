import { stageLabels, workflowStep } from "../../shared/workflow-steps.mjs";
import { useI18n } from "../i18n.jsx";

const states = { ready:"就绪", review:"等待人工复核", interrupted:"上次执行中断", failed:"失败",
  complete:"完成", ended:"已结束", running:"执行状态待核对", launching:"提交状态待核对", checking:"产物待核对" };

export function WorkflowLink({ workflow, onOpen }) {
  const { t } = useI18n();
  if (!workflow) return null;
  const {id,name,step,status,jobId,attemptId,blocked} = workflow;
  const detail = id ? [name,t(states[status]),t("已完成 {done}/{total}",workflow),
    t(stageLabels[workflowStep(step)?.output]),id.slice(0,8),blocked && t("原任务待核对")].filter(Boolean).join(" · ")
    : t("流程状态未知，请重新读取");
  return <span className="review-alert flow-alert" role="status">
    <button type="button" onClick={()=>onOpen(id)} title={[detail,id,jobId,attemptId].filter(Boolean).join(" · ")}>
      {t("核对原流程")} · {detail}
    </button>
  </span>;
}

export function ProjectActivity({ activity }) {
  const { t, language } = useI18n();
  if (activity?.status!=="known") return <small>{t("最近活动未知，请刷新项目")}</small>;
  const {workflow,lastAt} = activity;
  const date = lastAt && new Date(lastAt).toLocaleString(language==="zh" ? "zh-CN" : "en-US",
    { dateStyle:"short", timeStyle:"short" });
  const text = workflow && [workflow.name,t(states[workflow.status]),t("已完成 {done}/{total}",workflow)].join(" · ");
  return <>
    <small>{t("最近活动")} · {date || t("未记录")}</small>
    {text && <small title={text}>{text}</small>}
  </>;
}
