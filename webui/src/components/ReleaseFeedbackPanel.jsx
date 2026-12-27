import { useCallback, useEffect, useState } from "react";
import { IconChevronDown, IconCopy, IconExternalLink, IconRefresh, IconShieldCheck } from "@tabler/icons-react";
import { runtimeApi } from "../runtime/api.js";
import { useI18n } from "../i18n.jsx";
import "./release-feedback.css";
import { WorkflowLink } from "./WorkflowActivity.jsx";

const installationLabel = source => ({ "official-source": "官方固定源码", source: "源码安装", portable: "便携整合包", "local-source": "本地源码（未记录安装）" })[source] ?? "待检测";
const channelLabel = channel => ({ local: "本地开发", fixed: "固定发行版", installed: "已验证安装" })[channel] ?? "来源待核对";
const receiptLabel = status => ({ matched: "版本与清单一致", missing: "未记录", unbound: "旧回执缺少清单摘要", mismatch: "与当前文件或版本不符" })[status] ?? "未记录";

export function useReleaseInfo(serviceState) {
  const [release, setRelease] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);
  const refresh = useCallback(async () => {
    setLoading(true);
    try { setRelease(await runtimeApi.release()); setError(null); }
    catch (failure) { setError(failure); }
    finally { setLoading(false); }
  }, []);
  useEffect(() => { if (serviceState === "online") void refresh(); }, [refresh, serviceState]);
  return { release, error, loading, refresh };
}

export function ReleaseStrip({ release, onOpen, attention, onReview, workflow, onWorkflow, datasetStatus }) {
  const { t } = useI18n();
  const [expanded, setExpanded] = useState(false);
  // Keep the full workflow visible for active jobs, failures or uncertain exits.
  const collapsible = datasetStatus === "idle" || datasetStatus === "review";
  return <div className="release-strip">
    {collapsible && <button type="button" className="dataset-steps-toggle" aria-controls="workflow-stages"
      aria-expanded={expanded} onClick={() => setExpanded(value => !value)}>
      <IconChevronDown size={16} aria-hidden="true"/>
      <span>{t("项目流程")}{datasetStatus === "review" && <small>{t("待复核")}</small>}</span>
    </button>}
    <span className="release-version">DFL-PT-WEBUI {release?.appVersion ?? t("版本待检测")}</span>
    <span className="release-version">{t("启动器")} {release?.launcherVersion ?? t("未记录")}</span>
    <span className="release-version">{t(channelLabel(release?.build?.channel))} {release?.build?.clientSha256?.slice(0, 8)}</span>
    <WorkflowLink workflow={workflow} onOpen={onWorkflow}/>
    {attention && <span className="review-alert" role="status"><button type="button" onClick={onReview}>
      {t(attention==="unknown" ? "待核对事项读取失败，重新检查" : "待核对事项")}
      {attention.count && " · "+attention.count}{attention.sides && " · "+attention.sides}
    </button></span>}
    <button type="button" onClick={onOpen}>{t("版本与反馈")}</button>
  </div>;
}

const failureSteps = [
  ["start", "打开 WebUI"], ["install", "安装"], ["repair", "修复依赖"], ["upgrade", "升级 / 回退"],
  ["project", "创建 / 切换项目"], ["import", "导入素材"], ["extract", "提帧 / 提脸"],
  ["train", "训练 / 保存 / 恢复"], ["export", "合成 / 编码"], ["image", "图像编辑"], ["unknown", "其他步骤"],
];

export function ReleaseFeedbackPanel({ releaseState, onNotice, onError }) {
  const { t } = useI18n();
  const { release, loading, error, refresh } = releaseState;
  const [failureStep, setFailureStep] = useState("start");
  const [feedback, setFeedback] = useState(null);
  const [busy, setBusy] = useState(false);
  const prepare = async () => {
    if (busy) return;
    setBusy(true);
    setFeedback(null);
    try { setFeedback(await runtimeApi.prepareFeedback({ failureStep })); }
    catch (failure) { onError(failure); }
    finally { setBusy(false); }
  };
  const copy = async () => {
    try { await navigator.clipboard.writeText(feedback.preview); onNotice(t("反馈信息已复制，请检查后粘贴到 Issue。")); }
    catch { onNotice(t("无法写入剪贴板，请选中预览内容手动复制。"), "warning"); }
  };
  const revision = release?.source?.revision;
  const localVerified = release?.source?.localVerified === true;
  const sourceUrl = /^[a-f0-9]{40}$/i.test(revision ?? "") ? `https://github.com/LeoSasion/DFL-PT-WEBUI/tree/${revision}` : null;
  const issueUrl = feedback?.issueUrl && (() => {
    try { const url = new URL(feedback.issueUrl); return url.origin === "https://github.com" && url.pathname.startsWith("/LeoSasion/DFL-PT-WEBUI/issues/") ? url.href : null; }
    catch { return null; }
  })();
  return <section className="release-feedback-panel" aria-label={t("版本、来源与反馈")}>
    <header><div><IconShieldCheck size={19} /><h3>{t("版本、来源与反馈")}</h3></div><button type="button" className="button secondary" disabled={loading} onClick={() => void refresh()}><IconRefresh size={14} />{t("重新检测")}</button></header>
    {error ? <p role="alert">{t("版本来源读取失败，可重新检测后再准备反馈信息。")}</p> : null}
    <dl className="release-facts">
      <div><dt>{t("应用版本")}</dt><dd>{release?.appVersion ?? "—"}</dd></div>
      <div><dt>{t("启动器版本")}</dt><dd>{release?.launcherVersion ?? t("未记录")}</dd></div>
      <div><dt>{t("安装来源")}</dt><dd>{t(installationLabel(release?.installationSource))}</dd></div>
      <div><dt>{t("运行版本")}</dt><dd>{t(channelLabel(release?.build?.channel))}</dd></div>
      <div><dt>{t("发行版固定提交")}</dt><dd>{release?.build?.pinnedRevision?.slice(0, 12) ?? "—"}</dd></div>
      <div><dt>{t("TAEQI2.1 小样命令")}</dt><dd>{release?.build ? t(release.build.taePreview ? "可用" : "未提供") : "—"}</dd></div>
      <div className="release-full-row"><dt>{t("界面构建 SHA-256")}</dt><dd>{release?.build?.clientSha256 ?? t("构建未核实，请重新检测")}</dd></div>
      <div><dt>{t("本地清单")}</dt><dd className={localVerified ? "is-ready" : ""}>{localVerified ? t("清单内文件一致") : t("未验证或本地内容已变化")}</dd></div>
      <div><dt>{t("安装回执")}</dt><dd className={release?.source?.verified ? "is-ready" : ""}>{t(receiptLabel(release?.source?.receiptStatus))}</dd></div>
      <div className="release-full-row"><dt>{t("源码快照")}</dt><dd>{sourceUrl ? <a href={sourceUrl} target="_blank" rel="noreferrer">{revision}</a> : revision ?? t("未记录")}</dd></div>
      <div className="release-full-row"><dt>{t("源码内容树")}</dt><dd><code>{release?.source?.tree ?? t("未记录")}</code></dd></div>
      <div className="release-full-row"><dt>{t("内容 SHA-256")}</dt><dd><code>{release?.source?.contentSha256 ?? t("未记录")}</code></dd></div>
      {release?.portable?.version ? <div><dt>{t("便携包")}</dt><dd>{release.portable.version}</dd></div> : null}
    </dl>
    <p className="release-upgrade-note">{t("升级由你在启动器中主动发起。先停止运行中的任务，再备份并升级；失败时使用启动器回退。素材、模型与本地配置保留在原工作区。")}</p>
    <div className="feedback-prepare"><label><span>{t("失败步骤")}</span><select value={failureStep} disabled={busy} onChange={event => { setFailureStep(event.target.value); setFeedback(null); }}>{failureSteps.map(([value, label]) => <option key={value} value={value}>{t(label)}</option>)}</select></label><button type="button" className="button secondary" onClick={() => void prepare()} disabled={busy}>{t(busy ? "正在整理…" : "准备反馈信息")}</button></div>
    <p className="feedback-privacy">{t("仅在本机整理版本、来源、失败步骤和诊断摘要。请预览后复制；日志、素材、模型、API Key 与私有绝对路径不会自动上传。")}</p>
    {feedback ? <div className="feedback-preview"><label htmlFor="feedback-preview-text">{t("待提交内容预览")}</label><textarea id="feedback-preview-text" readOnly value={feedback.preview ?? ""} rows={12} spellCheck={false} /><div><button type="button" className="button secondary" onClick={() => void copy()}><IconCopy size={14} />{t("复制反馈信息")}</button>{issueUrl ? <a className="button primary" href={issueUrl} target="_blank" rel="noreferrer"><IconExternalLink size={14} />{t("打开 Issue 页面")}</a> : null}</div><small>{t("打开 Issue 只打开提交页面；请自行补充复现步骤并确认提交。")}</small></div> : null}
  </section>;
}
