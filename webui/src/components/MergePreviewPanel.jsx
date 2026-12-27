import { useEffect, useState } from "react";
import { IconPhoto, IconRefresh } from "@tabler/icons-react";
import { useI18n } from "../i18n.jsx";
import { runtimeApi } from "../runtime/api.js";
import { activeJobStates, jobPresentation } from "../domain/job-presentation.js";
import { commandModelFamily, taskModels } from "../domain/task-configuration.js";
import { MergeFrameReview } from "./MergeFrameReview.jsx";
import "./MergePreviewPanel.css";

export function MergePreviewPanel({ issue, onResolveIssue, workspace, modelFamily, selectedModel, jobs = [], initialJobId = null, onOpenCommand, onOpenJob, onError }) {
  const { t, language } = useI18n();
  const previewJobs = jobs.filter(job => ["merge.preview_me", "merge.preview_tae"].includes(job.commandId))
    .sort((a, b) => (b.createdAt ?? "").localeCompare(a.createdAt ?? ""));
  const [selectedId, setSelectedId] = useState(initialJobId);
  const [receipt, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [retry, setRetry] = useState(0);
  const selectedJob = selectedId ? previewJobs.find(job => job.id === selectedId)
    : selectedModel ? previewJobs.find(job => commandModelFamily({ id: job.commandId }) === modelFamily
      && job.parameters?.forceModelName === selectedModel.name) : previewJobs[0];
  const result = receipt && receipt.jobId === selectedJob?.id ? receipt : null;
  const family = commandModelFamily({ id: selectedJob?.commandId });
  const presentation = jobPresentation(selectedJob);
  const running = activeJobStates.has(selectedJob?.state);
  useEffect(() => {
    let cancelled = false;
    setResult(null); setError(null);
    if (!selectedJob || running) return undefined;
    void runtimeApi.mergePreview(selectedJob.id).then(value => {
      if (cancelled) return;
      if (value.jobId !== selectedJob.id || (value.preview.modelClass ?? "ME") !== family
        || (selectedJob.parameters?.forceModelName && value.preview.modelName !== selectedJob.parameters.forceModelName)) {
        throw new Error("小样回执与所选任务的模型不匹配。");
      }
      setResult(value);
    }).catch(nextError => {
      if (!cancelled) { setError(nextError); if (nextError.code !== "MERGE_PREVIEW_PENDING") onError?.(nextError); }
    });
    return () => { cancelled = true; };
  }, [selectedJob?.id, selectedJob?.state, selectedJob?.parameters?.forceModelName, family, running, retry, onError]);
  const finalParameters = result ? {
    ...result.preview.requestedParameters,
    forceModelName: result.preview.modelName,
    dstFaceset: result.preview.alignedPath,
    cpuOnly: result.preview.device?.cpuOnly ?? selectedJob?.parameters?.cpuOnly ?? false,
    gpuIndexes: result.preview.device?.gpuIndexes ?? selectedJob?.parameters?.gpuIndexes ?? "",
    ...(family === "TAE" && { vae_weights: selectedJob.parameters?.vae_weights ?? "" }),
    previewJobId: result.jobId,
  } : {};
  const previewCommand = modelFamily === "TAE" ? "merge.preview_tae" : "merge.preview_me";
  const candidates = taskModels({ id: previewCommand }, workspace?.models);
  const hasModel = Boolean(modelFamily && candidates.some(model => !selectedModel || model.name === selectedModel.name));
  const canChooseModel = candidates.length > 0 || taskModels({ id: modelFamily === "TAE" ? "merge.preview_me" : "merge.preview_tae" }, workspace?.models).length > 0;
  const mergeCommand = family === "TAE" ? "merge.tae" : "merge.me";
  // The preview endpoint verifies the recorded faceset, which may be a
  // custom selection unrelated to the default aligned directory or label.
  const custom = result?.preview.alignedPath && !/(^|[\\/])data_dst[\\/]aligned[\\/]?$/i.test(result.preview.alignedPath);
  const reviewFirst = issue && issue.target !== "roles" && !(custom && ["faces", "clean"].includes(issue.stage));
  const canReuse = !reviewFirst && result?.status === "complete" && result.items.length >= 1 && result.items.length <= 20
    && result.completeCount === result.items.length && result.preview.frameCount === result.items.length
    && taskModels({ id: mergeCommand }, workspace?.models).some(model => model.name === result.preview.modelName);
  return <section className="merge-preview-panel" aria-label={t("独立合成小样")}>
    <header><div><h3><IconPhoto size={18}/>{t("先检查独立小样")}</h3><p>{t("明确选择 1–20 帧，使用本次合成参数生成独立结果与遮罩。检查后可将相同参数填入全片合成。")}</p></div>
      {issue && <button type="button" className="button primary" disabled={issue.pending} onClick={onResolveIssue}>{t(issue.label)}</button>}
      <button type="button" className={issue ? "button secondary" : "button primary"} disabled={!hasModel || issue?.pending} title={!hasModel ? t("请选择要使用的模型") : undefined}
        onClick={() => onOpenCommand(previewCommand, selectedModel ? { forceModelName: selectedModel.name } : {})}>{t("配置合成小样")}</button>
      {hasModel && <button type="button" className="button secondary" disabled={issue?.pending}
        onClick={() => onOpenCommand("merge")}>{t("直接配置全片")}</button>}
    </header>
    {issue && !issue.pending && ["faces", "frames", "material", "clean"].includes(issue.stage) && <p className="merge-model-hint" role="status">{t("请先核对默认 DST。使用自定义人脸集时，请在参数页指定并预检。")}</p>}
    {!hasModel && workspace && <p className="merge-model-hint">{t(canChooseModel
      ? "请先在下方选择可用模型，再配置小样。" : "当前项目没有可用于合成的 ME 或 TAEQI2.1 模型。")}</p>}
    <details className="merge-preview-policy"><summary>{t("小样用途与保存位置")}</summary>
      <p>{t("小样保存在 .webui/merge-previews，不替换正式 merged 序列，也不能直接用于全片视频导出。")}</p>
      {result && <p>{result.outputLocation} · {t("这是局部样本，不能证明整段视频的合成质量。")}</p>}
    </details>
    {selectedId && !selectedJob && <p role="status">{t("这条小样记录已不在队列中，请重新选择。")}</p>}
    {previewJobs.length ? <div className="merge-preview-controls">
      <label><span>{t("查看小样任务")}</span><select value={selectedJob?.id ?? ""} onChange={event => setSelectedId(event.target.value)}>{!selectedJob && <option value="" disabled>{t("查看小样任务")}</option>}{previewJobs.map(job => <option key={job.id} value={job.id}>{job.commandId === "merge.preview_tae" ? "TAEQI2.1" : "ME"} · {job.parameters?.forceModelName} · {new Date(job.createdAt).toLocaleString(language === "zh" ? "zh-CN" : "en-US")} · {t("第 {start} 帧起，{count} 帧", { start: job.parameters?.frameStart, count: job.parameters?.frameCount })} · {t(jobPresentation(job).label)}</option>)}</select></label>
      <button type="button" className="button secondary" disabled={!selectedJob} onClick={() => setRetry(value => value + 1)}><IconRefresh size={15}/>{t("刷新")}</button>
      {onOpenJob && selectedJob ? <button type="button" className="button secondary" onClick={() => onOpenJob(selectedJob.id)}>{t(presentation.label)} · {t("查看日志")}</button> : null}
    </div> : null}
    {selectedJob && !result && !error && <p role="status">{t(running ? "小样任务进行中，结束后将自动读取结果。" : "正在核对小样、模型和原帧…")}</p>}
    {error ? <p role="status">{t(error.code === "MERGE_PREVIEW_PENDING" ? "小样尚未生成可读取回执；任务完成后会更新，或查看日志。" : error.message)}</p> : null}
    {result ? <>
      <div className="merge-preview-summary"><strong>{t("小样范围：第 {start}–{end} 帧 / 共 {total} 帧", { start: result.preview.frameStart, end: result.preview.frameStart + result.preview.frameCount - 1, total: result.preview.totalSourceFrames })}</strong><span>{t("完整结果 {count} / {total}", { count: result.completeCount, total: result.items.length })}</span></div>
      {family === "TAE" ? <details className="merge-preview-policy">
        <summary>TAEQI2.1 · {result.preview.modelName} · {t("第 {count} 步", { count: result.preview.checkpointIteration })}</summary>
        <p>tae.pt · SHA-256 <code>{result.preview.modelSha256}</code></p>
        <p>VAE · SHA-256 <code>{result.preview.vaeSha256}</code></p>
      </details> : null}
      <MergeFrameReview key={result.jobId + ":" + retry} items={result.items} frameStart={result.preview.frameStart} />
      <div className="merge-preview-footer">
        <span>{reviewFirst ? t(issue.label) : canReuse ? t("将沿用小样模型 {model} 和合成参数，启动前仍需预检。", { model: result.preview.modelName })
          : t("仅完整小样和对应的可用模型可以复用参数。")}</span>
        <button type="button" className="button primary" disabled={!canReuse} onClick={() => onOpenCommand(mergeCommand, finalParameters)}>{t("按相同参数配置全片合成")}</button>
      </div>
    </> : !selectedJob ? <p>{t("还没有独立合成小样。已有正式合成结果仍可在合成复核中查看。")}</p> : null}
  </section>;
}
