import { IconAlertTriangle, IconCheck, IconRefresh } from "@tabler/icons-react";
import { useI18n } from "../i18n.jsx";
import { OutputGallery } from "./OutputGallery.jsx";
import { CommandRows } from "./OperationsView.jsx";
import { jobPresentation } from "../domain/job-presentation.js";
import { getWorkflowArtifactState } from "../domain/workflow-readiness.js";
import { latestWorkflowJob } from "../domain/workflow-job-state.js";
import "./WorkflowGuidance.css";

export function ExportView({ workspace, commands, jobs, onOpenCommand, onError, onNotice, onOpenJob,
  online, refreshing, workspaceError, onRefresh, onOpenMedia, exportJob }) {
  const { t } = useI18n();
  const encoders = commands.filter(command => command.category === "encode");
  const job = exportJob ?? latestWorkflowJob(jobs, encoders.map(command => command.id));
  const presentation = jobPresentation(job);
  const artifacts = getWorkflowArtifactState(workspace);
  const hasModel = artifacts.meAvailable || artifacts.taeAvailable;
  const pending = workspace?.videoDeliveryPending;
  const retryDelivery = encoders.find(command => command.id === pending?.commandId);
  const missingDst = workspace && !workspace.materials?.dst;
  const blocked = !online || refreshing || Boolean(workspaceError);
  const unknownFormat = t("无法确认上次导出的格式。请查看任务日志并核对发布记录，暂勿再次导出。");
  const exportProgress = t(exportJob?.exitUnconfirmed ? "请先在任务日志中确认导出任务已结束。" : "导出任务正在运行");
  const exportBlockReason = !online ? t("工作区服务离线") : workspaceError ? t("工作区读取失败")
    : !workspace || refreshing ? t("正在读取合成产物") : exportJob ? exportProgress
    : pending && !retryDelivery ? unknownFormat
    : missingDst ? t("导出需要 DST 原视频作为时间轴与音轨参考。")
    : artifacts.partialMerge ? t("原帧、合成帧与遮罩的标识或数量不一致，请检查合成结果")
    : !artifacts.exportConfiguredReady ? t("需要先生成合成帧与遮罩序列") : "";
  const canExport = !exportBlockReason;
  return <section className="operation-view export-view">
    <header className="operation-header"><div><h2>{t("视频导出")}</h2><p>{t("先检查成片，再按需要重新导出。")}</p></div>
      <div className="output-actions">
        {job ? <button type="button" className={`button secondary is-${presentation.tone}`} onClick={() => onOpenJob(job.id)}>{t(job.exitUnconfirmed ? "退出未确认" : presentation.label)} · {t("查看任务日志")}</button> : null}
        <button type="button" className="button secondary" onClick={onRefresh} disabled={!online || refreshing}>
          <IconRefresh size={16}/>{t(refreshing && online ? "正在刷新…" : "刷新")}
        </button>
      </div>
    </header>
    {(!online || workspaceError) && <div className="workspace-read-error" role="alert">
      <strong>{t(!online ? "工作区服务离线" : workspace ? "工作区刷新失败，当前显示上次读取的内容。" : "工作区读取失败")}</strong>
      {online && <p>{t(workspaceError.message)}</p>}
    </div>}
    {pending ? <section className="workflow-guidance output-warning" role="status">
      <strong>{blocked ? t("检查未完成的导出") : exportJob ? exportProgress : retryDelivery ? t("上次导出尚未完成整组发布，已暂停读取成片。请重新执行同一导出以恢复。")
        : unknownFormat}</strong>
      {retryDelivery && !exportJob ? <button type="button" className="button primary" disabled={!canExport} title={exportBlockReason}
        onClick={() => onOpenCommand(retryDelivery.id)}>{t(retryDelivery.label)}</button> : null}
    </section> : workspace ? <OutputGallery workspace={workspace} jobs={jobs} onError={onError} onNotice={onNotice} onOpenJob={onOpenJob}/>
      : online && !workspaceError && <p role="status">{t("正在读取项目成果…")}</p>}
    {workspace ? <section className="export-readiness" aria-label={t("视频导出条件")}>
      {canExport ? <IconCheck size={18}/> : <IconAlertTriangle size={18}/>}
      <div>
        <strong>{artifacts.countsKnown ? t("合成帧 {frames} 张 · 遮罩 {masks} 张", { frames: artifacts.mergedCount.toLocaleString(), masks: artifacts.maskCount.toLocaleString() }) : t("输入数量将在任务预检中读取。")}</strong>
        {(!pending || blocked || (!exportJob && retryDelivery)) &&
          <p>{exportBlockReason || t("数量检查通过；启动前仍会检查逐帧对应关系、音轨与输出位置。")}</p>}
      </div>
      {missingDst ? <button type="button" className="button secondary" onClick={onOpenMedia}>{t("检查工作区素材")}</button>
        : !artifacts.exportConfiguredReady && <button type="button" className="button secondary" disabled={blocked}
          onClick={() => onOpenCommand(hasModel ? "merge" : "train")}>{t(hasModel ? artifacts.partialMerge ? "检查并补齐合成" : "配置合成" : "查看模型与训练配置")}</button>}
    </section> : null}
    {!pending && <><section className="export-recommended"><div><strong>{t("RGB 母版 + MP4 · 推荐方案")}</strong><p>{t("保留逐帧校验的 RGB 母版，同时生成可播放的 MP4 和遮罩视频。母版适合保存，MP4 适合播放和分享。")}</p></div>
      <button type="button" className="button primary" disabled={!canExport} title={exportBlockReason} onClick={() => onOpenCommand("encode.quality")}>{t("导出母版与播放版")}</button>
    </section>
    <details className="export-formats"><summary>{t("其他视频格式")}</summary><CommandRows commands={encoders.filter(command => command.id !== "encode.quality")} onOpenCommand={onOpenCommand} disabled={!canExport} disabledReason={exportBlockReason}/></details></>}
    <details className="export-formats"><summary>{t("模型导出（DFM）")}</summary>
      <p>{t("ME 与 TAEQI2.1 均可正常导出或极致量化。极致量化版需要 Blackwell 与 TensorRT；正常版适用于兼容的 DFM 加载器。")}</p>
      <p>{t("大于 2GB 的模型自动导出为 DFM + 外置权重，不限制模型总量。复制模型时请一并携带导出回执中列出的配套文件。")}</p>
      <CommandRows commands={commands.filter(command => command.id.startsWith("export.dfm_"))} onOpenCommand={onOpenCommand}/>
    </details>
  </section>;
}
