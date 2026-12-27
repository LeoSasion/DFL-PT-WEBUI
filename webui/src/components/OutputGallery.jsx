import { useRef, useState } from "react";
import { IconCopy, IconDownload, IconFolderOpen, IconMovie } from "@tabler/icons-react";
import { useI18n } from "../i18n.jsx";
import { runtimeApi } from "../runtime/api.js";
import { canSharePosition, isMask, matchingOutput, selectOutput, outputFormats, outputStatusLabels } from "../domain/output-review.js";

const fileVersion = file => JSON.stringify([file.name, file.modifiedAt, file.bytes, file.revision]);

function OutputPlayer({ outputs, lineage, onError, onNotice }) {
  const { t, language } = useI18n();
  const [selectedName, setSelectedName] = useState(null);
  const [failedVersion, setFailedVersion] = useState(null);
  const [revealing, setRevealing] = useState(false);
  const videoRef = useRef(null);
  const pendingSeek = useRef(null);
  const selected = selectOutput(outputs, selectedName, lineage);
  const version = fileVersion(selected);
  const other = matchingOutput(outputs, selected);
  const mask = isMask(selected);
  const master = selected.extension === ".nut";
  const preserveTime = canSharePosition(selected, other);
  const label = t(mask ? "遮罩视频" : "合成视频");
  const formats = outputFormats(outputs, lineage);
  const status = formats.find(row => row.files.includes(selected))?.status ?? "unknown";
  const choose = target => {
    if (!target || target === selected) return;
    const player = videoRef.current;
    // Never resume playback automatically, including after a rapid double switch.
    player?.pause();
    const time = pendingSeek.current?.version === version ? pendingSeek.current.time : player?.currentTime;
    pendingSeek.current = target === other && preserveTime && time > 0
      ? { version: fileVersion(target), time } : null;
    setFailedVersion(null);
    setSelectedName(target.name);
  };
  const restorePosition = event => {
    const pending = pendingSeek.current;
    if (pending?.version !== version || event.currentTarget !== videoRef.current) return;
    pendingSeek.current = null;
    const player = event.currentTarget;
    if (Number.isFinite(player.duration)) player.currentTime = Math.min(pending.time, player.duration);
  };
  const copyPath = async () => {
    try { await navigator.clipboard.writeText(selected.path); onNotice?.(t("文件路径已复制")); }
    catch { onNotice?.(selected.path, "warning"); }
  };
  const reveal = async () => {
    setRevealing(true);
    try { await runtimeApi.revealWorkspace(); }
    catch (error) { onError?.(error); }
    finally { setRevealing(false); }
  };
  return <div className="output-gallery-layout">
    <div className="output-stage">
      {master || failedVersion === version ? <div className="output-fallback" role="status">
        <IconMovie size={26} />
        <p>{t(master ? "浏览器无法播放 NUT，请下载或用本地播放器查看；回读校验结果见媒体记录。"
          : "浏览器无法播放此文件，请重试或使用本地播放器查看。")}</p>
        {!master && <button className="button secondary" type="button" onClick={() => setFailedVersion(null)}>{t("重试预览")}</button>}
      </div> : <video key={version} ref={videoRef} controls playsInline preload="metadata"
        src={`${selected.url}?v=${encodeURIComponent(version)}`} aria-label={`${label} · ${selected.name}`}
        onLoadedMetadata={restorePosition} onError={() => setFailedVersion(version)} />}
    </div>
    <div className="output-gallery-detail">
      <div className="output-picker">
        <div className="output-variants" role="group" aria-label={t("查看成果")}>
          {[false, true].map(showMask => <button key={String(showMask)} type="button"
            aria-pressed={mask === showMask} disabled={mask !== showMask && !other}
            onClick={() => choose(mask === showMask ? selected : other)}>
            {t(showMask ? "遮罩视频" : "合成视频")}
          </button>)}
        </div>
        {formats.length > 1 && <select aria-label={t("成片格式")} value={selected.extension} onChange={event => {
          const files = outputs.filter(file => file.extension === event.target.value);
          choose(files.find(file => isMask(file) === mask) ?? files[0]);
        }}>
          {formats.map(row => <option key={row.extension} value={"." + row.extension}>{row.extension === "nut" ? t("NUT 母版") : row.extension.toUpperCase()} · {t(outputStatusLabels[row.status])}</option>)}
        </select>}
      </div>
      <strong>{selected.name}</strong>
      <span className={status === "current" ? "" : "output-warning"}> · {t(outputStatusLabels[status])}</span>
      {status === "stale" && <p className="output-warning" role="status">{t("素材或成片已变动，请核对来源后再使用。")}</p>}
      <p>{t(mask ? "黑白遮罩，用于检查替换范围。" : master ? "FFV1 RGB 母版，可下载并查看校验记录。" : "合成后的视频，可直接播放检查。")}</p>
      {!other ? <p className="output-warning">{t(mask ? "此格式缺少合成视频。" : "此格式缺少遮罩视频。")}</p>
        : !master && <p>{t(preserveTime ? "切换合成与遮罩时会暂停，并保留播放位置。" : "未确认时长和尺寸一致，切换时将从头播放。")}</p>}
      <dl>
        <div><dt>{t("时长")}</dt><dd>{selected.durationSeconds ? `${selected.durationSeconds.toFixed(1)} s` : "—"}</dd></div>
        <div><dt>{t("分辨率")}</dt><dd>{selected.width && selected.height ? `${selected.width} × ${selected.height}` : "—"}</dd></div>
        <div><dt>{t("大小")}</dt><dd>{(selected.bytes / 1024 / 1024).toFixed(1)} MB</dd></div>
        <div><dt>{t("生成时间")}</dt><dd>{new Date(selected.modifiedAt).toLocaleString(language === "zh" ? "zh-CN" : "en-US")}</dd></div>
      </dl>
      <div className="output-actions">
        <button type="button" className="button secondary" disabled={revealing} onClick={() => void reveal()}><IconFolderOpen size={16}/>{t("打开文件夹")}</button>
        <button type="button" className="button secondary" onClick={() => void copyPath()}><IconCopy size={16}/>{t("复制路径")}</button>
        <a className="button secondary" href={selected.url} download={selected.name}><IconDownload size={16}/>{t("下载文件")}</a>
        {selected.mediaRecordUrl ? <a className="button secondary" href={selected.mediaRecordUrl} target="_blank" rel="noreferrer">{t("查看媒体校验记录")}</a> : null}
      </div>
    </div>
  </div>;
}

export function OutputGallery({ workspace, jobs = [], exportJob, onError, onNotice, onOpenJob, children }) {
  const { t, language } = useI18n();
  const outputs = workspace?.videoDeliveryPending ? [] : workspace?.outputs ?? [];
  const date = value => value ? new Date(value).toLocaleString(language === "zh" ? "zh-CN" : "en-US") : "—";
  const records = new Map((workspace?.exportHistory ?? []).map(record => [record.id, record]));
  for (const job of jobs) {
    if (job.commandId.startsWith("encode.") && job.state === "succeeded" && !records.has(job.id)) records.set(job.id, job);
  }
  const history = [...records.values()].sort((a,b) => (b.endedAt ?? "").localeCompare(a.endedAt ?? ""));
  return <section className="output-gallery" aria-label={t("项目成果")}>
    <header><h3><IconMovie size={18} />{t("项目成果")}</h3>
      {!workspace?.videoDeliveryPending && <span>{t("{count} 个文件", {count:outputs.length})}</span>}
    </header>
    {workspace?.videoDeliveryPending ? <p role="status" className="output-warning">{t(exportJob?.exitUnconfirmed
      ? "请先在任务日志中确认导出任务已结束。" : exportJob ? "导出任务正在运行" : "发布尚未完成，请前往视频导出检查恢复方式。")}</p>
      : outputs.length ? <OutputPlayer key={JSON.stringify([workspace.root, outputs.map(fileVersion), workspace.lineage])}
        outputs={outputs} lineage={workspace.lineage} onError={onError} onNotice={onNotice} />
      : <><p className="output-empty">{t("还没有成片。完成合成后，可按所选格式导出。")}</p>{children}</>}
    <details className="export-history"><summary>{t("生成记录")} · {history.length}</summary>
      <p>{t("记录保留任务和参数；历史视频可能已被后续导出更新。")}</p>
      {history.map(record => <article key={record.id}>
        <strong>{record.label ?? record.commandId}</strong><time>{date(record.endedAt)}</time>
        {onOpenJob && jobs.some(job => job.id === record.id) ? <button className="text-button" type="button" onClick={() => onOpenJob(record.id)}>{t("查看任务日志")}</button> : null}
        <details><summary>{t("任务参数")}</summary><pre>{JSON.stringify(record.parameters ?? {},null,2)}</pre><small>{record.id}{record.appVersion ? ` · v${record.appVersion}` : ""}</small></details>
      </article>)}
    </details>
  </section>;
}
