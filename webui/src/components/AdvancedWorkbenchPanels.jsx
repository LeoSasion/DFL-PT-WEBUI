import { useEffect, useMemo, useRef, useState } from "react";
import {
  IconAdjustmentsHorizontal,
  IconArchive,
  IconArrowBackUp,
  IconCheck,
  IconChevronDown,
  IconChevronLeft,
  IconChevronRight,
  IconChevronUp,
  IconCopy,
  IconDeviceFloppy,
  IconPhoto,
  IconPlayerPlay,
  IconRefresh,
  IconRestore,
  IconRoute,
  IconScissors,
  IconSparkles,
} from "@tabler/icons-react";
import { useI18n } from "../i18n.jsx";
import { runtimeApi } from "../runtime/api.js";
import { DatasetAuditPanel } from "./ToolWorkbenchPanels.jsx";
import { LoadingProgress } from "./ProgressFeedback.jsx";
import { RoleGroupingPanel } from "./RoleGroupingPanel.jsx";
import { SimilarityAuditPanel } from "./SimilarityAuditPanel.jsx";

const REVIEW_PAGE_SIZE = 60;
const LANDMARK_GROUPS = {
  all: Array.from({ length: 68 }, (_, index) => index),
  jaw: Array.from({ length: 17 }, (_, index) => index),
  brows: Array.from({ length: 10 }, (_, index) => index + 17),
  nose: Array.from({ length: 9 }, (_, index) => index + 27),
  eyes: Array.from({ length: 12 }, (_, index) => index + 36),
  mouth: Array.from({ length: 20 }, (_, index) => index + 48),
};

function PanelState({ icon, title, detail, loading = false }) {
  return (
    <div className={`tool-workbench-state${loading ? " is-loading" : ""}`} role={loading ? undefined : "status"}>
      {loading ? <LoadingProgress inline className="in-panel" label={title} detail={detail} /> : (
        <>
          {icon}
          <strong>{title}</strong>
          <span>{detail}</span>
        </>
      )}
    </div>
  );
}

export function DatasetCleaningPanel(props) {
  const { t } = useI18n();
  const [mode, setMode] = useState(() => ["similarity", "roles"].includes(props.initialMode) ? props.initialMode : "quality");
  return (
    <div className="advanced-audit-shell">
      <div className="advanced-mode-switch" role="tablist" aria-label={t("清洗分析模式") }>
        <button className={mode === "quality" ? "is-active" : ""} type="button" role="tab" disabled={props.reviewLocked} aria-selected={mode === "quality"} onClick={() => setMode("quality")}>
          <IconAdjustmentsHorizontal size={15} />{t("质量审计")}
        </button>
        <button className={mode === "similarity" ? "is-active" : ""} type="button" role="tab" disabled={props.reviewLocked} aria-selected={mode === "similarity"} onClick={() => setMode("similarity")}>
          <IconSparkles size={15} />{t("相似组清洗")}
        </button>
        <button className={mode === "roles" ? "is-active" : ""} type="button" role="tab" disabled={props.reviewLocked} aria-selected={mode === "roles"} onClick={() => setMode("roles")}>
          <IconPhoto size={15} />{t("按角色分组")}
        </button>
      </div>
      {mode === "quality" ? <DatasetAuditPanel key={JSON.stringify([props.workspaceKey, props.side])} {...props} /> : mode === "roles" ? <RoleGroupingPanel {...props} /> : <SimilarityAuditPanel {...props} />}
    </div>
  );
}


function cloneLandmarks(points) {
  return points.map(([x, y]) => [Number(x), Number(y)]);
}

function sameLandmarks(left, right) {
  return left?.length === 68
    && right?.length === 68
    && left.every(([x, y], index) => (
      Math.abs(x - right[index][0]) < 0.001
      && Math.abs(y - right[index][1]) < 0.001
    ));
}

export function AlignmentRepairPanel({ side, refreshVersion, onError, onNotice, onOpenCommand }) {
  const { t } = useI18n();
  const [coverage, setCoverage] = useState(null);
  const [offset, setOffset] = useState(0);
  const [frameIndex, setFrameIndex] = useState(0);
  const [faceIndex, setFaceIndex] = useState(0);
  const [landmarks, setLandmarks] = useState([]);
  const [baseline, setBaseline] = useState([]);
  const [group, setGroup] = useState("all");
  const [dragging, setDragging] = useState(null);
  const [selectedLandmark, setSelectedLandmark] = useState(null);
  const [landmarkAnnouncement, setLandmarkAnnouncement] = useState("");
  const [preview, setPreview] = useState(null);
  const [busy, setBusy] = useState(null);
  const [retry, setRetry] = useState(0);
  const [backups, setBackups] = useState([]);

  useEffect(() => setOffset(0), [side]);
  useEffect(() => {
    let cancelled = false;
    setCoverage(null);
    Promise.all([
      runtimeApi.extractionCoverage(side, { refresh: refreshVersion > 0 || retry > 0, offset, limit: REVIEW_PAGE_SIZE }),
      runtimeApi.alignedRepairBackups(side),
    ]).then(([nextCoverage, nextBackups]) => {
      if (cancelled) return;
      setCoverage(nextCoverage);
      setBackups(nextBackups);
      setFrameIndex(0);
      setFaceIndex(0);
    }).catch((error) => { if (!cancelled) onError(error); });
    return () => { cancelled = true; };
  }, [offset, onError, refreshVersion, retry, side]);

  const frames = coverage?.items ?? [];
  const frame = frames[Math.min(frameIndex, Math.max(frames.length - 1, 0))] ?? null;
  const face = frame?.faces[Math.min(faceIndex, Math.max(frame.faces.length - 1, 0))] ?? null;
  const faceLandmarksKey = JSON.stringify(face?.landmarks ?? []);
  useEffect(() => {
    const next = face?.landmarks?.length === 68 ? cloneLandmarks(face.landmarks) : [];
    setLandmarks(next);
    setBaseline(cloneLandmarks(next));
    setPreview(null);
    setSelectedLandmark(null);
  }, [face?.alignedName, faceLandmarksKey]);

  const previewMatches = sameLandmarks(preview?.sourceLandmarks, landmarks);

  const updatePoint = (event) => {
    if (dragging == null || !frame?.width || !frame?.height) return;
    const svg = event.currentTarget;
    const point = svg.createSVGPoint();
    point.x = event.clientX;
    point.y = event.clientY;
    const local = point.matrixTransform(svg.getScreenCTM().inverse());
    const x = Math.min(Math.max(local.x, 0), frame.width - 1);
    const y = Math.min(Math.max(local.y, 0), frame.height - 1);
    setPreview(null);
    setLandmarks((current) => current.map((point, index) => index === dragging ? [x, y] : point));
  };
  const nudge = (dx, dy) => {
    const indexes = new Set(LANDMARK_GROUPS[group]);
    setPreview(null);
    setLandmarks((current) => current.map(([x, y], index) => indexes.has(index)
      ? [Math.min(Math.max(x + dx, 0), frame.width - 1), Math.min(Math.max(y + dy, 0), frame.height - 1)]
      : [x, y]));
  };
  const nudgeOne = (pointIndex, dx, dy) => {
    if (!frame?.width || !frame?.height) return;
    setPreview(null);
    setLandmarks((current) => current.map(([x, y], index) => index === pointIndex
      ? [Math.min(Math.max(x + dx, 0), frame.width - 1), Math.min(Math.max(y + dy, 0), frame.height - 1)]
      : [x, y]));
    setLandmarkAnnouncement(t("定位点 {point} 已移动", { point: pointIndex + 1 }));
  };
  const handleLandmarkKeyDown = (event, pointIndex) => {
    const distance = event.shiftKey ? 5 : 1;
    const movement = {
      ArrowUp: [0, -distance],
      ArrowDown: [0, distance],
      ArrowLeft: [-distance, 0],
      ArrowRight: [distance, 0],
    }[event.key];
    if (!movement) return;
    event.preventDefault();
    event.stopPropagation();
    setSelectedLandmark(pointIndex);
    nudgeOne(pointIndex, movement[0], movement[1]);
  };
  const neighborFace = (direction) => {
    for (let next = frameIndex + direction; next >= 0 && next < frames.length; next += direction) {
      if (frames[next].faces[0]?.landmarks?.length === 68) return frames[next].faces[0];
    }
    return null;
  };
  const inherit = (mode) => {
    const previous = neighborFace(-1);
    const next = neighborFace(1);
    if (mode === "previous" && previous) setLandmarks(cloneLandmarks(previous.landmarks));
    if (mode === "next" && next) setLandmarks(cloneLandmarks(next.landmarks));
    if (mode === "interpolate" && previous && next) setLandmarks(previous.landmarks.map(([x, y], index) => [
      (x + next.landmarks[index][0]) / 2,
      (y + next.landmarks[index][1]) / 2,
    ]));
    setPreview(null);
  };
  const runPreview = async () => {
    if (!face || landmarks.length !== 68) return;
    setBusy("preview");
    try {
      setPreview(await runtimeApi.previewAlignedRepair(side, face.alignedName, landmarks, face.revision, frame.revision));
    } catch (error) { onError(error); } finally { setBusy(null); }
  };
  const applyRepair = async () => {
    if (!face || !previewMatches || !window.confirm(t("将按当前 68 点重新裁切 {name} 吗？原文件会先进入对齐恢复区。", { name: face.alignedName }))) return;
    setBusy("apply");
    try {
      const result = await runtimeApi.applyAlignedRepair(side, face.alignedName, landmarks, preview);
      onNotice(t("对齐已重裁并原子替换；恢复令牌 {token}", { token: result.token }));
      setRetry((value) => value + 1);
    } catch (error) { onError(error); } finally { setBusy(null); }
  };
  const restore = async (backup) => {
    setBusy("restore");
    try {
      const reviewed = await runtimeApi.previewRepairRestore(side, backup.token, backup.name, backup.undo);
      if (!window.confirm(t("恢复 {name} 的对齐备份吗？当前版本也会保留一份撤销副本。", { name: backup.name }))) return;
      const result = await runtimeApi.restoreAlignedRepair(side, backup.token, backup.name, reviewed);
      onNotice(result.undoToken ? t("已恢复对齐图片，撤销编号 {token}", {token:result.undoToken}) : t("已恢复 {name}", { name: backup.name }));
      setRetry((value) => value + 1);
    } catch (error) { onError(error); } finally { setBusy(null); }
  };

  if (!coverage) return <PanelState loading icon={<IconRoute size={26} />} title={t("正在关联源帧与 aligned 元数据…")} detail={t("修复只对已有 68 点人脸开放。") } />;
  if (!coverage.total) return <PanelState icon={<IconPhoto size={26} />} title={t("还没有源帧")} detail={t("先提取视频帧，再进入对齐修复。") } />;
  return (
    <div className="alignment-repair-workbench">
      {busy ? (
        <LoadingProgress
          compact
          label={t({ preview: "正在生成修复预览…", apply: "正在应用对齐修复…", restore: "正在恢复对齐备份…" }[busy])}
          detail={t("原图始终保留可恢复副本")}
        />
      ) : null}
      <header className="alignment-toolbar">
        <div><strong>{t("对齐修复工作台")}</strong><span>{t("拖动源帧 landmarks，预览确认后重新裁切；不会只改元数据。")}</span></div>
        <div className="frame-stepper">
          <button type="button" aria-label={t("上一帧") } disabled={frameIndex <= 0} onClick={() => { setFrameIndex((value) => value - 1); setFaceIndex(0); }}><IconChevronLeft size={17} /></button>
          <span>{frameIndex + 1} / {frames.length}</span>
          <button type="button" aria-label={t("下一帧") } disabled={frameIndex >= frames.length - 1} onClick={() => { setFrameIndex((value) => value + 1); setFaceIndex(0); }}><IconChevronRight size={17} /></button>
        </div>
        <div className="frame-stepper">
          <button type="button" aria-label={t("上一批") } disabled={offset <= 0} onClick={() => setOffset((value) => Math.max(0, value - REVIEW_PAGE_SIZE))}><IconChevronLeft size={17} /></button>
          <span>{coverage.offset + 1}–{coverage.offset + coverage.analyzedCount} / {coverage.total}</span>
          <button type="button" aria-label={t("下一批") } disabled={coverage.offset + coverage.analyzedCount >= coverage.total} onClick={() => setOffset((value) => value + REVIEW_PAGE_SIZE)}><IconChevronRight size={17} /></button>
        </div>
      </header>
      <div className="alignment-repair-layout">
        <section className="alignment-source-stage">
          {frame ? (
            <div className="alignment-source-canvas" style={{ aspectRatio: `${frame.width || 16}/${frame.height || 9}` }}>
              <svg
                viewBox={`0 0 ${frame.width} ${frame.height}`}
                role="group"
                aria-label={t("{name} 的 68 点定位编辑器", { name: frame.name })}
                onPointerMove={updatePoint}
                onPointerUp={() => setDragging(null)}
                onPointerLeave={() => setDragging(null)}
              >
                <image href={frame.frameUrl} x="0" y="0" width={frame.width} height={frame.height} preserveAspectRatio="none" />
                {face?.rect && <rect className="alignment-original-rect" x={face.rect[0]} y={face.rect[1]} width={face.rect[2] - face.rect[0]} height={face.rect[3] - face.rect[1]} />}
                {landmarks.map(([x, y], pointIndex) => (
                  <circle
                    className={LANDMARK_GROUPS[group].includes(pointIndex) ? "is-active" : ""}
                    key={pointIndex}
                    cx={x}
                    cy={y}
                    r={dragging === pointIndex ? 3.3 : 2.2}
                    tabIndex={busy ? -1 : 0}
                    role="button"
                    aria-pressed={selectedLandmark === pointIndex}
                    aria-label={t("定位点 {point}；方向键微调", { point: pointIndex + 1 })}
                    onFocus={() => {
                      setSelectedLandmark(pointIndex);
                      setLandmarkAnnouncement(t("已选择定位点 {point}", { point: pointIndex + 1 }));
                    }}
                    onKeyDown={(event) => handleLandmarkKeyDown(event, pointIndex)}
                    onPointerDown={(event) => { event.preventDefault(); setDragging(pointIndex); setSelectedLandmark(pointIndex); }}
                  />
                ))}
              </svg>
              <span>{frame.name}</span>
            </div>
          ) : null}
          <div className="alignment-face-picker">
            {frame?.faces.map((item, itemIndex) => (
              <button className={itemIndex === faceIndex ? "is-active" : ""} type="button" key={item.alignedName} onClick={() => setFaceIndex(itemIndex)}>
                <img src={item.alignedUrl} alt="" loading="lazy" decoding="async" /><span>{item.alignedName}</span>
              </button>
            ))}
            {frame && !frame.faces.length ? <span>{t("该帧没有可修复的 aligned 人脸")}</span> : null}
          </div>
        </section>
          <aside className="alignment-control-panel">
          <span className="visually-hidden" role="status" aria-live="polite">{landmarkAnnouncement}</span>
          <section>
            <header><strong>{t("点组与微调")}</strong><span>{selectedLandmark == null ? `${landmarks.length}/68` : t("点 {point} / 68", { point: selectedLandmark + 1 })}</span></header>
            <select aria-label={t("选择定位点组") } value={group} onChange={(event) => setGroup(event.target.value)}>
              <option value="all">{t("全部点")}</option><option value="jaw">{t("下颌")}</option><option value="brows">{t("眉毛")}</option>
              <option value="nose">{t("鼻部")}</option><option value="eyes">{t("双眼")}</option><option value="mouth">{t("嘴部")}</option>
            </select>
            <div className="alignment-nudge-grid">
              <button type="button" aria-label={t("向上微调点组") } onClick={() => nudge(0, -1)}><IconChevronUp size={16} /></button>
              <button type="button" aria-label={t("向左微调点组") } onClick={() => nudge(-1, 0)}><IconChevronLeft size={16} /></button>
              <button type="button" aria-label={t("向右微调点组") } onClick={() => nudge(1, 0)}><IconChevronRight size={16} /></button>
              <button type="button" aria-label={t("向下微调点组") } onClick={() => nudge(0, 1)}><IconChevronDown size={16} /></button>
            </div>
            <button type="button" onClick={() => { setLandmarks(cloneLandmarks(baseline)); setPreview(null); }}><IconArrowBackUp size={15} />{t("恢复本帧原始点")}</button>
          </section>
          <section>
            <header><strong>{t("邻帧继承")}</strong><span>{t("先复制，再人工校正")}</span></header>
            <div className="alignment-inherit-actions">
              <button type="button" onClick={() => inherit("previous")}><IconCopy size={14} />{t("上一帧")}</button>
              <button type="button" onClick={() => inherit("interpolate")}><IconRoute size={14} />{t("前后插值")}</button>
              <button type="button" onClick={() => inherit("next")}><IconCopy size={14} />{t("下一帧")}</button>
            </div>
          </section>
          <section className="alignment-preview-card">
            <header><strong>{t("重裁预览")}</strong><span>{preview ? t("待确认") : t("尚未生成")}</span></header>
            {preview ? <img src={preview.previewDataUrl} alt="" decoding="async" /> : face ? <img src={face.alignedUrl} alt="" decoding="async" /> : <div>{t("选择已有 aligned 人脸")}</div>}
            <button className="button secondary" type="button" disabled={!face || landmarks.length !== 68 || busy} onClick={() => void runPreview()}><IconRefresh size={15} />{t("生成新裁切预览")}</button>
            <button className="button primary" type="button" disabled={!previewMatches || busy} onClick={() => void applyRepair()}><IconCheck size={15} />{t("确认并原子替换")}</button>
          </section>
          <section className="alignment-backups">
            <header><strong>{t("最近恢复点")}</strong><span>{backups.length}</span></header>
            {backups.slice(0, 4).map((backup) => <button key={`${backup.token}-${backup.name}`} type="button" disabled={Boolean(busy)} onClick={() => void restore(backup)}><IconRestore size={14} /><span>{backup.name}<small>{backup.undo && t("撤销副本")} {backup.token}</small></span></button>)}
            {!backups.length ? <small>{t("首次应用修复后会在这里出现")}</small> : null}
          </section>
          <button className="alignment-manual-link" type="button" onClick={() => onOpenCommand(`${side}.extract_faces`)}><IconPlayerPlay size={15} />{t("需要重跑检测器？打开提取任务")}</button>
        </aside>
      </div>
    </div>
  );
}

function formatTime(value) {
  const seconds = Math.max(Number(value) || 0, 0);
  const minutes = Math.floor(seconds / 60);
  return `${String(minutes).padStart(2, "0")}:${(seconds % 60).toFixed(2).padStart(5, "0")}`;
}

export function SegmentTimelinePanel({ side, refreshVersion, onError, onNotice, onOpenCommand }) {
  const { t } = useI18n();
  const videoRef = useRef(null);
  const [timeline, setTimeline] = useState(null);
  const [segments, setSegments] = useState([]);
  const [currentTime, setCurrentTime] = useState(0);
  const [markIn, setMarkIn] = useState(0);
  const [markOut, setMarkOut] = useState(null);
  const [threshold, setThreshold] = useState(0.32);
  const [algorithm, setAlgorithm] = useState("ffmpeg");
  const [fps, setFps] = useState(0);
  const [conflict,setConflict] = useState(false);
  const [unconfirmed,setUnconfirmed] = useState(null);
  const frameId = () => new Date().toISOString().replace(/\D/g,"").slice(0,14)+"-"+crypto.randomUUID().replaceAll("-","").slice(0,10);
  const protectedDraft = useRef(false);
  const handleWriteError = (error,id) => {
    if (error.code==="SEGMENT_VERSION_CHANGED") {
      protectedDraft.current = true;
      setConflict(true);
    } else if (id && (!error.status || error.status>=500 || error.code==="FRAME_RECOVERY_REQUIRED")) {
      protectedDraft.current = true;
      setUnconfirmed(id);
    }
    onError(error);
  };
  const checkFrames = async () => {
    setBusy("restore");
    try {
      const result = await runtimeApi.frameReceipt(side,unconfirmed);
      if (result.id!==unconfirmed || result.side!==side || !["committed","rolled-back"].includes(result.status))
        throw new Error(t("请在空间与恢复按原编号核对。"));
      const archives = await runtimeApi.frameArchives(side);
      setTimeline(value=>({...value,archives}));
      setUnconfirmed(null); protectedDraft.current = conflict;
      onNotice(t(result.status==="committed" ? "已核对提交结果。" : "已恢复操作前的状态。"));
    } catch (error) { onError(error); } finally { setBusy(null); }
  };
  const [busy, setBusy] = useState(null);
  const [retry, setRetry] = useState(0);

  useEffect(() => {
    let cancelled = false;
    if (protectedDraft.current) return;
    void runtimeApi.videoTimeline(side).then((value) => {
      if (cancelled || protectedDraft.current) return;
      setTimeline(value);
      setConflict(false);
      setSegments(value.segments ?? []);
      setThreshold(value.sceneThreshold ?? 0.32);
      setAlgorithm(value.sceneAlgorithm ?? "ffmpeg");
      setMarkOut(value.material?.durationSeconds ?? null);
    }).catch((error) => { if (!cancelled) onError(error); });
    return () => { cancelled = true; };
  }, [onError, refreshVersion, retry, side]);
  const duration = Number(timeline?.material?.durationSeconds) || 0;
  const activeScene = timeline?.scenes.find((scene) => currentTime >= scene.start && currentTime < scene.end) ?? null;
  const addSegment = (start = markIn, end = markOut, sourceFrameRange) => {
    if (end == null || end <= start) return onError(new Error(t("出点必须晚于入点")));
    setSegments((current) => [...current, {
      id: `seg-${crypto.randomUUID().replaceAll("-", "").slice(0, 10)}`,
      label: t("片段 {count}", { count: current.length + 1 }),
      start,
      end,
      selected: true,
      ...(sourceFrameRange ? { sourceFrameRange } : {}),
    }].sort((left, right) => left.start - right.start));
  };
  const seek = (time) => {
    if (videoRef.current) videoRef.current.currentTime = time;
    setCurrentTime(time);
  };
  const save = async () => {
    setBusy("save");
    try {
      const result = await runtimeApi.saveVideoSegments(side, segments, timeline);
      setTimeline(value=>({...value,...result}));
      setSegments(value=>value===segments ? result.segments : value);
      onNotice(t("已保存 {count} 个分段", { count: result.segments.length }));
    } catch (error) { handleWriteError(error); } finally { setBusy(null); }
  };
  const detect = async () => {
    setBusy("detect");
    try {
      const result = await runtimeApi.detectVideoScenes(side, { algorithm, threshold });
      setTimeline((current) => ({ ...current, scenes: result.scenes, sceneThreshold: result.threshold, sceneAlgorithm: result.algorithm, sceneSummary: result.sceneSummary }));
      onNotice(t("已检测 {count} 个场景", { count: result.sceneSummary.total }));
    } catch (error) { onError(error); } finally { setBusy(null); }
  };
  const extract = async () => {
    const count = segments.filter((segment) => segment.selected).length;
    if (!count || !window.confirm(t("将从 {count} 个分段批量提帧吗？现有直接帧会先归档，aligned 目录不会被改动。", { count }))) return;
    setBusy("extract");
    const id = frameId();
    try {
      const result = await runtimeApi.extractVideoSegments(side, segments, fps, timeline,id);
      const archives = await runtimeApi.frameArchives(side);
      setTimeline((current) => ({ ...current, archives }));
      onNotice(t("已提取 {frames} 帧；原有 {archived} 帧已归档。", { frames: result.frameCount, archived: result.archivedFrameCount }));
    } catch (error) { handleWriteError(error,id); } finally { setBusy(null); }
  };
  const restoreArchive = async (archive) => {
    if (!window.confirm(t("恢复包含 {count} 帧的归档 {token} 吗？当前直接帧也会先形成新的撤销归档。", { count: archive.frameCount, token: archive.token }))) return;
    setBusy("restore");
    const id = frameId();
    try {
      const result = await runtimeApi.restoreFrameArchive(side, archive.token,id);
      const archives = await runtimeApi.frameArchives(side);
      setTimeline((current) => ({ ...current, archives }));
      onNotice(t("已恢复 {count} 帧；撤销令牌 {token}", { count: result.restoredFrameCount, token: result.undoToken })
        + (result.originVerified ? "" : " · " + t("旧归档来源未核实，请核对原视频和时间清单。")));
    } catch (error) { handleWriteError(error,id); } finally { setBusy(null); }
  };

  if (!timeline) return <PanelState loading icon={<IconScissors size={26} />} title={t("正在读取素材时间线…")} detail={t("场景和分段清单保存在当前项目内。") } />;
  if (!timeline.material) return <PanelState icon={<IconPhoto size={26} />} title={t("{side} 视频尚未导入", { side: side.toUpperCase() })} detail={t("导入素材后即可检测场景和批量分段提帧。") } />;
  return (
    <div className="segment-timeline-workbench">
      {busy ? (
        <LoadingProgress
          inline={busy === "detect"}
          compact
          label={t({ save: "正在保存分段清单…", detect: "正在检测场景边界…", extract: "正在提取选中分段…", restore: "正在恢复帧归档…" }[busy])}
          detail={t("当前时间线保持可见，完成后自动刷新")}
        />
      ) : null}
      <section className="segment-video-column">
        <video ref={videoRef} controls preload="metadata" poster={`/api/assets/${side}/poster`} src={timeline.material.url} onTimeUpdate={(event) => setCurrentTime(event.currentTarget.currentTime)} />
        <div className="scene-timeline" aria-label={t("场景时间线") }>
          <div className="scene-track">
            {timeline.scenes.map((scene) => <button key={scene.id} type="button" title={`${scene.id} ${formatTime(scene.start)}–${formatTime(scene.end)}`} style={{ left: `${scene.start / Math.max(duration, 1) * 100}%`, width: `${(scene.end - scene.start) / Math.max(duration, 1) * 100}%` }} onClick={() => seek(scene.start)} />)}
            {segments.map((segment) => <span className={segment.selected ? "is-selected" : ""} key={segment.id} style={{ left: `${segment.start / Math.max(duration, 1) * 100}%`, width: `${(segment.end - segment.start) / Math.max(duration, 1) * 100}%` }} />)}
            <i style={{ left: `${currentTime / Math.max(duration, 1) * 100}%` }} />
          </div>
          <div><span>00:00</span><strong>{formatTime(currentTime)}</strong><span>{formatTime(duration)}</span></div>
        </div>
        <div className="segment-mark-controls">
          <button type="button" onClick={() => setMarkIn(currentTime)}>{t("设为入点")}<strong>{formatTime(markIn)}</strong></button>
          <button type="button" onClick={() => setMarkOut(currentTime)}>{t("设为出点")}<strong>{formatTime(markOut)}</strong></button>
          <button className="button primary" type="button" onClick={() => addSegment()}><IconScissors size={15} />{t("添加分段")}</button>
          <button type="button" disabled={!activeScene} onClick={() => activeScene && addSegment(activeScene.start, activeScene.end, {
            sourceSha256: timeline.sceneSummary.sourceSha256, startIndex: activeScene.startFrameIndex,
            endIndexExclusive: activeScene.endFrameIndexExclusive, startPts: activeScene.startPts,
            endPts: activeScene.endPts, timeBase: activeScene.timeBase,
          })}>{t("添加当前场景")}</button>
        </div>
        <div className="segment-list">
          {segments.map((segment, index) => (
            <article key={segment.id}>
              <input type="checkbox" aria-label={t("选择片段 {label}", { label: segment.label })} checked={segment.selected} onChange={(event) => setSegments((current) => current.map((item) => item.id === segment.id ? { ...item, selected: event.target.checked } : item))} />
              <button type="button" onClick={() => seek(segment.start)}><strong>{segment.label}</strong><span>{formatTime(segment.start)} – {formatTime(segment.end)}</span></button>
              <small>{(segment.end - segment.start).toFixed(2)} s</small>
              <button type="button" aria-label={t("移除片段")} onClick={() => setSegments((current) => current.filter((_, itemIndex) => itemIndex !== index))}>×</button>
            </article>
          ))}
          {!segments.length ? <span>{t("尚未添加分段；可手动标记或从检测场景生成。")}</span> : null}
        </div>
      </section>
      <aside className="segment-control-panel">
        <header><div><span>{side.toUpperCase()}</span><strong>{timeline.material.name}</strong></div><small>{formatTime(duration)}</small></header>
        <section>
          <strong>{t("场景检测")}</strong>
          <label><span>{t("场景算法")}</span><select value={algorithm} onChange={event => { const value = event.target.value; setAlgorithm(value); setThreshold({ ffmpeg: 0.32, adaptive: 3, transnetv2: 0.5 }[value]); }}>
            {[{ id: "ffmpeg", label: "FFmpeg" }, { id: "adaptive", label: "Adaptive" }, { id: "transnetv2", label: "TransNetV2" }].map(item => <option key={item.id} value={item.id} disabled={timeline.sceneAlgorithms?.find(value => value.id === item.id)?.available === false}>{item.label}{timeline.sceneAlgorithms?.find(value => value.id === item.id)?.available === false ? t("（未准备）") : ""}</option>)}
          </select></label>
          <label><span>{t(algorithm === "adaptive" ? "变化比率阈值" : "敏感度阈值")}</span><input type="range" min={algorithm === "adaptive" ? "0.1" : "0.01"} max={algorithm === "adaptive" ? "20" : "0.99"} step={algorithm === "adaptive" ? "0.1" : "0.01"} value={threshold} onChange={(event) => setThreshold(Number(event.target.value))} /><b>{threshold.toFixed(2)}</b></label>
          <button className="button secondary" type="button" disabled={Boolean(busy) || timeline.sceneAlgorithms?.find(value => value.id === algorithm)?.available === false} onClick={() => void detect()}><IconSparkles size={15} />{busy === "detect" ? t("正在检测…") : t("检测场景边界")}</button>
          <small>{t("边界绑定原始帧索引与整数 PTS；视频保持原样。阈值越低，分段越密。")}</small>
          {timeline.sceneSummary ? <small>{t("已显示 {displayed} / {total} 个场景，本轮最多 500 个；尾段保留。", timeline.sceneSummary)}</small> : null}
          {timeline.sceneAlgorithms?.filter(item => !item.available).map(item => <small key={item.id}>{item.id}: {item.reason}</small>)}
        </section>
        <section>
          <strong>{t("批量提帧")}</strong>
          <label><span>{t("输出帧率")}</span><select value={fps} onChange={(event) => setFps(Number(event.target.value))}><option value="0">{t("保持源帧")}</option><option value="5">5 fps</option><option value="10">10 fps</option><option value="15">15 fps</option><option value="25">25 fps</option></select></label>
          {conflict && <><small role="alert">{t("原片或分段清单已变化，已保留当前草稿。请核对后重新载入。")}</small>
            <button type="button" disabled={Boolean(busy)} onClick={()=>{
              protectedDraft.current=false; setRetry(value=>value+1);
            }}>{t("放弃草稿并载入最新清单")}</button></>}
          {unconfirmed && <><small role="alert">{t("视频操作结果待核对")} · {unconfirmed}</small>
            <button disabled={Boolean(busy)} onClick={()=>void checkFrames()}>{t("按原编号核对")}</button></>}
          <button className="button secondary" type="button" disabled={Boolean(busy || conflict || unconfirmed)} onClick={() => void save()}><IconDeviceFloppy size={15} />{busy === "save" ? t("正在保存…") : t("保存分段清单")}</button>
          <button className="button primary" type="button" disabled={Boolean(busy || conflict || unconfirmed) || !segments.some((segment) => segment.selected)} onClick={() => void extract()}><IconPlayerPlay size={15} />{busy === "extract" ? t("正在提帧…") : t("提取选中分段")}</button>
          <small>{t("提交前会再次确认；现有直接帧先进入项目归档，aligned 不受影响。")}</small>
        </section>
        <section className="segment-archives">
          <strong>{t("帧恢复点")}</strong>
          {timeline.archives?.slice(0, 4).map((archive) => (
            <button type="button" key={archive.token} disabled={Boolean(busy || conflict || unconfirmed)} onClick={() => void restoreArchive(archive)}>
              <IconRestore size={14} /><span>{archive.token}<small>{t("{count} 帧", { count: archive.frameCount })}</small></span>
            </button>
          ))}
          {!timeline.archives?.length ? <small>{t("首次分段提帧并归档旧帧后出现")}</small> : null}
        </section>
        <button className="segment-command-link" type="button" onClick={() => onOpenCommand(`${side}.extract_frames`)}>{t("打开完整视频提帧命令")}</button>
      </aside>
    </div>
  );
}
