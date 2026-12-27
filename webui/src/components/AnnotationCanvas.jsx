import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { IconCheck, IconClipboard, IconCopy, IconDeviceFloppy, IconEye, IconEyeOff, IconHelpCircle, IconRestore, IconRotateClockwise, IconSparkles, IconTrash } from "@tabler/icons-react";
import { runtimeApi } from "../runtime/api.js";
import { draftKey, readDraft, updateDraft } from "../domain/xseg-draft.js";
import "./annotation-draft.css";
import { useI18n } from "../i18n.jsx";
import { LoadingProgress } from "./ProgressFeedback.jsx";

function closeMenuOnEscape(event) {
  if (event.key !== "Escape" || !event.currentTarget.open) return;
  event.stopPropagation();
  event.currentTarget.open = false;
  event.currentTarget.querySelector("summary")?.focus();
}

function imagePoint(svg, event, width, height) {
  const rect = svg.getBoundingClientRect();
  return [
    Math.max(0, Math.min(width, ((event.clientX - rect.left) / rect.width) * width)),
    Math.max(0, Math.min(height, ((event.clientY - rect.top) / rect.height) * height)),
  ];
}

export function AnnotationCanvas({
  side,
  projectId,
  onDraftChange,
  item,
  annotation,
  clipboard,
  locked = false,
  onClipboardChange,
  onNavigate,
  onLoadPrevious,
  onDirtyChange,
  onSaved,
  onError,
}) {
  const { t } = useI18n();
  const svgRef = useRef(null);
  const pointInstructionsId = useId();
  const menuGroup = useId();
  const [{ polygons, draft, history, base, scope }, setDrawing] = useState({ polygons:[], draft:[], history:[] });
  const key = draftKey(projectId,side,item.name);
  const stored = useRef();
  const [review, setReview] = useState(null);
  const [draftError, setDraftError] = useState(false);
  const [preview, setPreview] = useState(null);
  const dragStarted = useRef(false);
  const moreActions = useRef(null);
  const [polygonType, setPolygonType] = useState("include");
  const [saveError, setSaveError] = useState("");
  const [saving, setSaving] = useState(false);
  const [loadingPrevious, setLoadingPrevious] = useState(false);
  const [dragging, setDragging] = useState(null);
  const [selectedPoint, setSelectedPoint] = useState(null);
  const [pointAnnouncement, setPointAnnouncement] = useState("");
  const [showAppliedMask, setShowAppliedMask] = useState(true);
  const baselineRef = useRef("[]");
  const saveInFlightRef = useRef(false);
  const mounted = useRef(false);
  // This editor is keyed to a single page revision and image. A slow
  // completion must never reset the dirty flag or polygons on a new image.
  useLayoutEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);
  const editorBusy = locked || saving || loadingPrevious || Boolean(preview || review);
  const hasUnsavedChanges = JSON.stringify(polygons) !== baselineRef.current || draft.length > 0;

  useLayoutEffect(() => {
    const nextPolygons = annotation?.polygons ?? [];
    setDrawing({ polygons:nextPolygons, draft:[], history:[], base:annotation, scope:key });
    const local = readDraft(key, annotation);
    stored.current = local.raw;
    setReview(local.review ?? null);
    setDraftError(Boolean(local.unavailable));
    setPreview(null);
    baselineRef.current = JSON.stringify(nextPolygons);
    onDirtyChange(false);
    setDragging(null);
    setSelectedPoint(null);
  }, [annotation, key, onDirtyChange]);

  // A synchronous copy also protects the last open point on immediate reload.
  // Never let a fresh baseline erase a draft that still awaits review.
  useLayoutEffect(() => {
    if (!annotation || base !== annotation || scope !== key || review || saving || dragging) return;
    const previous = stored.current;
    if (!hasUnsavedChanges && previous == null) return;
    try {
      stored.current = updateDraft(key, previous, hasUnsavedChanges ? {
        version:1, projectId, side, name:item.name, revision:annotation.revision,
        width:annotation.width, height:annotation.height, polygons, draft, polygonType,
      } : null);
      if ((previous === null) !== (stored.current === null)) onDraftChange();
      setDraftError(false);
    } catch { setDraftError(true); }
  }, [key, scope, base, annotation, projectId, side, item.name, polygons, draft, polygonType,
    hasUnsavedChanges, review, saving, dragging, onDraftChange]);

  useLayoutEffect(() => {
    onDirtyChange(hasUnsavedChanges);
  }, [hasUnsavedChanges, onDirtyChange]);

  useLayoutEffect(() => {
    const handleKeyDown = (event) => {
      if (!annotation || event.defaultPrevented || event.isComposing || event.altKey || event.metaKey
        || event.target.isContentEditable || document.querySelector('[aria-modal="true"], dialog[open]')) return;
      if (event.target instanceof HTMLInputElement || event.target instanceof HTMLTextAreaElement || event.target instanceof HTMLSelectElement) return;
      const key = event.key.toLocaleLowerCase();
      if (preview && key === "escape") { event.preventDefault(); setPreview(null); return; }
      if (event.ctrlKey && key === "s") { event.preventDefault(); void save(); return; }
      if (editorBusy) return;
      if (event.ctrlKey && key === "c") { event.preventDefault(); copyPolygons(); return; }
      if (event.ctrlKey && key === "z" && !event.shiftKey) { event.preventDefault(); undo(); return; }
      if (event.ctrlKey && key === "v") { event.preventDefault(); pastePolygons(); return; }
      if (event.ctrlKey || event.shiftKey || event.target.closest?.(".xterm, [role=slider]")) return;
      if (key === "q") setPolygonType("include");
      else if (key === "w") setPolygonType("exclude");
      else if (key === "g") importSuggested();
      else if (event.key === "ArrowLeft") onNavigate(-1);
      else if (event.key === "ArrowRight") onNavigate(1);
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  });

  useEffect(() => { setSaveError(""); }, [polygons, draft]);

  if (!annotation) {
    return (
      <div className="asset-detail-loading">
        <LoadingProgress
          tone="violet"
          label={t("正在读取 DFL 标注元数据…")}
          detail={t("正在加载多边形、应用遮罩与建议轮廓")}
        />
      </div>
    );
  }

  // Immutable snapshots keep a whole replacement (including the open
  // polygon) or a pointer drag together as one undoable change.
  const edit = (update, remember = true) => setDrawing(current => ({
    ...current, ...update(current),
    history:remember ? [...current.history.slice(-31), {
      polygons:current.polygons, draft:current.draft, polygonType,
    }] : current.history,
  }));
  const setDraft = update => edit(current => ({ draft:update(current.draft) }));
  const setPolygons = (update, remember) => edit(current => ({ polygons:update(current.polygons) }), remember);
  const undo = () => {
    if (editorBusy || dragging) return;
    const previous = history.at(-1);
    if (previous) {
      setDrawing({ polygons:previous.polygons, draft:previous.draft, history:history.slice(0,-1), base, scope });
      setPolygonType(previous.polygonType);
    } else if (draft.length) {
      setDrawing(current => ({ ...current, draft:current.draft.slice(0,-1) }));
    }
    setSelectedPoint(null);
  };

  const addPoint = (event) => {
    if (editorBusy || dragging || event.button !== 0) return;
    const svg = svgRef.current;
    if (!svg) return;
    const point = imagePoint(svg, event, annotation.width, annotation.height);
    setDraft(current => [...current, point]);
  };

  const finishPolygon = () => {
    if (editorBusy) return;
    if (draft.length < 3) {
      onError(new Error(t("至少需要 3 个点才能闭合多边形")));
      return;
    }
    edit(current => ({ polygons:[...current.polygons, {type:polygonType, points:current.draft}], draft:[] }));
  };

  const movePoint = (event) => {
    if (editorBusy || !dragging || !svgRef.current) return;
    const point = imagePoint(svgRef.current, event, annotation.width, annotation.height);
    setPolygons((current) => current.map((polygon, polygonIndex) => (
      polygonIndex !== dragging.polygonIndex
        ? polygon
        : {
          ...polygon,
          points: polygon.points.map((candidate, pointIndex) => (
            pointIndex === dragging.pointIndex ? point : candidate
          )),
        }
    )), !dragStarted.current);
    dragStarted.current = true;
  };

  const save = async () => {
    if (editorBusy || saveInFlightRef.current) return;
    if (draft.length > 0) {
      onError(new Error(t("请先闭合当前多边形再保存")));
      return;
    }
    const submittedPolygons = structuredClone(polygons);
    saveInFlightRef.current = true;
    setSaving(true);
    setSaveError("");
    try {
      const result = await runtimeApi.saveAlignedAnnotation(side, item.name, submittedPolygons, annotation.revision);
      if (!mounted.current) return;
      if (!result.saved || !result.revision) throw new Error(t("写入回执不完整，请刷新核对原图。"));
      if (stored.current != null) {
        try {
          stored.current = updateDraft(key, stored.current, null);
          onDraftChange();
        } catch { setDraftError(true); }
      }
      baselineRef.current = JSON.stringify(submittedPolygons);
      onDirtyChange(false);
      onSaved(result);
    } catch (error) {
      const overflow = /JPG 标注和元数据共 (\d+) 字节，超过 65533 字节上限 (\d+) 字节/.exec(error.message);
      const message = overflow ? t("JPG 元数据共 {bytes} 字节，超出上限 {excess} 字节。原图未修改，请减少轮廓点数后再保存。",
        { bytes:overflow[1], excess:overflow[2] }) : t(error.message);
      if (mounted.current) setSaveError(message);
      onError(overflow ? new Error(message) : error);
    } finally {
      saveInFlightRef.current = false;
      setSaving(false);
    }
  };

  const copyPolygons = () => {
    if (!editorBusy && polygons.length) onClipboardChange({
      side, width:annotation.width, height:annotation.height, polygons:structuredClone(polygons),
    });
  };

  const replacePolygons = next => {
    edit(() => ({ polygons:next, draft:[] }));
    setSelectedPoint(null);
    setPreview(null);
  };
  const propose = source => {
    if (editorBusy || dragging || !source?.polygons?.length) return;
    if (moreActions.current) moreActions.current.open = false;
    const { width, height } = annotation;
    if (![source.width,source.height,width,height].every(n => Number.isSafeInteger(n) && n > 0)
        || source.width * height !== source.height * width) {
      onError(new Error(t("图片尺寸缺失或宽高比不一致，已保留当前标注")));
      return;
    }
    const next = source.polygons.map(polygon => ({ ...polygon,
      points:polygon.points.map(([x,y]) => [x * width / source.width, y * height / source.height]),
    }));
    if (width !== source.width || source.side !== side || hasUnsavedChanges) {
      setPreview({ polygons:next, side:source.side, width:source.width, height:source.height });
    } else replacePolygons(next);
  };
  const pastePolygons = () => propose(clipboard);

  const discardLocal = () => {
    if (!window.confirm(t("确定丢弃本标签页中这张图片的草稿吗？JPG 保持不变。"))) return;
    try {
      stored.current = updateDraft(key, stored.current, null);
      setReview(null);
      setPreview(null);
      setDraftError(false);
      onDraftChange();
    } catch { setDraftError(true); }
  };

  const restoreLocal = () => {
    if (!preview || !review?.row || review.conflict || locked) return;
    const { polygons, draft, polygonType } = review.row;
    edit(() => ({ polygons, draft }));
    setPolygonType(polygonType);
    setReview(null);
    setPreview(null);
  };

  const inheritPrevious = async (track = false) => {
    if (editorBusy) return;
    setLoadingPrevious(true);
    try {
      const previous = await onLoadPrevious(track);
      if (!mounted.current) return;
      if (previous?.polygons?.length) propose(track
        ? { side, width:annotation.width, height:annotation.height, polygons:previous.polygons }
        : { ...previous, side });
      else onError(new Error(t("上一张没有可继承的多边形标注")));
    } catch (error) {
      if (mounted.current) onError(error);
    } finally {
      setLoadingPrevious(false);
    }
  };

  const importSuggested = () => {
    if (editorBusy || !annotation.suggestedPolygons?.length) return;
    propose({ side, width:annotation.width, height:annotation.height, polygons:annotation.suggestedPolygons });
  };

  const colors = {
    include: { stroke: "#42d89a", fill: "rgba(52, 211, 153, 0.22)" },
    exclude: { stroke: "#ff7a7a", fill: "rgba(255, 92, 92, 0.18)" },
  };

  const pointName = (selection) => selection?.kind === "draft"
    ? t("待闭合点 {point}", { point: selection.pointIndex + 1 })
    : t("多边形 {polygon} 的点 {point}", {
      polygon: selection.polygonIndex + 1,
      point: selection.pointIndex + 1,
    });

  const selectPoint = (selection) => {
    setSelectedPoint(selection);
    setPointAnnouncement(t("已选择 {name}；方向键微调，Delete 删除", { name: pointName(selection) }));
  };

  const nudgePoint = (selection, dx, dy) => {
    if (editorBusy || !selection) return;
    const clamp = (value, maximum) => Math.max(0, Math.min(maximum, value));
    if (selection.kind === "draft") {
      const current = draft[selection.pointIndex];
      if (!current) return;
      const next = [clamp(current[0] + dx, annotation.width), clamp(current[1] + dy, annotation.height)];
      setDraft((points) => points.map((point, index) => index === selection.pointIndex ? next : point));
      setPointAnnouncement(t("{name} 已移动到 X {x}，Y {y}", {
        name: pointName(selection), x: Math.round(next[0]), y: Math.round(next[1]),
      }));
      return;
    }
    const current = polygons[selection.polygonIndex]?.points?.[selection.pointIndex];
    if (!current) return;
    const next = [clamp(current[0] + dx, annotation.width), clamp(current[1] + dy, annotation.height)];
    setPolygons((items) => items.map((polygon, polygonIndex) => (
      polygonIndex === selection.polygonIndex
        ? { ...polygon, points: polygon.points.map((point, pointIndex) => pointIndex === selection.pointIndex ? next : point) }
        : polygon
    )));
    setPointAnnouncement(t("{name} 已移动到 X {x}，Y {y}", {
      name: pointName(selection), x: Math.round(next[0]), y: Math.round(next[1]),
    }));
  };

  const removePoint = (selection) => {
    if (editorBusy || !selection) return;
    if (selection.kind === "draft") {
      setDraft((points) => points.filter((_, index) => index !== selection.pointIndex));
    } else {
      setPolygons((items) => items.flatMap((polygon, polygonIndex) => {
        if (polygonIndex !== selection.polygonIndex) return [polygon];
        if (polygon.points.length <= 3) return [];
        return [{ ...polygon, points: polygon.points.filter((_, pointIndex) => pointIndex !== selection.pointIndex) }];
      }));
    }
    setSelectedPoint(null);
    setPointAnnouncement(t("已删除 {name}", { name: pointName(selection) }));
  };

  const handlePointKeyDown = (event, selection) => {
    const distance = event.shiftKey ? 5 : 1;
    const movement = {
      ArrowUp: [0, -distance],
      ArrowDown: [0, distance],
      ArrowLeft: [-distance, 0],
      ArrowRight: [distance, 0],
    }[event.key];
    if (movement) {
      event.preventDefault();
      event.stopPropagation();
      setSelectedPoint(selection);
      nudgePoint(selection, movement[0], movement[1]);
      return;
    }
    if (event.key === "Delete" || event.key === "Backspace") {
      event.preventDefault();
      event.stopPropagation();
      removePoint(selection);
    }
  };
  const appliedMaskVisible = showAppliedMask && Boolean(annotation.appliedMaskDataUrl) && !(preview && review?.conflict);
  const visibleDraft = preview ? preview.draft ?? [] : draft;
  const visibleType = preview?.polygonType ?? polygonType;
  const AppliedMaskVisibilityIcon = appliedMaskVisible ? IconEye : IconEyeOff;
  const editorStatus = review ? (preview ? t("草稿预览") : t("本页草稿")) : preview ? t("替换预览") : draft.length
    ? t("{count} 点待闭合", { count: draft.length })
    : hasUnsavedChanges
      ? t("有未保存修改")
      : t("{count} 个标注", { count: polygons.length });

  return (
    <div className={`annotation-editor${editorBusy ? " is-busy" : ""}`} aria-busy={editorBusy}>
      <div className="annotation-toolbar" role="toolbar" aria-label={t("遮罩编辑工具")}>
        <div className="annotation-tool-summary">
          {!hasUnsavedChanges && !review && <strong>{t("遮罩工具")}</strong>}
          <span className={hasUnsavedChanges ? "is-dirty" : ""} aria-live="polite">{editorStatus}</span>
          {hasUnsavedChanges && !draftError && <span className="is-dirty">{t("本页已暂存")}</span>}
        </div>
        <div className="seg-type-switch" aria-label={t("多边形类型")}>
          <button
            className={polygonType === "include" ? "is-active" : ""}
            type="button"
            aria-pressed={polygonType === "include"}
            title={t("保留区（Q）")}
            disabled={editorBusy}
            onClick={() => setPolygonType("include")}
          >
            <span className="seg-swatch include" />{t("保留区")}
          </button>
          <button
            className={polygonType === "exclude" ? "is-active" : ""}
            type="button"
            aria-pressed={polygonType === "exclude"}
            title={t("排除区（W）")}
            disabled={editorBusy}
            onClick={() => setPolygonType("exclude")}
          >
            <span className="seg-swatch exclude" />{t("排除区")}
          </button>
        </div>
        <details className="annotation-help-popover" name={menuGroup} onKeyDown={closeMenuOnEscape}>
          <summary>
            <IconHelpCircle size={15} aria-hidden="true" />
            <span>{t("操作说明")}</span>
          </summary>
          <div>
            <strong>{t("绘制与导航")}</strong>
            <p>{t("草稿仅在本标签页暂存。刷新后重新选择同一图片，预览并恢复草稿。闭合轮廓后手动写入 JPG，关闭标签页可能丢失草稿。")}</p>
            <p>{t("点击图片添加点；闭合后拖动顶点微调。排除区会从保留区中扣除。")}</p>
            <span className="annotation-shortcuts">
              <kbd>Q</kbd>{t("保留")}
              <kbd>W</kbd>{t("排除")}
              <kbd>G</kbd>{t("导入")}
              <kbd>Ctrl S</kbd>{t("保存")}
              <kbd>← →</kbd>{t("切换图片")}
            </span>
          </div>
        </details>
        <button
          className="button primary annotation-save-button"
          type="button"
          onClick={() => void save()}
          disabled={editorBusy || draft.length > 0}
          title={`${side.toUpperCase()} · ${item.name} · Ctrl+S`}
          aria-description={`${side.toUpperCase()} · ${item.name}`}
        >
          <IconDeviceFloppy size={16} />
          <small aria-hidden="true">{side.toUpperCase()}</small>
          <span>{saving ? t("保存中") : t("写入 JPG")}</span>
        </button>
      </div>
      {saving || loadingPrevious ? (
        <LoadingProgress
          compact
          tone="violet"
          className="annotation-progress"
          label={saving ? t("正在保存 XSeg 标注…") : t("正在读取上一张标注…")}
          detail={saving ? t("正在原子写回 DFL JPG 元数据") : t("当前编辑内容保持不变")}
        />
      ) : null}
        {saveError && <span role="alert" className="annotation-save-error" title={t(saveError)}>{t(saveError)}</span>}
        {draftError && !saveError && <span role="alert" className="annotation-save-error">{t("本页草稿存储异常，刷新可能丢失修改。请先核对并保存。")}</span>}
      <div className="annotation-canvas-wrap">
        <p className="visually-hidden" id={pointInstructionsId}>
          {t("Tab 选择多边形顶点；方向键移动 1 像素，Shift 加方向键移动 5 像素，Delete 删除。")}
        </p>
        <span className="visually-hidden" role="status" aria-live="polite">{pointAnnouncement}</span>
        <svg
          ref={svgRef}
          className="annotation-canvas"
          viewBox={`0 0 ${preview?.draft ? preview.width : annotation.width} ${preview?.draft ? preview.height : annotation.height}`}
          role="group"
          aria-label={t("{name} XSeg 多边形编辑器", { name: item.name })}
          aria-describedby={pointInstructionsId}
          aria-disabled={editorBusy}
          onPointerDown={addPoint}
          onPointerMove={movePoint}
          onPointerUp={() => setDragging(null)}
          onPointerCancel={() => setDragging(null)}
        >
          {!(preview && review?.conflict) && <image
            href={item.imageUrl}
            x="0"
            y="0"
            width={annotation.width}
            height={annotation.height}
            preserveAspectRatio="none"
          />}
          {appliedMaskVisible ? (
            <image
              className="annotation-mask-overlay"
              href={annotation.appliedMaskDataUrl}
              x="0"
              y="0"
              width={annotation.width}
              height={annotation.height}
              opacity="0.42"
              preserveAspectRatio="none"
              pointerEvents="none"
            />
          ) : null}
          {(preview?.polygons ?? polygons).map((polygon, polygonIndex) => (
            <g key={`${polygon.type}-${polygonIndex}`}>
              <polygon
                points={polygon.points.map((point) => point.join(",")).join(" ")}
                stroke={colors[polygon.type].stroke}
                fill={colors[polygon.type].fill}
                strokeWidth="2"
                vectorEffect="non-scaling-stroke"
              />
              {polygon.points.map((point, pointIndex) => (
                <circle
                  key={`${polygonIndex}-${pointIndex}`}
                  className="annotation-handle"
                  cx={point[0]}
                  cy={point[1]}
                  r="4"
                  fill={colors[polygon.type].stroke}
                  stroke="#07110e"
                  strokeWidth="1.5"
                  tabIndex={editorBusy ? -1 : 0}
                  role="button"
                  aria-pressed={selectedPoint?.kind === "polygon" && selectedPoint.polygonIndex === polygonIndex && selectedPoint.pointIndex === pointIndex}
                  aria-label={pointName({ kind: "polygon", polygonIndex, pointIndex })}
                  onFocus={() => selectPoint({ kind: "polygon", polygonIndex, pointIndex })}
                  onKeyDown={(event) => handlePointKeyDown(event, { kind: "polygon", polygonIndex, pointIndex })}
                  onPointerDown={(event) => {
                    event.stopPropagation();
                    if (editorBusy) return;
                    event.currentTarget.setPointerCapture(event.pointerId);
                    dragStarted.current = false;
                    setDragging({ polygonIndex, pointIndex });
                    setSelectedPoint({ kind: "polygon", polygonIndex, pointIndex });
                  }}
                />
              ))}
            </g>
          ))}
          {visibleDraft.length > 0 && (
            <g>
              <polyline
                points={visibleDraft.map((point) => point.join(",")).join(" ")}
                stroke={colors[visibleType].stroke}
                fill="none"
                strokeWidth="2"
                strokeDasharray="7 5"
                vectorEffect="non-scaling-stroke"
              />
              {visibleDraft.map((point, index) => (
                <circle
                  key={`draft-${index}`}
                  cx={point[0]}
                  cy={point[1]}
                  r="4"
                  fill={colors[visibleType].stroke}
                  tabIndex={editorBusy ? -1 : 0}
                  role="button"
                  aria-pressed={selectedPoint?.kind === "draft" && selectedPoint.pointIndex === index}
                  aria-label={pointName({ kind: "draft", pointIndex: index })}
                  onFocus={() => selectPoint({ kind: "draft", pointIndex: index })}
                  onKeyDown={(event) => handlePointKeyDown(event, { kind: "draft", pointIndex: index })}
                />
              ))}
            </g>
          )}
        </svg>
      </div>
      {review ? <div className="annotation-actions annotation-review" role="group" aria-label={t("本页草稿")}>
        <span role="status">{review.invalid ? t("草稿损坏，无法恢复") : review.conflict
          ? t("原图已变，仅可预览草稿") : preview
            ? t("{closed} 个轮廓 · {open} 点待闭合", { closed:review.row.polygons.length, open:review.row.draft.length })
            : t("发现草稿，尚未写入 JPG")}</span>
        {preview
          ? <button className="button secondary" type="button" onClick={() => setPreview(null)}>{t("返回")}</button>
          : <button className="button secondary" type="button" onClick={discardLocal}>{t("丢弃草稿")}</button>}
        {!preview && review.row && <button className="button primary" type="button" onClick={() => setPreview(review.row)}>{t("预览草稿")}</button>}
        {preview && !review.conflict && <button className="button primary" type="button" disabled={locked} onClick={restoreLocal}>{t("恢复草稿")}</button>}
      </div> : preview ? <div className="annotation-actions annotation-preview" role="group" aria-label={t("替换预览")}>
        <span role="status">{preview.side.toUpperCase()} {preview.width}×{preview.height} → {side.toUpperCase()} {annotation.width}×{annotation.height}</span>
        <button className="button secondary" type="button" onClick={() => setPreview(null)}>{t("取消")}</button>
        <button className="button primary" type="button" disabled={locked} onClick={() => replacePolygons(preview.polygons)}>{t("替换草稿")}</button>
      </div> : <div className="annotation-actions" role="toolbar" aria-label={t("遮罩编辑操作")}>
        <button
          className={`button secondary annotation-mask-toggle ${appliedMaskVisible ? "is-active" : ""}`}
          type="button"
          aria-pressed={appliedMaskVisible}
          aria-label={t(appliedMaskVisible ? "隐藏应用遮罩" : "显示应用遮罩")}
          title={t(appliedMaskVisible ? "隐藏应用遮罩" : "显示应用遮罩")}
          onClick={() => setShowAppliedMask((value) => !value)}
          disabled={!annotation.appliedMaskDataUrl}
        >
          <AppliedMaskVisibilityIcon className="annotation-action-state" size={15} aria-hidden="true" />
          <span>{t("遮罩")}</span>
        </button>
        <button className="button secondary" type="button" onClick={importSuggested} disabled={editorBusy || !annotation.suggestedPolygons?.length} title={t("导入遮罩轮廓（G）")}>
          <IconSparkles size={15} />{t("导入")}
        </button>
        <button className="button secondary" type="button" onClick={undo} disabled={editorBusy || (!draft.length && !history.length)}
          title={draft.length && history.at(-1)?.draft.length < draft.length ? t("撤销最后一个点") : t("撤销上一步（Ctrl+Z）")}>
          <IconRotateClockwise size={15} />{t("撤销")}
        </button>
        <button className="button secondary" type="button" onClick={finishPolygon} disabled={editorBusy || draft.length < 3} title={t("闭合当前多边形")}>
          <IconCheck size={15} />{t("闭合")}
        </button>
        <details ref={moreActions} className="annotation-more-actions" name={menuGroup} onKeyDown={closeMenuOnEscape}>
          <summary>{t("更多")}</summary><div>
            <button className="button secondary" type="button" onClick={() => void inheritPrevious()} disabled={editorBusy}><IconRestore size={15}/>{t("继承上一张")}</button>
            <button className="button secondary" type="button" onClick={() => void inheritPrevious(true)} disabled={editorBusy} title={t("仅跟踪连续源帧。先核对人物和草稿，保存后才写入标注。")}>{t("光流追踪上一帧")}</button>
            <button className="button secondary" type="button" onClick={copyPolygons} disabled={!polygons.length} title="Ctrl+C"><IconCopy size={15}/>{t("复制多边形")}</button>
            <button className="button secondary" type="button" onClick={pastePolygons} disabled={editorBusy || !clipboard?.polygons?.length} title="Ctrl+V"><IconClipboard size={15}/>{t("粘贴多边形")}</button>
            <button className="button secondary" type="button" onClick={() => setPolygons(value => value.slice(0, -1))} disabled={editorBusy || !polygons.length}><IconTrash size={15}/>{t("移除最后一个多边形")}</button>
          </div>
        </details>
      </div>}
    </div>
  );
}
