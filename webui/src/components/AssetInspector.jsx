import { useCallback, useEffect, useId, useState } from "react";
import { IconAlertTriangle, IconEye, IconEyeOff, IconPhoto, IconPlayerPlay, IconSparkles } from "@tabler/icons-react";
import { useI18n } from "../i18n.jsx";
import { LoadingProgress } from "./ProgressFeedback.jsx";

const landmarkSegments = [
  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
  [17, 18, 19, 20, 21],
  [22, 23, 24, 25, 26],
  [27, 28, 29, 30],
  [30, 31, 32, 33, 34, 35],
  [36, 37, 38, 39, 40, 41, 36],
  [42, 43, 44, 45, 46, 47, 42],
  [48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 48],
  [60, 61, 62, 63, 64, 65, 66, 67, 60],
];

function InspectorLayerButton({
  active,
  available,
  detail,
  label,
  loading,
  onToggle,
  tone,
}) {
  const { t } = useI18n();
  const layerVisible = active && available;
  const VisibilityIcon = layerVisible ? IconEye : IconEyeOff;
  const actionLabel = t(layerVisible ? "隐藏图层：{label}" : "显示图层：{label}", { label });
  return (
    <button
      className={`asset-layer-button is-${tone}${layerVisible ? " is-active" : ""}`}
      type="button"
      aria-pressed={layerVisible}
      aria-label={`${actionLabel} · ${detail}`}
      title={`${actionLabel} · ${detail}`}
      disabled={loading || !available}
      onClick={onToggle}
    >
      <strong>{label}</strong>
      <VisibilityIcon className="asset-layer-visibility" size={14} stroke={1.8} aria-hidden="true" />
    </button>
  );
}

export function AssetInspector({
  annotation,
  annotationError,
  annotationLoading,
  quickPreview,
  item,
  onOpenTool,
  onOpenXSeg,
  side,
}) {
  const { t } = useI18n();
  const maskId = `asset-mask-${useId().replaceAll(":", "")}`;
  const [visibleLayers, setVisibleLayers] = useState({
    dfl: false,
    native: false,
    mask: false,
    points: false,
    polygons: false,
  });
  const toggleLayer = useCallback((layer) => {
    setVisibleLayers((current) => ({ ...current, [layer]: !current[layer] }));
  }, []);

  // Keep routine reads out of the global progress stack and away from the
  // action buttons. A slow read gets a local status for this image only.
  const [slowRead, setSlowRead] = useState(null);
  useEffect(() => {
    if (!annotationLoading) return;
    const timer = window.setTimeout(() => setSlowRead(item), 300);
    return () => {
      window.clearTimeout(timer);
      setSlowRead(null);
    };
  }, [annotationLoading, item]);
  const landmarks = annotation?.landmarks ?? [];
  const nativeLandmarks = annotation?.nativeLandmarks?.available ? annotation.nativeLandmarks.landmarks : [];
  const polygons = annotation?.polygons ?? [];
  const sourceRect = annotation?.sourceRectAligned ?? [];
  const polygonPointCount = polygons.reduce((total, polygon) => total + polygon.points.length, 0);
  const dflAvailable = landmarks.length > 0 || sourceRect.length === 4;
  const polygonsAvailable = polygons.length > 0;
  const pointsAvailable = polygonPointCount > 0;
  const maskAvailable = Boolean(annotation?.appliedMaskDataUrl);
  const width = annotation?.width || 1;
  const height = annotation?.height || 1;
  const pointRadius = Math.max(width, height) * 0.006;
  const dflDetail = annotation
    ? t("{type} · {count} 点", { type: annotation.faceType ?? "DFL", count: landmarks.length })
    : item.hasDflMetadata ? t("读取中…") : t("元数据无效");
  const polygonDetail = t("{count} 个 · {points} 点", {
    count: annotation ? polygons.length : item.polygonCount,
    points: annotation ? polygonPointCount : item.pointCount,
  });
  const pointDetail = t("{count} 点", {
    count: annotation ? polygonPointCount : item.pointCount,
  });
  const maskDetail = item.hasAppliedMask
    ? maskAvailable ? t("已写入 · 可预览") : annotation ? t("已写入 · 无法预览") : t("读取中…")
    : t("未写入");
  const isQuarantined = Boolean(item.token);
  const xsegTitle = isQuarantined ? t("请先恢复图片，再编辑 XSeg") : t("XSeg 编辑");

  return (
    <div className="asset-inspector" aria-busy={annotationLoading || quickPreview}>
      <div className="asset-layer-toolbar">
        <div className="asset-layer-buttons" role="group" aria-label={t("图层预览")}>
          <InspectorLayerButton
            active={visibleLayers.dfl}
            available={dflAvailable}
            detail={dflDetail}
            label={t("DFL 定位")}
            loading={annotationLoading}
            onToggle={() => toggleLayer("dfl")}
            tone="dfl"
          />
          <InspectorLayerButton
            active={visibleLayers.native}
            available={nativeLandmarks.length === 98}
            detail={annotation?.nativeLandmarks?.reason ?? "WFLW98 · 98"}
            label="TUFA98"
            loading={annotationLoading}
            onToggle={() => toggleLayer("native")}
            tone="native"
          />
          <InspectorLayerButton
            active={visibleLayers.polygons}
            available={polygonsAvailable}
            detail={polygonDetail}
            label={t("手绘多边形")}
            loading={annotationLoading}
            onToggle={() => toggleLayer("polygons")}
            tone="polygon"
          />
          <InspectorLayerButton
            active={visibleLayers.points}
            available={pointsAvailable}
            detail={pointDetail}
            label={t("标注点")}
            loading={annotationLoading}
            onToggle={() => toggleLayer("points")}
            tone="points"
          />
          <InspectorLayerButton
            active={visibleLayers.mask}
            available={maskAvailable}
            detail={maskDetail}
            label={t("应用遮罩")}
            loading={annotationLoading}
            onToggle={() => toggleLayer("mask")}
            tone="mask"
          />
        </div>
      </div>
      {annotationLoading && slowRead === item ? (
        <LoadingProgress
          inline compact rememberDuration={false}
          className="asset-inspector-progress"
          label={t("正在读取图层…")}
          detail={t("正在解析当前 JPG 内的真实 DFL 元数据")}
          operationKey={`aligned-annotation:${item.name}`}
        />
      ) : null}
      {annotationError ? (
        <div className="asset-layer-error" role="alert">
          <IconAlertTriangle size={15} />
          <span>{t("无法读取图层：{message}", { message: annotationError.message })}</span>
        </div>
      ) : null}
      <div className="asset-preview-stage">
        <svg
          className="asset-preview-canvas"
          viewBox={`0 0 ${width} ${height}`}
          preserveAspectRatio="xMidYMin meet"
          role="img"
          aria-label={t("{name} 图层预览", { name: item.name })}
        >
          <title>{t("{name} 图层预览", { name: item.name })}</title>
          <image
            href={quickPreview && item.thumbnail ? item.thumbnail : item.imageUrl}
            x="0"
            y="0"
            width={width}
            height={height}
            preserveAspectRatio={annotation ? "none" : "xMidYMin meet"}
          />
          {maskAvailable ? (
            <defs>
              <mask
                id={maskId}
                x="0"
                y="0"
                width={width}
                height={height}
                maskUnits="userSpaceOnUse"
                style={{ maskType: "luminance" }}
              >
                <image
                  href={annotation.appliedMaskDataUrl}
                  x="0"
                  y="0"
                  width={width}
                  height={height}
                  preserveAspectRatio="none"
                />
              </mask>
            </defs>
          ) : null}
          {visibleLayers.mask && maskAvailable ? (
            <rect className="asset-mask-layer" x="0" y="0" width={width} height={height} mask={`url(#${maskId})`} />
          ) : null}
          {visibleLayers.polygons ? polygons.map((polygon, polygonIndex) => (
            <polygon
              className={`asset-polygon-layer is-${polygon.type}`}
              key={`${polygon.type}-${polygonIndex}`}
              points={polygon.points.map((point) => point.join(",")).join(" ")}
              vectorEffect="non-scaling-stroke"
            />
          )) : null}
          {visibleLayers.points ? polygons.flatMap((polygon, polygonIndex) => (
            polygon.points.map(([x, y], pointIndex) => (
              <circle
                className={`asset-polygon-point is-${polygon.type}`}
                key={`${polygonIndex}-${pointIndex}`}
                cx={x}
                cy={y}
                r={pointRadius}
                vectorEffect="non-scaling-stroke"
              />
            ))
          )) : null}
          {visibleLayers.dfl && sourceRect.length === 4 ? (
            <polygon
              className="asset-source-rect-layer"
              points={sourceRect.map((point) => point.join(",")).join(" ")}
              vectorEffect="non-scaling-stroke"
            />
          ) : null}
          {visibleLayers.dfl ? landmarkSegments.map((segment, segmentIndex) => (
            <polyline
              className="asset-landmark-line"
              key={segmentIndex}
              points={segment.map((pointIndex) => landmarks[pointIndex]).filter(Boolean).map((point) => point.join(",")).join(" ")}
              vectorEffect="non-scaling-stroke"
            />
          )) : null}
          {visibleLayers.dfl ? landmarks.map(([x, y], pointIndex) => (
            <circle
              className="asset-landmark-point"
              key={pointIndex}
              cx={x}
              cy={y}
              r={pointRadius}
              vectorEffect="non-scaling-stroke"
            />
          )) : null}
          {visibleLayers.native ? nativeLandmarks.map(([x, y], pointIndex) => (
            <circle className="asset-native-landmark-point" key={`native-${pointIndex}`}
              cx={x} cy={y} r={pointRadius * 0.65} vectorEffect="non-scaling-stroke" />
          )) : null}
        </svg>
      </div>
      <div className="asset-preview-actions" role="toolbar" aria-label={t("素材操作")}>
        <button
          className="button secondary is-xseg"
          type="button"
          disabled={isQuarantined || !onOpenXSeg}
          title={xsegTitle}
          aria-label={xsegTitle}
          onClick={() => onOpenXSeg?.(side, item)}
        >
          <IconPhoto size={15} />{t("XSeg 编辑")}
        </button>
        <button
          className="button secondary"
          type="button"
          disabled={!onOpenTool}
          onClick={() => onOpenTool?.("clarity", side, item)}
        >
          <IconSparkles size={15} />{t("清晰增强")}
        </button>
        <button
          className="button secondary"
          type="button"
          disabled={!onOpenTool}
          onClick={() => onOpenTool?.("single-frame", side, item)}
        >
          <IconPlayerPlay size={15} />{t("参考图合成")}
        </button>
        <button
          className="button secondary"
          type="button"
          disabled={!onOpenTool}
          onClick={() => onOpenTool?.("ai-edit", side, item)}
        >
          <IconSparkles size={15} />{t("AI 图像编辑")}
        </button>
      </div>
    </div>
  );
}
