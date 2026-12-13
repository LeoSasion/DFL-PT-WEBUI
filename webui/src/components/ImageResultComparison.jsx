import { useEffect, useRef, useState } from "react";
import { IconPhoto } from "@tabler/icons-react";
import { useI18n } from "../i18n.jsx";
import "./image-result-comparison.css";

export function ComparisonPanel({ image, label, zoom, pan, onPan, placeholder }) {
  const { t } = useI18n();
  const drag = useRef(null);
  const picture = useRef(null);
  const [failedUrl, setFailedUrl] = useState(null);
  const failed = Boolean(image?.url && failedUrl === image.url);
  const canPan = zoom > 1 && image?.url && !failed;
  useEffect(() => { drag.current = null; setFailedUrl(null); }, [image?.url]);
  const start = event => {
    if (!canPan || !event.isPrimary || event.button !== 0) return;
    const bounds = picture.current.getBoundingClientRect();
    if (!bounds.width || !bounds.height) return;
    drag.current = { id: event.pointerId, x: event.clientX, y: event.clientY, pan,
      width: bounds.width / zoom, height: bounds.height / zoom };
    event.currentTarget.setPointerCapture(event.pointerId);
  };
  const move = event => {
    const origin = drag.current;
    if (!canPan || event.pointerId !== origin?.id) return;
    onPan({ x: origin.pan.x + (event.clientX - origin.x) / origin.width * 100,
      y: origin.pan.y + (event.clientY - origin.y) / origin.height * 100 });
  };
  const panWithKeys = event => {
    if (!canPan || event.altKey || event.ctrlKey || event.metaKey) return;
    const delta = { ArrowLeft: [5, 0], ArrowRight: [-5, 0], ArrowUp: [0, 5], ArrowDown: [0, -5] }[event.key];
    if (!delta) return;
    event.preventDefault();
    onPan({ x: pan.x + delta[0], y: pan.y + delta[1] });
  };
  return <figure className="image-comparison-panel">
    <figcaption><strong>{t(label)}</strong><span title={image?.name}>{image?.name ?? t("无本机图片")}</span></figcaption>
    <div className="image-comparison-viewport" role="group" tabIndex={canPan ? 0 : undefined}
      aria-label={canPan ? t("{label}预览，方向键同步平移", { label: t(label) }) : t(label)}
      onPointerDown={start} onPointerMove={move} onLostPointerCapture={() => { drag.current = null; }}
      onKeyDown={panWithKeys}>
      {image?.url && !failed ? <img key={image.url} ref={picture} src={image.url} alt={image.alt ?? image.name}
        draggable={false} decoding="async" onError={() => setFailedUrl(image.url)}
        onLoad={({ currentTarget: img }) => img.style.setProperty("--image-ratio", img.naturalWidth / img.naturalHeight)}
        style={{ transform: `translate(${pan.x}%, ${pan.y}%) scale(${zoom})` }} />
        : placeholder ? <div role="status">{failed ? t("本机图片无法读取") : placeholder}</div>
        : <div className="image-tools-empty"><IconPhoto size={28} /><strong>{t(failed ? "本机图片无法读取" : label === "原图" ? "此任务没有本机原图" : "结果尚未保存到本机")}</strong><p>{t(failed ? "原文件保留，请检查记录或继续查询原任务。" : "外部参考链接不会自动加载。")}</p></div>}
    </div>
  </figure>;
}

export function useComparisonZoom() {
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const limit = 50 * (zoom - 1);
  const boundedPan = next => setPan({ x: Math.max(-limit, Math.min(limit, next.x)), y: Math.max(-limit, Math.min(limit, next.y)) });
  return { zoom, pan, onPan: boundedPan, onZoom: value => { setZoom(value); setPan({ x: 0, y: 0 }); } };
}

export function ZoomControls({ zoom, onZoom, hint }) {
  const { t } = useI18n();
  return <div className="image-comparison-toolbar">
    <label><span>{t("同步缩放")}</span>
      <input type="range" min="1" max="4" step="0.25" value={zoom} aria-label={t("同步缩放")}
        aria-valuetext={`${Math.round(zoom * 100)}%`} onChange={event => onZoom(Number(event.target.value))} />
      <output>{Math.round(zoom * 100)}%</output>
    </label>
    <button className="button secondary" type="button" onClick={() => onZoom(1)}>{t("适应窗口")}</button>
    {hint && <small>{hint}</small>}
  </div>;
}

export function ImageResultComparison({ original, result }) {
  const { t } = useI18n();
  const view = useComparisonZoom();
  return <section className="image-result-comparison" aria-label={t("原图与结果并排比较")}>
    <ZoomControls {...view} hint={t("放大后拖动任一图片，两侧同步平移。")} />
    <div className="image-comparison-pair">
      <ComparisonPanel image={original} label="原图" {...view} />
      <ComparisonPanel image={result} label="生成结果" {...view} />
    </div>
  </section>;
}
