import { useState } from "react";
import { IconArrowLeft, IconArrowRight, IconArrowsHorizontal } from "@tabler/icons-react";
import { useI18n } from "../i18n.jsx";
import { ComparisonPanel, useComparisonZoom, ZoomControls } from "./ImageResultComparison.jsx";

const modes = [
  ["grid", "三图并排"],
  ["result", "原帧与合成"],
  ["mask", "合成与遮罩"],
];

// Keep the divider on the image itself, including portrait footage. A stale
// layer or a mismatched crop would give a misleading before/after comparison.
function Wipe({ left, right, position, onChange }) {
  const { t } = useI18n();
  const [sizes, setSizes] = useState({});
  const [failed, setFailed] = useState(false);
  const ready = sizes.left && sizes.right;
  if (!left.url || !right.url) return <p role="status">{t("此帧尚未生成完整结果，可切换到三图并排查看。")}</p>;
  if (failed) return <p role="alert">{t("无法加载对比图，请刷新小样并检查原文件。")}</p>;
  if (ready && Math.abs(sizes.left - sizes.right) > 0.001) {
    return <p role="alert">{t("图片宽高比不一致，请使用三图并排查看。")}</p>;
  }
  return <figure className="merge-wipe">
    <figcaption><strong>{t(left.label)}</strong><span>{t("拖动分界线或用方向键对比")}</span><strong>{t(right.label)}</strong></figcaption>
    <div className="merge-wipe-stage" style={{ "--split": position + "%", "--ratio": sizes.left || 1 }}
      aria-busy={!ready}>
      {[right, left].map((asset, i) => <img key={asset.url} src={asset.url} alt={asset.alt} draggable={false}
        onLoad={event => {
          const { naturalWidth, naturalHeight } = event.currentTarget;
          setSizes(previous => ({ ...previous, [i ? "left" : "right"]: naturalWidth / naturalHeight }));
        }}
        onError={() => setFailed(true)} />)}
      {ready ? <>
        <span className="merge-divider" aria-hidden="true"><IconArrowsHorizontal size={20}/></span>
        <input type="range" min="0" max="100" value={position} aria-label={t("对比分界线")}
          aria-valuetext={`${t(left.label)} ${position}% · ${t(right.label)} ${100 - position}%`}
          onChange={event => onChange(Number(event.target.value))} />
      </> : <span role="status">{t("正在读取小样图片…")}</span>}
    </div>
  </figure>;
}

export function MergeFrameReview({ items, frameStart }) {
  const { t } = useI18n();
  const [index, setIndex] = useState(0);
  const [mode, setMode] = useState("grid");
  const [position, setPosition] = useState(50);
  const view = useComparisonZoom();
  const item = items[index];
  if (!item) return null;
  const assets = [
    ["DST 原帧", item.sourceUrl],
    ["小样合成", item.mergedUrl],
    ["小样遮罩", item.maskUrl],
  ].map(([label, url]) => ({ label, url, name: item.name, alt: `${t(label)} · ${item.name}` }));
  return <div className="merge-review">
    <div className="merge-review-toolbar">
      <div className="merge-modes" role="group" aria-label={t("小样对比方式")}>
        {modes.map(([id, label]) => <button key={id} type="button" aria-pressed={mode === id}
          onClick={() => setMode(id)}>{t(label)}</button>)}
      </div>
      <div className="merge-preview-stepper">
        <button type="button" aria-label={t("上一张小样")} disabled={index <= 0} onClick={() => setIndex(index - 1)}><IconArrowLeft size={16}/></button>
        <span aria-live="polite">{t("第 {frame} 帧", { frame: frameStart + index })} · {index + 1} / {items.length}</span>
        {items.length > 1 && <input type="range" min="1" max={items.length} value={index + 1}
          aria-label={t("定位小样帧")} aria-valuetext={item.name} onChange={event => setIndex(Number(event.target.value) - 1)} />}
        <button type="button" aria-label={t("下一张小样")} disabled={index >= items.length - 1} onClick={() => setIndex(index + 1)}><IconArrowRight size={16}/></button>
      </div>
    </div>
    {mode === "grid" ? <>
      <div className="merge-preview-triptych">
        {assets.map(asset => <ComparisonPanel key={asset.label} image={asset} label={asset.label}
          placeholder={t("尚未生成")} {...view} />)}
      </div>
      <ZoomControls {...view} hint={t("放大后拖动任一图片或用方向键，三图同步移动。")} />
    </> : <Wipe key={mode + item.name} left={assets[mode === "mask" ? 1 : 0]} right={assets[mode === "mask" ? 2 : 1]}
      position={position} onChange={setPosition} />}
  </div>;
}
