import { useState } from "react";
import { runtimeApi } from "../runtime/api.js";
import { useI18n } from "../i18n.jsx";
import "./TAEEvaluationSummary.css";

const fmt = value => Number.isFinite(value) ? value.toFixed(4) : "—";

function PreferredSnapshot({ storageKey, snapshotId }) {
  const { t } = useI18n();
  const [preferred, setPreferred] = useState(() => {
    try { return localStorage.getItem(storageKey); } catch { return null; }
  });
  const [failed, setFailed] = useState(false);
  const active = preferred === snapshotId;
  const toggle = () => {
    try {
      if (active) localStorage.removeItem(storageKey);
      else localStorage.setItem(storageKey, snapshotId);
      setPreferred(active ? null : snapshotId);
      setFailed(false);
    } catch { setFailed(true); }
  };
  return <p><button className="button secondary" type="button" aria-pressed={active} onClick={toggle}>
    {active ? t("取消最佳标记") : t("标为本组最佳")}</button>{" "}
    {failed ? t("浏览器无法保存标记") : t("本机标记不保留模型文件，回滚需另有对应备份。")}
    {preferred && !active ? <code>{preferred}</code> : null}</p>;
}

function RetainEvaluation({ model, snapshot }) {
  const { t } = useI18n();
  const [state, setState] = useState("idle");
  const [result, setResult] = useState(null);
  const retain = async () => {
    setState("saving");
    try {
      setResult(await runtimeApi.retainEvaluation(model.name, snapshot.snapshotId));
      setState("saved");
    } catch (error) {
      setState(error.code === "EVALUATION_GENERATION_UNAVAILABLE" ? "missing" : "unknown");
    }
  };
  if (result) return <p role="status">{t("已保留手动恢复点，可在素材管理中查看模型恢复点。")} <code>{result.id}</code></p>;
  return <div className="evaluation-retain">
    {state === "confirm" ? <>
      <p>{t("将复制与评测完全匹配的模型和历史，额外占用磁盘空间。手动恢复点会长期保留。")}</p>
      <strong>{model.name} · {t("第 {count} 步", { count: snapshot.iteration })}</strong>{" "}
      <button className="button primary" type="button" onClick={retain}>{t("确认保留")}</button>{" "}
      <button className="button secondary" type="button" onClick={()=>setState("idle")}>{t("取消")}</button>
    </> : <button className="button secondary" type="button" disabled={state === "saving"} onClick={()=>setState("confirm")}>
      {t(state === "saving" ? "正在核对并保留…" : "保留此评测版本")}</button>}
    {state === "missing" && <p role="alert">{t("当前模型及备份中找不到与该评测完全匹配的权重。")}</p>}
    {state === "unknown" && <p role="alert">{t("留存未确认。请检查模型是否已停止、磁盘空间及模型恢复点，确认后再试。")}</p>}
  </div>;
}

export function TAEEvaluationSummary({ model, snapshot, baseline, expanded }) {
  const { t } = useI18n();
  const report = snapshot?.evaluation;
  if (!report || snapshot.modelKey !== model.evaluationModelKey) return null;
  const key = "dfl.preferred." + report.comparisonKey;
  const prior = baseline?.evaluation;
  const elapsed = Number.isFinite(report.computeSeconds) && Number.isFinite(prior?.computeSeconds)
    && prior.comparisonKey === report.comparisonKey && snapshot.iteration > baseline.iteration
    ? report.computeSeconds - prior.computeSeconds : null;
  const pair = metric => ["src", "dst"].map(side => fmt(report.reconstruction?.[side]?.[metric])).join(" / ");
  const progress = side => {
    const first = prior?.reconstruction?.[side]?.maskedMse;
    const last = report.reconstruction?.[side]?.maskedMse;
    return elapsed > 0 && Number.isFinite(first) && Number.isFinite(last)
      ? ((first - last) * 3600 / elapsed).toExponential(3) : "—";
  };
  const coverage = side => {
    const row = report.coverage?.[side];
    return row ? t("{samples} 个样本，覆盖 {chosen} / {available} 个有样本的姿态格", {
      samples: row.sampleCount, chosen: row.selectedCells, available: row.occupiedCells,
    }) : "—";
  };
  return <details className="tae-evaluation-summary" open={expanded}>
    <summary>TAEQI2.1 · {model.name} · {t("第 {count} 步", { count: snapshot.iteration })} · {t(report.mode === "pretraining-holdout" ? "预训练留出集" : "固定评测样本")}</summary>
    <dl>
      <div><dt>{t("重建误差")}</dt><dd>SRC / DST · MSE {fmt(report.reconstruction?.src?.maskedMse)} / {fmt(report.reconstruction?.dst?.maskedMse)}</dd></div>
      <div><dt>{t("结构与感知距离")}</dt><dd>SSIM {pair("ssim")}<br/>LPIPS {pair("lpips")}</dd></div>
      <div><dt>{t("遮罩边缘误差")}</dt><dd>MAE {pair("maskBoundaryMae")}</dd></div>
      <div><dt>{t("输入与重建特征余弦")}</dt><dd>SFace {pair("reconstructionCosine")}</dd></div>
      {elapsed > 0 ? <div><dt>{t("每计算小时 MSE 降幅")}</dt>
        <dd>{progress("src")} / {progress("dst")} · {elapsed.toFixed(1)} s</dd></div> : null}
      <div><dt>{t("换脸清晰度比")}</dt><dd>DST · {fmt(report.swap?.sharpnessRatio)}</dd></div>
      <div><dt>{t("遮罩重合度")}</dt><dd>SRC / DST / {t("换脸")} · Dice {fmt(report.masks?.srcDice)} / {fmt(report.masks?.dstDice)} / {fmt(report.masks?.swapDice)}</dd></div>
      <div><dt>{t("姿态与覆盖度")}</dt><dd>SRC · {coverage("src")}<br />DST · {coverage("dst")}</dd></div>
    </dl>
    <p>{t("清晰度和遮罩指标无法证明身份相似度。未验证身份独立性，不能据此判断泛化能力。")}</p>
    {report.nonComparableMetrics?.length ? <p role="status">{t("以下指标缺少有效值，无法比较")} · {report.nonComparableMetrics.join(", ")}</p> : null}
    <p>{t("固定清单")} <code>{snapshot.manifestId}</code> · SHA-256 <code>{report.checkpointSha256}</code></p>
    {report.initialization ? <p>{t("派生自")} {report.initialization.model_name} · {report.initialization.iteration}
      {" · "}<code>{report.initialization.checkpoint_sha256}</code></p> : null}
    {report.comparisonKey && snapshot.snapshotId ? <PreferredSnapshot key={key} storageKey={key} snapshotId={snapshot.snapshotId}/> : null}
    {snapshot.integrityStatus === "summary-verified" && report.checkpointSha256
      ? <RetainEvaluation key={snapshot.snapshotId} model={model} snapshot={snapshot}/> : null}
  </details>;
}
