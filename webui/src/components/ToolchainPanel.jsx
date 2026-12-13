import { useState } from "react";
import { IconAlertTriangle, IconCheck, IconFile, IconStethoscope } from "@tabler/icons-react";
import { useI18n } from "../i18n.jsx";
import { runtimeApi } from "../runtime/api.js";

const names = {
  python: "Python", torch: "PyTorch", cuda: "CUDA", ffmpeg: "FFmpeg", ffprobe: "FFprobe",
  extractor: "DeepFaceLab", me: "ME", tae: "TAEQI2.1", codec: "TAEQI2.1 VAE",
  detector: "S3FD", landmarks: "2DFAN", yolo: "YOLO26s", tufa: "TUFA", sface: "SFace",
  xseg: "XSeg", xsegData: "XSeg 元数据",
};
const states = {
  passed: "版本已确认", available: "可用", present: "文件存在", verified: "哈希通过",
  missing: "文件缺失", invalid: "文件异常", unknown: "未验证", timeout: "检测超时",
  failed: "运行失败", denied: "访问受限", unavailable: "不可用",
};
const remedies = [
  [["python", "torch"], "停止 WebUI 后，在项目启动器中选择“修复依赖”。"],
  [["cuda"], "确认显卡驱动和启动器中的 PyTorch 版本与显卡匹配。"],
  [["extractor", "me", "tae", "codec"], "检查项目更新和整合包中的内置资源。"],
  [["yolo", "tufa"], "如需使用可选检测器或关键点模型，请用安装器导入视觉资源包。"],
  [["ffmpeg", "ffprobe", "detector", "landmarks", "sface", "xseg", "xsegData"], "可通过“准备视觉依赖”检查并补齐资源。", "vision"],
];
const needsReview = item => !["passed", "available", "present", "verified"].includes(item.status);

export function ToolchainPanel({ online, runtime, onPrepareVision }) {
  const { t, language } = useI18n();
  const [report, setReport] = useState(null);
  const [checking, setChecking] = useState(false);
  const [failed, setFailed] = useState(false);
  async function runCheck() {
    setChecking(true);
    setFailed(false);
    try {
      const next = await runtimeApi.checkToolchain();
      if (!next?.items?.length || !Number.isFinite(Date.parse(next.checkedAt))) throw new Error();
      setReport(next);
    } catch {
      setFailed(true);
    } finally {
      setChecking(false);
    }
  }
  const issues = report?.items.filter(needsReview) ?? [];
  return <section className="toolchain" aria-label={t("工具链检查")}>
    <header>
      <div>
        <h3>{t("工具链检查")}</h3>
        <p>{t("检查本机环境、视频工具和内置资源。不会启动训练或安装依赖。")}</p>
      </div>
      <button type="button" className="button primary" disabled={!online || checking} onClick={runCheck}>
        <IconStethoscope size={16}/>{checking ? t("正在检查…") : failed ? t("重试检查") : report ? t("重新检查") : t("检查工具链")}
      </button>
    </header>
    <div role="status">
      {!online || failed ? <p className="needs-review">{!online ? t("本地服务离线，请重新连接后检查。") : t("未能完成检查，请重试。")}
        {report && t("当前显示上次结果。")}</p> : null}
      {report && <p className={issues.length ? "needs-review" : ""}>
        {new Date(report.checkedAt).toLocaleString(language === "zh" ? "zh-CN" : "en-US")} · {t("{count} 项", { count: report.items.length })} · {issues.length
          ? t("{count} 项需处理", { count: issues.length }) : t("未发现异常")}
      </p>}
    </div>
    {report && <>
      {remedies.map(([keys, hint, action]) => {
        const affected = issues.filter(item => keys.includes(item.key));
        return affected.length ? <div className="toolchain-hint" key={hint}>
          <strong>{affected.map(item => t(names[item.key])).join(" / ")}</strong>
          <span>{t(hint)}</span>
          {action === "vision" && onPrepareVision && <button type="button" className="button secondary"
            disabled={!online || checking || failed} onClick={onPrepareVision}>{t("配置依赖任务")}</button>}
        </div> : null;
      })}
      <ul>
        {report.items.map(item => {
          const caution = needsReview(item);
          const Icon = caution ? IconAlertTriangle : item.status === "present" ? IconFile : IconCheck;
          return <li key={item.key} className={caution ? "needs-review" : item.status === "present" ? "" : "checked"}>
            <Icon size={16}/><strong>{t(names[item.key] ?? item.key)}</strong><span>{t(states[item.status] ?? "未验证")}</span>
            {(item.version || item.file) && <code title={item.file}>{item.version || item.file}</code>}
          </li>;
        })}
      </ul>
      <p>{t("“文件存在”仅检查文件非空。哈希校验使用项目固定值。实际任务仍需通过前置检查。")}</p>
    </>}
    <details>
      <summary>{t("运行路径与安全边界")}</summary>
      <code>{runtime?.current?.dflRoot ?? t("未检测")}</code>
      <code>{runtime?.current?.python ?? t("Python 未检测")}</code>
      <p>{t("固定命令注册表 + ConPTY")} · {t("不执行、不解析 BAT；写操作需要本机会话")}</p>
    </details>
  </section>;
}
