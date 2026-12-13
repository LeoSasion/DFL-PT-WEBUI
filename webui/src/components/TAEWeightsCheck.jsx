import { useState } from "react";
import { useI18n } from "../i18n.jsx";
import { runtimeApi } from "../runtime/api.js";

// The caller keys this component by path. A late result for another file can
// never turn the current path green, even when its request finishes last.
export function TAEWeightsCheck({ info, path }) {
  const { t } = useI18n();
  const [check, setCheck] = useState(null);
  if (!info) return null;
  const status = check?.status ?? ((!path || path === info.path) ? info.status : "unverified");
  const failed = ["missing", "invalid", "error"].includes(status);
  const verify = async () => {
    setCheck({ status: "checking" });
    try {
      setCheck(await runtimeApi.verifyTaeWeights(path || ""));
    } catch (error) {
      setCheck({ status: "error", message: error.message });
    }
  };
  return <section className="tae-weight-check" aria-label={t("基础权重校验")}>
    <div>
      <span role="status" className={failed ? "wizard-field-error" : ""}>
        {status === "verified" ? t("权重大小和 SHA-256 已匹配") : status === "checking" ? t("正在校验权重…")
          : status === "missing" ? t("未找到基础权重，请放入指定位置或输入新路径。")
            : status === "invalid" ? t("权重不可读、大小或摘要不匹配。")
              : status === "error" ? t(check.message) : t("尚未校验此路径的权重")}
      </span>
      <button className="button secondary" type="button" disabled={status === "checking"} onClick={verify}>
        {failed ? t("重新校验权重") : t("校验权重")}
      </button>
    </div>
    <details open={failed || undefined}>
      <summary>{t("权重来源与安装位置")}</summary>
      <p>{t("从指定来源获取文件，放入默认位置或在上方填写本机绝对路径，再校验权重。")}</p>
      <p><a href={info.sourceUrl} rel="noreferrer" target="_blank">taeqi2_1.safetensors</a> · {t("{count} 字节", { count: info.expectedBytes })}</p>
      <p>{t("默认位置")} <code>{info.targetPath}</code></p>
      <p>{t("校验路径")} <code>{check?.path || path || info.path}</code></p>
      <p>SHA-256 <code>{info.expectedSha256}</code></p>
    </details>
  </section>;
}
