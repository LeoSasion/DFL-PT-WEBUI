import { reviewedPackage, upgradeBlock } from "../maintenance.js";
import sourcePin from "../../../../release/source-pin.json" with { type: "json" };

export function PackageInfo({ target, current }) {
  const known = reviewedPackage(target);
  return <>
    {current && <p>当前应用　{current.applicationVersion || "未验证"}　·　{current.sourceCommit || "来源未验证"}</p>}
    {current && !upgradeBlock(current, target) && <p>升级方向已核对。{target.upgradeFrom?.includes(current.sourceCommit)
      ? "当前提交在目标快照的前序提交清单中。" : "目标版本号高于当前版本。"}</p>}
    <p className="launcher-source-hash">目标应用　{target?.applicationVersion || "未验证"}<br />
      源码提交　{target?.sourceCommit || "未固定"}<br />ZIP SHA-256　{target?.archiveSha256 || "未固定"}</p>
    {known ? <>
      <dl className="package-features">
        <div><dt>素材准备</dt><dd>视频拆帧、人脸提取、相似组复核、隔离与恢复</dd></div>
        <div><dt>标注与训练</dt><dd>XSeg 遮罩、ME 与 TAEQI2.1 训练及续训</dd></div>
        <div><dt>合成与导出</dt><dd>1–20 帧小样、全片合成、视频封装、DFM 导出</dd></div>
      </dl>
      {target.sourceCommit === sourcePin.workstationGuideCommit
        ? <p>流程模板、交付中心和「空间与恢复」的操作步骤见随包的 docs/WORKSTATION_GUIDE.md。</p>
        : <p>请使用随包的 docs/USER_GUIDE.md。开发版教程中的流程模板、交付中心和新版「空间与恢复」未包含在此快照中。即使版本号相同，也请核对源码提交。</p>}
    </> : <p>此快照尚无核对过的功能清单。请按目标提交查阅随包文档，开发版教程可能与安装内容不同。</p>}
    {current ? <>
      <p><strong>升级影响　</strong>先保存并停止所有任务，关闭 WebUI 和传统终端。启动器备份后替换源码，移存已停用的文件，重新准备前端依赖并构建 WebUI。工作区、模型、本地配置和 Python 环境保留。</p>
      <p><strong>失败与回退　</strong>构建或检查失败时会尝试自动恢复原源码、前端依赖和构建。若中断，请保留 .launcher-install，重开启动器并选择「恢复未完成的升级」。成功归档后保留备份，不提供一键降级。</p>
    </> : <p>安装时会核对源码包摘要，按本机环境准备依赖。部分辅助资源需要手动获取。</p>}
  </>;
}
