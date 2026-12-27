import { CUDA_WORKING_STATES, projectDirectory, sameProject } from "./cuda-runtime.js";
import sourcePin from "../../../release/source-pin.json" with { type: "json" };

// These notes were checked against this exact Git snapshot. A new pin needs
// its own review even when the human-readable version string is unchanged.
export function reviewedPackage(target) {
  // The launcher pin is written after the application commit. Keeping the
  // reviewed guide reference there avoids putting a commit ID inside itself.
  return Boolean(target?.sourceCommit)
    && (target.sourceCommit === "86bec04ee55f45f73332465f12266584d42e8c5e"
      || target.sourceCommit === sourcePin.workstationGuideCommit)
    && target.sourceCommit === sourcePin.sourceCommit
    && target.applicationVersion === sourcePin.applicationVersion
    && target.archiveSha256 === sourcePin.archiveSha256;
}

function numericVersion(value) {
  const match = /^(\d+)\.(\d+)\.(\d+)(?:-[a-zA-Z0-9.-]+)?$/.exec(value);
  const parts = match?.slice(1).map(Number);
  return parts?.every(n => n <= 2147483647) ? parts : null;
}

export function upgradeBlock(current, target) {
  const from = numericVersion(current?.applicationVersion);
  const to = numericVersion(target?.applicationVersion);
  if (!from || !to) return "版本无法确认，请检查安装回执与启动器来源。";
  if (current.sourceCommit === target.sourceCommit) return "已是目标提交，无需升级。";
  for (let i = 0; i < 3; i++) {
    if (to[i] > from[i]) return null;
    if (to[i] < from[i]) return "目标版本旧于当前版本，已阻止降级。";
  }
  if (current.receiptStatus !== "matched" || current.sourceStatus !== "content-verified"
      || !/^[a-f0-9]{40}$/.test(current.sourceCommit))
    return "同版本升级需要可核验的当前提交和安装回执。";
  if (!Array.isArray(target.upgradeFrom) || !target.upgradeFrom.includes(current.sourceCommit))
    return "版本号相同，目标未声明可从当前提交升级。已阻止覆盖，请核对新版启动器。";
  return null;
}

export function maintenanceBlock(state, review) {
  if (!sameProject(projectDirectory(state), review.project)) return "项目目录已变化，请关闭后重新检查。";
  if (state.upgradePending) return "请先恢复未完成的源码升级。";
  if (state.runtimeRepairPending || state.cudaRuntime?.canRecover) return "请先恢复未完成的运行环境维护。";
  if (state.environmentStatus === "changing" || CUDA_WORKING_STATES.has(state.cudaRuntime?.status)) return "运行环境正在变更，请等待完成。";
  if (state.webuiRunning || state.terminalRunning) return "请先保存并结束任务，关闭 WebUI 和传统终端。";
  if (state.environmentStatus !== "ready" || state.projectReady === false) return "环境状态已变化，请重新检查并按提示恢复。";
  if (review.kind === "upgrade") {
    if (state.gitWorkingCopy) return "当前目录是 Git 工作副本。请使用已审查的固定提交升级，启动器不会覆盖此目录。";
    const target = state.upgradeTarget;
    if (!/^[a-f0-9]{40}$/i.test(target?.sourceCommit) || !/^[a-f0-9]{64}$/i.test(target?.archiveSha256)) {
      return "此启动器缺少完整的固定来源记录，请先获取新版启动器。";
    }
    if (target.sourceCommit !== review.commit || target.archiveSha256 !== review.digest) return "升级目标已变化，请重新核对版本。";
    return upgradeBlock(state.release, target);
  }
  return null;
}
