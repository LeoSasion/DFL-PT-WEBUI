import {
  IconCircleCheck,
  IconMaximize,
  IconMinus,
  IconTool,
  IconX,
} from "@tabler/icons-react";
import { launcherBridge } from "../bridge.js";
import { launcherVersion } from "../release-version.js";

const BRAND_MARK = "assets/brand-mark.png";

export function TitleBar({ state }) {
  const runWindowAction = (action) => launcherBridge.request("window." + action);
  const beginWindowDrag = (event) => {
    if (event.button !== 0 || event.target.closest("button")) return;
    launcherBridge.request("window.drag").catch(() => {});
  };
  const recovering = state.upgradePending || state.runtimeRepairPending || state.cudaRuntime?.canRecover;
  const healthy = !recovering && state.mode === "ready" && state.environmentStatus === "ready";
  const label = state.environmentStatus === "error" ? "检查失败"
    : state.mode === "loading" ? "正在检查"
      : state.environmentStatus === "changing" ? "维护中"
        : recovering ? "等待恢复" : healthy ? "环境就绪" : state.projectReady ? "环境待准备" : "首次配置";

  return (
    <header className="titlebar" data-drag-region onPointerDown={beginWindowDrag}>
      <div className="titlebar__brand" data-drag-region>
        <img src={BRAND_MARK} alt="" className="brand-mark brand-mark--small" />
        <strong>DFL-PT-WEBUI 启动器</strong>
        <small>{state.release?.launcherVersion || launcherVersion}</small>
        <span className="titlebar__divider" />
        <span className={"titlebar__state " + (healthy ? "is-healthy" : "is-warning")}>
          {healthy ? <IconCircleCheck size={15} /> : <IconTool size={15} />}
          {label}
        </span>
      </div>
      <div className="window-actions">
        <button aria-label="最小化" onClick={() => runWindowAction("minimize")}>
          <IconMinus size={16} />
        </button>
        <button aria-label="最大化" onClick={() => runWindowAction("maximize")}>
          <IconMaximize size={14} />
        </button>
        <button className="window-actions__close" aria-label="关闭" onClick={() => runWindowAction("close")}>
          <IconX size={16} />
        </button>
      </div>
    </header>
  );
}

export { BRAND_MARK };
