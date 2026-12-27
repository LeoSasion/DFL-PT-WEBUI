import { useEffect, useState } from "react";
import {
  IconChevronRight,
  IconCircleCheck,
  IconCloudDownload,
  IconGlobe,
  IconLoader2,
  IconPlayerPlay,
  IconPlayerStop,
  IconSettings,
  IconShieldCheck,
  IconTerminal2,
} from "@tabler/icons-react";
import { CUDA_WORKING_STATES } from "../cuda-runtime.js";
import { PlainLog } from "./PlainLog.jsx";

function IdleTerminal({ logs, webuiRunning }) {
  return (
    <div className="terminal-fallback" role="log" aria-label="终端等待启动">
      <PlainLog lines={logs} compact />
      <div className="terminal-cursor-line">
        <span>{webuiRunning ? "WebUI 正在运行，可在浏览器中继续使用。" : "请从右侧选择“启动 WebUI”或“传统 BAT 模式”。"}</span>
      </div>
      <div className="terminal-help">启动器不会在打开时静默启动 WebUI。</div>
    </div>
  );
}

function TerminalPanel({ url, logs, webuiRunning }) {
  const [Surface, setSurface] = useState(null);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    if (!url || Surface) return;
    let active = true;
    setFailed(false);
    import("./InteractiveTerminal.jsx").then(module => {
      if (active) setSurface(() => module.InteractiveTerminal);
    }, () => { if (active) setFailed(true); });
    return () => { active = false; };
  }, [url, Surface, attempt]);
  if (!url) return <IdleTerminal logs={logs} webuiRunning={webuiRunning} />;
  if (Surface) return <Surface key={url} url={url} />;
  if (failed) return <div role="alert">终端界面加载失败。<button onClick={() => setAttempt(n => n + 1)}>重新加载终端</button></div>;
  return <div role="status">正在加载终端…</div>;
}

function ActionRow({
  icon: Icon,
  title,
  subtitle,
  primary,
  dangerOnHover,
  disabled,
  busy,
  onClick,
}) {
  const className = "action-row"
    + (primary ? " is-primary" : "")
    + (dangerOnHover ? " is-stop-action" : "");
  return (
    <button
      className={className}
      disabled={disabled || busy}
      onClick={onClick}
    >
      <span className="action-row__icon">
        {busy ? <IconLoader2 className="spin" size={19} /> : <Icon size={19} stroke={1.8} />}
      </span>
      <span className="action-row__copy">
        <strong>{title}</strong>
        {subtitle && <small>{subtitle}</small>}
      </span>
      <IconChevronRight className="action-row__chevron" size={16} />
    </button>
  );
}

function ReadySidebar({ state, busyAction, onAction }) {
  const runtimeBlocked = Boolean(busyAction) || state.environmentStatus === "changing" || CUDA_WORKING_STATES.has(state.cudaRuntime?.status) || Boolean(state.cudaRuntime?.canRecover);
  const hasTerminal = Boolean(state.terminalRunning || state.terminalUrl);
  const webuiAction = state.webuiRunning ? "openWebUi" : "startWebUi";
  const webuiPid = Number.isInteger(state.webuiPid) && state.webuiPid > 0
    ? `PID ${state.webuiPid}`
    : null;
  return (
    <aside className="ready-sidebar">
      <section>
        <h2>运行模式</h2>
        <div className="action-stack">
          <ActionRow
            icon={IconPlayerPlay}
            title={state.webuiRunning ? "打开 WebUI" : "启动 WebUI"}
            subtitle={state.webuiRunning ? (webuiPid || "本地服务在线") : "点击后启动本地服务与浏览器"}
            primary
            disabled={Boolean(busyAction) || (runtimeBlocked && !state.webuiRunning)}
            busy={busyAction === webuiAction}
            onClick={() => onAction(webuiAction)}
          />
          {state.webuiRunning && <ActionRow icon={IconPlayerStop} title="停止 WebUI"
            subtitle={webuiPid ? "仅在任务和写入结束后停止服务" : "无法确认管理器，请检查服务来源"}
            dangerOnHover disabled={Boolean(busyAction) || !webuiPid} busy={busyAction === "stopWebUi"}
            onClick={() => onAction("stopWebUi")} />}
          <ActionRow
            icon={IconTerminal2}
            title={hasTerminal ? "刷新终端状态" : "传统 BAT 模式"}
            subtitle={hasTerminal ? "检查会话是否结束，保留当前终端" : "进入原有命令行工作流"}
            disabled={runtimeBlocked}
            busy={busyAction === "openLegacy"}
            onClick={() => onAction(hasTerminal ? "inspectEnvironment" : "openLegacy")}
          />
        </div>
      </section>

      <section>
        <h2>环境工具</h2>
        <div className="action-stack action-stack--compact">
          <ActionRow icon={IconSettings} title="检查运行环境" subtitle="查看本地组件状态，不安装或修复" disabled={runtimeBlocked} busy={busyAction === "inspectEnvironment"} onClick={() => onAction("inspectEnvironment")} />
          <ActionRow icon={IconCloudDownload} title="下载新版启动器" subtitle="通过发行页升级；不会自动更新" disabled={Boolean(busyAction)} onClick={() => onAction("openExternal", { url: "https://github.com/LeoSasion/DFL-PT-WEBUI/releases" })} />
          <ActionRow icon={IconCloudDownload} title="升级应用 / 备份与回退" subtitle="升级到此启动器固定的源码快照" disabled={runtimeBlocked || state.webuiRunning || state.terminalRunning} busy={busyAction === "applyUpdate"} onClick={() => onAction("reviewUpgrade")} />
          {state.upgradePending && <ActionRow icon={IconShieldCheck} title="恢复未完成的升级" subtitle="用本地备份恢复原源码和构建" busy={busyAction === "rollbackUpdate"} onClick={() => onAction("rollbackUpdate")} />}
          <ActionRow icon={IconShieldCheck} title="修复依赖" disabled={runtimeBlocked || state.webuiRunning || state.terminalRunning} busy={busyAction === "repairDependencies"} onClick={() => onAction("reviewRepair")} />
          {(state.webuiRunning || state.terminalRunning) && <small>请先停止 WebUI 和传统终端，再修复或升级。</small>}
          <ActionRow icon={IconGlobe} title="PyTorch 官方运行包" subtitle="CUDA 随匹配的运行包安装" disabled />
        </div>
      </section>

      <section className="project-facts">
        <dl>
          <div><dt>项目目录</dt><dd title={state.projectDir}>{state.projectDir}</dd></div>
          {typeof state.extractionReady === "boolean" && <div><dt>默认提取资源</dt><dd>{state.extractionReady ? "已核验" : "待补齐 · 见运行环境检查"}</dd></div>}
          <div><dt>应用版本</dt><dd>{state.release?.applicationVersion || "未验证"}</dd></div>
          <div><dt>安装来源</dt><dd>{state.release?.installationSource || "未验证"}</dd></div>
          <div><dt>源码快照</dt><dd title={state.release?.sourceCommit}>{state.release?.sourceCommit || "未验证"}</dd></div>
          <div><dt>本地清单</dt><dd>{state.release?.sourceStatus === "content-verified" ? "清单内文件一致" : state.release?.sourceStatus === "modified-or-incomplete" ? "源码有改动或不完整" : "尚未验证"}</dd></div>
          <div><dt>安装回执</dt><dd>{{ matched: "版本与清单一致", missing: "未记录", unbound: "旧回执缺少清单摘要", mismatch: "与当前文件或版本不符" }[state.release?.receiptStatus] || "尚未验证"}</dd></div>
          <div><dt>源码包 SHA-256</dt><dd title={state.release?.archiveSha256}>{state.release?.archiveSha256 || "未记录"}</dd></div>
          <div><dt>最后检查</dt><dd>{state.lastCheck || "尚未检查"}</dd></div>
        </dl>
      </section>
    </aside>
  );
}

export function ReadyView({ state, logs, busyAction, onAction }) {
  return (
    <main className="ready-layout">
      <section className="terminal-panel panel-line">
        <header className="terminal-tabs">
          <h1>交互终端</h1>
          <span className="terminal-output-label">启动器与任务输出</span>
          <span className="terminal-mode"><IconTerminal2 size={14} />{state.terminalUrl ? "ConPTY" : "日志"}</span>
        </header>
        <div className="terminal-stage">
          <TerminalPanel url={state.terminalUrl} logs={logs} webuiRunning={state.webuiRunning} />
        </div>
      </section>
      <ReadySidebar state={state} busyAction={busyAction} onAction={onAction} />
      <footer className="status-rail">
        <span className="status-rail__healthy"><IconCircleCheck size={14} />本地运行</span>
        <span><IconTerminal2 size={14} />{state.terminalUrl ? "终端会话" : state.webuiRunning ? "WebUI 运行中" : "等待用户启动"}</span>
        <span className="status-rail__hint">{state.terminalUrl ? "使用终端菜单提示的快捷键" : "Tab 切换操作　Enter 确认"}</span>
      </footer>
    </main>
  );
}
