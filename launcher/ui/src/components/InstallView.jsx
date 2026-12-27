import {
  IconArrowRight,
  IconBrandGithub,
  IconBrandNodejs,
  IconCheck,
  IconChevronRight,
  IconCloudDownload,
  IconCpu2,
  IconDeviceDesktopBolt,
  IconExternalLink,
  IconGauge,
  IconGlobe,
  IconLoader2,
  IconSettings,
  IconTerminal2,
  IconTrash,
  IconX,
} from "@tabler/icons-react";
import { launcherBridge } from "../bridge.js";
import { BRAND_MARK } from "./TitleBar.jsx";
import { PlainLog } from "./PlainLog.jsx";

const STATUS_LABELS = {
  complete: "已完成",
  installed: "已安装",
  downloading: "正在下载",
  installing: "正在安装",
  checking: "正在检查",
  waiting: "等待中",
  pending: "等待中",
  error: "需要处理",
};

const STEP_COPY = [
  ["environment", "环境检测"],
  ["project", "获取项目"],
  ["dependencies", "安装依赖"],
  ["finish", "准备完成"],
];

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return "—";
  if (bytes < 1024 * 1024) return Math.round(bytes / 1024) + " KB";
  return (bytes / 1024 / 1024).toFixed(1) + " MB";
}

function formatProgress(item) {
  if (!Number.isFinite(item.downloaded) || !Number.isFinite(item.total)) {
    return item.detail || "";
  }
  return formatBytes(item.downloaded) + " / " + formatBytes(item.total);
}

function StepRail({ steps }) {
  const map = new Map((steps || []).map((step) => [step.id, step.status]));
  return (
    <aside className="step-rail">
      <nav aria-label="安装步骤">
        {STEP_COPY.map(([id, label], index) => {
          const status = map.get(id) || (index === 0 ? "active" : "upcoming");
          return (
            <div className={"step-rail__item is-" + status} key={id}>
              <span className="step-rail__index">
                {status === "complete" ? <IconCheck size={14} /> : index + 1}
              </span>
              <span>{label}</span>
            </div>
          );
        })}
      </nav>
      <img src={BRAND_MARK} alt="DFL-PT-WEBUI" className="brand-mark brand-mark--large" />
    </aside>
  );
}

function RuntimeIcon({ id }) {
  const props = { size: 22, stroke: 1.7 };
  if (id === "project" || id === "git") return <IconBrandGithub {...props} />;
  if (id === "node") return <IconBrandNodejs {...props} />;
  if (id === "cuda") return <IconDeviceDesktopBolt {...props} />;
  if (id === "cudnn") return <IconCpu2 {...props} />;
  if (id === "python") return <IconTerminal2 {...props} />;
  return <IconCloudDownload {...props} />;
}

function RuntimeStateIcon({ status }) {
  if (status === "installed" || status === "complete") {
    return <span className="runtime-state runtime-state--complete"><IconCheck size={15} /></span>;
  }
  if (status === "downloading" || status === "installing" || status === "checking") {
    return <span className="runtime-state runtime-state--working"><IconLoader2 size={16} /></span>;
  }
  if (status === "error") {
    return <span className="runtime-state runtime-state--error"><IconX size={15} /></span>;
  }
  return <span className="runtime-state runtime-state--waiting"><IconGauge size={16} /></span>;
}

function RuntimeRow({ item }) {
  const working = ["downloading", "installing", "checking"].includes(item.status);
  const pct = Number.isFinite(item.progress) ? Math.max(0, Math.min(100, item.progress)) : null;

  return (
    <article className={"runtime-row" + (working ? " is-working" : "") + (item.status === "error" ? " is-error" : "")}>
      <div className="runtime-row__kind">
        <RuntimeStateIcon status={item.status} />
        <span className="runtime-row__product"><RuntimeIcon id={item.id} />{item.label}</span>
      </div>
      <div className={"runtime-row__status is-" + item.status}>
        <strong>{STATUS_LABELS[item.status] || item.status}</strong>
        <small>{item.detail || (item.status === "installed" ? "可用" : "")}</small>
      </div>
      <div className="runtime-row__source">
        <small>来源</small>
        <span>{item.source || "官方固定来源"}</span>
      </div>
      <div className="runtime-row__evidence">
        {working ? (
          <>
            <div className="runtime-row__progress-meta">
              <strong>{pct === null ? "处理中" : Math.round(pct) + "%"}</strong>
              <span>{formatProgress(item)}</span>
            </div>
            <div className={"progress-track" + (pct === null ? " is-indeterminate" : "")}>
              <span style={pct === null ? undefined : { width: pct + "%" }} />
            </div>
          </>
        ) : item.link ? (
          <button className="text-action" onClick={() => launcherBridge.request("openExternal", { url: item.link })}>
            查看详情 <IconExternalLink size={13} />
          </button>
        ) : (
          <span className="runtime-row__dash">—</span>
        )}
      </div>
    </article>
  );
}

function InstallLog({ logs, onClear }) {
  return (
    <section className="install-log panel-line">
      <header className="section-bar">
        <span><IconChevronRight size={16} />安装终端</span>
        <button className="quiet-action" onClick={onClear}><IconTrash size={14} />清空</button>
      </header>
      <PlainLog lines={logs} />
    </section>
  );
}

export function InstallView({ state, logs, busy, actionError, onAction, onClearLogs }) {
  const hasError = state.runtimeItems.some((item) => item.status === "error");
  const upgradeRecovery = Boolean(state.upgradePending);
  const finish = upgradeRecovery && state.upgradeCanFinish;
  const runtimeRecovery = !upgradeRecovery && Boolean(state.runtimeRepairPending);
  const relocate = !upgradeRecovery && !runtimeRecovery && state.relocationPending;
  const resourcesPending = !relocate && !upgradeRecovery && !runtimeRecovery && state.resourcePreparation && !state.resourcePreparation.complete;
  const action = relocate ? "relocateRuntime" : finish ? "finishUpdate" : upgradeRecovery ? "rollbackUpdate" : runtimeRecovery || resourcesPending ? "repairDependencies" : hasError ? "retryBootstrap" : "runBootstrap";
  const actionLabel = relocate ? "离线修正 Python 路径" : finish ? "核验并完成升级" : upgradeRecovery ? "恢复未完成的升级" : runtimeRecovery ? "恢复运行环境" : resourcesPending ? "重试准备辅助资源" : hasError ? "重试安装" : state.projectReady ? "检查并准备环境" : "开始安装";
  const changing = busy || state.environmentStatus === "changing";

  return (
    <div className="install-layout">
      <StepRail steps={state.steps} />
      <main className="install-main">
        <div className="install-main__intro">
          <p className="eyebrow">首次运行 · 本地部署</p>
          <div className="install-heading">
            <h1>{relocate ? "便携环境已移动" : upgradeRecovery ? "升级尚未完成" : runtimeRecovery ? "运行环境需要恢复" : "准备本地运行环境"}</h1>
            {!relocate && !upgradeRecovery && !runtimeRecovery && !state.projectReady &&
              <button className="text-action" onClick={() => onAction("packageInfo")}>
                {state.upgradeTarget?.applicationVersion}　查看版本与功能 <IconChevronRight size={15} />
              </button>}
          </div>
          <p>{relocate ? "修正本机路径并验证现有运行环境，不下载或安装依赖。" : upgradeRecovery ? "请先恢复上次升级，再继续准备环境。模型、素材和训练进度保留。" : runtimeRecovery ? "请先恢复中断的运行环境准备，再继续使用项目。模型和素材保留。" : "首次安装会获取 DFL-PT-WEBUI 官方源码并准备独立运行环境；已有项目可直接检查或修复。"}</p>
          {upgradeRecovery ? <p className="install-recovery-message" role="status">{finish ? "升级已通过环境检查。将重新核对文件并完成归档，原备份保留。" : state.upgradeMessage || (state.upgradeCanRollback ? "已找到本项目的升级备份，可以恢复。" : "当前恢复记录不完整，请查看日志；暂时不能继续安装或覆盖现有项目。")}</p> : null}
          {actionError ? <p className="dialog-error" role="alert">{actionError}</p> : null}
        </div>

        <section className={"runtime-list panel-line" + (resourcesPending ? " resource-preparation" : "")} aria-label={resourcesPending ? "辅助资源准备" : "运行环境组件"}>
        {resourcesPending ? <>
          <h2>辅助资源需要处理</h2>
          <p>可自动获取的文件会先下载并校验。请按下方路径创建目录并保存手动文件，再点击“重试准备辅助资源”；已校验文件会复用。</p>
          {state.resourcePreparation.message ? <p role="alert">{state.resourcePreparation.message}</p> : null}
          {(state.resourcePreparation.failed || []).map((item) => <article className="resource-file" key={item.group + "/" + item.path}>
            <div><strong>{item.group} / {item.path}</strong><p>{item.manual ? "需要从官方页面手动获取" : "下载或校验失败，可重试"}</p>
              {item.manual ? <><p>保存到：<code>{state.projectDir}/{item.savePath}</code></p><p>文件大小：{formatBytes(item.sizeBytes)} · SHA-256：<code>{item.sha256}</code></p></> : null}
              <details><summary>查看失败原因</summary><p>{item.error}</p></details></div>
            {item.manual && item.url ? <button className="text-action" disabled={changing} onClick={() => launcherBridge.request("openExternal", { url: item.url })}>打开官方获取页面 <IconExternalLink size={13} /></button> : null}
          </article>)}
        </> : state.runtimeItems.map((item) => <RuntimeRow item={item} key={item.id} />)}
        </section>
        <InstallLog logs={logs} onClear={onClearLogs} />

        <footer className="install-footer">
          <div className="install-setting">
            <IconSettings size={17} />
            <span>安装目录</span>
            <code title={state.installPath}>{state.installPath}</code>
            <button disabled={changing || upgradeRecovery || runtimeRecovery || relocate} onClick={() => onAction("chooseInstallPath")}>更改</button>
          </div>
          <div className="install-setting install-setting--network">
            <IconBrandGithub size={17} />
            <span>源码</span>
            <button
              className="select-like"
              disabled
            >
              官方 GitHub 源码
            </button>
          </div>
          <div className="install-setting install-setting--mirror">
            <IconGlobe size={17} />
            <span>运行包</span>
            <select className="select-like" aria-label="运行包下载线路" value={state.mirror || "auto"}
              disabled={changing || upgradeRecovery}
              onChange={event => onAction("setMirror", { mirror: event.target.value })}>
              <option value="auto">自动选择</option>
              <option value="official">仅官方</option>
              <option value="china">国内优先</option>
            </select>
          </div>
          <button className="primary-action" disabled={changing || (upgradeRecovery && !finish && !state.upgradeCanRollback)} onClick={() => onAction(action)}>
            {changing && <IconLoader2 className="spin" size={17} />}
            {actionLabel}
            {!changing && <IconArrowRight size={17} />}
          </button>
          {resourcesPending && state.webuiReady && <button disabled={changing} onClick={() => onAction(state.webuiRunning ? "openWebUi" : "startWebUi")}>{state.webuiRunning ? "打开 WebUI" : "先启动 WebUI"}</button>}
          {resourcesPending && state.webuiRunning && <button disabled={changing || !state.webuiPid} onClick={() => onAction("stopWebUi")}>停止 WebUI</button>}
          {finish && state.upgradeCanRollback && <button disabled={changing} onClick={() => onAction("rollbackUpdate")}>回退到升级前版本</button>}
          <p className="install-path-hint">{upgradeRecovery || runtimeRecovery ? "当前项目目录保持不变，恢复完成后再继续准备环境。模型和素材保留。" : "项目文件将直接安装到以上目录。选择空文件夹时直接使用；选择磁盘根目录或非空文件夹时，自动使用 DFL-PT-WEBUI 子文件夹。已有项目将继续使用。"}</p>
        </footer>
      </main>
    </div>
  );
}
