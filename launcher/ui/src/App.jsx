import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { InstallView } from "./components/InstallView.jsx";
import { ReadyView } from "./components/ReadyView.jsx";
import { TitleBar } from "./components/TitleBar.jsx";
import { Dialog } from "./components/Dialog.jsx";
import { PackageInfo } from "./components/PackageInfo.jsx";
import { CudaRuntimeNotice } from "./components/CudaRuntimeNotice.jsx";
import { CUDA_MUTATIONS, CUDA_WORKING_STATES, cleanupRuntime, cudaActionBlocked, formatRuntimeBytes, projectDirectory, runtimeLabel, sameProject, scopeCudaRuntime } from "./cuda-runtime.js";
import { launcherBridge, previewState } from "./bridge.js";
import { maintenanceBlock } from "./maintenance.js";

const PROJECT_MAINTENANCE = new Set(["runBootstrap", "retryBootstrap", "repairDependencies", "applyUpdate", "finishUpdate", "relocateRuntime", "rollbackUpdate"]);

function normalizeState(input) {
  const fallback = previewState();
  if (!input || typeof input !== "object") return fallback;
  return {
    ...fallback,
    ...input,
    steps: Array.isArray(input.steps) ? input.steps : fallback.steps,
    runtimeItems: Array.isArray(input.runtimeItems) ? input.runtimeItems : fallback.runtimeItems,
    cudaRuntime: scopeCudaRuntime(input.cudaRuntime, projectDirectory(input)),
  };
}

function normalizeLog(entry) {
  if (typeof entry === "string") return { text: entry };
  return { ...entry, text: entry.text || entry.line || entry.message || "" };
}

export function App() {
  const initial = useMemo(() => previewState(), []);
  const [state, setState] = useState(() => normalizeState(initial));
  const [logs, setLogs] = useState(() => initial.logs || []);
  const [loadError, setLoadError] = useState("");
  const [loading, setLoading] = useState(false);
  const [busyAction, setBusyAction] = useState("");
  const [failedStep, setFailedStep] = useState("unknown");
  const [feedback, setFeedback] = useState(null);
  const [copied, setCopied] = useState(false);
  const [maintenance, setMaintenance] = useState(null);
  const [cleanupReview, setCleanupReview] = useState(null);
  const [runtimeManager, setRuntimeManager] = useState(null);
  const [actionError, setActionError] = useState("");
  const [cudaError, setCudaError] = useState("");
  const [checkingCuda, setCheckingCuda] = useState(false);
  const stateRef = useRef(state);
  const busyRef = useRef("");
  const cudaRevision = useRef(0);
  const checkInFlight = useRef(0);
  const checkSequence = useRef(0);
  const projectEpoch = useRef(0);
  const cleanupSeen = useRef(new Set());
  const feedbackTrigger = useRef(null);
  stateRef.current = state;
  const mounted = useRef(true);
  const stateRead = useRef(0);

  const commitState = useCallback((update) => {
    const current = stateRef.current;
    const next = typeof update === "function" ? update(current) : update;
    if (!sameProject(projectDirectory(current), projectDirectory(next))) {
      setMaintenance(null);
      projectEpoch.current += 1;
      checkSequence.current += 1;
      checkInFlight.current = 0;
      setCheckingCuda(false);
      setCudaError("");
      setActionError("");
    }
    stateRef.current = next;
    setState(next);
  }, []);

  // Initial load, folder selection and failed maintenance need a full snapshot.
  // A recovery flag or a resource failure must not leak into a later snapshot.
  const loadState = useCallback(async (method = "getState", expectedProject = "") => {
    const id = ++stateRead.current;
    setLoading(true);
    setLoadError("");
    try {
      const result = await launcherBridge.request(method);
      if (!mounted.current || id !== stateRead.current) return;
      const next = result?.state || result;
      if (!["ready", "install"].includes(next?.mode) || !projectDirectory(next)
        || (expectedProject && !sameProject(expectedProject, projectDirectory(next)))) {
        throw new Error("项目状态未能确认，请重新读取。");
      }
      cudaRevision.current += 1;
      commitState(normalizeState(next));
      if (Array.isArray(next.logs)) setLogs(next.logs.map(normalizeLog));
    } catch (error) {
      if (mounted.current && id === stateRead.current) {
        const message = error?.message || "未能读取本地状态。";
        if (stateRef.current.terminalUrl) setActionError(message);
        else setLoadError(message);
      }
    } finally {
      if (mounted.current && id === stateRead.current) setLoading(false);
    }
  }, [commitState]);

  useEffect(() => {
    mounted.current = true;
    const offState = launcherBridge.on("state", (next) => {
      if (next?.mode && next.projectDir) {
        stateRead.current += 1;
        setLoading(false);
        setLoadError("");
      }
      cudaRevision.current += 1;
      commitState((current) => normalizeState({ ...current, ...next }));
    });
    const offProgress = launcherBridge.on("progress", (progress) => {
      commitState((current) => ({
        ...current,
        runtimeItems: current.runtimeItems.map((item) => item.id === progress.id ? { ...item, ...progress } : item),
      }));
    });
    const offLog = launcherBridge.on("log", (entry) => {
      setLogs((current) => [...current.slice(-499), normalizeLog(entry)]);
    });
    const offCuda = launcherBridge.on("cudaRuntime", (patch) => {
      if (!patch || (launcherBridge.isNative && !patch.projectDir)
        || (patch.projectDir && !sameProject(patch.projectDir, projectDirectory(stateRef.current)))) return;
      cudaRevision.current += 1;
      commitState((current) => ({ ...current, cudaRuntime: scopeCudaRuntime({ ...current.cudaRuntime, ...patch }, projectDirectory(current)) }));
    });

    loadState();

    return () => {
      mounted.current = false;
      stateRead.current += 1;
      offState();
      offProgress();
      offLog();
      offCuda();
    };
  }, [commitState, loadState]);

  const refreshCuda = useCallback(async (manual = false) => {
    if (!mounted.current || checkInFlight.current || busyRef.current || document.hidden) return false;
    const current = stateRef.current;
    if (cudaActionBlocked(current, false) || CUDA_WORKING_STATES.has(current.cudaRuntime?.status)) return false;
    if (current.upgradePending || current.runtimeRepairPending || (current.mode !== "ready" && !current.projectReady)) return false;
    const project = projectDirectory(current);
    const epoch = projectEpoch.current;
    const revision = cudaRevision.current;
    const requestId = ++checkSequence.current;
    checkInFlight.current = requestId;
    setCheckingCuda(true);
    try {
      const result = await launcherBridge.request("checkCudaRuntime", { force: manual === true });
      if (!mounted.current || busyRef.current || revision !== cudaRevision.current
        || epoch !== projectEpoch.current || !sameProject(project, projectDirectory(stateRef.current))
        || (result?.projectDir && !sameProject(result.projectDir, project))) return false;
      if (result && Object.hasOwn(result, "cudaRuntime")) {
        if (result.cudaRuntime?.projectDir && !sameProject(result.cudaRuntime.projectDir, project)) return false;
        cudaRevision.current += 1;
        commitState((value) => ({ ...value, cudaRuntime: scopeCudaRuntime(result.cudaRuntime, project) }));
        setCudaError("");
      }
      return true;
    } catch (error) {
      // Keep an actionable previous result; an unavailable first check is honest.
      if (mounted.current && epoch === projectEpoch.current && revision === cudaRevision.current && !stateRef.current.cudaRuntime) {
        commitState((value) => ({ ...value, cudaRuntime: scopeCudaRuntime({ status: "unavailable", message: "环境检查暂时不可用，请重新检测。" }, project) }));
      }
      if (manual === true && mounted.current && epoch === projectEpoch.current && revision === cudaRevision.current) {
        setCudaError(error?.message || "环境检查未完成，请重试。上次检测结果继续保留。");
      }
      return false;
    } finally {
      if (checkInFlight.current === requestId) {
        checkInFlight.current = 0;
        if (mounted.current) setCheckingCuda(false);
      }
    }
  }, [commitState]);

  useEffect(() => {
    const timer = window.setInterval(refreshCuda, 20000);
    const visibility = () => { if (!document.hidden) refreshCuda(); };
    window.addEventListener("focus", refreshCuda);
    document.addEventListener("visibilitychange", visibility);
    return () => { window.clearInterval(timer); window.removeEventListener("focus", refreshCuda); document.removeEventListener("visibilitychange", visibility); };
  }, [refreshCuda]);

  useEffect(() => {
    const runtime = state.cudaRuntime;
    if (runtime?.status !== "cleanup-choice" || runtime.canRecover || !runtime.transactionId || busyAction || feedback || maintenance || cleanupReview || runtimeManager) return;
    const key = (state.projectDir || state.installPath) + ":" + runtime.transactionId;
    if (cleanupSeen.current.has(key)) return;
    cleanupSeen.current.add(key);
    setActionError("");
    setCudaError("");
    setCleanupReview({ ...cleanupRuntime(runtime), projectKey: projectDirectory(state) });
  }, [state.cudaRuntime, state.projectDir, state.installPath, busyAction, feedback, maintenance, cleanupReview, runtimeManager]);

  useEffect(() => {
    if (cleanupReview && (!sameProject(cleanupReview.projectKey, projectDirectory(state))
      || state.cudaRuntime?.canRecover || (!busyAction && !cleanupRuntime(state.cudaRuntime, cleanupReview.transactionId)))) {
      setCleanupReview(null);
    }
    if (runtimeManager && (!sameProject(runtimeManager.projectKey, projectDirectory(state)) || state.cudaRuntime?.canRecover)) setRuntimeManager(null);
  }, [cleanupReview, runtimeManager, state.projectDir, state.installPath, state.cudaRuntime, busyAction]);

  const runAction = useCallback(async (method, parameters = {}) => {
    if (busyRef.current) return false;
    if (CUDA_MUTATIONS.has(method) && method !== "keepCudaRuntime" && cudaActionBlocked(stateRef.current, false)) return false;
    const project = projectDirectory(stateRef.current);
    const epoch = projectEpoch.current;
    if (CUDA_MUTATIONS.has(method) && !sameProject(parameters.expectedProjectDir, project)) return false;
    if (method === "prepareFeedback") feedbackTrigger.current = document.activeElement;
    busyRef.current = method;
    cudaRevision.current += 1;
    setBusyAction(method);
    setActionError("");
    if (CUDA_MUTATIONS.has(method)) setCudaError("");
    try {
      const result = await launcherBridge.request(method, {
        installPath: stateRef.current.installPath,
        mirror: stateRef.current.mirror,
        ...(PROJECT_MAINTENANCE.has(method) || ["openWebUi", "stopWebUi"].includes(method) ? { expectedProjectDir: project } : {}),
        ...(method === "stopWebUi" ? { expectedPid: String(stateRef.current.webuiPid) } : {}),
        ...parameters,
      });
      if (!mounted.current || ((CUDA_MUTATIONS.has(method) || method === "inspectEnvironment") && (epoch !== projectEpoch.current || !sameProject(project, projectDirectory(stateRef.current))))) return false;
      if (method === "chooseInstallPath" && launcherBridge.isNative) {
        if (!result?.cancelled) await loadState("getState", result?.projectDir);
        return true;
      }
      if (method === "prepareFeedback") { setFeedback(result); setCopied(false); return true; }
      if (result && result.state) {
        commitState((current) => normalizeState({ ...current, ...result.state }));
      } else if (result && typeof result === "object") {
        commitState((current) => normalizeState({ ...current, ...result }));
      }
      return true;
    } catch (error) {
      if (!mounted.current || (CUDA_MUTATIONS.has(method) && epoch !== projectEpoch.current)) return false;
      if (launcherBridge.isNative && PROJECT_MAINTENANCE.has(method) && epoch === projectEpoch.current) {
        // Installation can leave a resource receipt or recovery journal even
        // when the command rejected. Inspect once, never repeat the write.
        await loadState("inspectEnvironment", project);
        if (!mounted.current || epoch !== projectEpoch.current) return false;
        if (stateRef.current.mode === "install") setMaintenance(null);
      }
      setActionError(error?.message || "操作未完成，请重试。");
      if (CUDA_MUTATIONS.has(method)) setCudaError(error?.message || "运行环境操作未完成，请重试。");
      setFailedStep(method.includes("Update") ? "upgrade" : method.includes("repair") || CUDA_MUTATIONS.has(method) ? "repair" : method.includes("WebUi") ? "start" : PROJECT_MAINTENANCE.has(method) ? "install" : "unknown");
      setLogs((current) => [...current, {
        level: "error",
        time: new Date().toLocaleTimeString("zh-CN", { hour12: false }),
        tag: "ERROR",
        text: error && error.message ? error.message : "操作未完成，请查看终端详情。",
      }]);
      return false;
    } finally {
      busyRef.current = "";
      if (mounted.current) setBusyAction("");
    }
  }, [commitState, loadState]);

  const onAction = useCallback((method, parameters = {}) => {
    if (method === "checkCudaRuntime") return refreshCuda(true);
    if (method === "packageInfo") {
      setMaintenance({ kind: "package" });
      return;
    }
    if (["reviewUpgrade", "reviewRepair", "inspectEnvironment"].includes(method)) {
      if (busyRef.current) return;
      const current = stateRef.current;
      setActionError("");
      setMaintenance({
        kind: method === "reviewUpgrade" ? "upgrade" : method === "reviewRepair" ? "repair" : "inspect",
        project: projectDirectory(current), commit: current.upgradeTarget?.sourceCommit,
        digest: current.upgradeTarget?.archiveSha256,
      });
      if (method === "inspectEnvironment") return runAction(method);
      return;
    }
    return runAction(method, parameters);
  }, [runAction, refreshCuda]);

  const reviewCleanup = useCallback((runtime, transactionId) => {
    const selected = cleanupRuntime(stateRef.current.cudaRuntime, transactionId || runtime.transactionId);
    if (!selected || !sameProject(runtime.projectDir, projectDirectory(stateRef.current))) return;
    setActionError("");
    setRuntimeManager(null);
    setCleanupReview({ ...selected, projectKey: runtime.projectDir });
  }, []);
  const finishCleanup = async (remove) => {
    if (!cleanupReview || !cleanupReview.transactionId) return;
    const live = cleanupRuntime(stateRef.current.cudaRuntime, cleanupReview.transactionId);
    if (!live || (!remove && live.deleting) || (remove && !live.canDelete)) return;
    const succeeded = await runAction(remove ? "deleteCudaRuntime" : "keepCudaRuntime", {
      transactionId: cleanupReview.transactionId,
      expectedProjectDir: cleanupReview.projectKey,
      ...(remove ? { confirmed: true } : {}),
    });
    if (succeeded) setCleanupReview(null);
  };
  const liveCleanup = cleanupRuntime(state.cudaRuntime, cleanupReview?.transactionId);
  const upgrade = maintenance?.kind === "upgrade";
  const inspecting = maintenance?.kind === "inspect";
  const packageInfo = maintenance?.kind === "package";
  const blocked = maintenance && !inspecting && !packageInfo ? maintenanceBlock(state, maintenance) : null;
  const confirmMaintenance = async () => {
    if (!maintenance || inspecting || maintenanceBlock(stateRef.current, maintenance)) return;
    if (await runAction(upgrade ? "applyUpdate" : "repairDependencies", { expectedProjectDir: maintenance.project })) {
      setMaintenance(null);
    }
  };

  if (state.mode === "loading" || loadError || (loading && !busyAction && !state.terminalUrl)) {
    return <div className="launcher-shell">
      <TitleBar state={{ mode: "loading", environmentStatus: loadError ? "error" : "checking" }} />
      <main className="launcher-loading">
        {loadError ? <>
          <p role="alert">无法确认当前项目。{loadError}</p>
          <button className="primary-action" onClick={() => loadState("inspectEnvironment")}>重新读取状态</button>
        </> : <p role="status">正在检查本地项目和运行环境…</p>}
      </main>
    </div>;
  }

  const content = state.mode === "install"
    ? (
      <InstallView
        state={state}
        logs={logs}
        busy={Boolean(busyAction) || state.environmentStatus === "changing" || Boolean(state.cudaRuntime?.canRecover) || CUDA_WORKING_STATES.has(state.cudaRuntime?.status)}
        actionError={actionError}
        onAction={onAction}
        onClearLogs={() => setLogs([])}
      />
    )
    : <ReadyView state={state} logs={logs} busyAction={busyAction} onAction={onAction} />;

  return (
    <div className={"launcher-shell mode-" + state.mode}>
      <TitleBar state={state} />
      <div className="launcher-workspace">
        {!state.upgradePending && !state.runtimeRepairPending && <CudaRuntimeNotice state={state} busyAction={busyAction} checking={checkingCuda}
          error={cudaError}
          onAction={onAction} onReviewCleanup={reviewCleanup} onManageRetained={(runtime) => setRuntimeManager({ projectKey: runtime.projectDir })} />}
        {state.environmentStatus === "changing" && !busyAction &&
          <div className="launcher-refresh" role="status">上次检查时项目正在维护。
            <button className="text-action" onClick={() => loadState("inspectEnvironment")}>刷新维护状态</button>
          </div>}
        {state.mode === "ready" && actionError && !cudaError && !feedback && !cleanupReview && !maintenance &&
          <p role="alert" className="dialog-error launcher-refresh">{actionError}</p>}
        {content}
      </div>
      <div className="feedback-entry"><button disabled={Boolean(busyAction)} onClick={() => runAction("prepareFeedback", { step: failedStep })}>准备反馈信息</button><small>预览后复制，自行提交 Issue</small><details><summary>应用 {state.release?.applicationVersion || "未验证"} · 版本来源</summary><p>安装来源：{state.release?.installationSource || "未验证"}</p><p>源码快照：{state.release?.sourceCommit || "未验证"}</p></details></div>
      {packageInfo && <Dialog title="首次安装的版本与功能" onClose={() => setMaintenance(null)}
        actions={<button data-autofocus onClick={() => setMaintenance(null)}>关闭</button>}>
        <PackageInfo target={state.upgradeTarget} />
      </Dialog>}
      {maintenance && !packageInfo && <Dialog title={inspecting ? "运行环境检查" : upgrade ? "升级到启动器固定的应用版本" : "确认修复依赖"}
        busy={Boolean(busyAction)} onClose={() => setMaintenance(null)} actions={<>
        <button data-autofocus disabled={Boolean(busyAction)} onClick={() => setMaintenance(null)}>{inspecting ? "关闭" : "取消"}</button>
        {inspecting ? <button disabled={Boolean(busyAction)} onClick={() => runAction("inspectEnvironment")}>再次检查</button>
          : <button disabled={Boolean(busyAction || blocked)} onClick={confirmMaintenance}>{upgrade ? "备份并升级" : "确认修复"}</button>}
      </>}>
        <p className="launcher-source-hash">项目目录　{maintenance.project}</p>
        {inspecting ? busyAction ? <p role="status">正在核对本地组件…</p> : !actionError && <>
          {state.runtimeItems.length ? state.runtimeItems.map(item => <p key={item.id}>
            <strong>{item.label} · {item.ready ? "已就绪" : "待检查"}</strong>　{item.detail}</p>) : <p>暂时没有组件检查结果。</p>}
          {state.environmentStatus !== "ready" && <p>关闭后可在准备页面查看需要恢复或安装的项目。</p>}
        </> : upgrade ? <PackageInfo target={state.upgradeTarget} current={state.release || {}} />
          : <p>将重新校验本地运行环境，按需下载和修复依赖，并重新构建 WebUI。请先保存并结束所有任务。</p>}
        {blocked && <p className="dialog-error" role="alert">{blocked}</p>}
        {actionError ? <p className="dialog-error" role="alert">{actionError}</p> : null}
      </Dialog>}
      {feedback && <Dialog title="反馈信息预览" returnFocus={feedbackTrigger.current} onClose={() => setFeedback(null)} description="仅准备本地摘要。请检查后复制；不会自动上传日志、媒体、模型或 API Key。" actions={<>
        <button data-autofocus onClick={() => setFeedback(null)}>关闭</button>
        <button onClick={async () => { try { await navigator.clipboard.writeText(feedback.preview || ""); setActionError(""); setCopied(true); } catch { setCopied(false); setActionError("复制失败，请选中下方摘要后手动复制。"); } }}>{copied ? "已复制" : "复制反馈摘要"}</button>
        <button onClick={() => runAction("openExternal", { url: feedback.issueUrl })}>打开 Issue 页面</button>
      </>}>
        {actionError && <p role="alert" className="dialog-error">{actionError}</p>}
        <textarea className="resize-none" readOnly aria-label="反馈摘要" value={feedback.preview || ""} rows={13} />
      </Dialog>}
      {runtimeManager && !feedback && !maintenance && !cleanupReview ? <Dialog key="runtime-manager" title="本项目保留的 CUDA 运行包"
        onClose={() => setRuntimeManager(null)} description="这里只管理本项目保留的旧运行包。当前使用的环境、模型和素材会保留。"
        actions={<button data-autofocus onClick={() => setRuntimeManager(null)}>关闭</button>}>
        <ul className="runtime-retained-list">{state.cudaRuntime?.retainedRuntimes.map((row) => <li key={row.transactionId}>
          <div><strong>{runtimeLabel(row.runtime)}</strong><p>{formatRuntimeBytes(row.bytes)} · {row.deleting ? "清理尚未完成，只能继续删除" : row.kept ? "已保留" : "等待保留或清理"}</p></div>
          <button disabled={Boolean(busyAction)} onClick={() => reviewCleanup(state.cudaRuntime, row.transactionId)}>{row.deleting ? "继续清理" : "查看清理选项"}</button>
        </li>)}</ul>
        {!state.cudaRuntime?.retainedRuntimes.length ? <p>没有需要管理的旧运行包。</p> : null}
      </Dialog> : null}
      {cleanupReview && !feedback && !maintenance ? <Dialog key={"runtime-cleanup:" + cleanupReview.transactionId} title={liveCleanup?.deleting ? "继续删除未完成的旧运行包？" : "是否删除原 CUDA 运行包？"}
        busy={Boolean(busyAction)} onClose={() => setCleanupReview(null)} className="runtime-cleanup-dialog"
        description={liveCleanup?.deleting ? "上次清理已经开始，旧运行包可能不完整，不能再次标记为保留。确认后继续清理剩余内容。" : `${runtimeLabel(cleanupReview.currentRuntime, cleanupReview.currentLabel)} 是当前使用的版本。你可以保留原版本，以便以后更换显卡时再次使用。`}
        actions={<>
          {liveCleanup?.deleting ? <button data-autofocus className="runtime-button" disabled={Boolean(busyAction)} onClick={() => setCleanupReview(null)}>稍后处理</button>
            : <button data-autofocus className="runtime-button" disabled={Boolean(busyAction)} onClick={() => finishCleanup(false)}>{busyAction === "keepCudaRuntime" ? "正在保存选择…" : "保留旧版"}</button>}
          <button className="runtime-button is-danger" disabled={cudaActionBlocked(state, busyAction) || !liveCleanup?.canDelete} onClick={() => finishCleanup(true)}>{busyAction === "deleteCudaRuntime" ? "正在删除旧版…" : liveCleanup?.deleting ? "继续删除旧版" : "删除旧版"}</button>
        </>}>
        <dl className="runtime-cleanup-facts"><div><dt>准备清理</dt><dd>{runtimeLabel(cleanupReview.retainedRuntime)}</dd></div><div><dt>{liveCleanup?.deleting ? "原运行包大小" : "可释放空间"}</dt><dd>{formatRuntimeBytes(cleanupReview.retainedBytes)}</dd></div></dl>
        <p>只清理本项目中选中的旧版 CUDA 运行包，模型、素材、训练进度和当前正在使用的版本都会保留。不会卸载显卡驱动或系统 CUDA。删除后，再次使用原版本需要重新下载。</p>
        {state.webuiRunning || state.terminalRunning ? <p className="dialog-error">请先保存并结束所有任务、终端和 WebUI，再删除旧版。</p> : null}
        {!liveCleanup?.canDelete && !busyAction ? <p className="dialog-error">当前环境暂不满足清理条件，请重新检测；旧运行包保持原状。</p> : null}
        {actionError ? <p className="dialog-error" role="alert">{actionError}</p> : null}
      </Dialog> : null}
    </div>
  );
}
