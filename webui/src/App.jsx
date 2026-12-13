import {
  lazy,
  memo,
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { AppShell, ProjectHeader, WorkflowBar } from "./components/Chrome.jsx";
import { TaskQueueDialog } from "./components/TaskQueue.jsx";
import "./components/DeskReview.css";
import { ToolFinder } from "./components/ToolFinder.jsx";
import "./components/ToolNavigation.css";
import { ConsoleDock } from "./components/ConsoleDock.jsx";
import { DeferredDialog, StopConfirmDialog, Toast, useDialogFocus } from "./components/Overlays.jsx";
import { BackgroundOperations } from "./components/BackgroundOperations.jsx";
import { ProjectSwitchDialog } from "./components/ProjectSwitchDialog.jsx";
import { WorkbenchGrid } from "./components/TrainingView.jsx";
import { selectTrainingJob, resolveSavedTrainingModel, modelNavigation, isReadyFaceModel, faceCommandFamily, evaluationContext,
  resolveModelAction, resumeModelParameters } from "./domain/training-context.js";
import { LoadingProgress, ProgressHud } from "./components/ProgressFeedback.jsx";
import {
  navigationWorkflowStages,
  pipelineTasks,
  workflowStageDestinations,
} from "./data/dashboard.js";
import { useI18n } from "./i18n.jsx";
import { runtimeApi } from "./runtime/api.js";
import { useRuntime } from "./runtime/useRuntime.js";
import { useWorkspaceRead } from "./runtime/useWorkspaceRead.js";
import { blockingExport } from "./domain/output-review.js";
import { useTrainingHistory } from "./runtime/useTrainingHistory.js";
import { activeJobStates as activeStates, isFailedJob } from "./domain/job-presentation.js";
import { currentTrainingIteration, getNextWorkflowStep, getUsageReadiness, getWorkflowArtifactState, getTrainingSaveStatus } from "./domain/workflow-readiness.js";
import { latestWorkflowJob } from "./domain/workflow-job-state.js";
import { createLocalizedJobSelector } from "./domain/localized-jobs.js";
import { FirstUseGuide } from "./components/FirstUseGuide.jsx";
import { ReleaseStrip, useReleaseInfo } from "./components/ReleaseFeedbackPanel.jsx";
import { nativeToolDestination } from "./domain/native-tool-links.js";

const pipelineCommandMap = {
  extract: ["src.extract_frames", "dst.extract_frames"],
  src: ["src.extract_faces"],
  dst: ["dst.extract_faces"],
  sort: ["src.sort_faces", "dst.sort_faces"],
  xseg: ["xseg.train", "xseg.apply_src", "xseg.apply_dst"],
  me: ["train.me", "train.tae"],
  merge: ["merge.me", "merge.tae"],
  export: ["encode.quality", "encode.mp4", "encode.mp4_lossless", "encode.master", "encode.avi", "encode.mov_lossless"],
};

const frameCommandFilter = (command) => ["src.extract_frames", "dst.extract_frames"].includes(command.id);
const faceCommandFilter = (command) => ["src.extract_faces", "dst.extract_faces"].includes(command.id);
const trainingCommandFilter = (command) => command.category === "training" || command.id === "model.import_me_tf";
const mergeCommandFilter = (command) => command.category === "merge" && !command.id.startsWith("merge.preview_");
const exportCommandFilter = (command) => ["model", "encode"].includes(command.category) && command.id !== "model.import_me_tf";

function lazyNamed(loader, exportName) {
  return lazy(() => loader().then((module) => ({ default: memo(module[exportName]) })));
}

const CommandCenterView = lazyNamed(() => import("./components/OperationsView.jsx"), "CommandCenterView");
const DatasetView = lazyNamed(() => import("./components/OperationsView.jsx"), "DatasetView");
const ModelSummaryAside = lazyNamed(() => import("./components/OperationsView.jsx"), "ModelSummaryAside");
const SettingsView = lazyNamed(() => import("./components/OperationsView.jsx"), "SettingsView");
const QualityDiagnosticsView = lazyNamed(() => import("./components/QualityDiagnosticsView.jsx"), "QualityDiagnosticsView");
const ToolLabView = lazyNamed(() => import("./components/ToolLabView.jsx"), "ToolLabView");
const WorkspaceView = lazyNamed(() => import("./components/WorkspaceView.jsx"), "WorkspaceView");
const ExportView = lazyNamed(() => import("./components/ExportView.jsx"), "ExportView");
const MergePreviewPanel = lazyNamed(() => import("./components/MergePreviewPanel.jsx"), "MergePreviewPanel");
const RoleSelectionView = lazyNamed(() => import("./components/RoleGroupingPanel.jsx"), "RoleSelectionView");
const NewTaskDialog = lazyNamed(() => import("./components/NewTaskDialog.jsx"), "NewTaskDialog");
const ProjectPickerDialog = lazyNamed(() => import("./components/ProjectPickerDialog.jsx"), "ProjectPickerDialog");
const MemoWorkbenchGrid = memo(WorkbenchGrid);

function workspaceTaskReady(taskId, workspace) {
  if (!workspace) return false;
  const readiness = workspace.readiness ?? {};
  const datasets = workspace.datasets ?? {};
  if (taskId === "extract") return Boolean(readiness.frames);
  if (taskId === "src") return (datasets.srcFaces?.count ?? 0) > 0;
  if (taskId === "dst") return (datasets.dstFaces?.count ?? 0) > 0;
  if (taskId === "sort") return Boolean(workspace.roles?.src?.current && workspace.roles?.dst?.current);
  if (taskId === "xseg") return Boolean(readiness.xseg);
  if (taskId === "me") return workspace.models?.some(isReadyFaceModel) ?? Boolean(readiness.me || readiness.tae);
  if (taskId === "merge") return Boolean(readiness.merged);
  if (taskId === "export") return Boolean(readiness.encoded);
  return false;
}

function ModelChoiceDialog({ models, action, state, onPick, onCancel, onRecovery }) {
  const { t } = useI18n();
  const { dialogRef, initialFocusRef } = useDialogFocus(true, onCancel);
  const [value, setValue] = useState("");
  const choices = models.filter(isReadyFaceModel);
  if (!choices.length && action === "train") choices.push({ type: "ME", name: "" }, { type: "TAE", name: "" });
  const selected = choices.find(model => `${model.type}:${model.name}` === value);
  return <div className="modal-backdrop" role="presentation">
    <section className="modal-card stop-dialog" ref={dialogRef} role="dialog" aria-modal="true" aria-labelledby="model-choice-title">
      <h2 id="model-choice-title">{t("请选择要使用的模型")}</h2>
      {state === "missing" && <p>{t("原模型未找到，请重新选择模型")}</p>}
      {state === "recovery" && <p>{t("上次恢复未完成，请先在工作区重试恢复。")}</p>}
      {choices.length ? <label className="wizard-field"><span>{t("使用模型")}</span>
        <select ref={initialFocusRef} value={value} onChange={event => setValue(event.target.value)}>
          <option value="">{t("请选择模型")}</option>
          {choices.map(model => <option key={`${model.type}:${model.name}`} value={`${model.type}:${model.name}`}>
            {model.type === "TAE" ? "TAEQI2.1" : "ME"} · {model.name || t("新建训练")}
          </option>)}
        </select>
      </label> : <p>{t("还没有可用模型")}</p>}
      <footer>
        <button type="button" className="button secondary" onClick={onCancel}>{t("取消")}</button>
        {state === "recovery" && <button type="button" className="button secondary" onClick={onRecovery}>{t("查看模型恢复点")}</button>}
        {choices.length > 0 && <button type="button" className="button primary" disabled={!selected} onClick={() => onPick(selected)}>{t("下一步")}</button>}
      </footer>
    </section>
  </div>;
}

export function App() {
  const runtime = useRuntime();
  const releaseState = useReleaseInfo(runtime.serviceState);
  const usageReadiness = useMemo(() => getUsageReadiness({ serviceState: runtime.serviceState, health: runtime.health, telemetry: runtime.telemetry, release: releaseState.release }), [runtime.serviceState, runtime.health, runtime.telemetry, releaseState.release]);
  const {
    control,
    preflight,
    refresh: refreshRuntime,
    resize: resizeTerminal,
    selectJob,
    sendInput,
    startJob,
  } = runtime;
  const { language, localizeCommand, t } = useI18n();
  const [activeNav, setActiveNav] = useState("overview");
  const [selectedStage, setSelectedStage] = useState("train");
  const [activeTask, setActiveTask] = useState("me");
  const [previewRefresh, setPreviewRefresh] = useState(0);
  const [consoleCollapsed, setConsoleCollapsed] = useState(true);
  const [newTaskOpen, setNewTaskOpen] = useState(false);
  const [queueOpen, setQueueOpen] = useState(false);
  const [revealJob, setRevealJob] = useState(null);
  const openQueue = useCallback(() => setQueueOpen(true), []);
  const [finderScope, setFinderScope] = useState(null);
  useEffect(() => {
    const onKey = event => {
      if (event.defaultPrevented || event.isComposing || event.altKey || event.shiftKey ||
          !(event.ctrlKey || event.metaKey) || event.key.toLowerCase() !== "k" ||
          event.target.closest?.(".xterm") || document.querySelector('[aria-modal="true"], dialog[open]')) return;
      event.preventDefault();
      setFinderScope("all");
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  const [taskInitialStep, setTaskInitialStep] = useState("choice");
  const [projectPickerOpen, setProjectPickerOpen] = useState(false);
  const [trainingInputs, setTrainingInputs] = useState(null);
  const [stopTargetJobId, setStopTargetJobId] = useState(null);
  const [switchProject, setSwitchProject] = useState(null);
  const [taskType, setTaskType] = useState("src.extract_frames");
  const [taskDefaults, setTaskDefaults] = useState(null);
  const [modelChoice, setModelChoice] = useState(null);
  const [modelSelection, setModelSelection] = useState(null);
  const [recoveryRequest, setRecoveryRequest] = useState(null);
  const [roleSide, setRoleSide] = useState("src");
  const [xsegSide, setXsegSide] = useState("dst");
  const [xsegDirty, setXsegDirty] = useState(false);
  const workspaceScope = runtime.health?.runtime?.current?.workspace;
  const workspaceRefreshKey = useMemo(
    () => runtime.jobs.map((job) => `${job.id}:${job.state}:${job.endedAt ?? ""}:${Boolean(job.exitUnconfirmed)}`).join("|"),
    [runtime.jobs],
  );
  const inventoryRevision = useMemo(() => ({ workspaceScope, workspaceRefreshKey, service: runtime.serviceState }),
    [workspaceScope, workspaceRefreshKey, runtime.serviceState]);
  const { data: loadedWorkspace, loading: workspaceRefreshing, error: workspaceError, current: inventoryCurrent,
    refresh: refreshWorkspace, accept: setWorkspaceSnapshot } = useWorkspaceRead(runtimeApi.workspace, inventoryRevision);
  const workspaceSnapshot = loadedWorkspace?.root === workspaceScope ? loadedWorkspace : null;
  const [datasetFocus, setDatasetFocus] = useState(null);
  const [queueReview, setQueueReview] = useState(null);
  const [xsegFocus, setXsegFocus] = useState(null);
  const [toolFocus, setToolFocus] = useState(null);
  const [snapshotSummary, setSnapshotSummary] = useState(null);
  const [toast, setToast] = useState({ message: "", tone: "success" });
  const [pendingAction, setPendingAction] = useState(null);
  const [settingsFocus, setSettingsFocus] = useState(null);
  const navigationTouchedRef = useRef(false);
  const backgroundResultsTarget = useRef(null);

  useEffect(() => {
    if (!xsegDirty) return undefined;
    const handleBeforeUnload = (event) => {
      event.preventDefault();
      event.returnValue = "";
    };
    window.addEventListener("beforeunload", handleBeforeUnload);
    return () => window.removeEventListener("beforeunload", handleBeforeUnload);
  }, [xsegDirty]);

  const commands = useMemo(
    () => runtime.commands.map((command) => localizeCommand(command)),
    [language, localizeCommand, runtime.commands],
  );
  const commandById = useMemo(
    () => new Map(commands.map((command) => [command.id, command])),
    [commands],
  );
  const selectLocalizedJobs = useMemo(createLocalizedJobSelector, []);
  const jobs = useMemo(() => selectLocalizedJobs(runtime.jobs, commandById), [commandById, runtime.jobs, selectLocalizedJobs]);
  const exportJob = blockingExport(jobs);
  const selectedJob = useMemo(
    () => jobs.find((job) => job.id === runtime.selectedJobId) ?? null,
    [jobs, runtime.selectedJobId],
  );

  const showToast = useCallback((message, tone = "success") => {
    setToast({ message, tone });
  }, []);
  const showError = useCallback((error) => {
    showToast(t(error.message), "warning");
  }, [showToast, t]);

  useEffect(() => {
    if (!toast.message) return undefined;
    const timeout = window.setTimeout(() => setToast({ message: "", tone: "success" }), 4200);
    return () => window.clearTimeout(timeout);
  }, [toast.message]);

  useEffect(() => {
    if (runtime.serviceState === "online") void refreshWorkspace();
  }, [workspaceScope, runtime.serviceState, workspaceRefreshKey, refreshWorkspace]);

  useEffect(() => {
    if (workspaceError) showError(workspaceError);
  }, [workspaceError, showError]);

  const runAction = useCallback(async (action, successMessage, progressLabel = t("正在处理本地请求…")) => {
    setPendingAction(progressLabel);
    try {
      const result = await action();
      if (successMessage) showToast(successMessage);
      return result;
    } catch (error) {
      showToast(t(error.message), "warning");
      throw error;
    } finally {
      setPendingAction(null);
    }
  }, [showToast, t]);

  const selection = modelSelection?.root === workspaceScope ? modelSelection : null;
  const selectModel = useCallback(model => setModelSelection(model?.name
    ? { root: workspaceScope, type: model.type, name: model.name } : null), [workspaceScope]);
  const rememberJobModel = useCallback(job => {
    const type = faceCommandFamily(job?.commandId);
    if (type && job.parameters?.forceModelName) selectModel({ type, name: job.parameters.forceModelName });
  }, [selectModel]);
  const trainingJob = useMemo(() => selectTrainingJob(jobs, selectedJob, selection), [jobs, selectedJob, selection]);
  const navigation = useMemo(() => modelNavigation(workspaceSnapshot?.models, trainingJob, selection),
    [workspaceSnapshot, trainingJob, selection]);
  const savedTrainingModel = navigation.model;
  const savedModelState = workspaceSnapshot ? navigation.state : "loading";

  const { modelKey, job: evaluationJob } = useMemo(
    () => evaluationContext(jobs, trainingJob, savedTrainingModel), [jobs, trainingJob, savedTrainingModel]);
  const evaluationScope = JSON.stringify([workspaceScope, navigation.family, savedTrainingModel?.name, modelKey]);
  const diagnosticSnapshotCount = snapshotSummary?.scope === evaluationScope ? snapshotSummary.count : 0;
  const setDiagnosticSnapshotCount = useCallback(count => {
    setSnapshotSummary(previous => previous?.scope === evaluationScope && previous.count === count
      ? previous : { scope: evaluationScope, count });
  }, [evaluationScope]);

  useEffect(() => {
    if (!modelKey) {
      setDiagnosticSnapshotCount(0);
      return undefined;
    }
    let cancelled = false;
    void runtimeApi.trainingEvaluationSnapshots(modelKey).then((result) => {
      if (!cancelled) setDiagnosticSnapshotCount(result.snapshots.length);
    }).catch(() => {
      if (!cancelled) setDiagnosticSnapshotCount(0);
    });
    return () => { cancelled = true; };
  }, [modelKey, evaluationJob?.latestEvaluationSnapshotId, setDiagnosticSnapshotCount]);

  const livePipelineTasks = useMemo(() => pipelineTasks.map((sourceTask) => {
    const task = {
      ...sourceTask,
      label: t(sourceTask.label),
      time: t(sourceTask.time),
    };
    if (task.id === "diagnose") {
      return {
        ...task,
        state: diagnosticSnapshotCount >= 2 ? "done" : "waiting",
        time: diagnosticSnapshotCount >= 2
          ? t("已有 {count} 个评估快照", { count: diagnosticSnapshotCount })
          : t("可选：至少两个快照用于趋势比较"),
      };
    }
    if (task.id === "export" && exportJob) {
      return { ...task, state: exportJob.exitUnconfirmed ? "waiting" : "active",
        time: t(exportJob.exitUnconfirmed ? "退出未确认" : "导出任务正在运行") };
    }
    if (task.id === "export" && workspaceSnapshot?.videoDeliveryPending) {
      return { ...task, state: "waiting", time: t("发布待恢复") };
    }
    const commandIds = pipelineCommandMap[task.id] ?? [];
    const matchingJobs = jobs.filter((candidate) => commandIds.includes(candidate.commandId));
    const latestJobs = task.id === "me" ? [trainingJob].filter(Boolean)
      : task.id === "merge" || task.id === "export" ? [latestWorkflowJob(jobs, commandIds)].filter(Boolean) : commandIds
      .map((commandId) => matchingJobs.find((candidate) => candidate.commandId === commandId))
      .filter(Boolean);
    const latestStates = latestJobs.map((candidate) => candidate.state);
    const job = latestJobs.find((candidate) => activeStates.has(candidate.state)) ?? latestJobs[0];
    const artifactReady = task.id === "me" && navigation.state !== "ambiguous"
      ? Boolean(savedTrainingModel) : workspaceTaskReady(task.id, workspaceSnapshot);
    if (!job) {
      return artifactReady
        ? { ...task, state: task.id === "sort" ? "done" : "available", time: t("检测到工作区已有产物；使用前检查") }
        : task.id === "sort" ? { ...task, label:t("选择人物"), time:t(workspaceSnapshot?.readiness?.faces ? "待复核" : "未运行") }
        : task.id === "xseg" ? { ...task, time:t("可选") }
        : task;
    }
    const requiredStates = commandIds.map((commandId) => (
      latestJobs.find((candidate) => candidate.commandId === commandId)?.state
    ));
    const isActive = latestStates.some((state) => activeStates.has(state));
    const isAlternativeGroup = task.id === "export" || task.id === "merge";
    const isComplete = task.id !== "me" && (task.id !== "sort" && (isAlternativeGroup
      ? latestStates.some((state) => state === "succeeded")
      : requiredStates.every((state) => state === "succeeded")));
    const hasPartialSuccess = latestStates.some((state) => state === "succeeded");
    const failedJob = latestJobs.find(isFailedJob);
    const saveStatus = task.id === "me" ? getTrainingSaveStatus(job, resolveSavedTrainingModel(workspaceSnapshot?.models, job)) : null;
    const saveUnconfirmed = saveStatus?.saveState === "unconfirmed";
    const currentComplete = isComplete || saveStatus?.saveState === "confirmed";
    return {
      ...task,
      state: isActive ? "active" : saveUnconfirmed ? "unconfirmed" : failedJob ? "failed" : currentComplete ? "done" : artifactReady ? "available" : "waiting",
      time: isActive
        ? job.state === "waiting_input" ? t("等待输入") : t("运行中")
        : saveUnconfirmed ? t("已有历史检查点；最近保存未确认")
        : failedJob ? t("最近任务失败；已有产物另行检查")
        : currentComplete
          ? t(task.id === "me" ? "本次保存与退出已确认" : "最近任务已完成")
        : artifactReady ? t("检测到已有产物；最近任务未确认完成")
          : failedJob?.state === "orphaned"
            ? t("连接已丢失")
            : failedJob
              ? t("上次失败")
              : task.id === "sort" ? t("待复核") : hasPartialSuccess
                ? t("部分完成")
                : t("未运行"),
    };
  }), [diagnosticSnapshotCount, jobs, t, workspaceSnapshot, trainingJob, navigation.state, savedTrainingModel, exportJob]);

  const workflowStates = useMemo(() => {
    const stateFor = (commandId, artifactReady = false) => {
      const job = pipelineCommandMap.me.includes(commandId) ? trainingJob : jobs.find((candidate) => candidate.commandId === commandId);
      if (!job) return artifactReady ? "available" : "waiting";
      if (activeStates.has(job.state)) return "active";
      if (["train.me", "train.tae"].includes(commandId)) {
        const save = getTrainingSaveStatus(job, resolveSavedTrainingModel(workspaceSnapshot?.models, job));
        if (save.saveState === "unconfirmed") return "unconfirmed";
        if (save.saveState === "confirmed") return "done";
      }
      if (isFailedJob(job)) return "failed";
      if (!["train.me", "train.tae"].includes(commandId) && job.state === "succeeded") return "done";
      if (artifactReady) return "available";
      return "waiting";
    };
    const combinedStateFor = (commandIds, artifactReady = false, requiresReview = false) => {
      const states = commandIds.map((commandId) => stateFor(commandId));
      if (states.includes("active")) return "active";
      if (states.includes("failed")) return "failed";
      if (states.includes("unconfirmed")) return "unconfirmed";
      if (!requiresReview && states.every((state) => state === "done")) return "done";
      if (artifactReady) return requiresReview ? "done" : "available";
      return "waiting";
    };
    const readiness = workspaceSnapshot?.readiness ?? {};
    const artifacts = getWorkflowArtifactState(workspaceSnapshot);
    const latestEncoding = latestWorkflowJob(jobs, pipelineCommandMap.export);
    const cleanState = combinedStateFor(["src.sort_faces", "dst.sort_faces"], workspaceTaskReady("sort", workspaceSnapshot), true);
    return {
      material: readiness.materials ? "done" : "waiting",
      frames: combinedStateFor(["src.extract_frames", "dst.extract_frames"], readiness.frames),
      faces: combinedStateFor(["src.extract_faces", "dst.extract_faces"], readiness.faces),
      clean: cleanState === "waiting" && readiness.faces ? "review" : cleanState,
      mask: combinedStateFor(["xseg.train", "xseg.apply_src", "xseg.apply_dst"], readiness.xseg),
      train: stateFor(trainingJob?.commandId ?? "train.me", Boolean(savedTrainingModel) || navigation.state === "ambiguous"),
      diagnose: diagnosticSnapshotCount >= 2 ? "done" : "waiting",
      merge: stateFor(latestWorkflowJob(jobs, pipelineCommandMap.merge)?.commandId ?? "merge.me", artifacts.exportConfiguredReady),
      encode: exportJob ? (exportJob.exitUnconfirmed ? "unconfirmed" : "active")
        : workspaceSnapshot?.videoDeliveryPending ? "delivery"
        : latestEncoding ? stateFor(latestEncoding.commandId, artifacts.encodedAvailable) : artifacts.encodedAvailable ? "available" : "waiting",
    };
  }, [diagnosticSnapshotCount, jobs, workspaceSnapshot, trainingJob, savedTrainingModel, navigation.state, exportJob]);

  const nextWorkflowStep = useMemo(
    () => {
      if (workspaceError) return { label: "重新读取", target: "refresh" };
      if (exportJob) return { label: "查看导出任务", target: "export" };
      return getNextWorkflowStep(
        workspaceSnapshot,
        diagnosticSnapshotCount,
        Boolean(
          evaluationJob?.commandId === "train.me"
          && ["starting", "running", "waiting_input"].includes(evaluationJob.state)
          && evaluationJob.controls?.includes("evaluate"),
        ),
        usageReadiness,
        navigation,
      );
    },
    [diagnosticSnapshotCount, evaluationJob, usageReadiness, workspaceSnapshot, navigation, workspaceError, exportJob],
  );

  useEffect(() => {
    if (!workspaceSnapshot || navigationTouchedRef.current || newTaskOpen) return;
    if (nextWorkflowStep.commandId) setTaskType(nextWorkflowStep.commandId);
  }, [newTaskOpen, nextWorkflowStep, workspaceSnapshot]);

  useEffect(() => {
    navigationTouchedRef.current = false;
    setToolFocus(null);
    setQueueReview(null);
    setDatasetFocus(null);
    setModelSelection(null);
    setModelChoice(null);
    setRecoveryRequest(null);
  }, [runtime.health?.runtime?.current?.workspace]);

  const confirmDiscardXSeg = useCallback(() => {
    if (!xsegDirty) return true;
    const confirmed = window.confirm(t("当前 XSeg 标注尚未保存，确定放弃修改并继续吗？"));
    if (confirmed) setXsegDirty(false);
    return confirmed;
  }, [t, xsegDirty]);

  const handleNavigate = useCallback((id) => {
    if (id !== activeNav && !confirmDiscardXSeg()) return false;
    navigationTouchedRef.current = true;
    setActiveNav(id);
    const nextStage = navigationWorkflowStages[id];
    if (nextStage) setSelectedStage(nextStage);
    if (id === "overview") setActiveTask("me");
    if (id === "diagnostics") {
      setActiveTask("diagnose");
    }
    setConsoleCollapsed(id !== "overview");
    return true;
  }, [activeNav, confirmDiscardXSeg]);

  const nativeLinkHandler = useRef(null);
  nativeLinkHandler.current = () => {
    const destination = nativeToolDestination(window.location.hash);
    if (!destination || !handleNavigate(destination.nav)) return;
    if (destination.focus) setToolFocus({ ...destination.focus, nonce: Date.now() });
  };
  useEffect(() => {
    if (runtime.serviceState !== "online") return undefined;
    const open = () => nativeLinkHandler.current();
    open();
    window.addEventListener("hashchange", open);
    return () => window.removeEventListener("hashchange", open);
  }, [runtime.serviceState, workspaceScope]);

  const handleStageSelect = useCallback((stage) => {
    const destination = workflowStageDestinations[stage.id];
    if (destination?.nav && destination.nav !== activeNav && !confirmDiscardXSeg()) return;
    navigationTouchedRef.current = true;
    setSelectedStage(stage.id);
    if (destination?.nav) setActiveNav(destination.nav);
    if (destination?.task) setActiveTask(destination.task);
    setConsoleCollapsed(destination?.nav !== "overview");
  }, [activeNav, confirmDiscardXSeg]);

  const showCommand = useCallback((commandId, parameters) => {
    setTaskDefaults(parameters);
    setTaskType(commandId);
    setTaskInitialStep("parameters");
    setNewTaskOpen(true);
  }, []);
  const openCommand = useCallback((commandId, parameters = null) => {
    const action = resolveModelAction(commandId, parameters, navigation);
    if (action.choose) {
      setModelChoice(action);
      return;
    }
    showCommand(action.commandId, action.parameters);
  }, [navigation, showCommand]);

  const handleTaskSelect = useCallback((task) => {
    navigationTouchedRef.current = true;
    setActiveTask(task.id);
    if (task.id === "sort" || task.id === "export") {
      setSelectedStage(task.id === "sort" ? "clean" : "encode");
      setActiveNav(task.id === "sort" ? "workflow.roles" : "export");
      setConsoleCollapsed(true);
      return;
    }
    if (task.id === "diagnose") {
      setSelectedStage("diagnose");
      setActiveNav("diagnostics");
      setConsoleCollapsed(true);
      return;
    }
    if (task.id === "me") setSelectedStage("train");
    if (task.id === "xseg") setSelectedStage("mask");
    if (task.id === "merge") setSelectedStage("merge");
    if (task.id === "export") setSelectedStage("encode");
    const commandIds = pipelineCommandMap[task.id] ?? [];
    const existing = task.id === "me" ? trainingJob : jobs.find(
      (job) => commandIds.includes(job.commandId) && activeStates.has(job.state),
    ) ?? jobs.find((job) => commandIds.includes(job.commandId));
    if (existing) {
      selectJob(existing.id);
      setConsoleCollapsed(false);
      showToast(t("已切换到任务：{label}", { label: existing.label }));
    } else if (commandIds.length) {
      openCommand(task.id === "me" ? "train" : task.id === "merge" ? "merge" : commandIds[0]);
      showToast(t("「{label}」尚未启动，可从“新建任务”运行", { label: task.label }));
    } else {
      showToast(t("「{label}」将在后续外部窗口整合阶段接入", { label: task.label }), "warning");
    }
  }, [jobs, selectJob, showToast, t, openCommand, trainingJob]);

  const handleStartJob = useCallback(async (commandId, options = {}) => {
    const job = await runAction(
      () => startJob(commandId, options),
      t("任务已启动，终端会话正在连接"),
      t("正在创建任务并连接终端…"),
    );
    setConsoleCollapsed(false);
    rememberJobModel(job);
    return job;
  }, [runAction, startJob, t, rememberJobModel]);
  const useTrainingInput = useCallback(async (side, planId) => {
    if (!workspaceScope) return;
    try {
      const current = await runtimeApi.trainingInputs({ projectKey: workspaceScope });
      const updated = await runtimeApi.saveTrainingInput({ projectKey: workspaceScope, expectedRevision: current.revision, side, selection: { kind: "selected", planId } });
      setTrainingInputs(updated); openCommand("train");
    } catch (error) { showError(error); }
  }, [workspaceScope, openCommand, showError]);
  const openMergeReview = useCallback(() => { setToolFocus({ tab: "merge", nonce: Date.now() }); setActiveNav("tools"); }, []);
  const openOperationResult = useCallback(async operation => {
    if (!confirmDiscardXSeg()) return;
    try {
      const current = await runtimeApi.operation(operation.id);
      if (current.resultTarget?.projectKey !== workspaceScope) throw new Error("项目已切换，请在原项目查看此结果。");
      const tabs = { "asset-audit": "audit", "pose-atlas": "atlas", similarity: "audit", roles: "audit", pack: "metadata", coverage: "extract", "detect-scenes": "video" };
      const tab = tabs[current.kind] ?? "quality";
      setToolFocus({ tab, mode: current.kind === "similarity" ? "similarity" : current.kind === "roles" ? "roles" : current.kind.startsWith("mask-") ? "masks" : "best", side: current.resultTarget.side,
        planId: current.result?.planId ?? current.resultTarget.planId, draftId: current.result?.draftId ?? (current.kind.startsWith("mask-") ? current.result?.id : null), nonce: Date.now() });
      setActiveNav("tools");
      navigationTouchedRef.current = true;
      setConsoleCollapsed(true);
    } catch (error) { showError(error); }
  }, [workspaceScope, showError, confirmDiscardXSeg]);

  const openRecovery = useCallback(() => {
    if (!handleNavigate("video")) return;
    setRecoveryRequest({ root: workspaceScope, family: navigation.family,
      name: trainingJob?.parameters?.forceModelName || selection?.name });
  }, [handleNavigate, navigation.family, selection, trainingJob, workspaceScope]);
  const activateRecommendedAction = useCallback(() => {
    if (nextWorkflowStep.pending) return;
    if (nextWorkflowStep.target === "refresh") return void refreshWorkspace();
    if (nextWorkflowStep.target === "choose-merge") return openCommand("merge");
    if (nextWorkflowStep.target === "choose-training") return openCommand("train");
    if (nextWorkflowStep.target === "settings") { setSettingsFocus({ target: "environment", request: Date.now() }); handleNavigate("settings", t("运行时与恢复")); return; }
    if (nextWorkflowStep.commandId) {
      openCommand(nextWorkflowStep.commandId);
      return;
    }
    if (nextWorkflowStep.target === "diagnostics") {
      handleNavigate("diagnostics", t("质量诊断"));
      return;
    }
    if (nextWorkflowStep.target === "export") { handleNavigate("export",t("视频导出")); return; }
    if (nextWorkflowStep.target === "roles") { handleNavigate("workflow.roles",t("选择人物")); setSelectedStage("clean"); return; }
    if (navigation.state === "recovery") return openRecovery();
    handleNavigate("video", t("工作区"));
  }, [handleNavigate, navigation.state, nextWorkflowStep, openCommand, openRecovery, refreshWorkspace, t]);
  const consoleRecommendedAction = useMemo(() => ({
    label: t(nextWorkflowStep.label),
    commandId: nextWorkflowStep.commandId,
    modelFamily: navigation.family,
    onActivate: activateRecommendedAction,
  }), [activateRecommendedAction, nextWorkflowStep.commandId, nextWorkflowStep.label, navigation.family, t]);

  const handleResolvePreflight = useCallback((target) => {
    if (target === "parameters") return;
    setNewTaskOpen(false);
    if (target === "settings") {
      setActiveNav("settings");
      setConsoleCollapsed(true);
      return;
    }
    if (target === "console") {
      setActiveNav("overview");
      setConsoleCollapsed(false);
      showToast(t("已打开终端，请先停止占用资源的任务"), "warning");
      return;
    }
    if (target === "xseg") {
      setActiveNav("xseg");
      setSelectedStage("mask");
      setActiveTask("xseg");
      setConsoleCollapsed(true);
      return;
    }
    const destinations = {
      workspace: ["video", "material", "extract"],
      frames: ["workflow.frames", "frames", "extract"],
      faces: ["src", "faces", "src"],
      training: ["training", "train", "me"],
      merge: ["merge", "merge", "merge"],
    };
    const [nav, stage, task] = destinations[target] ?? destinations.workspace;
    setActiveNav(nav);
    setSelectedStage(stage);
    setActiveTask(task);
    setConsoleCollapsed(nav !== "overview");
  }, [showToast, t]);

  const openDatasetSample = useCallback((side, sample) => {
    setDatasetFocus(sample ? { side, sample, nonce: Date.now() } : null);
    setActiveNav(side);
    setConsoleCollapsed(true);
    setSelectedStage("faces");
    showToast(sample?.name
      ? t("已在 {side} 数据集中定位 {name}", { side: side.toUpperCase(), name: sample.name })
      : t("已打开 {side} 数据集", { side: side.toUpperCase() }));
  }, [showToast, t]);
  const consumeDatasetFocus = useCallback(() => setDatasetFocus(null), []);
  const openRoles = useCallback((side) => {
    setRoleSide(side); setActiveNav("workflow.roles"); setSelectedStage("clean"); setConsoleCollapsed(true);
  }, []);
  const openJobLog = useCallback((id) => {
    setQueueOpen(false);
    setRevealJob({ id });
    selectJob(id);
    setConsoleCollapsed(false);
  }, [selectJob]);
  useEffect(() => {
    if (queueReview && queueReview.nav !== activeNav) setQueueReview(null);
  }, [activeNav, queueReview]);
  const activeReview = queueReview?.nav === activeNav ? queueReview : null;
  const queueProps = {
    jobs, commands, models: inventoryCurrent ? workspaceSnapshot?.models : undefined,
    inventoryLoading: workspaceRefreshing || (!inventoryCurrent && !workspaceError), online: runtime.serviceState === "online",
    onRefresh: () => Promise.all([refreshRuntime({ quiet: true }), refreshWorkspace()]), onLog: openJobLog,
    onReview: target => {
      if (runtime.serviceState !== "online" || !handleNavigate(target.nav)) return;
      setQueueOpen(false);
      const nonce = Date.now();
      setQueueReview({ ...target, nonce });
      if (target.nav === "tools") setToolFocus({ tab: "merge", nonce });
      if (!target.previewId) void refreshWorkspace();
    },
    onConfigure: (id, parameters) => {
      if (runtime.serviceState !== "online" || !commandById.has(id)) return;
      setQueueOpen(false);
      showCommand(id, parameters);
    },
  };

  const openXSegSample = useCallback((side, sample) => {
    if (!sample) return;
    setXsegSide(side);
    setXsegFocus({ side, sample, nonce: Date.now() });
    setActiveNav("xseg");
    setSelectedStage("mask");
    setActiveTask("xseg");
    setConsoleCollapsed(true);
    showToast(t("已打开 {side} 的 XSeg 编辑：{name}", {
      side: side.toUpperCase(),
      name: sample.name,
    }));
  }, [showToast, t]);
  const consumeXSegFocus = useCallback(() => setXsegFocus(null), []);

  const openDatasetImageTool = useCallback((toolId, side, sample) => {
    if (!sample) return;
    const toolLabel = {
      clarity: t("清晰增强"),
      "single-frame": t("单图合成"),
      "ai-edit": t("AI 图像编辑"),
    }[toolId] ?? t("图像工具");
    setToolFocus({ toolId, side, sample, nonce: Date.now() });
    setActiveNav("tools");
    setConsoleCollapsed(true);
    showToast(t("已将 {name} 带入图像工具：{tool}", {
      name: sample.name,
      tool: toolLabel,
    }));
  }, [showToast, t]);

  const handleArchivedJobs = useCallback((result) => {
    void refreshRuntime({ quiet: true });
    if (result.uncertain) return;
    showToast(result.archived
      ? t("已归档 {count} 个任务，可从 .webui/archive 恢复", { count: result.archived })
      : t("没有可归档的已结束任务"));
  }, [refreshRuntime, showToast, t]);

  const handleCreateTask = useCallback(async (options) => {
    try {
      await handleStartJob(taskType, options);
      setNewTaskOpen(false);
    } catch (error) {
      // The dialog stays open so the user can correct the missing input.
      throw error;
    }
  }, [handleStartJob, taskType]);

  const controlTraining = useCallback(async (operation, message) => {
    if (!trainingJob) {
      showToast(t("当前没有训练任务"), "warning");
      return;
    }
    try {
      await runAction(
        () => control(operation, trainingJob.id),
        message,
        t({
          save: "正在保存训练模型…",
          backup: "正在创建训练备份…",
          preview: "正在刷新训练预览…",
          close: "正在安全保存并停止训练…",
        }[operation] ?? "正在处理训练控制…"),
      );
      if (operation === "preview") setPreviewRefresh((current) => current + 1);
    } catch {
      // runAction already surfaced a recovery-oriented toast.
    }
  }, [control, runAction, showToast, t, trainingJob]);

  const evaluateTraining = useCallback(async () => {
    if (evaluationJob?.commandId !== "train.me" || !evaluationJob.controls?.includes("evaluate")) {
      showToast(t("当前训练任务不能生成评估快照"), "warning");
      throw new Error(t("当前训练任务不能生成评估快照"));
    }
    return runAction(
      () => control("evaluate", evaluationJob.id),
      t("评估请求已送入 Trainer，不会修改训练权重"),
      t("正在生成只读评估快照…"),
    );
  }, [control, evaluationJob, runAction, showToast, t]);

  const openQualityDiagnostics = useCallback(() => {
    setActiveNav("diagnostics");
    setSelectedStage("diagnose");
    setActiveTask("diagnose");
    setConsoleCollapsed(true);
  }, []);
  const openTrainingView = useCallback(() => {
    handleNavigate("training", t("模型训练"));
  }, [handleNavigate, t]);

  const openPoseAtlasCell = useCallback((cellId) => {
    setToolFocus({ tab: "atlas", cellId, nonce: Date.now() });
    setActiveNav("tools");
    setConsoleCollapsed(true);
    showToast(t("已按同一姿势格打开数据图谱：{cellId}", { cellId }));
  }, [showToast, t]);

  const handleStopConfirm = useCallback(async () => {
    const targetJobId = stopTargetJobId;
    if (!targetJobId || runtime.serviceState !== "online") return;
    setStopTargetJobId(null);
    await runAction(
      () => control("close", targetJobId),
      t("已请求安全停止；启动问答会直接结束，训练中会先保存"),
      t("正在安全停止训练…"),
    ).catch(() => {});
  }, [control, runAction, runtime.serviceState, stopTargetJobId, t]);
  useEffect(() => {
    if (runtime.serviceState !== "online") setStopTargetJobId(null);
  }, [runtime.serviceState]);

  const handleCopyText = useCallback(async (value, successMessage = t("内容已复制")) => {
    if (!value) return;
    try {
      await navigator.clipboard.writeText(value);
      showToast(successMessage);
    } catch {
      showToast(value, "warning");
    }
  }, [showToast, t]);
  const chooseTaskType = useCallback(value => {
    const action = resolveModelAction(value, null, navigation);
    setTaskDefaults(action.parameters);
    setTaskType(action.commandId);
  }, [navigation]);
  const openNewTask = useCallback(() => {
    chooseTaskType(nextWorkflowStep.commandId ?? taskType);
    setTaskInitialStep("choice");
    setNewTaskOpen(true);
  }, [chooseTaskType, nextWorkflowStep.commandId, taskType]);
  const toggleConsole = useCallback(() => setConsoleCollapsed((current) => !current), []);
  const retryRuntimeConnection = useCallback(() => void refreshRuntime(), [refreshRuntime]);
  const safeStopSelectedJob = useCallback(() => {
    if (selectedJob?.id) setStopTargetJobId(selectedJob.id);
  }, [selectedJob?.id]);

  const workspacePath = runtime.health?.runtime?.current?.workspace ?? "workspace";
  const trainingMetric = trainingJob?.latestMetric;
  const trainingHistory = useTrainingHistory(trainingJob);
  const resumeTraining = useCallback(() => {
    openCommand("train", resumeModelParameters(trainingJob, savedTrainingModel));
  }, [openCommand, savedTrainingModel, trainingJob]);
  const modelSummaryAside = useMemo(
    () => <ModelSummaryAside workspace={workspaceSnapshot} trainingJob={trainingJob}
      savedModel={savedTrainingModel} onSelectModel={selectModel} />,
    [workspaceSnapshot, trainingJob, savedTrainingModel, selectModel],
  );
  const overviewPipeline = useMemo(() => ({
    activeTask,
    title: "训练与评估",
    description: "已有 PAK / aligned 可直接配置训练；需要处理素材时进入预处理。",
    tasks: livePipelineTasks.filter(task => ["me", "diagnose"].includes(task.id)).map((task, index) => ({ ...task, index: index + 1 })),
    onSelectTask: handleTaskSelect,
  }), [activeTask, handleTaskSelect, livePipelineTasks]);
  const overviewTraining = useMemo(() => ({
    iteration: currentTrainingIteration(trainingJob) ?? 0,
    trainingState: trainingJob?.state ?? "idle",
    trainingJob,
    savedModel: savedTrainingModel,
    savedModelState,
    selectedFamily: navigation.family,
    onResume: resumeTraining,
    onMerge: () => openCommand("merge"),
    previewVersion: trainingJob?.previewVersion ?? null,
    manualPreviewRefresh: previewRefresh,
    etaSeconds: trainingMetric?.etaSeconds,
    targetIterations: trainingMetric?.targetIterations,
    startedAt: trainingJob?.startedAt,
    operationKey: trainingJob?.id ? `job:${trainingJob.id}` : "job:training-me",
    onSave: () => void controlTraining("save", t("保存请求已送入 Trainer")),
    onBackup: () => void controlTraining("backup", t("备份请求已送入 Trainer")),
    onRefresh: () => void controlTraining("preview", t("预览刷新请求已送入 Trainer")),
    onEvaluate: () => void evaluateTraining().catch(() => {}),
    onOpenDiagnostics: openQualityDiagnostics,
    canEvaluate: Boolean(
      evaluationJob?.commandId === "train.me"
      && ["starting", "running", "waiting_input"].includes(evaluationJob.state)
      && evaluationJob.controls?.includes("evaluate")
    ),
    latestEvaluationSnapshotId: evaluationJob?.latestEvaluationSnapshotId,
    pendingAction: pendingAction || runtime.serviceState !== "online",
    onSafeStop: () => trainingJob?.id && setStopTargetJobId(trainingJob.id),
  }), [controlTraining, evaluateTraining, evaluationJob, navigation.family, openCommand, openQualityDiagnostics, pendingAction, previewRefresh, resumeTraining, runtime.serviceState, savedModelState, savedTrainingModel, t, trainingJob, trainingMetric]);
  const openModelDirectory = useCallback(() => handleCopyText(`${workspacePath}\\model`, t("模型目录已复制")), [handleCopyText, t, workspacePath]);
  const overviewStatus = useMemo(() => ({
    trainingJob,
    telemetry: runtime.telemetry,
    lossHistory: trainingHistory.points,
    historyError: trainingHistory.error,
    onRetryHistory: trainingHistory.retry,
    onOpenModels: openModelDirectory,
  }), [openModelDirectory, runtime.telemetry, trainingHistory.error, trainingHistory.points, trainingHistory.retry, trainingJob]);

  const firstUseGuide = <FirstUseGuide readiness={usageReadiness} workspace={workspaceSnapshot}
    project={runtime.health?.project} nextStep={nextWorkflowStep} onNext={activateRecommendedAction}
    onMaterialsPage={activeNav === "video"} onProjects={() => setProjectPickerOpen(true)} />;
  let mainContent;
  if (activeNav === "video") {
    mainContent = (
      <WorkspaceView
        key={runtime.health?.runtime?.current?.workspace}
        guide={firstUseGuide}
        onOpenCommand={openCommand}
        onOpenDataset={openDatasetSample}
        onOpenOutputs={() => handleNavigate("export")}
        serviceOnline={runtime.serviceState === "online"}
        onError={showError}
        onNotice={showToast}
        onArchived={handleArchivedJobs}
        workspace={workspaceSnapshot} loading={workspaceRefreshing} workspaceError={workspaceError}
        refresh={refreshWorkspace} exportJob={exportJob}
        jobs={jobs}
        onOpenJob={openJobLog}
        onOpenRoles={openRoles}
        selectedModel={savedTrainingModel}
        onSelectModel={selectModel}
        recoveryRequest={recoveryRequest}
        onRecoveryHandled={setRecoveryRequest}
      />
    );
  } else if (activeNav === "workflow.frames") {
    mainContent = (
      <CommandCenterView
        title={t("视频帧提取")}
        description={t("从 SRC 与 DST 视频生成固定工作区帧序列。")}
        commands={commands}
        filter={frameCommandFilter}
        onOpenCommand={openCommand}
      />
    );
  } else if (activeNav === "workflow.faces") {
    mainContent = (
      <CommandCenterView
        title={t("人脸提取")}
        description={t("从 SRC 与 DST 帧序列生成 aligned 人脸数据集。")}
        commands={commands}
        filter={faceCommandFilter}
        onOpenCommand={openCommand}
      />
    );
  } else if (activeNav === "workflow.clean" || activeNav === "workflow.roles") {
    mainContent = (
      <RoleSelectionView side={roleSide} onSideChange={setRoleSide} workspace={workspaceSnapshot}
        onOpenCommand={openCommand} onError={showError} onNotice={showToast}
        onNavigateDataset={openDatasetSample} onWorkspaceChange={setWorkspaceSnapshot}/>
    );
  } else if (activeNav === "src" || activeNav === "dst") {
    mainContent = (
      <DatasetView
        key={JSON.stringify([workspaceScope, activeNav, activeReview?.nonce])}
        side={activeNav}
        onInventoryChange={refreshWorkspace}
        commands={commands}
        jobs={jobs}
        workspace={runtime.serviceState === "online" && !workspaceError ? workspaceSnapshot : null}
        onOpenMedia={() => handleNavigate("video")}
        focusItem={datasetFocus?.side === activeNav ? datasetFocus.sample : null}
        focusNonce={datasetFocus?.side === activeNav ? datasetFocus.nonce : null}
        onFocusConsumed={consumeDatasetFocus}
        onOpenXSeg={openXSegSample}
        onOpenRoles={openRoles}
        onOpenTools={setFinderScope}
        onOpenTool={openDatasetImageTool}
        onOpenCommand={openCommand}
        onError={showError}
        onNotice={showToast}
      />
    );
  } else if (activeNav === "xseg") {
    mainContent = (
      <DatasetView
        side={xsegSide}
        commands={commands}
        jobs={jobs}
        workspace={runtime.serviceState === "online" && !workspaceError ? workspaceSnapshot : null}
        onOpenMedia={() => handleNavigate("video")}
        editMasks
        focusItem={xsegFocus?.side === xsegSide ? xsegFocus.sample : null}
        focusNonce={xsegFocus?.side === xsegSide ? xsegFocus.nonce : null}
        onFocusConsumed={consumeXSegFocus}
        onSideChange={setXsegSide}
        onMaskDirtyChange={setXsegDirty}
        onOpenCommand={openCommand}
        onError={showError}
        onNotice={showToast}
      />
    );
  } else if (activeNav === "training") {
    mainContent = (
      <CommandCenterView
        title={t("模型训练")}
        description={t("选择已准备的 PAK / aligned 人脸集，使用 ME 或 TAEQI2.1。TAEQI2.1 始终冻结 Encoder，Decoder 训练范围可选。")}
        actions={<div className="training-page-actions"><button type="button" className="button secondary" onClick={() => handleNavigate("overview",t("总览"))}>{t("训练预览与曲线")}</button><button type="button" className="button primary" disabled={trainingJob && activeStates.has(trainingJob.state)} onClick={resumeTraining}>{savedTrainingModel ? t("继续训练") : savedModelState === "empty" ? t("新建训练") : t("选择训练模型")}</button></div>}
        commands={commands}
        filter={trainingCommandFilter}
        onOpenCommand={openCommand}
        aside={modelSummaryAside}
      />
    );
  } else if (activeNav === "diagnostics") {
    mainContent = (
      <QualityDiagnosticsView
        key={evaluationScope}
        selectedModel={savedTrainingModel}
        onOpenCommand={openCommand}
        workspace={workspaceSnapshot}
        onOpenMerge={() => openCommand("merge")}
        evaluationJob={evaluationJob}
        refreshKey={evaluationJob?.latestEvaluationSnapshotId}
        onEvaluate={evaluateTraining}
        onOpenTraining={openTrainingView}
        onOpenPoseAtlas={openPoseAtlasCell}
        onError={showError}
        onNotice={showToast}
        onSnapshotCount={setDiagnosticSnapshotCount}
      />
    );
  } else if (activeNav === "merge") {
    mainContent = (
      <div className="merge-workflow-page">
      <MergePreviewPanel key={JSON.stringify([workspaceScope, activeReview?.nonce])} initialJobId={activeReview?.previewId}
        workspace={workspaceSnapshot} jobs={jobs} modelFamily={navigation.family}
        selectedModel={savedTrainingModel} onOpenCommand={openCommand} onOpenJob={openJobLog} onError={showError}/>
      <CommandCenterView
        title={t("模型应用")}
        description={t("使用所选 ME 或 TAEQI2.1 模型合成人脸，产物写入 merged 与 merged_mask 序列。")}
        commands={commands}
        filter={mergeCommandFilter}
        onOpenCommand={openCommand}
        aside={modelSummaryAside}
      />
      </div>
    );
  } else if (activeNav === "export") {
    mainContent = (
      <ExportView workspace={workspaceSnapshot} commands={commands} jobs={jobs} onOpenCommand={openCommand}
        online={runtime.serviceState === "online"} refreshing={workspaceRefreshing} workspaceError={workspaceError}
        onRefresh={refreshWorkspace} onOpenMedia={() => handleNavigate("video")} exportJob={exportJob}
        onOpenJob={openJobLog} onError={showError} onNotice={showToast}/>
    );
  } else if (activeNav === "tools") {
    mainContent = (
      <ToolLabView
        workspaceKey={workspaceScope}
        onWorkspaceChange={setWorkspaceSnapshot}
        commands={commands}
        onOpenCommand={openCommand}
        onError={showError}
        onNotice={showToast}
        onNavigateDataset={openDatasetSample}
        onUseTrainingInput={useTrainingInput}
        serviceOnline={runtime.serviceState === "online"}
        toolFocus={toolFocus}
      />
    );
  } else if (activeNav === "settings") {
    mainContent = (
      <SettingsView
        serviceOnline={runtime.serviceState === "online"}
        onPrepareVision={commandById.has("runtime.prepare_vision") ? () => openCommand("runtime.prepare_vision") : null}
        onSwitchProject={setSwitchProject}
        health={runtime.health}
        releaseState={releaseState}
        focusRequest={settingsFocus}
        jobs={jobs}
        queueProps={queueProps}
        onError={showError}
        onNotice={showToast}
      />
    );
  } else {
    mainContent = (
      <MemoWorkbenchGrid
        pipeline={overviewPipeline}
        training={overviewTraining}
        status={overviewStatus}
      />
    );
  }

  return (
    <AppShell activeNav={activeNav} onNavigate={handleNavigate}>
      <main className={`main-surface${activeNav === "tools" ? " is-tools" : ""}${activeNav === "diagnostics" ? " is-diagnostics" : ""}`}>
        <ProjectHeader
          projectName={runtime.health?.project?.name}
          workspacePath={workspacePath}
          onCopyPath={workspaceScope ? () => handleCopyText(workspaceScope, t("项目目录已复制")) : null}
          serviceState={runtime.serviceState}
          telemetry={runtime.telemetry}
          onNewTask={openNewTask}
          onSearch={() => setFinderScope("all")}
          onProjectMenu={() => setProjectPickerOpen(true)}
          onMenu={() => handleNavigate("video",t("工作区"))}
        />
        <ReleaseStrip release={releaseState.release} onOpen={() => { setSettingsFocus({ target: "release", request: Date.now() }); handleNavigate("settings", t("版本与反馈")); }} />
        {runtime.serviceState === "loading" ? (
          <LoadingProgress
            className="global-loading-progress"
            compact
            label={t("正在检测本地服务…")}
            detail={t("正在读取运行时、显卡与项目状态")}
            operationKey="runtime-bootstrap"
          />
        ) : pendingAction && activeNav !== "diagnostics" ? (
          <LoadingProgress
            className="global-loading-progress"
            compact
            label={pendingAction}
            detail={t("完成后会自动更新当前视图")}
            operationKey={`app-action:${pendingAction}`}
          />
        ) : null}
        {activeNav !== "tools" && (
          <WorkflowBar
            activeNav={activeNav}
            selectedStage={selectedStage}
            stageStates={workflowStates}
            onSelectStage={handleStageSelect}
          />
        )}
        {["workflow.frames", "workflow.faces", "workflow.roles"].includes(activeNav) && firstUseGuide}
        <div className="route-content"><Suspense
          fallback={(
            <div className="route-loading-state">
              <LoadingProgress
                label={t("正在打开工作区…")}
                detail={t("正在按需加载当前功能，终端任务不会中断")}
                operationKey={`route:${activeNav}`}
              />
            </div>
          )}
        >
          {mainContent}
        </Suspense></div>
        <div className="console-dock-slot">
          <div className="background-results-slot" ref={backgroundResultsTarget} />
          <div className="global-feedback-anchor">
            <div className="global-feedback-stack">
              <Toast
                message={toast.message}
                tone={toast.tone}
                onDismiss={() => setToast({ message: "", tone: "success" })}
              />
              <BackgroundOperations
                key={runtime.health?.project?.id ?? "connecting"}
                projectId={runtime.health?.project?.id}
                serviceOnline={runtime.serviceState === "online"}
                onError={showError}
                onNotice={showToast}
                onOpenResult={openOperationResult}
                resultsTarget={backgroundResultsTarget}
              />
              <ProgressHud />
            </div>
          </div>
          <ConsoleDock
            collapsed={consoleCollapsed}
            inlineProgressJobId={activeNav === "overview" ? trainingJob?.id : null}
            onToggle={toggleConsole}
            serviceState={runtime.serviceState}
            socketState={runtime.socketState}
            commands={commands}
            jobs={jobs}
            selectedJob={selectedJob}
            eventStore={runtime.terminalStore}
            onSelectJob={selectJob}
            onChooseSession={rememberJobModel}
            onStart={handleStartJob}
            onOpenCommand={openCommand}
            onOpenNewTask={openNewTask}
            onOpenQueue={openQueue}
            revealJob={revealJob}
            recommendedAction={consoleRecommendedAction}
            onRetry={retryRuntimeConnection}
            onInput={sendInput}
            onResize={resizeTerminal}
            onControl={control}
            onSafeStop={safeStopSelectedJob}
            onCopyText={handleCopyText}
            onError={showError}
            onNotice={showToast}
          />
        </div>
      </main>
      {queueOpen && <TaskQueueDialog key={workspaceScope} {...queueProps} onClose={() => setQueueOpen(false)}/>}
      {finderScope && <ToolFinder commands={commands} online={runtime.serviceState === "online"}
        datasetSide={finderScope === "all" ? null : finderScope}
        onClose={() => setFinderScope(null)}
        onSelect={item => {
          setFinderScope(null);
          if (item.target === "command") {
            if (runtime.serviceState === "online" && commandById.has(item.id)) openCommand(item.id);
          } else if (item.target === "queue") {
            openQueue();
          } else if (item.target === "environment") {
            if (handleNavigate("settings")) setSettingsFocus({ target: "environment", request: Date.now() });
          } else if (handleNavigate("tools")) {
            setToolFocus({ ...item.focus, nonce: Date.now() });
          }
        }}/>}
      {modelChoice && <ModelChoiceDialog models={workspaceSnapshot?.models ?? []} action={modelChoice.id} state={navigation.state}
        onCancel={() => setModelChoice(null)}
        onRecovery={() => { setModelChoice(null); openRecovery(); }}
        onPick={model => {
          setModelChoice(null);
          selectModel(model);
          const parameters = model.name ? { ...modelChoice.parameters, forceModelName: model.name } : modelChoice.parameters;
          showCommand(`${modelChoice.id}.${model.type.toLowerCase()}`, parameters);
        }}/>}
      {newTaskOpen && <DeferredDialog label={t("新建任务")} onClose={() => setNewTaskOpen(false)}><NewTaskDialog
        open={newTaskOpen}
        taskType={taskType}
        workspacePath={workspacePath}
        serviceOnline={runtime.serviceState === "online"}
        commands={commands}
        workspace={workspaceSnapshot}
        telemetry={runtime.telemetry}
        initialParameters={taskDefaults}
        initialStep={taskInitialStep}
        projectKey={workspaceScope}
        trainingInputs={trainingInputs}
        onTrainingInputsChange={setTrainingInputs}
        onOpenMergeReview={openMergeReview}
        recommendedCommandId={nextWorkflowStep.commandId}
        onTaskType={chooseTaskType}
        onPreflight={preflight}
        onResolvePreflight={handleResolvePreflight}
        onClose={() => setNewTaskOpen(false)}
        onCreate={handleCreateTask}
      /></DeferredDialog>}
      <StopConfirmDialog
        open={Boolean(stopTargetJobId)}
        onCancel={() => setStopTargetJobId(null)}
        onConfirm={() => void handleStopConfirm()}
      />
      <ProjectSwitchDialog project={switchProject} onClose={() => setSwitchProject(null)} onReady={() => window.location.reload()}/>
      {projectPickerOpen && <DeferredDialog label={t("项目与工作区")} onClose={() => setProjectPickerOpen(false)}><ProjectPickerDialog open health={runtime.health} activeJobCount={jobs.filter(job => activeStates.has(job.state)).length} blockedReason={xsegDirty ? t("当前遮罩修改尚未保存，请先保存或放弃修改再切换项目。") : null} onClose={() => setProjectPickerOpen(false)} onSwitchProject={setSwitchProject} onNotice={showToast}/></DeferredDialog>}
    </AppShell>
  );
}
