import { AssetInspector } from "./AssetInspector.jsx";
import { AnnotationCanvas } from "./AnnotationCanvas.jsx";
import { draftKey, draftKeys } from "../domain/xseg-draft.js";
import { ToolchainPanel } from "./ToolchainPanel.jsx";
import { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { IconAlertTriangle, IconArchive, IconArrowLeft, IconArrowRight, IconBoxModel2, IconDownload, IconMinus, IconPhoto, IconPlayerPlay, IconPlus, IconRefresh, IconRestore, IconSearch, IconShieldCheck, IconX } from "@tabler/icons-react";
import { loadFirstPage, loadWholePage } from "../runtime/thumbnail-page.js";
import { runtimeApi } from "../runtime/api.js";
import { withRequestDeadline } from "../runtime/request-deadline.js";
import { useI18n } from "../i18n.jsx";
import { LoadingProgress } from "./ProgressFeedback.jsx";
import { ProjectManagerPanel } from "./ProjectManagerPanel.jsx";
import { ReleaseFeedbackPanel } from "./ReleaseFeedbackPanel.jsx";
import { datasetWriteIds, needsDatasetRefresh } from "../domain/workflow-job-state.js";
import { isReadyFaceModel } from "../domain/training-context.js";
import { jobHoldsWorkspace } from "../../shared/task-states.mjs";
import { TaskQueue } from "./TaskQueue.jsx";
import { useThumbnailKeys } from "./useThumbnailKeys.js";
import { DatasetReview, FaceMoveDialog, ViewerWidth } from "./DatasetReview.jsx";
import "./WorkflowGuidance.css";

const categoryLabels = {
  dataset: "数据集工具",
  encode: "视频封装",
  extract: "提取",
  mask: "XSeg 遮罩",
  merge: "模型应用",
  model: "模型导出",
  sort: "排序清洗",
  training: "模型训练",
  video: "视频处理",
};

const thumbnailMinWidths = [72, 88, 108, 132];
const datasetPageSize = 200;
const emptyDatasetCollection = (side) => ({ side, total: 0, offset: 0, limit: datasetPageSize, items: [] });
const datasetAssetKey = (item) => (item?.token ? `${item.token}:${item.name}` : item?.name ?? "");

// Only the two changed tiles need to render when the selection moves.
const AssetThumbnail = memo(function AssetThumbnail({ item, active, tabbable, draft, onSelect }) {
  const { t } = useI18n();
  return <button type="button" className={`asset-thumbnail ${active ? "is-active" : ""}`}
    aria-pressed={active} tabIndex={active || tabbable ? 0 : -1}
    onClick={() => { if (!active) onSelect(item); }} title={item.sourceFilename ?? item.name}>
    <img src={item.thumbnail || item.imageUrl} alt="" loading="lazy" decoding="async" />
    <span>{item.name}</span>
    <small>{draft ? t("本页草稿") : item.polygonCount
      ? t("{count} 个标注", { count: item.polygonCount })
      : item.hasAppliedMask ? t("已有应用遮罩") : t("未标注")}</small>
  </button>;
});

function profileLabel(profile) {
  return profile === "pytorch" ? "ME PyTorch" : "PyTorch 素材工具";
}

export function CommandRows({ commands, onOpenCommand, disabled = false, disabledReason = "" }) {
  const { t } = useI18n();
  const groups = useMemo(() => {
    const result = new Map();
    for (const command of commands) {
      const key = command.category ?? "other";
      if (!result.has(key)) result.set(key, []);
      result.get(key).push(command);
    }
    return [...result.entries()];
  }, [commands]);

  if (!commands.length) {
    return <div className="operation-empty">{t("当前分区没有可运行的源码命令。")}</div>;
  }

  return (
    <div className="command-groups">
      {groups.map(([category, items]) => (
        <section className="command-group" key={category}>
          <header>
            <h3>{t(category === "model" && items.every(command => command.id.startsWith("model.import_"))
              ? "模型导入" : categoryLabels[category] ?? category)}</h3>
            <span>{t("{count} 项", { count: items.length })}</span>
          </header>
          <div className="command-rows">
            {items.map((command) => (
              <button
                className="command-row"
                key={command.id}
                type="button"
                disabled={disabled}
                title={disabled ? disabledReason : undefined}
                onClick={() => onOpenCommand(command.id)}
              >
                <span className="command-row-state"><IconPlayerPlay size={15} /></span>
                <span className="command-row-copy">
                  <strong>{command.label}</strong>
                  <small>{command.description}</small>
                </span>
                <span className="command-row-meta">
                  <span>{profileLabel(command.profile)}</span>
                  <span>{t("{count} 个参数", { count: command.parameters?.length ?? 0 })}</span>
                </span>
                <IconArrowRight size={17} />
              </button>
            ))}
          </div>
        </section>
      ))}
    </div>
  );
}

export function CommandCenterView({
  title,
  description,
  commands,
  filter,
  onOpenCommand,
  aside,
  actions,
}) {
  const { t } = useI18n();
  const visibleCommands = useMemo(
    () => commands.filter(filter),
    [commands, filter],
  );
  return (
    <section className="operation-view">
      <header className="operation-header">
        <div>
          <h2>{title}</h2>
          <p>{description}</p>
        </div>
        <span className="operation-count">{t("{count} 个已接入功能", { count: visibleCommands.length })}</span>
      </header>

      {actions}
      <div className={`operation-layout ${aside ? "has-aside" : ""}`}>
        <CommandRows commands={visibleCommands} onOpenCommand={onOpenCommand} />
        {aside}
      </div>
    </section>
  );
}


export function DatasetView({
  side,
  projectId,
  commands,
  jobs,
  workspace,
  onInventoryChange,
  onOpenMedia,
  focusItem,
  focusNonce,
  onFocusConsumed,
  onOpenCommand,
  onOpenTool,
  onOpenXSeg,
  onError,
  onNotice,
  editMasks = false,
  onOpenRoles,
  onOpenTools,
  onSideChange,
  onMaskDirtyChange,
}) {
  const { t } = useI18n();
  const [assets, setAssets] = useState(null);
  const [quarantine, setQuarantine] = useState(null);
  const [datasetMode, setDatasetMode] = useState("workspace");
  const [workspaceSelectedName, setWorkspaceSelectedName] = useState(null);
  const [recoverySelectedKey, setRecoverySelectedKey] = useState(null);
  const [workspaceOffset, setWorkspaceOffset] = useState(0);
  const [recoveryOffset, setRecoveryOffset] = useState(0);
  const [collectionRevision, setCollectionRevision] = useState(0);
  const [annotation, setAnnotation] = useState(null);
  const [annotationError, setAnnotationError] = useState(null);
  const [annotationLoading, setAnnotationLoading] = useState(false);
  const [loading, setLoading] = useState(true);
  const [readError, setReadError] = useState(null);
  const [datasetAction, setDatasetAction] = useState(null);
  const [move, setMove] = useState(null);
  const moving = useRef(false);
  const thumbnails = useRef(null);
  const focusThumbnail = useRef(false);
  const lastStep = useRef(-Infinity);
  const [quickPreview, setQuickPreview] = useState(false);
  const [maskClipboard, setMaskClipboard] = useState(null);
  const [maskDirty, setMaskDirtyState] = useState(false);
  const [savedDrafts, setSavedDrafts] = useState(() => editMasks ? draftKeys() : new Set());
  const refreshDrafts = useCallback(() => setSavedDrafts(draftKeys()), []);
  const [thumbnailSizeIndex, setThumbnailSizeIndex] = useState(1);
  const [detailWidth, setDetailWidth] = useState(() => {
    try { const value = Number(localStorage.getItem("dfl.dataset-detail-width")); return Number.isFinite(value) && value >= 280 && value <= 680 ? value : 440; }
    catch { return 440; }
  });
  const sideRef = useRef(side);
  const collectionOffsetsRef = useRef({ workspace: 0, recovery: 0 });
  const refreshRequestRef = useRef(0);
  const scanRef = useRef(null);
  const initialRecovery = useRef(null);
  const linkedItem = useRef(null);
  linkedItem.current = focusItem;
  const reportError = useRef(onError);
  reportError.current = onError;
  const annotationRequestRef = useRef(0);
  const maskDirtyRef = useRef(false);
  const writesRef = useRef([]);
  const scannedRef = useRef(new Set());
  sideRef.current = side;
  const setMaskDirty = useCallback((value) => {
    maskDirtyRef.current = value;
    setMaskDirtyState(value);
  }, []);

  useEffect(() => {
    writesRef.current = datasetWriteIds(jobs, commands, side);
  }, [commands, jobs, side]);

  useEffect(() => {
    if (editMasks) onMaskDirtyChange?.(maskDirty);
  }, [editMasks, maskDirty, onMaskDirtyChange]);

  useEffect(() => () => {
    if (editMasks) onMaskDirtyChange?.(false);
  }, [editMasks, onMaskDirtyChange]);

  const resetAnnotation = useCallback(() => {
    annotationRequestRef.current += 1;
    setQuickPreview(false);
    setAnnotation(null);
    setAnnotationError(null);
    setAnnotationLoading(false);
  }, []);

  const refresh = useCallback(async ({
    workspaceOffset: requestedWorkspaceOffset = collectionOffsetsRef.current.workspace,
    recoveryOffset: requestedRecoveryOffset = collectionOffsetsRef.current.recovery,
    automatic = false,
    initial = false,
    workspacePage = false,
    seek = null,
    locate = linkedItem.current?.name,
  } = {}) => {
    // A write completing during this request still needs a subsequent scan.
    const previousScan = scannedRef.current;
    scannedRef.current = new Set(writesRef.current);
    const requestId = refreshRequestRef.current + 1;
    refreshRequestRef.current = requestId;
    scanRef.current?.abort();
    if (!workspacePage) initialRecovery.current?.abort();
    scanRef.current = new AbortController();
    const { signal } = scanRef.current;
    setLoading(true);
    try {
      if (initial && !editMasks && !linkedItem.current) {
        // Do not hold the first usable grid behind an unrelated history scan.
        initialRecovery.current = new AbortController();
        const recoverySignal = initialRecovery.current.signal;
        void runtimeApi.alignedQuarantine(side, { offset:0, limit:datasetPageSize, signal: recoverySignal })
          .then(list => {
            if (recoverySignal.aborted || sideRef.current !== side) return;
            setQuarantine(list);
            setRecoverySelectedKey(datasetAssetKey(list.items[0]) || null);
          }, error => {
            if (!recoverySignal.aborted && sideRef.current === side) setQuarantine({ ...emptyDatasetCollection(side), error });
          });
        let shown;
        const display = list => {
          if (signal.aborted || sideRef.current !== side) return;
          if (!shown || shown.generation !== list.generation) {
            resetAnnotation();
            setCollectionRevision(current => current + 1);
            setWorkspaceSelectedName(current => list.items.some(item => item.name === current) ? current : list.items[0]?.name ?? null);
          }
          shown = list;
          setAssets(list);
          setLoading(false);
        };
        const page = await loadFirstPage(runtimeApi.alignedAssets, side, datasetPageSize, signal, display);
        display(page);
        return !signal.aborted;
      }
      let [nextAssets, nextQuarantine] = await Promise.all([
        loadWholePage(runtimeApi.alignedAssets, side, { offset: requestedWorkspaceOffset, limit: datasetPageSize, locate, signal }),
        // Ordinary paging must not relaunch the recovery metadata reader.
        workspacePage ? null : editMasks
          ? emptyDatasetCollection(side)
          : runtimeApi.alignedQuarantine(side, { offset: requestedRecoveryOffset, limit: datasetPageSize, signal }),
      ]);
      if (nextAssets.total > 0 && nextAssets.items.length === 0 && nextAssets.offset > 0) {
        const fallbackOffset = Math.floor((nextAssets.total - 1) / datasetPageSize) * datasetPageSize;
        nextAssets = await loadWholePage(runtimeApi.alignedAssets, side, { offset: fallbackOffset, limit: datasetPageSize, signal });
      }
      if (nextQuarantine?.total > 0 && nextQuarantine.items.length === 0 && nextQuarantine.offset > 0) {
        const fallbackOffset = Math.floor((nextQuarantine.total - 1) / datasetPageSize) * datasetPageSize;
        nextQuarantine = await runtimeApi.alignedQuarantine(side, { offset: fallbackOffset, limit: datasetPageSize, signal });
      }
      if (requestId !== refreshRequestRef.current || sideRef.current !== side) return false;
      if (automatic && maskDirtyRef.current) {
        scannedRef.current = previousScan;
        return false;
      }
      resetAnnotation();
      setReadError(null);
      setAssets(nextAssets);
      collectionOffsetsRef.current.workspace = nextAssets.offset;
      setWorkspaceOffset(nextAssets.offset);
      if (nextQuarantine) {
        setQuarantine(nextQuarantine);
        collectionOffsetsRef.current.recovery = nextQuarantine.offset;
        setRecoveryOffset(nextQuarantine.offset);
      }
      setCollectionRevision((current) => current + 1);
      // Select the requested tile in the same render as its page. Otherwise
      // the first tile can mount and lose keyboard focus before seek resumes.
      const list = seek?.recovery ? nextQuarantine : nextAssets;
      const target = seek && list.items[Math.min(seek.number, list.total) - 1 - list.offset];
      focusThumbnail.current = Boolean(target && seek.keyboard);
      const selection = (collection, current) => {
        if (locate && collection === nextAssets) return locate;
        if (target && collection === list) return datasetAssetKey(target);
        if (current && collection.items.some(item => datasetAssetKey(item) === current)) return current;
        return datasetAssetKey(collection.items[0]) || null;
      };
      setWorkspaceSelectedName(current => selection(nextAssets, current));
      if (nextQuarantine) setRecoverySelectedKey(current => selection(nextQuarantine, current));
      return { assets: nextAssets, quarantine: nextQuarantine };
    } catch (error) {
      if (requestId === refreshRequestRef.current && sideRef.current === side) setReadError(error);
      return false;
    } finally {
      if (requestId === refreshRequestRef.current && sideRef.current === side) setLoading(false);
    }
  }, [editMasks, resetAnnotation, side]);

  useEffect(() => {
    refreshRequestRef.current += 1;
    collectionOffsetsRef.current = { workspace: 0, recovery: 0 };
    setReadError(null);
    setAssets(null);
    setMove(null);
    setQuarantine(null);
    setDatasetMode("workspace");
    setWorkspaceSelectedName(null);
    setRecoverySelectedKey(null);
    setWorkspaceOffset(0);
    setRecoveryOffset(0);
    resetAnnotation();
    void refresh({ workspaceOffset: 0, recoveryOffset: 0, initial:true });
    return () => {
      scanRef.current?.abort();
      initialRecovery.current?.abort();
      refreshRequestRef.current += 1;
      annotationRequestRef.current += 1;
    };
  }, [refresh, resetAnnotation]);

  useEffect(() => {
    if (needsDatasetRefresh(writesRef.current, scannedRef.current, { loading, datasetAction, maskDirty })) {
      void refresh({ automatic: true });
    }
  }, [commands, jobs, side, loading, datasetAction, maskDirty, refresh]);

  useEffect(() => {
    if (!focusItem || !focusNonce || !assets || assets.pending || assets.side !== side) return;
    if (focusItem.recovery) { setDatasetMode("recovery"); onFocusConsumed?.(); return; }
    if (!assets.items.some(item => item.name === focusItem.name)) {
      if (!loading && !readError) void refresh({ locate:focusItem.name });
      return;
    }
    if (!editMasks) onNotice(t("已在 {side} 数据集中定位 {name}", { side:side.toUpperCase(), name:focusItem.name }));
    setDatasetMode("workspace");
    setWorkspaceSelectedName(focusItem.name);
    resetAnnotation();
    onFocusConsumed?.();
  }, [assets, focusItem, focusNonce, onFocusConsumed, resetAnnotation, side, editMasks, onNotice, t, refresh, loading, readError]);

  const activeCollection = datasetMode === "recovery" ? quarantine : assets;
  const activeItems = activeCollection?.items ?? [];
  const activeOffset = datasetMode === "recovery" ? recoveryOffset : workspaceOffset;
  const selectedKey = datasetMode === "recovery" ? recoverySelectedKey : workspaceSelectedName;
  const selected = activeItems.find((item) => datasetAssetKey(item) === selectedKey) ?? null;
  const selectedIndex = selected ? activeItems.findIndex((item) => datasetAssetKey(item) === selectedKey) : -1;
  const pageLength = activeItems.length;
  const position = selectedIndex < 0 ? null : activeOffset + selectedIndex + 1;
  const moveRevision = selected?.revision || (annotation?.name === selected?.name ? annotation?.revision?.slice(0,20) : null);
  const canMove = !editMasks && !quickPreview && selected && !activeCollection?.pending && activeCollection?.side === side && !loading && !readError
    && (datasetMode === "recovery" ? Boolean(selected.token) : !selected.token && Boolean(moveRevision));

  useLayoutEffect(() => {
    if (editMasks || !selectedKey) return;
    const grid = thumbnails.current;
    const button = grid?.querySelector(".asset-thumbnail.is-active");
    if (!button) return;
    if (focusThumbnail.current && (grid.contains(document.activeElement) || document.activeElement === document.body
      || document.activeElement?.closest(".review-position"))) {
      button.focus({ preventScroll: true });
    }
    focusThumbnail.current = false;
    // Scroll the thumbnail pane only. On a phone the inspector may be in view.
    const bounds = grid.getBoundingClientRect();
    const tile = button.getBoundingClientRect();
    if (tile.top < bounds.top) grid.scrollTop += tile.top - bounds.top - 4;
    else if (tile.bottom > bounds.bottom) grid.scrollTop += tile.bottom - bounds.bottom + 4;
  }, [editMasks, selectedKey, collectionRevision, thumbnailSizeIndex, datasetMode]);

  // Paint the right thumbnail on every keystroke. Only repeated movements
  // within the same page defer full resolution and metadata until a pause.
  useEffect(() => {
    if (!quickPreview) return;
    const timer = window.setTimeout(() => setQuickPreview(false), 64);
    return () => window.clearTimeout(timer);
  }, [quickPreview, selectedKey]);

  // Give the remainder of the page priority on the shared read-only worker.
  // A manual selection is inspected immediately even during that read.
  const deferInspector = activeCollection?.pending === true && selectedIndex === 0 && !readError;
  useEffect(() => {
    if (quickPreview) return;
    if (deferInspector) { setAnnotationLoading(true); return; }
    if (
      !selected
      || activeCollection?.side !== side
      || !selected.hasDflMetadata
    ) {
      setAnnotation(null);
      setAnnotationError(null);
      setAnnotationLoading(false);
      return;
    }
    const controller = new AbortController();
    const { signal } = controller;
    const requestId = annotationRequestRef.current + 1;
    annotationRequestRef.current = requestId;
    setAnnotation(null);
    setAnnotationError(null);
    setAnnotationLoading(true);
    const request = selected.token
      ? runtimeApi.quarantinedAnnotation(side, selected.token, selected.name, { signal })
      : runtimeApi.alignedAnnotation(side, selected.name, { signal });
    void request
      .then((value) => {
        if (!selected.token && selected.revision && value.revision && !value.revision.startsWith(selected.revision))
          throw new Error("图片已变化，请保留草稿并刷新核对");
        if (!signal.aborted && requestId === annotationRequestRef.current) setAnnotation(value);
      })
      .catch((error) => {
        if (signal.aborted || requestId !== annotationRequestRef.current) return;
        setAnnotationError(error);
        reportError.current(error);
      })
      .finally(() => {
        if (!signal.aborted && requestId === annotationRequestRef.current) setAnnotationLoading(false);
      });
    return () => {
      controller.abort();
      if (annotationRequestRef.current === requestId) annotationRequestRef.current += 1;
    };
  }, [activeCollection?.side, collectionRevision, datasetMode, deferInspector, quickPreview, selected?.hasDflMetadata, selected?.name, selected?.token, side]);

  const previewReady = !quickPreview && (!selected?.hasDflMetadata ||
    (!annotationLoading && !annotationError && annotation?.name === selected.name));
  const warmed = useRef(null);
  useEffect(() => {
    if (!previewReady || loading || readError || datasetAction || datasetMode === "recovery" || !assets || assets.pending || assets.side !== side
      || assets.offset + datasetPageSize >= assets.total || !window.requestIdleCallback
      || navigator.connection?.saveData) return;
    // Checking the current photo reads its bytes before requesting the shared
    // worker. Starting the next page even a frame later can still overtake it.
    const key = side + ":" + assets.offset + ":" + collectionRevision;
    if (warmed.current === key) return;
    const controller = new AbortController();
    let idle;
    const timer = window.setTimeout(() => {
      idle = window.requestIdleCallback(() => {
        if (document.hidden) return;
        warmed.current = key;
        void runtimeApi.alignedAssets(side, { offset: assets.offset + datasetPageSize, limit: datasetPageSize,
          warm: true, signal: controller.signal }).catch(() => {});
      });
    }, assets.offset === 0 && !editMasks ? 0 : 100);
    return () => {
      window.clearTimeout(timer);
      if (idle != null) window.cancelIdleCallback(idle);
      controller.abort();
    };
  }, [previewReady, collectionRevision, assets?.side, assets?.pending, assets?.offset, assets?.total, side, datasetMode, loading, editMasks, readError, datasetAction]);

  const inventoryTimer = useRef(null);
  useEffect(() => () => {
    if (inventoryTimer.current) {
      clearTimeout(inventoryTimer.current);
      inventoryTimer.current = null;
      void onInventoryChange?.();
    }
  }, [side,onInventoryChange]);

  const confirmDiscardMask = useCallback(() => !maskDirtyRef.current
    || window.confirm(t("当前 XSeg 标注尚未写入 JPG。已暂存的草稿仅限本标签页，确定离开吗？")), [t]);
  const refreshDataset = async () => {
    if (!confirmDiscardMask()) return;
    const result = await refresh();
    if (result) setMaskDirty(false);
  };
  const selectAsset = useCallback((item) => {
    if (!confirmDiscardMask()) return;
    resetAnnotation();
    if (datasetMode === "recovery") {
      setRecoverySelectedKey(datasetAssetKey(item));
    } else {
      setWorkspaceSelectedName(item.name);
    }
    setMaskDirty(false);
  }, [confirmDiscardMask, datasetMode, resetAnnotation, setMaskDirty]);
  // Following an uncertain move or a failed scan, only a fresh read of both
  // lists may clear the warning and enable the next edit.
  const pageOnly = !editMasks && datasetMode === "workspace" && !readError;
  const seekFace = async (number, keyboard = false) => {
    if (editMasks || loading || datasetAction || !Number.isSafeInteger(number)
      || number < 1 || number > activeCollection.total || number === position) return;
    const offset = Math.floor((number - 1) / datasetPageSize) * datasetPageSize;
    const recovery = datasetMode === "recovery";
    if (offset !== activeOffset || (activeCollection.pending && number > activeOffset + pageLength)) {
      await refresh({ [recovery ? "recoveryOffset" : "workspaceOffset"]: offset,
        workspacePage: pageOnly, seek: { recovery, number, keyboard } });
      return;
    }
    const target = activeItems[number - 1 - activeOffset];
    if (!target) return;
    focusThumbnail.current = keyboard;
    resetAnnotation();
    const now = performance.now();
    setQuickPreview(now - lastStep.current < 96);
    lastStep.current = now;
    if (recovery) setRecoverySelectedKey(datasetAssetKey(target));
    else setWorkspaceSelectedName(target.name);
  };
  const browseKeys = useThumbnailKeys({ grid:thumbnails, position, total:activeCollection?.total ?? 0,
    pageSize:datasetPageSize, loading, readError, disabled:editMasks || Boolean(datasetAction || move),
    seek:seekFace, side, mode:datasetMode });
  const navigateAsset = async (direction) => {
    if (loading || !activeItems.length || selectedIndex < 0 || !confirmDiscardMask()) return;
    const nextIndex = selectedIndex + direction;
    if (nextIndex < 0 || nextIndex >= activeItems.length) {
      if (datasetMode !== "workspace") return;
      const hasAdjacentPage = direction < 0
        ? workspaceOffset > 0
        : workspaceOffset + pageLength < (assets?.total ?? 0);
      if (!hasAdjacentPage) return;
      const nextOffset = direction < 0
        ? Math.max(0, workspaceOffset - datasetPageSize)
        : workspaceOffset + datasetPageSize;
      const result = await refresh({ workspaceOffset: nextOffset });
      const nextItem = direction < 0 ? result?.assets?.items.at(-1) : result?.assets?.items[0];
      if (result && sideRef.current === side) {
        setMaskDirty(false);
        if (nextItem) setWorkspaceSelectedName(nextItem.name);
      }
      return;
    }
    resetAnnotation();
    if (datasetMode === "recovery") {
      setRecoverySelectedKey(datasetAssetKey(activeItems[nextIndex]));
    } else {
      setWorkspaceSelectedName(activeItems[nextIndex].name);
    }
    setMaskDirty(false);
  };
  const loadPreviousAnnotation = async track => {
    const load = previous => track ? runtimeApi.desk("track", { side, previous, current: selected.name,
      projectId: workspace.projectId ?? "default" }) : runtimeApi.alignedAnnotation(side, previous);
    if (!assets?.items.length || selectedIndex < 0) return null;
    if (selectedIndex > 0) {
      return load(assets.items[selectedIndex - 1].name);
    }
    if (workspaceOffset <= 0) return null;
    const previousPage = await runtimeApi.alignedAssets(side, {
      offset: workspaceOffset - 1,
      limit: 1,
    });
    const previousItem = previousPage.items[0];
    if (!previousItem?.hasDflMetadata) return null;
    return load(previousItem.name);
  };
  const shortcuts = ["extract_frames", "extract_faces", "sort_faces"]
    .map(id => commands.find(command => command.id === side + "." + id)).filter(Boolean);

  const switchDatasetMode = (nextMode) => {
    if (nextMode === datasetMode || !confirmDiscardMask()) return;
    resetAnnotation();
    setDatasetMode(nextMode);
    if (nextMode === "recovery") {
      // The count shown during browsing is a snapshot. Never offer a restore
      // from that snapshot without re-reading the recovery directory.
      setQuarantine(null);
      void refresh();
    }
    if (nextMode === "workspace" && !workspaceSelectedName) {
      setWorkspaceSelectedName(assets?.items[0]?.name ?? null);
    }
    setMaskDirty(false);
  };

  const changePage = async (direction) => {
    if (loading || datasetAction || !confirmDiscardMask()) return;
    const nextOffset = Math.max(0, activeOffset + (direction * datasetPageSize));
    if (nextOffset === activeOffset) return;
    // Keep the current selection and annotation until refresh commits a new page.
    const result = await refresh(datasetMode === "recovery"
      ? { recoveryOffset: nextOffset } : { workspaceOffset: nextOffset, workspacePage: pageOnly });
    if (result && sideRef.current === side) setMaskDirty(false);
  };

  const confirmMove = async reviewed => {
    if (moving.current) return;
    if (!canMove || move.item !== selected || move.side !== side || move.revision !== collectionRevision) {
      setMove(null);
      onNotice(t("列表已变化，请重新选择图片。"), "warning");
      return;
    }
    moving.current = true;
    const item = move.item;
    const restore = Boolean(item.token);
    setDatasetAction(restore ? "restore" : "quarantine");
    try {
      await withRequestDeadline(signal => restore
        ? runtimeApi.restoreAligned(side, item.token, item.name, { signal, revision:move.revisionHash, ...reviewed })
        : runtimeApi.quarantineAligned(side, item.name, { signal, revision:move.revisionHash }), { timeoutMs: 30_000 });
      onNotice(restore ? t("{name} 已恢复到 {side} aligned", { name: item.name, side: side.toUpperCase() })
        : t("{name} 已移入隔离区，可随时恢复", { name: item.name }));
      void onInventoryChange?.();
      if (sideRef.current !== side) return;
      setMove(null);
      await refresh({ recoveryOffset: restore ? recoveryOffset : 0,
        seek: position ? { number: position, recovery: restore } : null });
    } catch (error) {
      onError(error);
      if (sideRef.current === side) {
        setReadError({ moveFailed: true, message: error.message });
        void onInventoryChange?.();
      }
    } finally {
      moving.current = false;
      setMove(null);
      setDatasetAction(null);
    }
  };

  return (
    <section className={`dataset-view ${editMasks ? "is-mask-editor-view" : "is-browser-view"}`}>
      <header className="operation-header dataset-header">
        <div>
          <h2>{editMasks ? t("XSeg Web 遮罩编辑器") : t("{side} 数据集", { side: side.toUpperCase() })}</h2>
          <p>
            {editMasks
              ? t("在浏览器中直接读写 DFL aligned JPG 的 include / exclude 多边形。")
              : t("隔离的图片可从恢复区找回。")}
          </p>
        </div>
        <div className="dataset-header-actions">
          {editMasks && (
            <div className="side-switch">
              {["src", "dst"].map((value) => (
                <button
                  className={side === value ? "is-active" : ""}
                  aria-pressed={side === value}
                  key={value}
                  type="button"
                  onClick={() => {
                    if (value === side || !confirmDiscardMask()) return;
                    setMaskDirty(false);
                    onSideChange(value);
                  }}
                >
                  {value.toUpperCase()}
                </button>
              ))}
            </div>
          )}
          <button className="button secondary" type="button" onClick={() => void refreshDataset()} disabled={loading}>
            <IconRefresh size={15} />{loading ? t("扫描中") : readError ? t("重试") : t("刷新")}
          </button>
        </div>
      </header>
      {readError && <div className="workspace-read-error" role="alert">
        <strong>{readError.moveFailed ? t("请重新扫描工作区和恢复区，核对图片位置后再操作。")
          : t(assets ? "数据集刷新失败，当前显示上次读取的内容。" : "无法读取数据集，请重试。")}</strong>
        <p>{t(readError.message)}</p>
      </div>}
      {editMasks ? <section className="mask-workflow-guidance" aria-label={t("遮罩处理方式")}>
        <header><strong>{t("手工修正")}</strong><details><summary>{t("查看遮罩用途")}</summary><div className="workflow-guidance">
          <div><strong>{t("手工修正")}</strong><p>{t("逐张修正 include / exclude 多边形。已有人工标注与已应用遮罩分别显示，保存后再检查边缘。")}</p></div>
          <div><strong>{t("自动应用遮罩")}</strong><p>{t("将内置或所选 XSeg 写入本侧 aligned；需要批量更新遮罩时使用。")}</p></div>
          <div><strong>{t("辅助 XSeg 训练")}</strong><p>{t("用手工标注训练场景专用遮罩，适合内置遮罩无法覆盖的遮挡或轮廓。")}</p></div>
        </div></details><div className="mask-workflow-actions">
          <button type="button" className="button secondary" disabled={maskDirty} title={maskDirty ? t("先保存或放弃当前手工修改") : undefined} onClick={() => onOpenCommand(`xseg.apply_${side}`)}>{t("配置自动应用")}</button>
          <button type="button" className="button secondary" disabled={maskDirty} title={maskDirty ? t("先保存或放弃当前手工修改") : undefined} onClick={() => onOpenCommand("xseg.train")}>{t("配置 XSeg 训练")}</button>
        </div></header>
      </section> : null}
      {datasetAction ? (
        <LoadingProgress
          compact
          tone={editMasks ? "violet" : "green"}
          label={datasetAction === "quarantine" ? t("正在隔离样本…") : t("正在恢复样本…")}
          detail={t("完成后会重新扫描当前数据集")}
          operationKey={`dataset:${side}:${datasetMode}:${datasetAction}`}
        />
      ) : loading && editMasks ? (
        <LoadingProgress
          compact
          tone="violet"
          label={assets ? t("正在刷新 aligned 数据集…") : t("正在扫描 aligned 数据集…")}
          detail={t("正在读取样本与可恢复隔离区")}
          operationKey={`dataset:${side}:${datasetMode}:scan`}
        />
      ) : null}

      {!editMasks && (
        <div className="dataset-command-strip" role="toolbar" aria-label={t("数据集操作")}>
          <div className="dataset-command-primary">
            {onOpenRoles ? <button type="button" className="dataset-person-entry" onClick={() => onOpenRoles(side)}><IconPhoto size={16}/>{t("选择人物")}</button> : null}
            {datasetMode === "workspace" ? (
              <>
                {shortcuts.map((command) => (
                  <button type="button" className="dataset-shortcut" key={command.id} title={command.label} onClick={() => onOpenCommand(command.id)}>
                    <IconPlayerPlay size={14} />{command.shortLabel}
                  </button>
                ))}
                <button type="button" aria-haspopup="dialog" onClick={() => onOpenTools(side)}>
                  <IconSearch size={15} />{t("{side} 全部工具", { side: side.toUpperCase() })}
                </button>
              </>
            ) : (
              <div className="dataset-recovery-summary">
                <IconShieldCheck size={17} />
                <span>
                  <strong>{t("恢复区")}</strong>
                  <small>{t("隔离样本不会参与训练、合成或导出")}</small>
                </span>
              </div>
            )}
          </div>
          <div className="dataset-command-context">
            <button
              className={`dataset-mode-toggle${datasetMode === "recovery" ? " is-recovery-active" : ""}`}
              type="button"
              aria-controls="dataset-browser-panel"
              aria-label={datasetMode === "workspace" ? t("切换到恢复区") : t("切换到工作区")}
              disabled={Boolean(datasetAction) || (datasetMode === "workspace" && (loading || !quarantine))}
              title={quarantine?.error?.message}
              onClick={() => quarantine?.error && datasetMode === "workspace"
                ? void refreshDataset() : switchDatasetMode(datasetMode === "workspace" ? "recovery" : "workspace")}
            >
              {datasetMode === "workspace" ? <IconShieldCheck size={15} /> : <IconPhoto size={15} />}
              {datasetMode === "workspace" ? t("恢复区") : t("工作区")}
              {datasetMode === "workspace" && <span className="dataset-mode-count">{quarantine?.error ? t("重试") : quarantine?.total ?? "—"}</span>}
            </button>
            <button
              className={datasetMode === "workspace" ? "dataset-context-action is-danger" : "dataset-context-action is-restore"}
              type="button"
              onClick={() => setMove({ side, item: selected, revision: collectionRevision, revisionHash:moveRevision })}
              disabled={!canMove || Boolean(datasetAction)}
              aria-haspopup="dialog"
            >
              {datasetMode === "workspace" ? <IconArchive size={15} /> : <IconRestore size={15} />}
              {datasetMode === "workspace" ? t("隔离") : t("恢复")}
            </button>
          </div>
        </div>
      )}

      {!activeItems.length ? (
        !loading && !readError && activeCollection?.total === 0
          ? <EmptyDataset side={side} recovery={datasetMode === "recovery"} workspace={workspace}
              onOpenMedia={onOpenMedia} onOpenCommand={onOpenCommand} />
          : <div id="dataset-browser-panel" className="dataset-loading">
              {loading && !editMasks && !datasetAction && <LoadingProgress inline compact
                label={datasetMode === "recovery" ? t("正在读取恢复区…") : t("正在扫描 aligned 数据集…")}
                detail={t("正在读取样本与可恢复隔离区")} operationKey={`dataset:${side}:${datasetMode}:scan`}/>}
            </div>
      ) : <>
      {editMasks && <ViewerWidth width={detailWidth} onChange={setDetailWidth}/>}
      <div id="dataset-browser-panel" className={`dataset-layout ${editMasks ? "is-mask-editor" : "is-browser"}`} style={{ "--dataset-inspector-width": `${detailWidth}px` }}>
        {!editMasks && <DatasetReview item={selected} current={position} total={activeCollection.total}
          disabled={loading || Boolean(datasetAction)} onSeek={seekFace}>
          <ViewerWidth width={detailWidth} onChange={setDetailWidth}/>
        </DatasetReview>}
        <aside className="asset-browser" aria-busy={loading || Boolean(activeCollection?.pending)}>
          <div className="asset-browser-heading">
            <div>
              {datasetMode === "recovery" ? <IconShieldCheck size={18} /> : <IconPhoto size={18} />}
              <strong>
                {datasetMode === "recovery"
                  ? t("恢复区人脸（数量：{count}）", { count: activeCollection?.total ?? 0 })
                  : t("aligned 人脸（数量：{count}）", { count: activeCollection?.total ?? 0 })}
              </strong>
            </div>
            <div className="asset-browser-heading-tools">
              {loading && !editMasks && <span className="asset-page-loading" role="status">{t("正在读取…")}</span>}
              <div className="asset-thumbnail-density" role="group" aria-label={t("缩略图密度")}>
                <button
                  type="button"
                  aria-label={t("减少每行数量，放大缩略图")}
                  title={t("减少每行数量，放大缩略图")}
                  disabled={thumbnailSizeIndex >= thumbnailMinWidths.length - 1}
                  onClick={() => setThumbnailSizeIndex((current) => Math.min(current + 1, thumbnailMinWidths.length - 1))}
                >
                  <IconMinus size={14} stroke={2} />
                </button>
                <button
                  type="button"
                  aria-label={t("增加每行数量，缩小缩略图")}
                  title={t("增加每行数量，缩小缩略图")}
                  disabled={thumbnailSizeIndex <= 0}
                  onClick={() => setThumbnailSizeIndex((current) => Math.max(current - 1, 0))}
                >
                  <IconPlus size={14} stroke={2} />
                </button>
              </div>
            </div>
          </div>
          <div
            className="asset-thumbnails"
            ref={thumbnails}
            {...browseKeys}
            style={{ "--asset-thumbnail-min": `${thumbnailMinWidths[thumbnailSizeIndex]}px`,
              "--compact-columns": thumbnailMinWidths.length - thumbnailSizeIndex }}
          >
            {activeItems.map((item) => (
              <AssetThumbnail key={datasetAssetKey(item) + (item.revision ?? "")}
                item={item} active={selectedKey === datasetAssetKey(item)}
                tabbable={editMasks || !selected}
                draft={editMasks && savedDrafts.has(draftKey(projectId,side,item.name))}
                onSelect={selectAsset}/>
            ))}
          </div>
          <div className="asset-browser-pager" role="navigation" aria-label={t("素材分页") }>
            <button
              type="button"
              aria-label={t("上一页素材")}
              disabled={loading || Boolean(datasetAction) || activeOffset <= 0}
              onClick={() => changePage(-1)}
            >
              <IconArrowLeft size={15} />{t("上一页")}
            </button>
            <span>
              {activeCollection?.total
                ? `${activeOffset + 1}–${activeOffset + pageLength} / ${activeCollection.total}`
                : "0 / 0"}
            </span>
            <button
              type="button"
              aria-label={t("下一页素材")}
              disabled={loading || Boolean(datasetAction) || activeOffset + datasetPageSize >= (activeCollection?.total ?? 0)}
              onClick={() => changePage(1)}
            >
              {t("下一页")}<IconArrowRight size={15} />
            </button>
          </div>
        </aside>

        <section
          className="asset-detail"
          aria-label={selected ? t("{name} 图层预览", { name: selected.name }) : t("人脸图层预览")}
        >
          {selected ? (
            <>
              {editMasks ? (
                !selected.hasDflMetadata || annotationError ? (
                  <div className="asset-detail-loading is-error" role="alert">
                    <IconAlertTriangle size={24} />
                    <strong>{t("无法读取 DFL 图层数据")}</strong>
                    <span>{annotationError?.message ?? t("元数据无效")}</span>
                  </div>
                ) : (
                  <AnnotationCanvas
                    key={JSON.stringify([side, selected.name, collectionRevision])}
                    projectId={projectId}
                    onDraftChange={refreshDrafts}
                    side={side}
                    item={selected}
                    annotation={annotation}
                    clipboard={maskClipboard}
                    locked={loading || Boolean(readError) || !workspace}
                    onClipboardChange={setMaskClipboard}
                    onNavigate={navigateAsset}
                    onLoadPrevious={loadPreviousAnnotation}
                    onDirtyChange={setMaskDirty}
                    onError={onError}
                    onSaved={(result) => {
                      onNotice(t("已写入 {count} 个多边形标注", { count: result.polygonCount }));
                      if (!result.revision || !Array.isArray(result.polygons) || !result.cleaning?.verified) {
                        void onInventoryChange?.();
                        void refresh();
                        return;
                      }
                      // The JPEG pixels are unchanged. Only patch the verified item and
                      // its editor baseline. Keep other thumbnails and selection mounted.
                      setAssets(list => list?.side !== side ? list : { ...list, items:list.items.map(item =>
                        item !== selected ? item : { ...item, polygonCount:result.polygonCount,
                          pointCount:result.pointCount, revision:result.revision.slice(0,20) }) });
                      setAnnotation(current => current !== annotation ? current :
                        { ...current, revision:result.revision, polygons:result.polygons });
                      clearTimeout(inventoryTimer.current);
                      inventoryTimer.current = setTimeout(() => {
                        inventoryTimer.current = null;
                        void onInventoryChange?.();
                      }, 750);
                    }}
                  />
                )
              ) : (
                <AssetInspector
                  annotation={annotation}
                  annotationError={annotationError}
                  annotationLoading={annotationLoading}
                  quickPreview={quickPreview}
                  item={selected}
                  onOpenTool={loading || readError || quickPreview ? undefined : onOpenTool}
                  onOpenXSeg={loading || readError || quickPreview ? undefined : onOpenXSeg}
                  side={side}
                />
              )}
            </>
          ) : (
            <div className="asset-detail-empty">
              {datasetMode === "recovery" ? <IconShieldCheck size={28} /> : <IconPhoto size={28} />}
              {datasetMode === "recovery" ? t("选择恢复区中的图片查看。") : t("选择一张 aligned 人脸查看。")}
            </div>
          )}
        </section>
      </div>
      </>}
      {move && <FaceMoveDialog action={move} busy={Boolean(datasetAction)} onClose={() => setMove(null)} onConfirm={confirmMove}/>}
    </section>
  );
}

function EmptyDataset({ side, recovery, workspace, onOpenMedia, onOpenCommand }) {
  const { t } = useI18n();
  const name = side.toUpperCase();
  const frames = workspace?.datasets?.[side + "Frames"]?.count;
  const video = workspace?.materials?.[side];
  const command = frames > 0 ? "extract_faces" : frames === 0 && video ? "extract_frames" : null;
  return <div className="asset-browser-empty" id="dataset-browser-panel">
    {recovery ? <>
      <IconShieldCheck size={28} />
      <strong>{t("恢复区暂无图片。")}</strong>
      <span>{t("隔离的图片会显示在这里，可按需恢复到原数据集。")}</span>
    </> : <>
      <IconPhoto size={28} />
      <strong>{t("{side} 暂无对齐人脸", { side: name })}</strong>
      <span>{command === "extract_faces" ? t("已有 {count} 张视频帧，切脸后可在这里检查人脸。", { count: frames.toLocaleString() })
        : command === "extract_frames" ? t("已导入视频，请先提帧，再从视频帧中提取人脸。")
        : t("检查 {side} 视频或帧序列，切脸后可在这里检查人脸。", { side: name })}</span>
      <button type="button" className="button primary" onClick={() => command ? onOpenCommand(side + "." + command) : onOpenMedia()}>
        {command === "extract_faces" ? t("配置 {side} 切脸", { side: name })
          : command === "extract_frames" ? t("配置 {side} 提帧", { side: name }) : t("检查工作区素材")}
      </button>
    </>}
  </div>;
}

export function ModelSummaryAside({ workspace, trainingJob, savedModel, onSelectModel, nextStep, onNext }) {
  const { t } = useI18n();
  if (!workspace) {
    return (
      <aside className="model-summary-aside">
        <LoadingProgress compact label={t("正在读取模型目录…")} detail={t("正在核对模型家族与文件状态")} />
      </aside>
    );
  }
  return (
    <aside className="model-summary-aside">
      <div className="model-summary-heading">
        <IconBoxModel2 size={19} />
        <h3>{t("已检测模型")}</h3>
      </div>
      {workspace?.models?.length ? workspace.models.map((model) => (
        <div className="model-summary-row" key={`${model.type}-${model.name}`}>
          <span>{model.type === "TAE" ? "TAEQI2.1" : model.type}</span>
          <div>
            <strong>{model.name}</strong>
            <small>{t("{count} 个文件", { count: model.fileCount })} · {t(model.restorePending ? "上次恢复未完成，请先在工作区重试恢复。" : model.ready === false ? "缺少必要文件" : "已发现，使用前检查")}</small>
            {isReadyFaceModel(model) && onSelectModel && <button type="button" className="text-button"
              disabled={jobHoldsWorkspace(trainingJob)}
              aria-pressed={savedModel === model} onClick={() => onSelectModel(model)}>
              {t(savedModel === model ? "正在使用" : "使用模型")}
            </button>}
          </div>
        </div>
      )) : (
        <div className="model-empty-guide">
          <strong>{t("还没有可用模型")}</strong>
          {nextStep && <button className="text-button" type="button" disabled={nextStep.pending} onClick={onNext}>
            {t("下一步：{step}", { step: t(nextStep.label) })}
          </button>}
          <small>{t("训练生成的模型文件会自动出现在这里。")}</small>
        </div>
      )}
    </aside>
  );
}

export function SettingsView({ serviceOnline, onPrepareVision, health, releaseState, focusRequest, jobs, queueProps, onError, onNotice, onSwitchProject }) {
  const { language, t } = useI18n();
  const [diagnosticBusy, setDiagnosticBusy] = useState(false);
  const [diagnosticMeta, setDiagnosticMeta] = useState(null);
  const releasePanelRef = useRef(null);
  const projectPanelRef = useRef(null);
  const environmentPanelRef = useRef(null);
  useEffect(() => {
    const target = { release: releasePanelRef, projects: projectPanelRef, environment: environmentPanelRef }[focusRequest?.target]?.current;
    if (!target) return;
    target.focus({ preventScroll: true });
    target.scrollIntoView({ block: "start" });
  }, [focusRequest]);
  const activeJobCount = jobs.filter(jobHoldsWorkspace).length;
  const exportDiagnostics = async () => {
    setDiagnosticBusy(true);
    try {
      const snapshot = await runtimeApi.diagnostics();
      const generatedAt = snapshot.generatedAt ?? new Date().toISOString();
      const blob = new Blob([`${JSON.stringify(snapshot, null, 2)}\n`], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `dfl-pt-webui-diagnostics-${generatedAt.replace(/[:.]/g, "-")}.json`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      setDiagnosticMeta({
        version: snapshot.product?.version ?? health?.version ?? "—",
        sampledAt: generatedAt,
      });
      onNotice(t("诊断摘要已导出到本机下载目录。"));
    } catch (error) {
      onError(error);
    } finally {
      setDiagnosticBusy(false);
    }
  };
  return (
    <section className="operation-view settings-view">
      <header className="operation-header">
        <div>
          <h2>{t("运行时与恢复")}</h2>
          <p>{t("检查本机工具链，查看任务日志或复用历史参数重新配置。")}</p>
        </div>
        <span className="operation-count">{health?.loopbackOnly ? t("仅本机访问") : t("状态未知")}</span>
      </header>
      <div ref={environmentPanelRef} tabIndex={-1}>
        <ToolchainPanel online={serviceOnline} onPrepareVision={onPrepareVision} runtime={health?.runtime}/>
      </div>
      <div ref={releasePanelRef} tabIndex={-1}><ReleaseFeedbackPanel releaseState={releaseState} onNotice={onNotice} onError={onError} /></div>
      <section className="diagnostic-export-strip">
        <span className="diagnostic-export-icon"><IconShieldCheck size={18} /></span>
        <div>
          <strong>{t("诊断摘要")}</strong>
          <p>{t("仅导出运行状态摘要，不含绝对路径、命令参数或终端内容。")}</p>
          <small aria-live="polite">
            {t("产品版本 {version} · 最近采样 {sampledAt}", {
              version: diagnosticMeta?.version ?? health?.version ?? "—",
              sampledAt: diagnosticMeta?.sampledAt
                ? new Date(diagnosticMeta.sampledAt).toLocaleString(language === "zh" ? "zh-CN" : "en-US")
                : t("尚未采样"),
            })}
          </small>
        </div>
        <button
          className="button secondary"
          type="button"
          onClick={() => void exportDiagnostics()}
          disabled={diagnosticBusy}
        >
          <IconDownload size={15} />{diagnosticBusy ? t("正在生成…") : t("导出诊断摘要")}
        </button>
      </section>
      <div ref={projectPanelRef} tabIndex={-1}><ProjectManagerPanel health={health} activeJobCount={activeJobCount} onSwitchProject={onSwitchProject} onNotice={onNotice}/></div>
      <TaskQueue key={health?.runtime?.current?.workspace} {...queueProps}/>
      <section className="deferred-section">
        <IconX size={18} />
        <div>
          <strong>{t("WebUI 替代与待补能力")}</strong>
          <p>{t("aligned 浏览与日常相似图审查优先使用 WebUI，相似组可选择每批最多 500 张，或比较两批各最多 250 张。EbSynth 的关键帧结果传播尚未实现，列为后续原生功能候选；已有外部程序可选配置。")}</p>
        </div>
      </section>
    </section>
  );
}
