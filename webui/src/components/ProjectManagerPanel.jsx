import { useEffect, useId, useRef, useState } from "react";
import { IconBoxModel2, IconCheck, IconRefresh } from "@tabler/icons-react";
import { normalizeProjectName, normalizeProjectId, projectIdentityIssues } from "../../shared/project-identity.mjs";
import { useI18n } from "../i18n.jsx";
import { runtimeApi } from "../runtime/api.js";
import { useWorkspaceRead } from "../runtime/useWorkspaceRead.js";
import { LoadingProgress } from "./ProgressFeedback.jsx";
import { ProjectActivity } from "./WorkflowActivity.jsx";

const readProjects = () => runtimeApi.projects({ signal: AbortSignal.timeout(15_000) });

export function ProjectManagerPanel({ health, activeJobCount, blockedReason, onSwitchProject, onNotice }) {
  const { t } = useI18n();
  const { data, loading, error, refresh } = useWorkspaceRead(readProjects);
  const [name, setName] = useState("");
  const [id, setId] = useState("");
  const [practice,setPractice] = useState(false);
  const [creation, setCreation] = useState({ phase: "idle", error: null });
  const [review, setReview] = useState(null);
  const [linkName, setLinkName] = useState("");
  const creating = useRef(false);
  const fieldId = useId();
  const runningId = health?.project?.id ?? data?.runningId;
  const pending = Boolean(data?.restartPending || (data && runningId && data.activeId !== runningId));
  const pendingProject = pending ? data?.projects.find(project => project.id === data.activeId) : null;
  const busy = creation.phase === "creating";
  const uncertain = creation.phase === "unknown";
  const normalizedName = normalizeProjectName(name);
  const normalizedId = normalizeProjectId(id);
  const issues = projectIdentityIssues(normalizedName, normalizedId, data?.projects);
  const nameError = name ? (issues.name ? t("项目名称需为 1–64 个字符，不能包含路径符号。") : "") : "";
  const idError = id ? (issues.id === "PROJECT_EXISTS" ? t("这个项目标识已存在，请换一个标识。")
    : issues.id ? t("标识需包含英文字母或数字，不能使用 default、CON 等系统保留名称。") : "") : "";
  const formBlocked = busy || uncertain || loading || !data || Boolean(error) || pending;
  const directoryBlocked = formBlocked || activeJobCount > 0 || !runningId || Boolean(blockedReason);
  const link = review?.action === "associate";
  const linkInvalid = link && Boolean(projectIdentityIssues(normalizeProjectName(linkName),review.id).name);
  const existing = data?.available?.find(project => project.id === normalizedId);
  const chooseTemplate = () => {
    if (!practice && !id && !name) {
      const taken = new Set([...data.projects,...(data.available ?? [])].map(item=>item.id));
      let n=1;
      while (taken.has("practice-"+n)) n++;
      setId("practice-"+n);
      setName(t("练习项目")+" "+n);
    }
    setPractice(!practice);
    setCreation({phase:"idle"});
  };
  useEffect(() => { void refresh(); }, [refresh, health?.project?.id]);

  const inspect = (project, action) => {
    setReview({ ...project, action });
    setLinkName(normalizedId === project.id && name ? name : project.id);
    setCreation({phase:"idle", error:null});
  };
  const create = async event => {
    event.preventDefault();
    if (creating.current || (review ? directoryBlocked || linkInvalid : (practice ? directoryBlocked : formBlocked) || issues.name || issues.id || existing)) return;
    creating.current = true;
    setCreation({ phase: "creating", error: null });
    try {
      const options = {signal:AbortSignal.timeout(practice ? 90_000 : 15_000)};
      if (review) {
        const payload = {confirm:true, revision:review.revision};
        if (link) await runtimeApi.associateProject({...payload,id:review.id,name:normalizeProjectName(linkName)},options);
        else await runtimeApi.repairProject(review.id,payload,options);
        const message = link ? "项目目录已关联，当前工作区保持不变。" : "已补建缺少的目录，当前工作区保持不变。";
        setCreation({phase:"updated",message});
        onNotice?.(t(message));
        setReview(null);
        if (link && normalizedId === review.id) { setName(""); setId(""); }
        await refresh();
        return;
      }
      const project = await runtimeApi.createProject({ name: normalizedName, id: normalizedId, ...(practice && {template:"practice"}) }, options);
      setName(""); setId(""); setPractice(false);
      setCreation({ phase: "created", error: null, name: project.name, project });
      onNotice?.(t("项目“{name}”已创建，当前工作区保持不变。", { name: project.name }));
      await refresh();
    } catch (failure) {
      const rejected = failure.status >= 400 && failure.status < 500 && ![408, 425].includes(failure.status);
      setCreation({ phase: rejected ? "error" : "unknown", error: failure });
    } finally { creating.current = false; }
  };
  const recheckCreation = async () => {
    if (await refresh()) { setCreation({ phase: "idle", error: null }); setReview(null); }
  };
  const edit = setter => event => {
    setter(event.target.value);
    if (!uncertain) setCreation({ phase: "idle", error: null });
  };
  return <section className="project-manager-section">
    <header>
      <div><IconBoxModel2 size={19}/><div><h3>{t("受管项目工作区")}</h3><p>{t("每个项目独立保存素材、模型、任务日志、诊断与恢复记录。")}</p></div></div>
      <div className="project-list-controls"><span className={activeJobCount || pending ? "is-warning" : "is-ok"}>
        {pending ? t("项目切换尚未完成") : activeJobCount ? t("{count} 个任务阻止切换", { count: activeJobCount }) : runningId ? t("当前项目已连接") : t("等待服务状态")}
      </span>{pendingProject ? <button type="button" className="button secondary" onClick={() => onSwitchProject({ ...pendingProject, checkOnly: true })}>{t("检查切换状态")}</button> : null}
      <button type="button" className="button secondary" disabled={loading || busy} onClick={() => void recheckCreation()}><IconRefresh size={14}/>{t("刷新项目")}</button></div>
    </header>
    {loading ? <LoadingProgress compact label={t("正在读取受管项目…")} detail={t("正在确认当前工作区与切换安全性")} operationKey="settings-projects-load"/> : null}
    {busy ? <LoadingProgress compact label={t(review ? "正在更新项目…" : "正在创建项目…")} detail={review?.id ?? normalizedName} operationKey="settings-project-create"/> : null}
    {error ? <div className="workspace-read-error project-read-error" role="alert"><strong>{t("项目清单读取失败")}</strong><p>{t(error.message)}</p><button type="button" className="button secondary" disabled={loading} onClick={() => void refresh()}>{t("重新读取")}</button></div> : null}
    {blockedReason ? <p className="project-field-error" role="status">{blockedReason}</p> : null}
    <div className="project-manager-grid">
      <div className="project-list">
        {data?.projects.map(project => {
          const active = project.id === runningId;
          return <article className={active ? "is-active" : ""} key={project.id}>
            <span>{active ? <IconCheck size={15}/> : <IconBoxModel2 size={15}/>}</span>
            <div><strong>{project.name}</strong><small>{project.id} · {project.practice ? t("练习项目") : project.managed ? t("受管目录") : t("兼容默认工作区")}</small>
              <ProjectActivity activity={project.activity}/>
              {project.ready === false && <div className="project-id-preview" role="alert">
                <span>{t(project.status === "unsafe" ? "目录不安全" : project.status === "incomplete" ? "目录不完整" : "目录缺失")} · {t("原路径")}</span>
                <code>{project.workspaceRoot}</code>
              </div>}
            </div>
            {project.ready === false && project.status !== "unsafe" && !active ?
              <button type="button" className="button secondary" disabled={directoryBlocked} onClick={() => inspect(project,"repair")}>{t("修复目录")}</button> :
              <button type="button" className="button secondary" disabled={active || directoryBlocked || project.ready === false} onClick={() => onSwitchProject(project)}>{active ? t("当前") : t("切换")}</button>}
          </article>;
        })}
        {data?.available?.map(project => <article key={project.id}>
          <span><IconBoxModel2 size={15}/></span>
          <div><strong>{project.id}</strong><small>{t("未登记目录")}</small></div>
          <button type="button" className="button secondary" disabled={directoryBlocked} onClick={() => inspect(project,"associate")}>{t("关联已有目录")}</button>
        </article>)}
        {!data && !error ? <div className="operation-empty">{t("项目清单准备中")}</div> : null}
      </div>
      <form className="project-create-form" onSubmit={create}>
        {creation.error ? <div className="workspace-read-error" role="alert"><p>{t(creation.error.message)}</p>{uncertain ? <><p>{t("操作结果尚未确认，请先刷新项目清单核对。")}</p><button type="button" className="button secondary" disabled={loading} onClick={() => void recheckCreation()}>{t("刷新并核对结果")}</button></> : null}</div> : null}
        {creation.phase === "updated" && <p role="status">{t(creation.message)}</p>}
        {review ? <>
          <strong>{t(link ? "关联已有目录" : "修复目录")} · {review.id}</strong>
          <div className="project-id-preview"><code>{review.workspaceRoot}</code></div>
          {link && <label><span>{t("项目名称")}</span><input maxLength={64} value={linkName} aria-invalid={linkInvalid}
            disabled={directoryBlocked} onChange={edit(setLinkName)}/></label>}
          {linkInvalid && <p className="project-field-error">{t("项目名称需为 1–64 个字符，不能包含路径符号。")}</p>}
          {review.missing?.length > 0 && <small>{t("缺少的目录")} · {review.missing.join(", ")}</small>}
          <p role="alert" className="project-field-error">{t(link ? "仅登记上方目录，保留已有文件。缺少的目录需另行修复。" : "如需找回原项目，请先把原目录移回上方路径，再刷新项目。补建只能创建空目录，无法找回素材或模型。")}</p>
          <button type="button" className="button secondary" disabled={busy || uncertain} onClick={() => { setReview(null); setCreation({phase:"idle"}); }}>{t("取消")}</button>
          <button type="submit" className="button primary" disabled={directoryBlocked || linkInvalid}>{t(link ? "确认关联" : "确认补建空目录")}</button>
        </> : <>
        <strong>{t("新建项目")}</strong>
        <button type="button" className="button secondary" disabled={formBlocked} aria-pressed={practice} onClick={chooseTemplate}>
          {t(practice ? "改为空项目" : "使用教程样片练习")}</button>
        {practice && <small>{t("本地复制两段 2 秒虚构人物视频，各提取 12 帧。切换后可播放教程成片和遮罩。不会启动训练。")}</small>}
        <label htmlFor={`${fieldId}-name`}><span>{t("项目名称")}</span><input id={`${fieldId}-name`} value={name} maxLength={64} disabled={formBlocked} onChange={edit(setName)} aria-invalid={Boolean(nameError)} aria-describedby={nameError ? `${fieldId}-name-error` : undefined} placeholder={t("例如：访谈片 A")}/></label>
        {nameError ? <p className="project-field-error" id={`${fieldId}-name-error`}>{nameError}</p> : null}
        <label htmlFor={`${fieldId}-id`}><span>{t("项目标识")}</span><input id={`${fieldId}-id`} value={id} maxLength={48} disabled={formBlocked} onChange={edit(setId)} aria-invalid={Boolean(idError)} aria-describedby={`${fieldId}-id-help`} placeholder="interview-a" spellCheck={false}/></label>
        <div id={`${fieldId}-id-help`} className={idError ? "project-field-error" : "project-id-preview"} aria-live="polite">
          {idError || (normalizedId ? <>{t("实际项目目录")}<code>workspaces/{normalizedId}</code></> : t("输入标识后可预览实际项目目录。"))}
        </div>
        <small>{t("仅在仓库的 workspaces 目录中创建，不接受任意磁盘路径。创建不会自动切换。")}</small>
        {existing && <p className="project-field-error">{t("同名目录已存在，请核对后使用关联已有目录。")}</p>}
        {creation.phase === "created" ? <div role="status"><p>{t("项目“{name}”已创建，当前工作区保持不变。", { name: creation.name })}</p><button type="button" className="button secondary" disabled={directoryBlocked} onClick={() => onSwitchProject(creation.project)}>{t("切换到新项目")}</button></div> : null}
        <button className="button primary" type="submit" disabled={(practice ? directoryBlocked : formBlocked) || Boolean(issues.name || issues.id || existing)}>{busy ? t("正在创建项目…") : t(practice ? "创建练习项目" : "创建受管项目")}</button>
        </>}
      </form>
    </div>
  </section>;
}
