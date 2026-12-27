import { activeOperationStates } from "../shared/task-states.mjs";
import { rollbackDelivery, currentFiles, listDeliveries, preserveDelivery, recoverySpace, versionAsset, checkDelivery, verifySavedDelivery,
  backupSnapshot, listDeliveryBackups } from "./delivery-center.mjs";
import { workflowPage } from "./workflow-manager.mjs";
import { restoreBatch, trackAnnotation } from "./asset-manager.mjs";
import { PATHS } from "./paths.mjs";

function conflict(message) {
  throw Object.assign(new Error(message), { status:409, code:"DELIVERY_CONFLICT" });
}

async function startDelivery(server, route, body) {
  const { extension, requestId, expected, resumeId, planRevision, versionId } = body;
  const backup = body.backup!==undefined ? {id:body.backup?.id,revision:body.backup?.revision} : null;
  if (backup && (route!=="preserve" || body.confirm!==true || expected!==undefined ||
      typeof backup.id!=="string" || !/^[a-f0-9]{32}$/.test(backup.id) ||
      typeof backup.revision!=="string" || !/^[a-f0-9]{64}$/.test(backup.revision)))
    conflict("请确认历史批次和另存范围。");
  const validId = id => typeof id === "string" && /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/.test(id);
  if (versionId !== undefined && (route !== "check" || !validId(versionId))) conflict("版本或文件无效");
  if (resumeId !== undefined && (route !== "preserve" || !validId(resumeId) ||
      !/^[0-9a-f]{64}$/.test(planRevision) || body.confirm !== true)) conflict("请确认待续办的副本计划。");
  if (!validId(requestId) || (!versionId && !backup && (!Array.isArray(expected) || expected.length !== (extension === "quality" ? 4 : 2) ||
      expected.some(file => !file || typeof file !== "object"))))
    conflict("请刷新并重新选择成片");
  const label = route === "preserve" ? String(body.label || "").trim().slice(0,60) : "";
  const kind = "delivery-" + route;
  const resultTarget = versionId ? { projectKey:PATHS.workspaceRoot, requestId, versionId }
    : { projectKey:PATHS.workspaceRoot, requestId, extension, label, ...(resumeId && { resumeId, planRevision }),
    ...(backup ? {backup} : {expected:expected.map(({name,bytes,modifiedAt,revision,recordRevision}) => ({name,bytes,modifiedAt,revision,recordRevision}))}) };
  const manager = server.operationManager;
  const existing = () => {
    const records = manager.list().filter(op => ["delivery-check","delivery-preserve"].includes(op.kind));
    const prior = records.find(op => op.resultTarget?.requestId === requestId);
    if (prior) {
      if (prior.kind !== kind || JSON.stringify(prior.resultTarget) !== JSON.stringify(resultTarget))
        conflict("操作编号与所选成片不一致，请核对后台记录");
      return manager.get(prior.id);
    }
    if (records.some(op => activeOperationStates.has(op.status))) conflict("已有成片操作，请先核对后台进度");
  };
  const prior = existing();
  if (prior) return prior;
  if (versionId) {
    server.assertNoWorkspaceMutation();
    return manager.start(kind, context => verifySavedDelivery(versionId, context),
      { label:"核对保留副本", resultTarget });
  }
  const checkPublishing = () => {
    if (server.activeJobs().some(job => job.commandId?.startsWith("encode."))) conflict("编码尚未结束，请等待交付完成");
  };
  checkPublishing();
  const captured = backup ? (await backupSnapshot(backup.id,backup.revision)).files : await currentFiles(extension, resultTarget.expected);
  // Recheck after the asynchronous snapshot. start() registers before its first await.
  const concurrent = existing();
  if (concurrent) return concurrent;
  server.assertNoWorkspaceMutation();
  checkPublishing();
  const commit = callback => server.withWorkspaceMutation("复核成片与遮罩", () => {
    checkPublishing();
    return callback();
  }, { allowActiveJobs:true });
  return manager.start(kind, context => {
    checkPublishing();
    const options = { ...context, captured, commit };
    return route === "check" ? checkDelivery(extension,options) : preserveDelivery(resultTarget,options);
  }, { label:route === "check" ? "检查视频交付" : "保留导出版本", resultTarget });
}

export async function handleDesk(server, request, response, url, { sendJson, sendVideoArtifact, readJsonBody }) {
  const route = url.pathname.slice("/api/desk/".length);
  const ok = data => sendJson(response, 200, { ok: true, data });
  if (request.method === "GET") {
    const match = route.match(/^version\/([a-f0-9-]+)\/(result(?:_mask)?\.[a-z0-9]+)$/);
    if (match) return sendVideoArtifact(request, response, await versionAsset(match[1],match[2]));
    if (route === "versions") {
      const project=url.searchParams?.get("projectId");
      if (project!=null && project!==PATHS.activeProject.id) conflict("请刷新并确认当前项目");
      return ok(await listDeliveries());
    }
    if (route === "delivery-backups") {
      if (url.searchParams.get("projectId")!==PATHS.activeProject.id) conflict("请刷新并确认当前项目");
      return ok(await listDeliveryBackups());
    }
    if (route === "space") return ok(await recoverySpace());
    if (route === "workflow") {
      const query=url.searchParams;
      return ok(await server.workflow.read({summary:true,side:query.get("side"),last:query.get("last"),
        offset:Number(query.get("offset")),revision:Number(query.get("revision"))}));
    }
  }
  if (request.method === "POST") {
    const body = await readJsonBody(request);
    if (body?.projectId !== PATHS.activeProject.id)
      throw Object.assign(new Error("请刷新并确认当前项目"), { status: 409, code: "PROJECT_CHANGED" });
    if (route === "delivery-recovery") return ok(await server.withWorkspaceMutation("核对导出前文件", () => {
      if (server.activeOperations().length) conflict("请先等待后台操作结束，再恢复导出。");
      return rollbackDelivery(body);
    }));
    if (route === "track") return ok(await trackAnnotation(body));
    if (route === "workflow" && body.action==="confirm-cleaning" && body.background===true) {
      server.assertNoWorkspaceMutation();
      const operation=await server.operationManager.start("verify-cleaning",context=>
        server.withWorkspaceMutation("核对清洗批次",()=>server.workflow.action(body,context)),
        {label:"核对清洗批次",resultTarget:{projectKey:PATHS.workspaceRoot,side:body.side,cleaningId:body.cleaningId}});
      return sendJson(response,202,{ok:true,data:operation});
    }
    if (route === "workflow") return ok(workflowPage(await server.withWorkspaceMutation("执行项目流程", () => server.workflow.action(body))));
    if (route === "restore") return ok(await server.withWorkspaceMutation("预检与恢复批次", () => restoreBatch({ ...body, previewRevision:body.previewRevision ?? null })));
    if (route === "preserve" || route === "check") {
      return sendJson(response, 202, { ok:true, data:await startDelivery(server, route, body) });
    }
  }
  return sendJson(response, 404, { ok: false, error: { message: "工作站操作不存在" } });
}
