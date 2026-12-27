import { activeJobStates, activeOperationStates } from "../shared/task-states.mjs";
import { randomUUID } from "node:crypto";
import { getCommandDefinition, validateCommandParameters } from "./command-registry.mjs";
import { workflowStep, deliveryExtensions, outputKeys } from "../shared/workflow-steps.mjs";
import { checkedWorkflow } from "../shared/workflow-record.mjs";
import { requireStepSpace } from "./workflow-storage.mjs";
import { inspectStorage } from "./system-diagnostics.mjs";
import { PATHS } from "./paths.mjs";
import { inspectWorkspaceImages } from "./workspace-image-inventory.mjs";
import { assess, lineageReceipts, projectStamp, readState, saveState } from "./lineage.mjs";
import { reviewPageSize } from "./review-slice.mjs";
import { cleaningHeader, latestCleaning, cleaningLog, cleaningWindow, reviewChain, editsMatch } from "./cleaning.mjs";
import { auditAlignedAssets } from "./asset-manager.mjs";
import { checkDelivery, currentFiles } from "./delivery-center.mjs";

const file = "workflow.json";
function reject(message) {
  throw Object.assign(new Error(message), { status: 409, code: "WORKFLOW_INVALID" });
}
export function validateRecipe(value) {
  const name = String(value?.name ?? "").trim();
  if (!name || name.length > 48 || !Array.isArray(value.steps) || !value.steps.length || value.steps.length > 8)
    reject("请命名模板并选择 1 到 8 步");
  const seen = new Set();
  const steps = value.steps.map((item, index) => {
    if (typeof item?.id !== "string") reject("流程步骤格式无效");
    const { id, parameters = {} } = item;
    const rule = workflowStep(id);
    if (!rule || !getCommandDefinition(id) || seen.has(rule.output)) reject("流程包含不支持或重复的步骤");
    seen.add(rule.output);
    if (rule.confirm && value.steps[index-1]?.id !== id.replace("merge.", "merge.preview_"))
      reject("正式合成前必须先生成同架构小样");
    if (rule.extension && index !== value.steps.length - 1) reject("编码必须位于最后一步");
    const params = validateCommandParameters(id, parameters, "guided");
    if (id.startsWith("merge.") && (!params.forceModelName || params.dstFaceset !== "data_dst/aligned"))
      reject("流程需要明确选择合成模型并使用当前 DST 人脸目录");
    if (params.previewJobId) reject("请在本流程内复核小样");
    return { id, parameters: params };
  });
  for (const [i, item] of steps.entries()) {
    if (workflowStep(item.id).confirm) {
      const { frameStart, frameCount, ...params } = steps[i-1].parameters;
      item.parameters = validateCommandParameters(item.id, params, "guided");
    }
    for (const dep of workflowStep(item.id).inputs)
      if (steps.slice(i+1).some(later => workflowStep(later.id).output === dep)) reject("上游步骤必须排在下游之前");
  }
  return { name, steps };
}

// advance() clears jobId when a preview enters review. A full merge
// still needs that preview's job record on every launch, including retries.
export function workflowArchiveExclusions(run) {
  if (!run || ["complete", "ended"].includes(run.status)) return [];
  const ids = run.jobId ? [run.jobId] : [];
  const step = run.steps?.[run.index];
  const prior = run.results?.at(-1);
  if (workflowStep(step?.id)?.confirm && prior?.jobId &&
      prior.id === step.id.replace("merge.", "merge.preview_")) ids.push(prior.jobId);
  return ids;
}

function assertPriorInputs(run, stamp) {
  for (const result of run.results) {
    if (!result.versions || Object.entries(result.versions).some(([key, version]) => stamp[key] !== version))
      reject("前序素材已变动，请结束本流程并重新核对输入");
  }
}

function matchingStep(run, key, origin) {
  return run?.results.find(result => result.jobId === origin?.jobId &&
    workflowStep(result.id)?.output === key && result.versions?.[key] && result.versions[key] === origin?.version);
}

function dependsOnSide(run,side) {
  const key=side+"Faces";
  return run?.steps?.slice(run.index).some(step=>workflowStep(step.id)?.inputs.includes(key))
    || run?.results?.some(result=>Object.hasOwn(result.versions ?? {},key));
}

async function cleaningReview(state, stamp, options) {
  const sides=["src","dst"];
  const headers=await Promise.allSettled(sides.map(cleaningHeader));
  const latest=headers.map(item=>item.value?.rows.at(-1));
  if (headers.every((item,i)=>item.status==="fulfilled" && !latest[i])) return [];
  // Use one journal header for both the generation stamp and the visible rows.
  // Approval, resume and every write still use a fresh scan and the full log.
  const context=Promise.all([
    (async()=>{
      if (stamp!==projectStamp) return stamp();
      const images=options.summary ? await inspectWorkspaceImages(PATHS.workspaceRoot,{passive:true}) : undefined;
      return projectStamp(images,new Map(sides.map((side,i)=>[side,latest[i]])));
    })(),
    lineageReceipts(state.acceptedCleaning),
  ]).then(([versions,receipts])=>({versions,receipts}));
  const [{versions,receipts},windows]=await Promise.all([context,
    options.summary && Promise.allSettled(sides.map((side,i)=>latest[i] &&
      cleaningWindow(side,headers[i].value,context,options.side===side ? options.offset ?? 0 : 0))),
  ]);
  const statuses=assess(versions,receipts);
  const reviews=[];
  for (const [i,side] of sides.entries()) {
    if (headers[i].status==="fulfilled" && !latest[i]) continue;
    const key=side+"Faces", origin=receipts[key];
    const offset=options.side===side ? options.offset ?? 0 : 0;
    let window;
    try {
      if (headers[i].status==="rejected") throw headers[i].reason;
      if (windows?.[i]?.status==="rejected") throw windows[i].reason;
      if (options.summary) window=windows[i].value;
      else {
        const rows=await cleaningLog(side);
        window={history:rows.slice(-20),pending:reviewChain(rows,origin,versions,side)};
      }
      if (window.history.some(row=>!row?.id || !row.before || !row.after))
        throw new Error("编辑记录异常");
    } catch (error) {
      reviews.push({side,history:[],pending:[],status:"damaged",damagedPage:error?.pageId,
        blocked:Boolean(dependsOnSide(state.run,side))});
      continue;
    }
    const step=matchingStep(state.run,key,origin);
    const inUse=!["complete","ended"].includes(state.run?.status) && state.run?.results.some(result=>
      result!==step && Object.hasOwn(result.versions ?? {},key));
    const count=window.pendingCount ?? window.pending.length;
    const pending=count && !inUse && !["stale","incomplete"].includes(statuses[side+"Frames"].status);
    reviews.push({side,history:window.history,approved:origin?.cleaningId,status:statuses[key].status,
      pending:pending ? window.pending : [],stepId:step?.jobId,
      ...(pending && options.summary && {pendingCount:count,pendingFirst:window.pendingFirst,
        pendingLast:window.pendingLast,pendingOffset:offset}),
      blockedByOutput:Boolean(inUse && count),blocked:Boolean(inUse || step) && statuses[key].status!=="current"});
  }
  return reviews;
}

// Page the review displayed by the desk only. Confirmation always reloads
// the entire chain and checks the current bytes through editsMatch.
export function workflowPage(state,{side,offset=0,last,revision}={}) {
  if (side && (!["src","dst"].includes(side) || revision !== state.revision ||
      !last || !state.cleaning.some(r=>r.side===side && (r.pendingLast ?? r.pending.at(-1))?.id===last)))
    reject("清洗记录或上游素材已变化，请重新读取并核对。");
  const detail = ({names,...row}) => row;
  const size=reviewPageSize;
  return {...state,cleaning:state.cleaning.map(review=>{
    const {pending,history}=review;
    const start=side===review.side ? offset : 0;
    const count=review.pendingCount ?? pending.length;
    if (!Number.isSafeInteger(start) || start<0 || start%size || start && start>=count)
      reject("流程状态已更新，请重新读取");
    return {...review,history:history.map(detail),pendingCount:count,pendingOffset:start,
      pendingFirst:review.pendingFirst ?? pending[0]?.before,pendingLast:count ? detail(review.pendingLast ?? pending.at(-1)) : null,
      pending:(review.pendingCount!=null ? pending : pending.slice(start,start+size)).map(detail)};
  })};
}

async function verifyOutput(rule, stamp, jobId) {
  if (rule.output === "preview") return; // previewJobId is checked by merge preflight
  for (const key of outputKeys(rule)) {
    const receipt = await readState("origin-" + key + ".json");
    if (!stamp[key] || receipt?.jobId !== jobId || receipt.version !== stamp[key] || receipt.unknown)
      reject("无法确认当前产物来自原任务，请核对文件");
  }
}

// One revision per project. Persist intent before starting a process, and never
// replay a pending intent after a crash, duplicate POST or lost response.
export class WorkflowManager {
  constructor(server, { stamp = projectStamp, storage = inspectStorage, audit = auditAlignedAssets,
    check = checkDelivery } = {}) {
    Object.assign(this, { server, stamp, storage, audit, check });
  }
  async cursor() {
    const state = checkedWorkflow(await readState(file, { revision: 0, templates: [], run: null }),
      PATHS.activeProject.id, {historyOnly:true});
    const run = state.run;
    if (!this.active && run?.attemptId && !run.jobId && ["launching","failed","interrupted"].includes(run.status)) {
      const matches = this.server.jobManager.list().filter(job => job.submissionId === run.attemptId);
      if (/^flow-[0-9a-f-]{36}$/.test(run.attemptId) && matches.length === 1 &&
          matches[0].commandId === run.steps[run.index]?.id) run.jobId = matches[0].id;
      run.status = "launching"; // Resolve from the job log on every read, without relaunching.
    }
    if (["launching","running","checking"].includes(state.run?.status) && !this.active) {
      state.run.status = "interrupted";
      state.run.resumeBlocked = !state.run.jobId;
      state.run.message = state.run.resumeBlocked
        ? "启动中断，未能保存任务编号。请检查任务列表和已有产物，结束此流程后再决定是否重建。"
        : "服务已重启，请核对当前任务。已完成的任务仅复核产物，失败步骤需要确认后重试。";
    }
    if (run?.jobId && ["failed","interrupted"].includes(run.status)) {
      try {
        const jobs = this.server.jobManager;
        const job = jobs.getInternal ? jobs.getInternal(run.jobId) : jobs.list().find(item => item.id===run.jobId);
        if (job?.id!==run.jobId || job.commandId!==run.steps[run.index]?.id || job.exitUnconfirmed ||
            run.attemptId && run.attemptId!==job.submissionId) run.resumeBlocked = true;
      } catch { run.resumeBlocked = true; }
    }
    return state;
  }
  async readRun() { return (await this.cursor()).run; }
  async read(options={}) {
    const state=await this.cursor();
    const cleaning = this.active ? [] : await cleaningReview(state, this.stamp, options);
    const view={ ...state, cleaning, projectId: PATHS.activeProject.id };
    return options.summary ? workflowPage(view,options) : view;
  }
  async write(state) {
    state.revision++;
    const { cleaning, ...record } = state;
    await saveState(file, { ...record, projectId:PATHS.activeProject.id });
    return state;
  }
  async action(body, context={}) {
    const state = body.action==="end" ? await this.cursor() : await this.read();
    if (state.revision !== body.revision) reject("流程状态已更新，请重新读取");
    if (this.active) reject("流程正在运行，请通过任务控制台停止当前任务");
    if (body.action === "confirm-cleaning") {
      const review = state.cleaning.find(item => item.side === body.side);
      const last = review?.pending.at(-1);
      if (!last || body.confirm !== true || body.cleaningId !== last.id || body.jobId !== last.jobId)
        reject("清洗记录或上游素材已变化，请重新读取并核对。");
      const key = review.side + "Faces";
      const origin = await readState("origin-" + key + ".json");
      if (origin?.jobId !== last.jobId || !await editsMatch(review.side, review.pending,context))
        reject("清洗记录或上游素材已变化，请重新读取并核对。");
      const [current,fresh,tail,revision]=await Promise.all([
        this.stamp(),readState("origin-"+key+".json"),latestCleaning(review.side),this.cursor(),
      ]);
      if (revision.revision!==body.revision || tail?.id!==last.id || current[key]!==last.after.version ||
          JSON.stringify(fresh)!==JSON.stringify(origin) ||
          Object.entries(origin.inputs).some(([k,v])=>current[k]!==v))
        reject("清洗记录或上游素材已变化，请重新读取并核对。");
      const result = state.run?.results.find(item => review.stepId && item.jobId === review.stepId);
      const approval = { id: last.id, jobId: last.jobId, original: origin.version,
        version: last.after.version, count: last.after.count, time: new Date().toISOString() };
      state.acceptedCleaning ??= {};
      state.acceptedCleaning[key] = approval;
      if (result) {
        result.versions[key] = approval.version;
        result.cleaning = approval;
      }
      context.signal?.throwIfAborted();
      context.beginCommit?.();
      await this.write(state);
      return context.beginCommit ? {revision:state.revision} : this.read();
    }
    if (body.action === "save") {
      const recipe = validateRecipe(body.recipe);
      state.templates = [recipe, ...state.templates.filter(t => t.name !== recipe.name)];
      if (state.templates.length > 24) reject("最多保存 24 个模板，请复用已有名称");
      return this.write(state);
    }
    if (body.action === "start") {
      const recipe = state.templates.find(t => t.name === body.name);
      if (!recipe || body.confirm !== true) reject("请选择并确认已保存的模板");
      if (state.run && !["complete","ended"].includes(state.run.status)) reject("请先结束上次流程");
      state.run = { ...validateRecipe(recipe), id: randomUUID(), index: 0, results: [], status: "ready" };
    } else if (body.action === "end" && body.confirm === true
      && ["failed", "interrupted", "review"].includes(state.run?.status)) {
      state.run.status = "ended";
      await this.write(state);
      return this.read();
    } else if (body.action !== "resume" || !["failed","interrupted","review"].includes(state.run?.status)
      || body.confirm !== true) reject("请检查当前流程和复核状态");
    const run = state.run;
    if (state.cleaning.some(item=>item.status==="damaged" && dependsOnSide(run,item.side)))
      reject("当前步骤依赖的清洗记录异常，请先核对恢复区。");
    if (run.resumeBlocked || (run.status === "interrupted" && !run.jobId))
      reject("无法确认上次是否已经启动，请核对任务并结束旧流程，避免重复操作");
    run.steps = validateRecipe(run).steps;
    if (!Number.isInteger(run.index) || run.index < 0 || run.index >= run.steps.length || run.results?.length !== run.index)
      reject("流程记录不完整，请核对任务并结束旧流程");
    if (["failed","interrupted"].includes(run.status) && run.jobId) {
      const existing = this.server.jobManager.list().find(job => job.id === run.jobId);
      if (!existing || existing.commandId !== run.steps[run.index]?.id || existing.exitUnconfirmed ||
          run.attemptId && existing.submissionId !== run.attemptId)
        reject("无法确认原任务状态，请核对产物并结束旧流程，避免重复操作");
      if (existing.state === "succeeded") {
        if (!run.before) reject("缺少输入快照，请核对原任务");
        const stamps = await this.stamp();
        assertPriorInputs(run, stamps);
        await verifyOutput(workflowStep(existing.commandId), stamps, existing.id);
        this.active = run.id;
        run.status = "checking";
        run.message = null;
        try { await this.write(state); }
        catch (error) { this.active = null; throw error; }
        this.schedule(state, run.before);
        return state;
      }
      if (!["cancelled","failed"].includes(existing.state))
        reject("原任务状态不确定，请先核对原任务并结束旧流程");
    }
    return this.launch(state, body.action === "resume");
  }
  async launch(state, confirmed) {
    const run = state.run;
    const item = run.steps[run.index], rule = workflowStep(item.id);
    const params = { ...item.parameters };
    if (rule.confirm) {
      if (!confirmed) { run.status = "review"; return this.write(state); }
      const receipt=run.results.at(-1);
      const expected=item.id.replace("merge.","merge.preview_");
      if (run.steps[run.index-1]?.id!==expected || receipt?.id!==expected ||
          typeof receipt.jobId!=="string" || !receipt.jobId.trim() ||
          !rule.inputs.every(key=>typeof receipt.versions?.[key]==="string" && receipt.versions[key]))
        reject("小样记录不完整，请结束流程并重新生成小样");
      const jobs=this.server.jobManager;
      let prior;
      try { prior=jobs.getInternal ? jobs.getInternal(receipt.jobId) : jobs.get(receipt.jobId); }
      catch(error) { if (error?.code!=="JOB_NOT_FOUND") throw error; }
      if (prior?.id!==receipt.jobId || prior.commandId!==expected || prior.state!=="succeeded" || prior.exitUnconfirmed)
        reject("原小样任务未通过核验，请结束流程并重新生成小样");
      // The command preflight also verifies the on-disk preview and exact model/profile.
      params.previewJobId = receipt.jobId;
    }
    const stamp = await this.stamp();
    assertPriorInputs(run, stamp);
    if (rule.inputs.some(key => !stamp[key])) reject("当前步缺少素材或输入不完整");
    const statuses = assess(stamp, await lineageReceipts(state.acceptedCleaning));
    if (rule.inputs.some(key => ["stale", "incomplete"].includes(statuses[key]?.status)))
      reject("当前输入已失效，请核对清洗记录或重新生成上游产物。");
    await requireStepSpace(item.id,this.storage);
    if (this.server.isStopping || this.server.projectRestartPending) reject("服务正在停止或切换项目");
    const replacesVideo = deliveryExtensions(rule).some(ext =>
      stamp["result." + ext] || stamp["result_mask." + ext] || stamp["encoded-" + ext]);
    if (replacesVideo && !confirmed && run.index) {
      run.status = "review"; run.message = "目标成片已存在，继续会替换当前成片。可先保留版本。";
      return this.write(state);
    }
    this.active = run.id;
    run.before = Object.fromEntries(rule.inputs.map(k => [k,stamp[k]]));
    // The flow prefix is outside the user-submitted UUID namespace. The job
    // persists this ID before spawn, covering a crash before the second write.
    Object.assign(run, { status:"launching", jobId:null, message:null, attemptId:"flow-" + randomUUID() });
    try {
      await this.write(state);
      const job = await this.server.jobManager.start(item.id, { launchMode:"guided", parameters:params,
        submissionId:run.attemptId });
      run.jobId = job.id;
      run.status = "running";
      await this.write(state);
      this.schedule(state, stamp);
      return state;
    } catch (error) {
      if (!run.jobId && error.status >= 400 && error.status < 500 &&
          !this.server.jobManager.list().some(job => job.submissionId === run.attemptId))
        delete run.attemptId; // Rejected before admission. A confirmed retry can use a fresh attempt.
      return this.fail(state, error);
    }
  }
  schedule(state, stamp) {
    this.timer = setTimeout(() => this.advance(state, stamp).catch(error => this.fail(state, error))
      .catch(error => this.server.jobManager.emit("warning", { message: error.message })), 900);
    this.timer.unref();
  }
  async fail(state, error) {
    this.active = null;
    state.run.status = "failed";
    state.run.message = error.message;
    return this.write(state);
  }
  async checkExport(state, extension) {
    const manager = this.server.operationManager;
    const operation = await this.server.withWorkspaceMutation("检查视频交付", async () => {
      if (manager.list().some(item => activeOperationStates.has(item.status)
          && ["delivery-check", "delivery-preserve"].includes(item.kind)))
        reject("交付操作正在进行，请稍后重试。");
      return manager.start("delivery-check", context => this.check(extension, context), {
        label: "检查视频交付",
        resultTarget: { projectKey: PATHS.workspaceRoot, extension, workflowId: state.run.id },
      });
    });
    state.run.operationId = operation.id;
    await this.write(state);
    const completed = await manager.wait(operation.id);
    if (completed?.status !== "succeeded" || !completed.result)
      reject(completed?.error?.message || "交付检查未完成，请核对后台操作后重试。");
    return completed.result;
  }
  async advance(state, before) {
    const run = state.run;
    if (this.active !== run.id) return;
    const job = this.server.jobManager.get(run.jobId);
    if (!job || job.id !== run.jobId || job.commandId !== run.steps[run.index]?.id) reject("流程任务记录不匹配，请核对原任务");
    if (activeJobStates.has(job.state))
      return this.schedule(state, before);
    if (job.state !== "succeeded" || job.exitUnconfirmed) reject("当前任务未成功，请先核对任务日志。");
    const item = run.steps[run.index], rule = workflowStep(item.id), key = rule.output;
    const verify = async () => {
      const stamp = await this.stamp();
      assertPriorInputs(run, stamp);
      if (rule.inputs.some(k => !before[k] || stamp[k] !== before[k]))
        reject("输入已变化或输出不完整，请检查后再继续");
      await verifyOutput(rule, stamp, job.id);
      return stamp;
    };
    let initial, delivery;
    if (rule.extension) {
      initial = await this.server.withWorkspaceMutation("核对流程产物", async () => {
        const stamp = await verify();
        run.status = "checking";
        await this.write(state);
        return stamp;
      });
      // A quality export is one batch. Checking each pair separately accepts
      // two internally consistent pairs produced by different exports.
      delivery = await this.checkExport(state, item.id === "encode.quality" ? "quality" : rule.extension);
    }
    await this.server.withWorkspaceMutation("核对流程产物", async () => {
      const stamp = await verify();
      if (initial && outputKeys(rule).some(output => stamp[output] !== initial[output]))
        reject("输入已变化或输出不完整，请检查后再继续");
      if (delivery?.inputs) await currentFiles(delivery.extension, delivery.inputs);
      delete run.operationId;
      run.status = "checking";
      await this.write(state);
      const result = { id: item.id, jobId: job.id, attemptId:run.attemptId,
        versions: Object.fromEntries([...rule.inputs, ...(key === "preview" ? [] : outputKeys(rule))].map(k => [k,stamp[k]])) };
      if (key.endsWith("Faces")) {
        const audit = await this.audit(key.slice(0,3), { refresh: true, limit: 500 });
        result.audit = { sampled: audit.items.length, total: audit.total, issues: audit.issueCounts };
      }
      if (delivery) result.delivery = delivery;
      run.results.push(result);
      run.index++;
      run.previousJobId = run.jobId;
      if (run.index < run.steps.length) { run.jobId = null; delete run.attemptId; }
      this.active = null;
      if (run.index === run.steps.length) {
        run.status = "complete";
        if (result.audit) run.message = "抽检完成，请打开数据集进行人工筛选。";
        return this.write(state);
      }
      if (result.audit) {
        run.status = "review"; run.message = "请人工复核人脸素材，再继续下一步。";
        return this.write(state);
      }
      await this.launch(state, false);
    });
  }
}
