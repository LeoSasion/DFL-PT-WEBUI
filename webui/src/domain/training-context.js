import { activeJobStates } from "./job-presentation.js";
import { faceModelFamily } from "./tae-training-configuration.js";

// A terminal selection must never redirect controls away from a live trainer.
export function selectTrainingJob(jobs = [], selectedJob = null, selection = null) {
  let first = null, queued = null, selected = null;
  for (const job of jobs) {
    if (job.commandId !== "train.me" && job.commandId !== "train.tae") continue;
    if (job.exitUnconfirmed || (job.state !== "queued" && activeJobStates.has(job.state))) return job;
    if (job.state === "queued") queued ??= job;
    if (selection && (job.commandId !== `train.${selection.type.toLowerCase()}`
        || job.parameters?.forceModelName !== selection.name)) continue;
    first ??= job;
    if (job.id === selectedJob?.id) selected ??= job;
  }
  return queued ?? selected ?? first;
}

export function isReadyFaceModel(model) {
  return ["ME", "TAE"].includes(faceModelFamily(model)) && !model.restorePending && model.ready !== false;
}

// An explicitly named model that has disappeared is not interchangeable with
// another checkpoint. Leave the new-task model picker in control when ambiguous.
export function getSavedTrainingContext(models = [], job = null, selection = null) {
  const family = job ? (job.commandId === "train.tae" ? "TAE" : "ME") : faceModelFamily(selection);
  const requestedName = job ? job.parameters?.forceModelName : selection?.name;
  let candidate = null;
  let pending = false;
  for (const model of models) {
    const modelFamily = faceModelFamily(model);
    if (family ? modelFamily !== family : modelFamily !== "ME" && modelFamily !== "TAE") continue;
    if (requestedName && model.name !== requestedName) continue;
    pending ||= Boolean(model.restorePending);
    if (!isReadyFaceModel(model)) continue;
    if (candidate) return { model: null, state: "ambiguous" };
    candidate = model;
  }
  return { model: candidate, state: candidate ? "available" : pending ? "recovery" : requestedName ? "missing" : "empty" };
}

export function modelNavigation(models = [], job = null, selection = null) {
  const context = getSavedTrainingContext(models, job, selection);
  const families = new Set(models.filter(isReadyFaceModel).map(faceModelFamily));
  const family = job ? (job.commandId === "train.tae" ? "TAE" : "ME")
    : faceModelFamily(selection ?? context.model) ?? (families.size === 1 ? [...families][0] : null);
  return { ...context, family };
}

export function faceCommandFamily(id) {
  if (id === "evaluate.tae" || id === "tune.tae") return "TAE";
  return /^(?:train\.|merge\.(?:preview_)?|export\.dfm_)(me|tae)$/.exec(id)?.[1].toUpperCase() ?? null;
}

// TAE evaluates a stopped checkpoint in its own job. Its catalog survives
// archiving those jobs. Only a live ME trainer accepts the evaluate control.
export function evaluationContext(jobs, trainingJob, model) {
  if (faceModelFamily(model) === "TAE" || trainingJob?.commandId === "train.tae") {
    const modelKey = isReadyFaceModel(model) && faceModelFamily(model) === "TAE" ? model.evaluationModelKey : null;
    const job = modelKey && jobs.find(item => item.commandId === "evaluate.tae"
      && item.evaluation?.enabled && item.evaluation.modelClass === "TAE" && item.evaluation.modelKey === modelKey
      && (!item.parameters?.forceModelName || item.parameters.forceModelName === model.name));
    return { modelKey: modelKey || null, job: job || null };
  }
  const job = trainingJob?.commandId === "train.me" && trainingJob.evaluation?.enabled ? trainingJob
    : isReadyFaceModel(model) && jobs.find(item => item.commandId === "train.me"
      && item.parameters?.forceModelName === model.name && item.evaluation?.enabled);
  return { modelKey: job?.evaluation?.modelKey ?? null, job: job || null };
}

// "train" and "merge" are UI actions. They become registered commands only
// after a family is resolved. Explicit command cards always retain their family.
export function resolveModelAction(id, parameters, context) {
  const generic = id === "train" || id === "merge";
  if (generic && (!context.family || ["ambiguous", "missing", "recovery"].includes(context.state))) {
    return { choose: true, id, parameters };
  }
  const commandId = generic ? `${id}.${context.family.toLowerCase()}` : id;
  const family = faceCommandFamily(commandId);
  if (!family || family !== context.family || Object.hasOwn(parameters ?? {}, "forceModelName")) {
    return { commandId, parameters };
  }
  if (context.model || context.state !== "empty") {
    return { commandId, parameters: { ...parameters, forceModelName: context.model?.name ?? "" } };
  }
  return { commandId, parameters };
}

export function resumeModelParameters(job, model) {
  if (!isReadyFaceModel(model)) return null;
  const tae = faceModelFamily(model) === "TAE";
  const previous = job?.commandId === (tae ? "train.tae" : "train.me")
    && job.parameters?.forceModelName === model.name ? job.parameters : {};
  // A restored checkpoint may be older than this job. Let the wizard read
  // all training settings from that checkpoint, including mutable TAE fields.
  const fields = ["srcFaceset", "dstFaceset", "gpuIndexes", "cpuOnly", "targetIterations",
    ...(tae ? ["maxMinutes", "saveIntervalMinutes", "saveEvery", "backupEvery", "backupKeep"]
      : ["pretrainingDataDir", "evaluationSrcFaceset", "evaluationDstFaceset"])];
  const runtime = Object.fromEntries(fields.filter(key => Object.hasOwn(previous, key)).map(key => [key, previous[key]]));
  return { ...runtime, forceModelName: model.name, silentStart: true, initializeFrom: "",
    resetDataState: false, stopAtTarget: false,
    // Preserve even an expired deadline. Preflight requires the user to
    // replace or remove it before a new relative duration can take effect.
    ...(tae ? { initializeSha256: "", stopAtUtc: previous.stopAtUtc ?? "" }
      : { allowConfigChange: false, resetOptimizer: false, debugSamples: false }) };
}

export function resolveSavedTrainingModel(models = [], job = null) {
  return getSavedTrainingContext(models, job).model;
}

export function getSavedTrainingModelState(models = [], job = null) {
  return getSavedTrainingContext(models, job).state;
}
