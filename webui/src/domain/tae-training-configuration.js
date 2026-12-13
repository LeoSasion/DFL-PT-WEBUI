// TAE has an independent checkpoint contract. Resume never borrows ME settings.
export function modelTAEParameters(schemas = [], model = null) {
  const values = Object.fromEntries(schemas.filter(schema => schema.configKey).map(schema => [
    schema.id, model?.config?.[schema.configKey] ?? schema.default,
  ]));
  const vaeSchema = schemas.find(schema => schema.id === "vae_weights");
  if (vaeSchema) values.vae_weights = model?.vae_weights ?? model?.metadata?.vae_weights ?? vaeSchema.default;
  if (schemas.some(schema => schema.id === "pretraining")) values.pretraining = model?.training_mode === "pretraining";
  if (schemas.some(schema => schema.id === "pretrainingDataDir")) values.pretrainingDataDir = model?.pretraining_data ?? "";
  return values;
}

export function restoreTAEModelConfiguration(command, current, model) {
  const next = { ...current, ...modelTAEParameters(command?.parameters, model),
    forceModelName: model?.name ?? "", silentStart: Boolean(model) };
  for (const id of ["initializeFrom", "initializeSha256"]) {
    if (Object.hasOwn(next, id)) next[id] = "";
  }
  if (Object.hasOwn(next, "resetDataState")) next.resetDataState = false;
  return next;
}

// The candidate list already excludes incompatible families and checkpoint formats.
export function isTAEParent(model) {
  return model?.type === "TAE" && model.format === "tae-liae-pytorch" && model.files?.includes("tae.pt")
    && model.ready === true && !model.restorePending && model.training_mode === "pretraining";
}

export function initializeTAEParameters(schemas, current, name, models) {
  const parent = models.find(model => model.name === name && isTAEParent(model));
  const next = { ...current, initializeFrom: name, initializeSha256: "", pretraining: false,
    pretrainingDataDir: "", resetDataState: false, silentStart: false };
  for (const schema of schemas) {
    if (schema.structural) next[schema.id] = parent?.config?.[schema.configKey] ?? schema.default;
  }
  return next;
}

export function confirmedTAEParent(parameters, data) {
  const source = data?.training?.initialization;
  return parameters.initializeFrom && source?.kind === "tae-pretraining"
    && source.model_name === parameters.initializeFrom
    && Number.isSafeInteger(source.iteration) && source.iteration >= 0
    && /^[a-f0-9]{64}$/i.test(source.checkpoint_sha256) ? source : null;
}

export function faceModelFamily(model) {
  const family = model?.type?.toUpperCase();
  return family;
}

export function trainingModelFamily(job, savedModel) {
  return job?.commandId === "train.tae" || (!job && faceModelFamily(savedModel) === "TAE") ? "TAE" : "ME";
}
