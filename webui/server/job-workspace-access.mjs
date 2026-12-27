import { realpath } from "node:fs/promises";
import path from "node:path";
import { PATHS, assertWithin } from "./paths.mjs";
import { readState } from "./project-state.mjs";
import { checkRoleWrites } from "./media-mutation.mjs";

// Store project-relative keys so a relocated installation can recover the
// reservation. Resolve existing ancestors even before an output folder exists.
async function resourceKey(root, value) {
  let target = assertWithin(PATHS.workspaceRoot, path.resolve(PATHS.workspaceRoot, value));
  const suffix = [];
  for (;;) {
    try {
      const resolved = path.join(await realpath(target), ...suffix);
      assertWithin(root, resolved);
      return path.relative(root, resolved).split(path.sep).join("/").toLowerCase();
    } catch (error) {
      if (error.code !== "ENOENT" || target === PATHS.workspaceRoot) throw error;
      suffix.unshift(path.basename(target));
      target = path.dirname(target);
    }
  }
}

// Direct frame jobs leave the aligned, merged and private dataset subfolders
// untouched. A recursive faceset reader, on the other hand, includes children.
export async function workspaceAccess(definition, parameters = {}, preflight = {}) {
  const { id, category, side, stage } = definition;
  const requested = [];
  const add = (value, mode = "read", direct = false) => {
    if (value) requested.push({ value, mode, direct });
  };
  const folder = `data_${side}`;
  const aligned = `${folder}/aligned`;
  if (id === "train.me" || id === "train.tae") {
    const training = preflight?.training;
    const pooled = training?.pretraining ?? training?.config?.pretrain ?? parameters.pretraining ?? parameters.pretrain;
    if (pooled) {
      add(training?.pretrainingDataDir || parameters.pretrainingDataDir);
    } else {
      add(training?.srcFaceset || parameters.srcFaceset || "data_src/aligned");
      add(training?.dstFaceset || parameters.dstFaceset || "data_dst/aligned");
    }
    add(parameters.evaluationSrcFaceset);
    add(parameters.evaluationDstFaceset);
  } else if (id === "tune.tae") {
    add(preflight.src || parameters.srcFaceset || "data_src/aligned");
    add(preflight.dst || parameters.dstFaceset || "data_dst/aligned");
  } else if (id === "evaluate.tae") {
    if (parameters.evaluationMode === "pretraining-holdout") add(preflight.evaluation?.pool || parameters.pretrainingDataDir);
    else {
      add(parameters.evaluationSrcFaceset || "data_src/aligned");
      add(parameters.evaluationDstFaceset || "data_dst/aligned");
    }
  } else if (id === "xseg.train") {
    add("data_src/aligned");
    add("data_dst/aligned");
    add("pretrain_faces");
  } else if (id.startsWith("export.dfm_")) {
    if (parameters.exportMode === "extreme") add(preflight?.calibrationDir || parameters.calibrationDir || "data_dst/aligned");
  } else if (category === "merge") {
    add("data_dst", "read", true);
    add(preflight?.dstFaceset || parameters.dstFaceset || "data_dst/aligned");
    if (!id.startsWith("merge.preview_")) {
      add("data_dst/merged", "write");
      add("data_dst/merged_mask", "write");
    }
  } else if (category === "encode") {
    add("data_dst", "read", true);
    add((await readState("origin-merged.json"))?.faceset?.path || "data_dst/aligned");
    add("data_dst/merged");
    add("data_dst/merged_mask");
    add("data_dst/frames.timeline.json");
  } else if (id === "dst.denoise_frames" || (category === "extract" && stage === "frames")) {
    add(folder, "write", true);
    add(`${folder}/frames.timeline.json`, "write");
  } else if (id.endsWith(".extract_restored")) {
    add(`${folder}/aligned_restored/${parameters.restorationTaskId}`, "write");
  } else if (category === "extract") {
    add(folder, "read", true);
    add(aligned, "write");
  } else if (["mask", "dataset", "sort"].includes(category)) {
    add(aligned, parameters.dryRun === true ? "read" : "write");
    if (id.endsWith(".faces_resize")) add(`${folder}/aligned_resized`, "write");
    if (id.endsWith(".faces_enhance")) add(`${folder}/aligned_enhanced`, "write");
    if (id.endsWith("_fetch_labels")) add(`${folder}/aligned_xseg`, "write");
  }
  if (!requested.length) return [];
  if (category === "encode" || requested.some(item => item.mode === "write"))
    await checkRoleWrites(["merge","encode"].includes(category) ? "dst" : side);
  const root = await realpath(PATHS.workspaceRoot);
  return Promise.all(requested.map(async ({ value, mode, direct }) => ({
    path: await resourceKey(root, value), mode, direct,
  })));
}

function covers(parent, child) {
  return parent.path === child.path || (!parent.direct &&
    (parent.path === "" || child.path.startsWith(parent.path + "/")));
}

export function conflictingAccess(left, right) {
  return left.find(a => right.some(b => (a.mode === "write" || b.mode === "write")
    && (covers(a, b) || covers(b, a))));
}
