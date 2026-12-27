// Only registered non-training operations can be assembled into a recipe.
export const steps = Object.freeze({
  ...Object.fromEntries(["src", "dst"].flatMap(side => [
    [side + ".extract_frames", { inputs: [side + "Video"], output: side + "Frames" }],
    [side + ".extract_faces", { inputs: [side + "Frames"], output: side + "Faces" }],
  ])),
  ...Object.fromEntries(["tae", "me"].flatMap(type => [
    ["merge.preview_" + type, { inputs: ["dstFrames", "dstFaces"], output: "preview" }],
    ["merge." + type, { inputs: ["dstFrames", "dstFaces"], output: "merged", confirm: true }],
  ])),
  ...Object.fromEntries(["mp4", "mp4_lossless", "avi", "mov_lossless", "master", "quality"].map(mode =>
    ["encode." + mode, { inputs: ["merged", "dstVideo"], output: "encoded",
      extension: ({ avi: "avi", mov_lossless: "mov", master: "nut" })[mode] || "mp4",
      ...(mode === "quality" ? { additionalExtensions: ["nut"] } : {}) }])),
});
export const workflowStep = id => Object.hasOwn(steps, id) ? steps[id] : null;
export function deliveryExtensions(rule) {
  return rule?.extension ? [rule.extension, ...(rule.additionalExtensions ?? [])] : [];
}

export const outputKeys = step => step.extension
  ? deliveryExtensions(step).map(ext => "encoded-" + ext) : [step.output];

// A legacy project without receipts remains browsable. An explicit null is
// a failed read, not evidence that the outputs are up to date.
export function usableArtifact(lineage, key) {
  return lineage !== null && !["stale", "incomplete", "empty"].includes(lineage?.[key]?.status);
}

export const stageLabels = {
  srcVideo: "SRC 视频", dstVideo: "DST 视频", srcFrames: "SRC 帧", dstFrames: "DST 帧",
  srcFaces: "SRC 人脸", dstFaces: "DST 人脸", merged: "合成与遮罩", encoded: "成片", preview: "小样",
};
