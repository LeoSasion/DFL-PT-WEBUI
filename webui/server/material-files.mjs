import path from "node:path";

// Native timeline projects can already contain a NUT reference. Keep the
// import chooser limited to the existing six workstation upload formats.
const uploads = new Set([".avi", ".mkv", ".mov", ".mp4", ".m4v", ".webm"]);
export const uploadExtension = extension => uploads.has(extension);
export function videoName(name, side) {
  const ext = path.extname(name).toLowerCase();
  return (uploadExtension(ext) || ext === ".nut") && name.toLowerCase() === "data_" + side + ext;
}
