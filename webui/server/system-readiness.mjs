import { stat } from "node:fs/promises";
import path from "node:path";

export const coreResources = Object.freeze({
  python: ".venv/Scripts/python.exe",
  ffmpeg: "_internal/ffmpeg/ffmpeg.exe",
  ffprobe: "_internal/ffmpeg/ffprobe.exe",
  extractor: "_internal/DeepFaceLab/main.py",
  detector: "_internal/DeepFaceLab/facelib/S3FD.npy",
  landmarks: "_internal/DeepFaceLab/facelib/2DFAN.npy",
  me: "_internal/DeepFaceLab/me.py",
});

export async function inspectToolResources(root) {
  const checks = Object.fromEntries(await Promise.all(Object.entries(coreResources).map(async ([name, relative]) => {
    try {
      const entry = await stat(path.join(root, relative));
      return [name, entry.isFile() && entry.size > 0];
    }
    catch { return [name, false]; }
  })));
  return { toolsReady: Object.values(checks).every(Boolean), toolsStatus: "resource-presence-checked",
    trainingReady: null, trainingStatus: "requires-command-preflight", checks };
}
