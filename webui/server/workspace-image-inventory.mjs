import { cachedView } from "./view-cache.mjs";
import path from "node:path";
import { directFileNames, directFileStats } from "./directory-files.mjs";
import { runHelperProcess } from "./helper-process.mjs";
import { frameParts } from "./merge-sequence.mjs";
import { PATHS, pathExists } from "./paths.mjs";

// Match core.pathex.get_image_paths. Neither audits nor dataset sidecars are frames.
const extensions = new Set([".jpg", ".jpeg", ".png", ".tif", ".tiff"]);
const isImage = name => extensions.has(path.extname(name).toLowerCase());
// Local measurements still favored individual reads at 4096 files. Leave
// headroom for process startup on slower machines.
const batchThreshold = 6144;
const slots = {
  srcFrames: "data_src", dstFrames: "data_dst",
  srcFaces: "data_src/aligned", dstFaces: "data_dst/aligned",
  merged: "data_dst/merged", mergedMask: "data_dst/merged_mask",
};

function framesMatch({ dstFrames, merged, mergedMask }) {
  if (!dstFrames.length || merged.length !== dstFrames.length || mergedMask.length !== dstFrames.length) return false;
  // Each numeric ID must be unique, and the actual stems must agree including
  // zero padding. A matching count alone cannot establish either condition.
  const stem = name => path.parse(name).name.toLowerCase();
  const ids = new Set();
  const results = new Set(merged.map(stem));
  const masks = new Set(mergedMask.map(stem));
  for (const name of dstFrames) {
    const id = frameParts(name).join("\0");
    const expected = stem(name);
    if (ids.has(id) || !results.delete(expected) || !masks.delete(expected)) return false;
    ids.add(id);
  }
  return true;
}

async function summarize(groups) {
  const helper = path.join(PATHS.webuiRoot, "python", "directory_stats.py");
  // Small projects and runtime repair must not pay for a Python process.
  if (process.platform !== "win32" || groups.reduce((n, group) => n + group.names.length, 0) < batchThreshold
      || !await pathExists(PATHS.python) || !await pathExists(helper)) {
    return Promise.all(groups.map(({ directory, names }) => directFileStats(directory, undefined, { selectedNames: names, versions: true })));
  }
  const { code, stdout } = await runHelperProcess(PATHS.python, ["-I", "-S", "-B", helper], {
    cwd: PATHS.webuiRoot, input: groups, label: "工作区图片统计", maxBytes: 64 * 1024,
  });
  if (code !== 0) throw new Error("无法完成工作区图片统计，请检查目录是否可读或文件是否发生变化后重试");
  const rows = JSON.parse(stdout);
  if (!Array.isArray(rows) || rows.length !== groups.length) throw new Error("工作区图片统计不完整");
  return rows.map(({ count, bytes, mtimeMs, version }, i) => {
    if (count !== groups[i].names.length || !Number.isSafeInteger(bytes) || bytes < 0
        || (count ? !Number.isFinite(mtimeMs) : mtimeMs !== null)) throw new Error("工作区图片统计无效");
    return { version, count, bytes, modifiedAt: count ? new Date(mtimeMs).toISOString() : null };
  });
}

export async function inspectWorkspaceImages(root, { passive = false } = {}) {
  if (passive) return cachedView("images", Object.values(slots).map(slot => path.join(root, slot)),
    "inventory", () => inspectWorkspaceImages(root));
  const keys = Object.keys(slots);
  const groups = await Promise.all(keys.map(async key => {
    const directory = path.join(root, slots[key]);
    return { directory, names: (await directFileNames(directory, isImage)).sort() };
  }));
  const rows = await summarize(groups);
  return {
    versions: Object.fromEntries(keys.map((key, i) => [key, rows[i].count ? rows[i].version : null])),
    datasets: Object.fromEntries(keys.map((key, i) => {
      const { version, ...stats } = rows[i];
      return [key, stats];
    })),
    frameIdsMatch: framesMatch(Object.fromEntries(keys.map((key, i) => [key, groups[i].names]))),
  };
}
