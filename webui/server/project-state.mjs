import path from "node:path";
import { lstat, mkdir, readFile } from "node:fs/promises";
import { PATHS } from "./paths.mjs";
import { writeJsonFileAtomic } from "./atomic-json.mjs";
export async function stateFile(name) {
  if (!/^[a-zA-Z0-9-]+\.json$/.test(name)) throw new Error("无效的记录名称");
  await mkdir(PATHS.runtimeRoot, { recursive: true });
  if (!(await lstat(PATHS.runtimeRoot)).isDirectory()) throw new Error("项目状态目录不安全");
  const file = path.join(PATHS.runtimeRoot, name);
  const stat = await lstat(file).catch(e => { if (e.code !== "ENOENT") throw e; });
  if (stat && !stat.isFile()) throw new Error("项目记录不是普通文件");
  return file;
}
export async function readState(name, fallback = null) {
  try { return JSON.parse(await readFile(await stateFile(name), "utf8")); }
  catch (e) { if (e.code === "ENOENT") return fallback; throw e; }
}
export async function saveState(name, value) {
  await writeJsonFileAtomic(await stateFile(name), value);
}
