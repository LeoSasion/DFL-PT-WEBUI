import { randomBytes } from "node:crypto";
import { lstat, mkdir, open, readdir, realpath } from "node:fs/promises";
import path from "node:path";
import { pipeline } from "node:stream/promises";
import { compareEnglishNaturalNames } from "./directory-files.mjs";
import { PATHS, assertWithin, pathExists } from "./paths.mjs";

export const IMAGE_NAME = /^[^<>:"/\\|?*\u0000-\u001f]{1,220}\.(?:jpe?g|png)$/i;
export const QUARANTINE_TOKEN = /^\d{14}-[a-f0-9]{10}$/;
export class AssetError extends Error {
  constructor(message, code = "ASSET_ERROR", status = 400, details) {
    super(message);
    this.name = "AssetError";
    this.code = code;
    this.status = status;
    this.details = details;
  }
}

export function alignedDirectory(side) {
  if (!["src", "dst"].includes(side)) {
    throw new AssetError("数据集类型不受支持", "SIDE_INVALID");
  }
  return path.join(PATHS.workspaceRoot, `data_${side}`, "aligned");
}

export function quarantineDirectory(side) {
  alignedDirectory(side);
  return assertWithin(
    PATHS.runtimeRoot,
    path.join(PATHS.runtimeRoot, "quarantine", side),
    "隔离目录",
  );
}

export function decodeImageName(encodedName) {
  let name;
  try {
    name = decodeURIComponent(encodedName);
  } catch {
    throw new AssetError("图片文件名无效", "IMAGE_NAME_INVALID");
  }
  if (!IMAGE_NAME.test(name) || path.basename(name) !== name) {
    throw new AssetError("图片文件名不在允许范围内", "IMAGE_NAME_INVALID");
  }
  return name;
}

function validateQuarantineToken(token) {
  if (!QUARANTINE_TOKEN.test(token)) {
    throw new AssetError("隔离记录无效", "QUARANTINE_TOKEN_INVALID");
  }
  return token;
}

export async function lstatIfPresent(target, options) {
  try {
    return await lstat(target, options);
  } catch (error) {
    if (error?.code === "ENOENT" || error?.code === "ENOTDIR") return null;
    throw error;
  }
}

async function verifyPlainDirectory(target, label, code = "QUARANTINE_PATH_UNSAFE") {
  const info = await lstatIfPresent(target);
  if (!info) {
    throw new AssetError(`${label}不存在`, code, 404);
  }
  if (!info.isDirectory() || info.isSymbolicLink()) {
    throw new AssetError(`${label}不是安全的本地目录`, code, 400);
  }
}

export async function inspectAlignedDirectory(side) {
  const directory = alignedDirectory(side);
  const directoryInfo = await lstatIfPresent(directory, { bigint: true });
  if (!directoryInfo) return null;
  const dataDirectory = path.dirname(directory);
  await verifyPlainDirectory(dataDirectory, "数据集目录", "ALIGNED_PATH_UNSAFE");
  if (!directoryInfo.isDirectory() || directoryInfo.isSymbolicLink()) {
    throw new AssetError("aligned 目录不是安全的本地目录", "ALIGNED_PATH_UNSAFE", 400);
  }
  const [workspaceRealPath, directoryRealPath] = await Promise.all([
    realpath(PATHS.workspaceRoot),
    realpath(directory),
  ]);
  try {
    assertWithin(workspaceRealPath, directoryRealPath, "aligned 目录");
  } catch {
    throw new AssetError("aligned 目录超出工作区", "ALIGNED_PATH_UNSAFE", 400);
  }
  return { directory, directoryRealPath, directoryInfo };
}

export async function verifyAlignedDirectory(side) {
  return (await inspectAlignedDirectory(side))?.directory ?? null;
}

export async function resolveExistingAlignedImage(side, encodedName) {
  const target = resolveAlignedImage(side, encodedName);
  const root = await inspectAlignedDirectory(side);
  if (!root) {
    throw new AssetError("aligned 图片不存在", "IMAGE_MISSING", 404);
  }
  await inspectAlignedFile(target, root.directoryRealPath);
  return target;
}

export async function inspectAlignedFile(target, directoryRealPath) {
  const fileInfo = await lstatIfPresent(target, { bigint: true });
  if (!fileInfo) {
    throw new AssetError("aligned 图片不存在", "IMAGE_MISSING", 404);
  }
  if (!fileInfo.isFile() || fileInfo.isSymbolicLink()) {
    throw new AssetError("aligned 图片不是安全的本地图片", "ALIGNED_PATH_UNSAFE", 400);
  }
  const targetRealPath = await realpath(target);
  try {
    assertWithin(directoryRealPath, targetRealPath, "aligned 图片");
  } catch {
    throw new AssetError("aligned 图片超出工作区", "ALIGNED_PATH_UNSAFE", 400);
  }
  return fileInfo;
}

export function sameFileIdentity(left, right) {
  return left.dev === right.dev && left.ino === right.ino;
}

export async function openVerifiedImage(
  target,
  label,
  unsafeCode,
  { containmentRoot = path.dirname(target), boundaryRoot = PATHS.workspaceRoot } = {},
) {
  let fileHandle;
  try {
    fileHandle = await open(target, "r");
  } catch (error) {
    if (error?.code === "ENOENT" || error?.code === "ENOTDIR") {
      throw new AssetError(`${label}不存在`, "IMAGE_MISSING", 404);
    }
    throw error;
  }
  try {
    const openedInfo = await fileHandle.stat({ bigint: true });
    const [boundaryRealPath, containmentRealPath, targetRealPath] = await Promise.all([
      realpath(boundaryRoot),
      realpath(containmentRoot),
      realpath(target),
    ]);
    try {
      assertWithin(boundaryRealPath, containmentRealPath, label);
      assertWithin(containmentRealPath, targetRealPath, label);
    } catch {
      throw new AssetError(`${label}超出允许范围`, unsafeCode, 400);
    }
    // Check the path after canonicalization so an ancestor swap cannot redirect the opened handle.
    const pathInfo = await lstat(target, { bigint: true });
    if (
      !openedInfo.isFile()
      || !pathInfo.isFile()
      || pathInfo.isSymbolicLink()
      || !sameFileIdentity(openedInfo, pathInfo)
    ) {
      throw new AssetError(`${label}在读取前发生了不安全的路径变化`, unsafeCode, 400);
    }
    return { fileHandle, fileInfo: openedInfo };
  } catch (error) {
    await fileHandle.close().catch(() => {});
    if (error?.code === "ENOENT" || error?.code === "ENOTDIR") {
      throw new AssetError(`${label}不存在`, "IMAGE_MISSING", 404);
    }
    throw error;
  }
}

export async function ensureSafeAlignedDirectory(side) {
  const directory = alignedDirectory(side);
  const dataDirectory = path.dirname(directory);
  const dataInfo = await lstatIfPresent(dataDirectory);
  if (dataInfo) {
    await verifyPlainDirectory(dataDirectory, "数据集目录", "ALIGNED_PATH_UNSAFE");
  } else {
    await mkdir(dataDirectory);
  }
  const alignedInfo = await lstatIfPresent(directory);
  if (alignedInfo) {
    await verifyPlainDirectory(directory, "aligned 目录", "ALIGNED_PATH_UNSAFE");
  } else {
    await mkdir(directory);
  }
  return verifyAlignedDirectory(side);
}

export async function verifyQuarantineRoot(side) {
  const root = quarantineDirectory(side);
  if (!(await pathExists(root))) return null;
  const base = path.dirname(root);
  await verifyPlainDirectory(PATHS.runtimeRoot, "运行时目录");
  await verifyPlainDirectory(base, "隔离根目录");
  await verifyPlainDirectory(root, "数据集隔离目录");
  const [workspaceRealPath, runtimeRealPath, rootRealPath] = await Promise.all([
    realpath(PATHS.workspaceRoot),
    realpath(PATHS.runtimeRoot),
    realpath(root),
  ]);
  try {
    assertWithin(workspaceRealPath, runtimeRealPath, "运行时目录");
    assertWithin(runtimeRealPath, rootRealPath, "数据集隔离目录");
  } catch {
    throw new AssetError("隔离目录超出运行时目录", "QUARANTINE_PATH_UNSAFE", 400);
  }
  return root;
}

async function ensureQuarantineRoot(side) {
  const root = quarantineDirectory(side);
  const base = path.dirname(root);
  const runtimeInfo = await lstatIfPresent(PATHS.runtimeRoot);
  if (runtimeInfo) await verifyPlainDirectory(PATHS.runtimeRoot, "运行时目录");
  else await mkdir(PATHS.runtimeRoot);
  const baseInfo = await lstatIfPresent(base);
  if (baseInfo) await verifyPlainDirectory(base, "隔离根目录");
  else await mkdir(base);
  const rootInfo = await lstatIfPresent(root);
  if (rootInfo) await verifyPlainDirectory(root, "数据集隔离目录");
  else await mkdir(root);
  await verifyQuarantineRoot(side);
  return root;
}

export async function createQuarantineTokenDirectory(side) {
  const root = await ensureQuarantineRoot(side);
  for (let attempt = 0; attempt < 3; attempt += 1) {
    const token = recoveryToken();
    const directory = assertWithin(root, path.join(root, token), "隔离记录目录");
    try {
      await mkdir(directory);
      return { token, directory };
    } catch (error) {
      if (error?.code !== "EEXIST") throw error;
    }
  }
  throw new AssetError("无法创建唯一的隔离记录", "QUARANTINE_TOKEN_COLLISION", 500);
}

export function resolveAlignedImage(side, encodedName) {
  const name = decodeImageName(encodedName);
  return assertWithin(alignedDirectory(side), path.join(alignedDirectory(side), name), "aligned 图片");
}

export async function resolveQuarantinedImage(side, token, encodedName) {
  validateQuarantineToken(token);
  const name = decodeImageName(encodedName);
  const root = await verifyQuarantineRoot(side);
  if (!root) {
    throw new AssetError("隔离文件不存在", "QUARANTINE_MISSING", 404);
  }
  const tokenDirectory = assertWithin(root, path.join(root, token), "隔离记录目录");
  const target = assertWithin(tokenDirectory, path.join(tokenDirectory, name), "隔离文件");
  if (!(await pathExists(tokenDirectory)) || !(await pathExists(target))) {
    throw new AssetError("隔离文件不存在", "QUARANTINE_MISSING", 404);
  }
  await verifyPlainDirectory(tokenDirectory, "隔离记录目录");
  const fileInfo = await lstat(target);
  if (!fileInfo.isFile() || fileInfo.isSymbolicLink()) {
    throw new AssetError("隔离文件不是安全的本地图片", "QUARANTINE_PATH_UNSAFE", 400);
  }
  const [rootRealPath, tokenRealPath, targetRealPath] = await Promise.all([
    realpath(root),
    realpath(tokenDirectory),
    realpath(target),
  ]);
  try {
    assertWithin(rootRealPath, tokenRealPath, "隔离记录目录");
    assertWithin(tokenRealPath, targetRealPath, "隔离文件");
  } catch {
    throw new AssetError("隔离文件超出允许范围", "QUARANTINE_PATH_UNSAFE", 400);
  }
  return target;
}

export function recoveryToken() {
  return `${new Date().toISOString().replace(/\D/g, "").slice(0, 14)}-${randomBytes(5).toString("hex")}`;
}

async function streamImageFile(response, target, { label, unsafeCode }) {
  const { fileHandle, fileInfo } = await openVerifiedImage(target, label, unsafeCode);
  try {
    const contentType = path.extname(target).toLowerCase() === ".png" ? "image/png" : "image/jpeg";
    response.writeHead(200, {
      "Content-Type": contentType,
      "Content-Length": Number(fileInfo.size),
      "Cache-Control": "private, no-cache",
    });
    try {
      await pipeline(fileHandle.createReadStream({ autoClose: false }), response);
    } catch {
      // Headers may already be committed; terminate only this response and keep the runtime alive.
      if (!response.destroyed) response.destroy();
    }
  } finally {
    await fileHandle.close().catch(() => {});
  }
}

export async function streamAlignedImage(response, side, encodedName) {
  const target = await resolveExistingAlignedImage(side, encodedName);
  return streamImageFile(response, target, {
    label: "aligned 图片",
    unsafeCode: "ALIGNED_PATH_UNSAFE",
  });
}

export async function streamQuarantinedImage(response, side, token, encodedName) {
  const target = await resolveQuarantinedImage(side, token, encodedName);
  return streamImageFile(response, target, {
    label: "隔离图片",
    unsafeCode: "QUARANTINE_PATH_UNSAFE",
  });
}

export async function streamAlignedPoster(response, side) {
  const directory = await verifyAlignedDirectory(side);
  if (!directory) {
    throw new AssetError("aligned 预览图不存在", "IMAGE_MISSING", 404);
  }
  let first;
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    if (!entry.isFile() || entry.isSymbolicLink() || !IMAGE_NAME.test(entry.name)) continue;
    if (first === undefined || compareEnglishNaturalNames(entry.name, first) < 0) first = entry.name;
  }
  if (first === undefined) {
    throw new AssetError("aligned 预览图不存在", "IMAGE_MISSING", 404);
  }
  return streamAlignedImage(response, side, encodeURIComponent(first));
}
