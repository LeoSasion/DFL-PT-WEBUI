import { execFile } from "node:child_process";
import { lstat, readFile, realpath } from "node:fs/promises";
import { promisify } from "node:util";
import path from "node:path";
import { buildDflEnvironment } from "./environment.mjs";
import { PATHS } from "./paths.mjs";

const executeFile = promisify(execFile);
const MODEL_NAME = /^(?!CON(?:\.|$)|PRN(?:\.|$)|AUX(?:\.|$)|NUL(?:\.|$)|COM[1-9](?:\.|$)|LPT[1-9](?:\.|$))[^<>:"/\\|?*\u0000-\u001f]{1,64}$/i;
const BACKUP_ID = /^(?:automatic|manual|legacy)\/iter-\d{8,12}-\d{10,20}$/;

export class ModelBackupError extends Error {
  constructor(message, code = "MODEL_BACKUP_ERROR", status = 400) {
    super(message);
    this.code = code;
    this.status = status;
  }
}

export class ModelBackupManager {
  constructor({ workspaceRoot = PATHS.workspaceRoot, python = PATHS.python,
    meMain = PATHS.meMain, taeMain = PATHS.taeMain, executor = executeFile } = {}) {
    this.modelRoot = path.resolve(workspaceRoot, "model");
    this.python = python;
    this.meMain = meMain;
    this.taeMain = taeMain;
    this.executor = executor;
  }

  async modelDirectory(name) {
    if (typeof name !== "string" || !MODEL_NAME.test(name) || name !== name.trim() || /[. ]$/.test(name)) {
      throw new ModelBackupError("模型名称无效", "MODEL_NAME_INVALID");
    }
    const candidate = path.join(this.modelRoot, name);
    let root, directory, info, rootInfo;
    try {
      [root, directory, info, rootInfo] = await Promise.all([
        realpath(this.modelRoot), realpath(candidate), lstat(candidate), lstat(this.modelRoot),
      ]);
    } catch {
      throw new ModelBackupError("模型不存在", "MODEL_NOT_FOUND", 404);
    }
    const relative = path.relative(root, directory);
    if (rootInfo.isSymbolicLink() || !info.isDirectory() || info.isSymbolicLink()
      || !relative || relative.startsWith("..") || path.isAbsolute(relative)) {
      throw new ModelBackupError("模型目录无效", "MODEL_DIRECTORY_INVALID", 400);
    }
    return directory;
  }

  async modelEntry(model, expected) {
    if (expected != null && !["ME", "TAE"].includes(expected)) {
      throw new ModelBackupError("模型类型无效", "MODEL_FAMILY_INVALID");
    }
    const families = new Set();
    const pending = new Set();
    const checkpoints = [["me.pt", "ME"], ["tae.pt", "TAE"]];
    const journals = [[".me-restore.json", "ME"], [".tae-restore.json", "TAE"]];
    for (const [file, family] of [...checkpoints, ...journals, ["metadata.json"]]) {
      const target = path.join(model, file);
      const info = await lstat(target).catch(error => {
        if (error.code !== "ENOENT") throw error;
        return null;
      });
      if (!info) continue;
      if (!info.isFile() || info.isSymbolicLink()) throw new ModelBackupError("模型文件无效", "MODEL_DIRECTORY_INVALID");
      if (file.endsWith(".pt")) {
        families.add(family);
        continue;
      }
      if (family) pending.add(family);
      if (info.size <= 65536) {
        // Recovery must still work if metadata is torn. An intact checkpoint
        // filename can identify the family, but contradictory evidence cannot.
        let metadata;
        try { metadata = JSON.parse(await readFile(target, "utf8")); }
        catch (error) { if (!(error instanceof SyntaxError)) throw error; }
        if (family) {
          // During rollback, both primary files can be absent. The journal
          // identifies the family; Python verifies its contents before writing.
          for (const [checkpoint, type] of checkpoints) {
            const digest = metadata?.new?.[checkpoint];
            if (metadata?.version === 1 && typeof digest === "string" && /^[0-9a-f]{64}$/i.test(digest)) families.add(type);
            if (Object.hasOwn(metadata?.old ?? {}, checkpoint) || Object.hasOwn(metadata?.new ?? {}, checkpoint)) {
              pending.add(type);
            }
          }
          continue;
        }
        for (const key of [metadata?.model_class, metadata?.modelClass]) {
          if (key) families.add(key);
        }
        if (metadata?.checkpoint === "tae.pt") families.add("TAE");
        if (metadata?.checkpoint === "me.pt") families.add("ME");
      }
    }
    const [family] = families;
    if (families.size !== 1 || !["ME", "TAE"].includes(family) || [...pending].some(type => type !== family)
      || (expected != null && expected !== family)) {
      throw new ModelBackupError("模型类型无法确认或与所选模型不一致，请核对检查点。", "MODEL_FAMILY_MISMATCH", 409);
    }
    return family === "TAE" ? this.taeMain : this.meMain;
  }

  async run(command, model, backupId, family) {
    const args = [await this.modelEntry(model, family), command, "--model", model];
    if (backupId != null) args.push("--backup-id", backupId);
    try {
      const result = await this.executor(this.python, args, {
        windowsHide: true,
        timeout: command === "restore-backup" ? 600_000 : 60_000,
        maxBuffer: 4 * 1024 * 1024,
        env: buildDflEnvironment("pytorch"),
      });
      return JSON.parse(result.stdout.trim().split(/\r?\n/).at(-1));
    } catch (error) {
      throw new ModelBackupError(
        error?.stderr?.trim().split(/\r?\n/).at(-1) || error?.message || "备份命令失败",
        "MODEL_BACKUP_COMMAND_FAILED", 422,
      );
    }
  }

  async list(name, family) {
    return this.run("list-backups", await this.modelDirectory(name), null, family);
  }

  async restore(name, backupId, family) {
    if (typeof backupId !== "string" || !BACKUP_ID.test(backupId)) {
      throw new ModelBackupError("请选择有效的模型恢复点", "MODEL_BACKUP_ID_INVALID");
    }
    return this.run("restore-backup", await this.modelDirectory(name), backupId, family);
  }
}
