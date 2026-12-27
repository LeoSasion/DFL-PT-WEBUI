import { jobHoldsWorkspace } from "../shared/task-states.mjs";
import { lstat, mkdir, mkdtemp, open, readFile, readdir, rename, rm } from "node:fs/promises";
import { createHash } from "node:crypto";
import path from "node:path";
import { writeJsonFileAtomic } from "./atomic-json.mjs";
import { projectActivity } from "./project-activity.mjs";
import { PATHS, assertWithin } from "./paths.mjs";
import { PROJECT_ID_PATTERN, normalizeProjectName, normalizeProjectId, projectIdentityIssues,
  defaultProjectRegistry as defaultRegistry, normalizeProjectRegistry as normalizeRegistry,
  parseProjectRegistry, projectDirectories, projectSubdirectories } from "../shared/project-identity.mjs";

const PROJECT_ID = PROJECT_ID_PATTERN;
const registryMutationLocks = new Map();

async function withRegistryMutation(registryFile, callback) {
  const key = path.resolve(registryFile).toLocaleLowerCase("en-US");
  const previous = registryMutationLocks.get(key) ?? Promise.resolve();
  let release;
  const gate = new Promise((resolve) => {
    release = resolve;
  });
  const queued = previous.catch(() => {}).then(() => gate);
  registryMutationLocks.set(key, queued);
  await previous.catch(() => {});
  try {
    return await callback();
  } finally {
    release();
    if (registryMutationLocks.get(key) === queued) registryMutationLocks.delete(key);
  }
}

export class ProjectError extends Error {
  constructor(message, code = "PROJECT_ERROR", status = 400, details) {
    super(message);
    this.name = "ProjectError";
    this.code = code;
    this.status = status;
    this.details = details;
  }
}

function normalizeName(value) {
  const name = normalizeProjectName(value);
  if (projectIdentityIssues(name, "valid").name) {
    throw new ProjectError("项目名称需为 1–64 个安全字符", "PROJECT_NAME_INVALID");
  }
  return name;
}

function normalizeId(value) {
  const id = normalizeProjectId(value);
  if (projectIdentityIssues("valid", id).id) {
    throw new ProjectError("项目标识需由小写字母、数字和连字符组成", "PROJECT_ID_INVALID");
  }
  return id;
}

async function projectDirectory(directory) {
  const info = await lstat(directory, { bigint:true }).catch(error => {
    if (error.code !== "ENOENT") throw error;
  });
  if (info && !info.isDirectory()) {
    throw new ProjectError("项目目录已重定向或不是普通文件夹，未切换工作区", "PROJECT_WORKSPACE_UNSAFE", 409);
  }
  return info && [info.dev,info.ino,info.birthtimeNs].join("/");
}

function changed() {
  throw new ProjectError("目录状态已变化，请刷新项目并重新核对。", "PROJECT_DIRECTORY_CHANGED", 409);
}

async function createExclusive(directory) {
  try { await mkdir(directory); }
  catch (error) {
    if (error.code === "EEXIST") throw new ProjectError("同名目录已存在，请核对后使用关联已有目录。", "PROJECT_DIRECTORY_EXISTS", 409);
    throw error;
  }
}

export class ProjectManager {
  constructor({
    registryRoot = PATHS.projectRegistryRoot,
    registryFile = PATHS.projectRegistryFile,
    managedRoot = PATHS.managedWorkspacesRoot,
    legacyWorkspace = path.join(PATHS.repositoryRoot, "workspace"),
  } = {}) {
    this.registryRoot = registryRoot;
    this.registryFile = registryFile;
    this.managedRoot = managedRoot;
    this.legacyWorkspace = legacyWorkspace;
  }

  async initialize() {
    await mkdir(this.registryRoot, { recursive: true });
    await projectDirectory(this.managedRoot);
    await mkdir(this.managedRoot, { recursive: true });
    await withRegistryMutation(this.registryFile, async () => {
      let file;
      try {
        // Exclusive creation must never replace an existing unreadable registry.
        file = await open(this.registryFile, "wx");
        await file.writeFile(`${JSON.stringify(defaultRegistry(), null, 2)}\n`, "utf8");
      } catch (error) {
        if (error.code !== "EEXIST") throw new ProjectError("项目清单无法读取；请检查清单文件或权限后重试，现有项目不会被覆盖", "PROJECT_REGISTRY_UNREADABLE", 500);
      } finally { await file?.close(); }
    });
  }

  async readRegistry() {
    try {
      return parseProjectRegistry(await readFile(this.registryFile, "utf8"));
    } catch (error) {
      if (error.code === "ENOENT") return defaultRegistry();
      throw new ProjectError("项目清单无法读取；请检查清单文件或权限后重试，现有项目不会被覆盖", "PROJECT_REGISTRY_UNREADABLE", 500);
    }
  }

  async writeRegistry(value) {
    const registry = normalizeRegistry(value);
    await mkdir(this.registryRoot, { recursive: true });
    await writeJsonFileAtomic(this.registryFile, registry);
    return registry;
  }

  workspaceFor(id) {
    if (id === "default") return this.legacyWorkspace;
    if (!PROJECT_ID.test(id)) throw new ProjectError("项目标识无效", "PROJECT_ID_INVALID");
    return assertWithin(this.managedRoot, path.join(this.managedRoot, id), "项目工作区");
  }

  async inspectWorkspace(id) {
    const workspaceRoot = this.workspaceFor(id);
    if (id !== "default") await projectDirectory(this.managedRoot);
    const root = await projectDirectory(workspaceRoot);
    const children = root ? await Promise.all(projectDirectories.map(name =>
      projectDirectory(path.join(workspaceRoot,name)))) : [];
    if (root) await Promise.all(projectSubdirectories.map(name => projectDirectory(path.join(workspaceRoot,name))));
    const missing = projectDirectories.filter((name,i) => !children[i]);
    const status = !root ? "missing" : missing.length && id !== "default" ? "incomplete" : "ready";
    const revision = createHash("sha256").update(JSON.stringify([id,root,children])).digest("hex");
    return { workspaceRoot, status, missing, revision, ready:status === "ready" };
  }

  async describe(id) {
    try { return await this.inspectWorkspace(id); }
    catch (error) {
      if (error.code !== "PROJECT_WORKSPACE_UNSAFE") throw error;
      return { workspaceRoot:this.workspaceFor(id), status:"unsafe", ready:false };
    }
  }

  async list() {
    await this.initialize();
    const registry = await this.readRegistry();
    const registered = new Set(registry.projects.map(project => project.id));
    const available = [];
    for (const entry of await readdir(this.managedRoot, {withFileTypes:true})) {
      if (!entry.isDirectory() || registered.has(entry.name) || projectIdentityIssues("valid",entry.name).id) continue;
      const info = await this.describe(entry.name);
      if (["ready","incomplete"].includes(info.status)) available.push({ id:entry.name, ...info });
    }
    return {
      activeId: registry.activeId,
      available,
      projects: await Promise.all(registry.projects.map(async project => {
        const info = await this.describe(project.id);
        return { ...project, active:project.id===registry.activeId, ...info,
          activity:await projectActivity(project,info) };
      })),
    };
  }

  create(input) { return this.register(input, false); }
  associate(input) { return this.register(input, true); }

  async register({ name, id, confirm, revision, template } = {}, associate) {
    const practice = !associate && template === "practice";
    await this.initialize();
    const safeName = normalizeName(name);
    const safeId = normalizeId(id || safeName);
    return withRegistryMutation(this.registryFile, async () => {
      let registry = await this.readRegistry();
      if (registry.projects.some((project) => project.id === safeId)) {
        throw new ProjectError("项目标识已存在", "PROJECT_EXISTS", 409);
      }
      const before = await this.inspectWorkspace(safeId);
      const { workspaceRoot } = before;
      if (associate) {
        if (confirm !== true || id !== safeId || before.status === "missing" || revision !== before.revision) changed();
      } else if (practice) {
        if (before.status !== "missing") changed();
        const { verifyPracticeAssets,preparePractice } = await import("./practice-project.mjs");
        const clips = await verifyPracticeAssets();
        const stage = await mkdtemp(path.join(this.managedRoot,".practice-"));
        const identity = await projectDirectory(stage);
        try {
          for (const name of projectDirectories) await createExclusive(path.join(stage,name));
          await preparePractice(stage,clips);
          if ((await this.inspectWorkspace(safeId)).status!=="missing" || await projectDirectory(stage)!==identity) changed();
          await rename(stage,workspaceRoot);
        } catch (error) {
          if (identity && await projectDirectory(stage)===identity) await rm(stage,{recursive:true,maxRetries:2});
          throw error;
        }
      } else {
        await createExclusive(workspaceRoot);
        for (const name of projectDirectories) await createExclusive(path.join(workspaceRoot,name));
      }

      // Re-read immediately before commit so another manager cannot overwrite a
      // project registered while this process was preparing the workspace.
      registry = await this.readRegistry();
      if (registry.projects.some((project) => project.id === safeId)) {
        throw new ProjectError("项目标识已存在", "PROJECT_EXISTS", 409);
      }
      const info = await this.inspectWorkspace(safeId);
      if (associate ? info.revision !== before.revision : !info.ready) changed();
      const record = {
        id: safeId,
        name: safeName,
        ...(practice && {practice:true}),
        managed: true,
        createdAt: new Date().toISOString(),
      };
      await this.writeRegistry({ ...registry, projects: [...registry.projects, record] });
      return { ...record, active: false, ...info };
    });
  }

  async repair(id, { confirm, revision } = {}) {
    await this.initialize();
    return withRegistryMutation(this.registryFile, async () => {
      const registry = await this.readRegistry();
      const project = registry.projects.find(item => item.id === id);
      if (!project) throw new ProjectError("项目不存在", "PROJECT_MISSING", 404);
      if (id === registry.activeId) throw new ProjectError("请先切换到其他项目，再修复目录。", "PROJECT_BUSY", 409);
      const before = await this.inspectWorkspace(id);
      if (confirm !== true || before.ready || before.revision !== revision) changed();
      if (before.status === "missing") await createExclusive(before.workspaceRoot);
      for (const name of before.missing) await createExclusive(path.join(before.workspaceRoot, name));
      const info = await this.inspectWorkspace(id);
      if (!info.ready) changed();
      return { ...project, ...info, active:false };
    });
  }

  async activate(id, jobs = []) {
    await this.initialize();
    if (!PROJECT_ID.test(id)) throw new ProjectError("项目标识无效", "PROJECT_ID_INVALID");
    const activeJobs = jobs.filter(jobHoldsWorkspace);
    if (activeJobs.length) {
      throw new ProjectError(
        "切换项目前请先停止所有运行中任务",
        "PROJECT_BUSY",
        409,
        { jobIds: activeJobs.map((job) => job.id) },
      );
    }
    return withRegistryMutation(this.registryFile, async () => {
      const registry = await this.readRegistry();
      const project = registry.projects.find((candidate) => candidate.id === id);
      if (!project) throw new ProjectError("项目不存在", "PROJECT_MISSING", 404);
      const info = await this.inspectWorkspace(id);
      if (!info.ready) throw new ProjectError("项目目录缺失或不完整，已保留当前项目。请核对原路径。", "PROJECT_WORKSPACE_MISSING", 409, info);
      if (registry.activeId === id) return { ...project, changed: false, restartRequired: false };
      const { workspaceRoot } = info;
      await this.writeRegistry({ ...registry, activeId: id });
      return { ...project, changed: true, restartRequired: true, workspaceRoot };
    });
  }
}

export const projectManager = new ProjectManager();
