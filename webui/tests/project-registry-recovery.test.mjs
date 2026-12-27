import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, readdir, rename, rm, symlink, unlink, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { ProjectManager } from "../server/project-manager.mjs";
import { normalizeProjectName, normalizeProjectId, projectIdentityIssues } from "../shared/project-identity.mjs";

async function fixture(t) {
  const root = await mkdtemp(path.join(os.tmpdir(), "dfl-project-recovery-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const options = {
    registryRoot: path.join(root, "registry"), registryFile: path.join(root, "registry", "projects.json"),
    managedRoot: path.join(root, "workspaces"), legacyWorkspace: path.join(root, "legacy"),
  };
  await mkdir(options.legacyWorkspace, { recursive: true });
  return { ...options, manager: new ProjectManager(options) };
}

test("project creation uses the same normalized identity that the form previews", async t => {
  const { manager } = await fixture(t);
  const name = "  Interview    A  ";
  const id = "  Interview / A  ";
  const created = await manager.create({ name, id });
  assert.equal(created.name, normalizeProjectName(name));
  assert.equal(created.id, normalizeProjectId(id));
  assert.equal(path.basename(created.workspaceRoot), "interview-a");
  assert.equal((await manager.list()).activeId, "default", "creation does not change the current project");
  const issues = projectIdentityIssues(normalizeProjectName(name), normalizeProjectId(id), [created]);
  assert.equal(issues.id, "PROJECT_EXISTS");
  await assert.rejects(manager.create({ name, id: "INTERVIEW-A" }), error => error.code === issues.id);
});

test("reserved Windows directory names and empty normalized identifiers cannot be created", async t => {
  const { manager, managedRoot } = await fixture(t);
  for (const input of ["CON", "NUL", "COM1", "lpt9", "aux", "prn", "default", "///", "访谈"]) {
    const id = normalizeProjectId(input);
    assert.equal(projectIdentityIssues("Interview", id).id, "PROJECT_ID_INVALID");
    await assert.rejects(manager.create({ name: "Interview", id: input }), error => error.code === "PROJECT_ID_INVALID");
  }
  assert.equal(projectIdentityIssues("bad/name", "valid").name, "PROJECT_NAME_INVALID");
  assert.deepEqual(await readdir(managedRoot), []);
});

test("an unreadable project registry is preserved and project writes fail until it is repaired", async t => {
  const { manager, registryFile, managedRoot } = await fixture(t);
  await manager.create({ name: "Existing", id: "existing" });
  const original = await readFile(registryFile, "utf8");
  const registry = JSON.parse(original);
  const corruptions = [
    '{"projects":',
    JSON.stringify({ ...registry, projects: {} }),
    JSON.stringify({ ...registry, activeId: "missing" }),
    JSON.stringify({ ...registry, projects: [...registry.projects, registry.projects[1]] }),
    JSON.stringify({ ...registry, projects: [...registry.projects, { name: "Missing ID" }] }),
    JSON.stringify({ ...registry, projects: [...registry.projects, { id: "../outside" }] }),
  ];
  for (const contents of corruptions) {
    await writeFile(registryFile, contents);
    for (const action of [() => manager.list(), () => manager.create({ name: "New", id: "new" }), () => manager.activate("existing")]) {
      await assert.rejects(action(), error => error.code === "PROJECT_REGISTRY_UNREADABLE" && error.status === 500);
      assert.equal(await readFile(registryFile, "utf8"), contents);
    }
    assert.deepEqual(await readdir(managedRoot), ["existing"]);
  }
  await writeFile(registryFile, original);
  assert.equal((await manager.list()).projects.length, 2);
  await manager.activate("existing");
  assert.equal((await manager.list()).activeId, "existing");
});

test("project creation and activation reject redirected targets before writing any directory", async t => {
  const { manager, legacyWorkspace, managedRoot, registryFile } = await fixture(t);
  const kind = process.platform === "win32" ? "junction" : "dir";
  await manager.initialize();
  const alias = path.join(managedRoot, "alias");
  await symlink(legacyWorkspace, alias, kind);
  await assert.rejects(manager.create({name:"Alias", id:"alias"}), {code:"PROJECT_WORKSPACE_UNSAFE"});
  assert.deepEqual(await readdir(legacyWorkspace), []);
  const records = await manager.readRegistry();
  records.projects.push({id:"alias", name:"Alias"});
  await manager.writeRegistry(records);
  const before = await readFile(registryFile, "utf8");
  assert.equal((await manager.list()).projects.find(row => row.id === "alias").ready,false);
  await assert.rejects(manager.activate("alias"), {code:"PROJECT_WORKSPACE_UNSAFE"});
  assert.equal(await readFile(registryFile, "utf8"),before);
  assert.deepEqual(await readdir(legacyWorkspace), []);
});

test("missing projects stay missing until the exact empty-folder repair is confirmed", async t => {
  const { manager, registryFile } = await fixture(t);
  const project = await manager.create({name:"Interview",id:"interview"});
  const file = path.join(project.workspaceRoot,"sample.txt");
  await writeFile(file,"original");
  const original = await readFile(registryFile,"utf8");
  const moved = project.workspaceRoot + "-moved";
  await rename(project.workspaceRoot,moved);
  await assert.rejects(manager.activate(project.id), error =>
    error.code === "PROJECT_WORKSPACE_MISSING" && error.details.workspaceRoot === project.workspaceRoot);
  await assert.rejects(readdir(project.workspaceRoot),{code:"ENOENT"});
  const missing = (await manager.list()).projects.find(p => p.id === project.id);
  assert.equal(missing.status,"missing");
  assert.equal(missing.ready,false);
  const approval = {confirm:true, revision:missing.revision};
  await assert.rejects(manager.repair(project.id,{...approval,confirm:false}),{code:"PROJECT_DIRECTORY_CHANGED"});
  await rename(moved, project.workspaceRoot);
  await assert.rejects(manager.repair(project.id,approval),{code:"PROJECT_DIRECTORY_CHANGED"});
  assert.equal(await readFile(file,"utf8"),"original");
  await rename(project.workspaceRoot,moved);
  assert.equal((await manager.repair(project.id,approval)).ready,true);
  assert.equal(await readFile(registryFile,"utf8"),original);
  assert.equal(await readFile(path.join(moved,"sample.txt"),"utf8"),"original");
  await assert.rejects(readFile(file),{code:"ENOENT"});
  await manager.activate(project.id);
  assert.equal((await manager.list()).activeId,project.id);
});

test("new projects refuse orphan folders, association preserves contents and repair fills only missing folders", async t => {
  const { manager, managedRoot, legacyWorkspace } = await fixture(t);
  const root = path.join(managedRoot,"old");
  await mkdir(path.join(root,"data_src"), {recursive:true});
  await writeFile(path.join(root,"data_src","old.txt"),"keep");
  const input = {id:"old",name:"Old"};
  await assert.rejects(manager.create(input),{code:"PROJECT_DIRECTORY_EXISTS"});
  const {available:[candidate]} = await manager.list();
  assert.equal(candidate.workspaceRoot,root);
  await assert.rejects(manager.associate({...input,revision:candidate.revision}),{code:"PROJECT_DIRECTORY_CHANGED"});
  await mkdir(path.join(root,"data_dst"));
  await assert.rejects(manager.associate({...input,revision:candidate.revision,confirm:true}),{code:"PROJECT_DIRECTORY_CHANGED"});
  const revision = (await manager.list()).available[0].revision;
  const linked = await manager.associate({...input,revision,confirm:true});
  assert.equal(linked.ready,false);
  await assert.rejects(manager.activate("old"),{code:"PROJECT_WORKSPACE_MISSING"});
  assert.deepEqual((await readdir(root)).sort(),["data_dst","data_src"]);
  assert.equal((await manager.list()).available.length,0);
  const redirected = path.join(root,"model");
  await symlink(legacyWorkspace,redirected,process.platform === "win32" ? "junction" : "dir");
  await assert.rejects(manager.repair("old",{revision,confirm:true}),{code:"PROJECT_WORKSPACE_UNSAFE"});
  assert.equal((await manager.list()).projects.at(-1).status,"unsafe");
  await unlink(redirected);
  assert.equal((await manager.repair("old",{revision,confirm:true})).ready,true);
  assert.equal(await readFile(path.join(root,"data_src","old.txt"),"utf8"),"keep");
  assert.equal((await manager.list()).activeId,"default");
});
