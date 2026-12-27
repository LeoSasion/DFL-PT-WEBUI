// Run from the project-local Node runtime. CI mode needs no media, models or GPU.
import { spawnSync, execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";
import { verifySourcePin } from "./verify-source-pin.mjs";

const repo = fileURLToPath(new URL("../",import.meta.url));
const read = file => readFileSync(path.join(repo,file));
const json = file => JSON.parse(read(file).toString("utf8").replace(/^\uFEFF/,""));
const git = (...args) => execFileSync("git",args,{cwd:repo,encoding:"utf8",maxBuffer:8*1024*1024}).trim();
const flags = new Set(process.argv.slice(2));
const node = process.execPath;
const python = path.join(repo,".venv/Scripts/python.exe");
if (flags.has("--check") && flags.has("--ci")) throw new Error("--check 是只读检查，不能同时运行 --ci");
function execute(cwd, cmd, args, { capture = false, env = {} } = {}) {
  console.log(">",cmd,...args);
  const result = spawnSync(cmd,args,{
    cwd:path.join(repo,cwd), stdio:capture ? ["ignore","pipe","inherit"] : "inherit",
    encoding:"utf8", maxBuffer:8*1024*1024, env:{...process.env, ...env, DFL_E2E_MUTATING:"0"},
  });
  if (result.stdout) process.stdout.write(result.stdout);
  if (result.status!==0) throw result.error ?? new Error("检查失败 "+args.join(" "));
  return result.stdout;
}
const run = (cwd,cmd,...args) => execute(cwd,cmd,args);

// The test process launched by run-isolated inherits the reporter too. A
// successful exit alone would also accept suites that skipped their fixtures.
function requiredNodeTests(cwd, ...args) {
  const output = execute(cwd,node,args,{capture:true, env:{
    NODE_OPTIONS:[process.env.NODE_OPTIONS,"--test-reporter=tap"].filter(Boolean).join(" "),
  }});
  assert.match(output,/^# pass [1-9]\d*$/m,"必测用例未运行");
  assert.match(output,/^# skipped 0$/m,"必测用例被跳过");
  assert.match(output,/^# todo 0$/m,"必测用例标记为待完成");
}
function verifyMediaAndBrowser() {
  const output = execute("_internal/DeepFaceLab",python,
    ["-m","pytest","-q","-rs","--color=no","tests/test_media_safety.py","tests/test_jpg_integrity.py","tests/test_faceset_resize_safety.py"], {capture:true});
  assert.match(output,/\b[1-9]\d* passed\b/,"素材安全用例未运行");
  assert.doesNotMatch(output,/\b\d+ (?:skipped|deselected|xfailed|xpassed)\b/,"素材安全用例未全部执行");
  run("webui",node,"tests/run-isolated.mjs","--integrity");
  run("webui",node,"tests/run-isolated.mjs","--xseg-transfer");
  run("webui",node,"tests/run-isolated.mjs","--thumbnail-flow");
  run("webui",node,"tests/run-isolated.mjs","--recovery");
  run("webui",node,"tests/run-isolated.mjs","--restore-safety");
  run("webui",node,"tests/run-isolated.mjs","--review-flow");
  run("webui",node,"tests/run-isolated.mjs","--workflow-navigation");
  run("webui",node,"tests/run-isolated.mjs","--continuity");
  run("webui",node,"tests/run-isolated.mjs","--job-submissions");
  run("webui",node,"tests/run-isolated.mjs","--terminal");
  run("webui",node,"tests/run-isolated.mjs","--resume-desk","--no-guide");
  run("webui",node,"tests/run-isolated.mjs","--quarantine-recovery","--no-guide");
  requiredNodeTests("webui","--test","--test-concurrency=1","tests/project-recovery.browser.mjs","tests/cleaning.browser.mjs","tests/terminal-drafts.browser.mjs");
}
const pin = json("release/source-pin.json"), version = json("release/version.json");
const head = git("rev-parse","HEAD");
const dirty = Boolean(git("status","--porcelain","--untracked-files=normal"));
const release = flags.has("--release");
const inventory=json("release/source-files.json");
console.log({source:head,pin:pin.sourceCommit,dirty,version:version.version,pinnedVersion:pin.applicationVersion,
  launcher:version.launcherVersion,release});
const comparison=verifySourcePin({pin,version,inventory,git,dirty,release:false});
if (!comparison.sameSources) {
  const baseline=JSON.parse(git("show",pin.sourceCommit+":release/source-files.json"));
  const pinned=new Map(baseline.files.map(item=>[item.path,item.sha256]));
  const changed=inventory.files.filter(item=>pinned.get(item.path)!==item.sha256);
  for (const {path} of inventory.files) pinned.delete(path);
  console.log({addedOrChanged:changed.length,removed:pinned.size,
    examples:[...changed.map(item=>item.path),...pinned.keys()].slice(0,5)});
}
console.log(comparison);
if (release) verifySourcePin({pin,version,inventory,git,dirty,release});
run(".",node,"tools/verify-version.mjs");
run(".",node,"tools/release-snapshot.mjs");
run(".",node,"tools/check-i18n.mjs");
if (flags.has("--ci")) {
  requiredNodeTests(".","--test","tools/tests/verify-version.test.mjs","tools/tests/verify-source-pin.test.mjs",
    "tools/tests/dist-provenance.test.mjs","webui/tests/release-feedback.test.mjs");
  run(".",python,"-B","-m","pytest","-q","-p","no:cacheprovider","tools/tests/test_package_launcher.py::ApplicationPinTests");
  run(".","powershell.exe","-NoProfile","-ExecutionPolicy","Bypass","-File","tools/run-launcher-tests.ps1","-InstallationOnly");
  run(".",node,"tools/dist-provenance.mjs","check");
  requiredNodeTests("webui","tests/run-isolated.mjs","--only","workstation-upgrade",
    "job-admission","backend-reliability","role-assignment-recovery","review-progress","project-activity",
    "mask-assist-manager","quality-operation-locks","xseg-draft","video-guards","workspace-material-archive",
    "job-occupancy","runtime-extensions-api","tae-evaluation","operation-manager","dataset-browser-layout","workflow-readiness","workflow-cli",
    "project-registry-startup","project-registry-recovery","thumbnail-reader","media-recovery","job-submissions","merge-source","edit-journal","restore-journal","history-scale",
    "output-parser-prompts","terminal-channel","terminal-event-store","runtime-observation","terminal-sessions","job-view-store");
  run("_internal/DeepFaceLab",python,"-B","-m","pytest","-q","-p","no:cacheprovider","tests/test_checkpoint_publication.py","../../tools/tests/test_tae_checkpoint_backup.py");
  verifyMediaAndBrowser();
  run("webui",node,"scripts/workflow.mjs","catalog");
  requiredNodeTests("launcher/ui","--test","tests/maintenance.test.mjs","tests/cuda-runtime.test.mjs");
  requiredNodeTests(".","--test","launcher/tests/runtime-stop.test.mjs","launcher/server/tests/local-manager-identity.test.mjs");
} else {
  const host = "launcher/bin/workstation-upgrade";
  if (!flags.has("--check")) {
    run("webui",node,"node_modules/vite/bin/vite.js","build","--configLoader","runner");
    run("webui",node,"scripts/prepare-sites-build.mjs");
    run(".",node,"tools/dist-provenance.mjs","write");
    run("webui",node,"--test","tests/sites-worker.test.mjs");
    run("webui",node,"tests/run-isolated.mjs");
    verifyMediaAndBrowser();
    // These isolated workstation cases require the local FFmpeg tools, the
    // bundled practice clips or the verified SFace analysis dependency.
    for (const mode of ["--resize-draft","--video-guards","--practice","--stability","--large-review","--browser"])
      run("webui",node,"tests/run-isolated.mjs",mode,"--no-guide");
    run(".",python,"-m","pytest","-q","tools/tests/test_workspace_inventory.py","_internal/DeepFaceLab/tests/test_merge_sequence.py");
    for (const [script,...args] of [["tools/run-launcher-tests.ps1","-Offline"],["launcher/build-host.ps1","-NoDownload","-OutputDirectory",host]])
      run(".","powershell.exe","-NoProfile","-ExecutionPolicy","Bypass","-File",script,...args);
    run(".",node,"--test","launcher/tests/project-recovery.test.mjs");
    run(".",python,"-I","-B","launcher/tests/inspect-built-launcher.py");
    run("launcher/ui",node,"scripts/prepare-sites-build.mjs");
    run("launcher/ui",node,"--test","tests/*.test.mjs");
    process.env.NODE_PATH = path.join(repo,"webui/node_modules");
    process.env.DFL_CUDA_UI_QA_ROOT = path.join(repo,".validation","workstation-ui");
    const chrome = path.join(process.env.ProgramFiles || "C:/Program Files","Google/Chrome/Application/chrome.exe");
    if (!process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH && existsSync(chrome))
      process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH = chrome;
    run("launcher/ui",node,"tests/cuda-runtime.browser.mjs");
    run("launcher/ui",node,"tests/launcher-guards.browser.mjs","--built-host");
    if (flags.has("--benchmark")) run("webui",node,"tests/run-isolated.mjs","--benchmark-desk");
  }
  run(".",node,"tools/dist-provenance.mjs","check");
  const manifest = json(host+"/launcher-build.json");
  assert.equal(manifest.uiBuildPerformed,true);
  assert.equal(manifest.executable.file,"DFL-PT-WEBUI.Launcher.exe");
  assert.ok(manifest.sources.length>0);
  for (const {path:file,sha256,bytes} of [...manifest.sources,{ ...manifest.executable,path:host+"/"+manifest.executable.file }]) {
    assert.match(file,/^(launcher|release)\//);
    assert.ok(!file.includes("..") && !file.includes("\\"));
    const content = read(file);
    assert.equal(content.length,bytes,file);
    assert.equal(createHash("sha256").update(content).digest("hex"),sha256,file);
  }
  console.log("Launcher verified",manifest.payloadBuildId,manifest.executable.sha256);
}
