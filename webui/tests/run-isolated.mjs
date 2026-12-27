import { spawnSync } from "node:child_process";
import {
  access,
  cp,
  readFile,
  mkdir,
  mkdtemp,
  readdir,
  realpath,
  rm,
  symlink,
} from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createHash } from "node:crypto";
import { mapPythonRuntime, probePythonRuntime } from "./python-runtime.mjs";

const testsRoot = path.dirname(fileURLToPath(import.meta.url));
const sourceWebuiRoot = path.resolve(testsRoot, "..");
const sourceRepositoryRoot = path.resolve(sourceWebuiRoot, "..");
// The offline source candidate contains no binary dependencies. Only borrow
// installed tools for the isolated acceptance run, never an existing project.
const toolsRoot = ["--practice","--delivery-recovery"].includes(process.argv[2]) && process.env.DFL_CANDIDATE_TOOLS
  ? path.resolve(process.env.DFL_CANDIDATE_TOOLS) : sourceRepositoryRoot;

async function exists(target) {
  try {
    await access(target);
    return true;
  } catch {
    return false;
  }
}

function fail(message, result) {
  const details = [result?.stdout, result?.stderr].filter(Boolean).join("\n").trim();
  throw new Error(details ? `${message}\n${details}` : message);
}

async function discoverPythonRuntime() {
  // An explicit test interpreter must override a bundled production runtime.
  const explicit = process.env.DFLSN_TEST_PYTHON;
  if (explicit) return probePythonRuntime(explicit);
  const bundled = path.join(sourceRepositoryRoot, ".venv", "Scripts");
  if (process.platform === "win32" && await exists(path.join(bundled, "python.exe"))) {
    return probePythonRuntime(path.join(bundled, "python.exe"));
  }
  return probePythonRuntime(process.platform === "win32" ? "python.exe" : "python3");
}

async function copyWebui(source, destination) {
  const excluded = new Set(["node_modules", "dist", ".runtime", "__pycache__"]);
  await cp(source, destination, {
    recursive: true,
    filter(candidate) {
      if (candidate === source) return true;
      return !excluded.has(path.basename(candidate));
    },
  });
}

async function createJunction(target, link) {
  if (!(await exists(target))) throw new Error(`Required test dependency is missing: ${target}`);
  await mkdir(path.dirname(link), { recursive: true });
  await symlink(path.resolve(target), link, process.platform === "win32" ? "junction" : "dir");
}

async function prepareRepository(testRoot) {
  const repositoryRoot = path.join(testRoot, "repo");
  const webuiRoot = path.join(repositoryRoot, "webui");
  const internalRoot = path.join(repositoryRoot, "_internal");
  await mkdir(internalRoot, { recursive: true });
  const compareThumbnails = mode === "--benchmark-thumbnails" && process.argv.includes("--build");
  const base = (mode === "--recovery-bench" || mode === "--long-retention" || compareThumbnails) && process.env.DFL_RECOVERY_BEFORE === "1"
    ? path.resolve(process.env.DFL_RECOVERY_BASELINE || path.join(sourceRepositoryRoot, ".validation", "recovery-before")) : null;
  await copyWebui(base ? path.join(base,"webui") : sourceWebuiRoot, webuiRoot);
  if (base) {
    const manifest=JSON.parse(await readFile(path.join(base,"snapshot.json"),"utf8"));
    for (const [name,hash] of Object.entries(manifest)) {
      if (!/^(webui\/(server|shared|src|python)\/|_internal\/DeepFaceLab\/)/.test(name)) continue;
      const bytes=await readFile(path.join(base,name));
      if (createHash("sha256").update(bytes).digest("hex")!==hash) throw new Error("Baseline changed: "+name);
    }
    await cp(path.join(sourceWebuiRoot,"tests"),path.join(webuiRoot,"tests"),{recursive:true});
    // Source-only snapshots omit PNGs. Keep the same shell asset on both sides of the comparison.
    if (compareThumbnails || ["fluid","history","retention"].includes(process.argv[3])) {
      const mark = "public/assets/brand-mark.png";
      await cp(path.join(sourceWebuiRoot,mark),path.join(webuiRoot,mark));
    }
  }
  const pythonRuntime = await discoverPythonRuntime();

  await Promise.all([
    cp(
      path.join(sourceRepositoryRoot, "启动 WebUI.bat"),
      path.join(repositoryRoot, "启动 WebUI.bat"),
    ),
    cp(
      path.join(sourceRepositoryRoot, "release"),
      path.join(repositoryRoot, "release"),
      { recursive: true },
    ),
    createJunction(
      path.join(toolsRoot, "webui", "node_modules"),
      path.join(webuiRoot, "node_modules"),
    ),

    createJunction(
      path.join(base ?? sourceRepositoryRoot, "_internal", "DeepFaceLab"),
      path.join(internalRoot, "DeepFaceLab"),
    ),

    cp(path.join(sourceRepositoryRoot, "tools"), path.join(repositoryRoot, "tools"), { recursive: true }),
    cp(path.join(sourceRepositoryRoot, "legacy-cli"), path.join(repositoryRoot, "legacy-cli"), { recursive: true }),
    cp(path.join(sourceRepositoryRoot, "_internal", "setenv.bat"), path.join(internalRoot, "setenv.bat")),
    cp(path.join(sourceRepositoryRoot, "launcher"), path.join(repositoryRoot, "launcher"), { recursive: true,
      filter: candidate => !["node_modules", "dist", "bin", "obj", "vendor", "bin-host-verify", ".launcher-install"].includes(path.basename(candidate)) }),
    mapPythonRuntime(pythonRuntime, repositoryRoot),
  ]);
  const pythonExecutable = path.join(repositoryRoot, ".venv", "Scripts", "python.exe");
  // Validate the actual child-process layout before creating fixtures or jobs.
  probePythonRuntime(pythonExecutable);
  await Promise.all([
    mkdir(path.join(internalRoot, "_e", "t"), { recursive: true }),
    mkdir(path.join(internalRoot, "_e", "u", "AppData", "Local"), { recursive: true }),
    mkdir(path.join(internalRoot, "_e", "u", "AppData", "Roaming"), { recursive: true }),
  ]);
  return { repositoryRoot, webuiRoot, internalRoot, pythonExecutable };
}

async function generateFixture(layout) {
  const fixtureScript = path.join(layout.webuiRoot, "tests", "create-dfl-fixture.py");
  const workspace = path.join(layout.repositoryRoot, "workspace");
  const result = spawnSync(layout.pythonExecutable, [
    fixtureScript,
    "--workspace",
    workspace,
    "--fixture-root",
    layout.repositoryRoot,
    "--dfl-root",
    path.join(layout.internalRoot, "DeepFaceLab"),
  ], {
    cwd: layout.repositoryRoot,
    encoding: "utf8",
    timeout: 120_000,
    env: { ...process.env, PYTHONIOENCODING: "utf-8" },
  });
  if (result.status !== 0) fail("Failed to create the isolated DFL fixture.", result);
}

async function listUnitTests(webuiRoot) {
  const entries = await readdir(path.join(webuiRoot, "tests"), { withFileTypes: true });
  return entries
    .filter((entry) => entry.isFile() && entry.name.endsWith(".test.mjs"))
    .filter((entry) => entry.name !== "sites-worker.test.mjs")
    .map((entry) => path.join("tests", entry.name))
    .sort();
}

// All browser fixtures own their project and use the production client.
const browserCases = new Map([
  ["--workflow-safety","tests/workflow-safety.browser.mjs"],
  ["--roles-recovery","tests/roles-recovery.browser.mjs"],
  ["--frame-recovery","tests/frame-recovery.browser.mjs"],
  ["--delivery-recovery","tests/delivery-recovery.browser.mjs"],
  ["--long-delivery","tests/long-delivery.browser.mjs"],
  ["--long-retention","tests/long-retention.browser.mjs"],
  ["--resize-draft", "tests/resize-draft.browser.mjs"],
  ["--video-guards", "tests/video-guards.browser.mjs"],
  ["--resume-desk", "tests/resume-desk.browser.mjs"],
  ["--stability", "tests/stability.browser.mjs"],
  ["--benchmark-stability", "tests/benchmark-stability.mjs"],
  ["--benchmark-large-review", "tests/benchmark-large-review.mjs"],
  ["--large-review", "tests/large-review.browser.mjs"],
  ["--practice", "tests/practice.browser.mjs"],
  ["--benchmark-quarantine", "tests/benchmark-quarantine.mjs"],
  ["--quarantine-recovery", "tests/quarantine-recovery.browser.mjs"],
  ["--job-submissions", "tests/job-submissions.browser.mjs"],
  ["--benchmark-review-http", "tests/review-flow.browser.mjs"],
  ["--benchmark-cold", "tests/benchmark-cold.mjs"],
  ["--workstation-next","tests/workstation-next.browser.mjs"],
  ["--benchmark-jobs", "tests/benchmark-jobs.mjs"],
  ["--continuity", "tests/continuity.browser.mjs"],
  ["--workflow-navigation", "tests/workflow-navigation.browser.mjs"],
  ["--review-flow", "tests/review-flow.browser.mjs"],
  ["--benchmark-review", "tests/benchmark-history.mjs"],
  ["--benchmark-history", "tests/benchmark-history.mjs"],
  ["--restore-safety", "tests/restore-safety.browser.mjs"],
  ["--benchmark-edits", "tests/benchmark-edits.mjs"],
  ["--terminal", "tests/terminal.browser.mjs"],
  ["--integrity", "tests/integrity.browser.mjs"],
  ["--xseg-transfer", "tests/xseg-transfer.browser.mjs"],
  ["--recovery", "tests/media-recovery.browser.mjs"],
  ["--thumbnail-flow", "tests/thumbnail-flow.browser.mjs"],
  ["--browser", "tests/desk-browser.mjs"],
  ["--benchmark-thumbnails", "tests/benchmark-thumbnails.mjs"],
]);
const mode = process.argv[2];
if (mode==="--recovery-bench") {
  const scenario=process.argv[3];
  if (!["frames","roles","delivery","review","draft","desk","analysis","terminal","cancel","fluid","history","retention"].includes(scenario)) throw new Error("Unknown recovery scenario");
  browserCases.set(mode,scenario === "retention" ? "tests/video-guards.browser.mjs" : "tests/bench-recovery-"+scenario+".mjs");
}
// Match Windows long paths before the media transaction checks directory identity.
const tempBase = browserCases.has(mode) && !["--browser","--benchmark-thumbnails"].includes(mode)
  ? await realpath(os.tmpdir()) : os.tmpdir();
const testRoot = await mkdtemp(path.join(tempBase, "dflsn-webui-tests-"));
try {
  const layout = await prepareRepository(testRoot);
  await generateFixture(layout);
  if (browserCases.has(mode)) {
    if (mode==="--benchmark-stability" && process.env.DFL_STABILITY_REFERENCE==="1") {
      const baseline=path.join(sourceRepositoryRoot,".validation","stability-start");
      for (const dir of ["server","shared","python","src"])
        await cp(path.join(baseline,dir),path.join(layout.webuiRoot,dir),{recursive:true});
    }
    if (mode==="--benchmark-jobs" && process.env.DFL_JOBS_REFERENCE==="1") {
      const reference=path.join(sourceRepositoryRoot,".validation","continuity-next-before");
      for (const part of ["server","shared","python","src"])
        await cp(path.join(reference,part),path.join(layout.webuiRoot,part),{recursive:true});
    }
    if (process.argv.includes("--build") || mode==="--recovery-bench" && ["review","draft","desk","analysis","terminal","cancel","fluid","history","retention"].includes(process.argv[3])) {
      const build = spawnSync(process.execPath, ["node_modules/vite/bin/vite.js","build"], {
        cwd:layout.webuiRoot, stdio:"inherit", timeout:120_000,
      });
      if (build.status !== 0) fail("Isolated client build failed",build);
    } else if (mode!=="--recovery-bench") {
      await cp(path.join(sourceWebuiRoot, "dist", "client"),path.join(layout.webuiRoot,"dist","client"),{recursive:true});
      if (mode === "--continuity") {
        for (const part of ["server/index.js", ".build-provenance.json"]) {
          await cp(path.join(sourceWebuiRoot,"dist",part),path.join(layout.webuiRoot,"dist",part));
        }
      }
    }
    if (["--roles-recovery","--benchmark-large-review","--large-review","--stability"].includes(mode) ||
        (mode==="--recovery-bench" && !["terminal","fluid"].includes(process.argv[3]))) {
      const model = "vision_models/face_recognition_sface_2021dec.onnx";
      await cp(path.join(sourceRepositoryRoot,"_internal",model),path.join(layout.internalRoot,model));
      if (mode === "--benchmark-large-review" && process.env.DFL_LARGE_REFERENCE === "1") {
        for (const part of ["server","shared","python"])
          await cp(path.join(sourceRepositoryRoot,".validation","continuity-next-before",part),path.join(layout.webuiRoot,part),{recursive:true});
      }
    }
    if (mode==="--benchmark-quarantine" && process.env.DFL_QUARANTINE_REFERENCE==="1") {
      const reference=path.join(sourceRepositoryRoot,".validation","continuity-next-before");
      for (const part of ["server","shared","python"])
        await cp(path.join(reference,part),path.join(layout.webuiRoot,part),{recursive:true});
    } else if (mode==="--benchmark-cold" && process.env.DFL_COLD_REFERENCE==="1") {
      const reference=path.join(sourceRepositoryRoot,".validation","cold-open-reference-22","webui");
      for (const part of ["server","shared","python","dist/client"])
        await cp(path.join(reference,part),path.join(layout.webuiRoot,part),{recursive:true});
    } else if (["--benchmark-review","--benchmark-review-http"].includes(mode) && process.env.DFL_REVIEW_REFERENCE === "1") {
      const reference = path.join(sourceRepositoryRoot, ".validation", "workflow-review-baseline", "webui");
      for (const part of ["server","shared"])
        await cp(path.join(reference,part),path.join(layout.webuiRoot,part),{recursive:true});
    } else if (["--benchmark-history","--benchmark-edits","--benchmark-thumbnails"].includes(mode) && process.env.DFL_HISTORY_REFERENCE === "1") {
      const reference = path.join(sourceRepositoryRoot, ".validation", "recovery-scale-baseline", "webui");
      for (const part of ["server","shared","python","dist/client"])
        await cp(path.join(reference,part),path.join(layout.webuiRoot,part),{recursive:true});
    } else if (["--benchmark-edits","--benchmark-thumbnails"].includes(mode) && process.env.DFL_BENCH_REFERENCE === "1") {
      const reference = path.join(sourceRepositoryRoot, ".validation", "edits-reference", "webui");
      for (const part of ["server","shared","python","dist/client"])
        await cp(path.join(reference,part),path.join(layout.webuiRoot,part),{recursive:true});
    }
    if (mode === "--practice") {
      const clips="docs/tutorials/me-e2e-20261212/media";
      await cp(path.join(sourceRepositoryRoot,clips),path.join(layout.repositoryRoot,clips),{recursive:true});
    }
    if (["--roles-recovery","--frame-recovery","--delivery-recovery","--long-delivery","--long-retention","--browser","--benchmark-thumbnails","--workstation-next","--practice","--resize-draft","--video-guards","--stability","--recovery-bench"].includes(mode))
      await createJunction(path.join(toolsRoot,"_internal","ffmpeg"),path.join(layout.internalRoot,"ffmpeg"));
    const flags = mode === "--long-retention" || mode === "--recovery-bench" || mode === "--benchmark-stability" || mode === "--benchmark-large-review" && process.env.DFL_LARGE_GC_CHECK === "1"
      ? ["--expose-gc"] : [];
    const result = spawnSync(process.execPath, [...flags,browserCases.get(mode)], {
      cwd: layout.webuiRoot, stdio:"inherit", timeout:mode === "--benchmark-thumbnails" ? undefined : ["--recovery-bench","--long-delivery","--long-retention"].includes(mode) ? 5_100_000 : mode.startsWith("--benchmark-") || mode.endsWith("-recovery") ? 600_000 : 180_000,
      env:{ ...process.env, DFLSN_ISOLATED_TEST_ROOT:testRoot, DFL_E2E_MUTATING:"0",
        DFL_RETENTION_BENCH:mode==="--recovery-bench" && process.argv[3]==="retention" ? "1" : "0",
        DFL_STABILITY_DESK_BUILD:process.argv.includes("--build") ? "1" : "0",
        DFL_REVIEW_HTTP:mode === "--benchmark-review-http" ? "1" : "0",
        DFL_REVIEW_BENCHMARK: mode === "--benchmark-review" ? "1" : "0",
        DFL_CONTINUITY_EVIDENCE: process.env.DFL_CONTINUITY_EVIDENCE ?? path.join(sourceRepositoryRoot, ".validation", "browser", "continuity"),
        DFL_INTEGRITY_EVIDENCE: path.join(sourceRepositoryRoot, ".validation", "browser", "integrity"),
        DFL_TERMINAL_EVIDENCE: path.join(sourceRepositoryRoot, ".validation", "browser", "terminal"),
        DFL_GUIDE: process.argv.includes("--no-guide")
          ? path.join(sourceRepositoryRoot, ".validation", "browser", "workstation")
          : path.join(sourceRepositoryRoot, "docs", "images", "workstation") },
    });
    if (result.status !== 0) fail("Isolated browser tests failed", result);
  } else {
    const tests = process.argv[2] === "--benchmark-desk" ? [path.join("tests","benchmark-desk.mjs")]
      : process.argv[2] === "--benchmark-workspace"
      ? [path.join("tests", "benchmark-workspace.mjs")]
      : [...await listUnitTests(layout.webuiRoot), path.join("src", "domain", "tae-training.test.js")];
    const filter = process.argv[2] === "--only" && process.argv.slice(3);
    if ((!filter && process.argv[2] !== "--benchmark-workspace" && process.argv[2] !== "--benchmark-desk") || filter?.some(name=>["delivery-center","video-role-delivery"].includes(name))) {
      await createJunction(path.join(sourceRepositoryRoot, "_internal", "ffmpeg"), path.join(layout.internalRoot, "ffmpeg"));
    }
    const selected = filter ? tests.filter(test => filter.includes(path.basename(test, ".test.mjs"))) : tests;
    if (!selected.length || (filter && filter.length !== selected.length)) throw new Error("Unknown isolated test selection");
    const result = spawnSync(process.execPath, [
      "--test",
      "--test-concurrency=1",
      ...selected,
    ], {
      cwd: layout.webuiRoot,
      stdio: "inherit",
      env: {
        ...process.env,
        DFLSN_TEST_PYTHON: layout.pythonExecutable,
        DFLSN_ISOLATED_TEST_ROOT: testRoot,
      },
    });
    if (result.error) throw result.error;
    process.exitCode = result.status ?? 1;
  }
} finally {
  await rm(testRoot, { recursive: true, force: true, maxRetries: 3, retryDelay: 200 });
}
