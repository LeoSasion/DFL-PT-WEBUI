import path from "node:path";
import { runHelperProcess } from "../server/helper-process.mjs";
import { PATHS } from "../server/paths.mjs";

// Windows may reuse a parent PID while children of its previous owner still
// exist. The real terminator must refuse that tree. Let an idle test fixture
// exit on its own before it reports ready, without signalling any process.
const conflict = "fixture: older child of a reused PID";
export const checkFixtureTree = `
import os, sys
if os.name == "nt":
    from runpy import run_path
    probe = run_path(${JSON.stringify(path.join(PATHS.webuiRoot, "python", "job_process_evidence.py"))})
    root = os.getppid() if os.getppid() != ${process.pid} else os.getpid()
    rows = probe["windows_tree"]([root])
    created = {r["pid"]: int(r["created"]) for r in rows}
    if root not in created or os.getpid() not in created:
        raise RuntimeError("Missing test process identity")
    if any(r["parent"] in created and int(r["created"]) < created[r["parent"]] for r in rows):
        print("${conflict}", file=sys.stderr, flush=True)
        sys.exit(75)
`;

export async function runStopFixture(...args) {
  for (let attempt = 1; attempt <= 5; attempt++) {
    // Never retry an actual stop, timeout, stream failure, or unknown identity.
    const result = await runHelperProcess(...args);
    if (result.code !== 75 || result.stdout || result.stderr.trim() !== conflict) return result;
    console.info(conflict, "before readiness, attempt", attempt);
  }
  throw new Error("Could not allocate a Windows test process tree with unambiguous ancestry");
}
