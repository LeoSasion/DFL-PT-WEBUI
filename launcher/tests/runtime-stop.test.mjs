import assert from "node:assert/strict";
import { test } from "node:test";
import { stopIfIdle } from "../../webui/server/runtime-stop.mjs";

function fixture() {
  return {
    assertNoWorkspaceMutation() { if (this.workspaceMutation || this.projectRestartPending || this.isStopping) throw new Error("busy"); },
    pendingWrites: 0, workflow: {}, activeJobs: () => [],
    jobManager: { locks: new Map(), unresolved: new Set(), pathReservations: new Map(), jobs: new Map() },
    operationManager: { running: 0, queue: [], persistChains: new Map(), list: () => [] },
    imageServiceManager: { activeTasks: () => [] }, restorationManager: { activeTasks: () => [] },
    stop() { this.isStopping = true; },
  };
}

test("refuse every running, unconfirmed, reserved, writing or unknown state", async () => {
  for (const mutate of [
    s => s.activeJobs = () => [{ state: "running", runtimeIndependent: true }],
    s => s.jobManager.jobs.set("job", { state: "orphaned", exitUnconfirmed: true }),
    s => s.jobManager.jobs.set("job", { state: "unknown" }),
    s => s.jobManager.unresolved.add("orphan"),
    s => s.jobManager.locks.set("model", "owner"),
    s => s.jobManager.pathReservations.set("owner", ["frames"]),
    s => s.pendingWrites++, s => s.workspaceMutation = "restore", s => s.projectRestartPending = true,
    s => s.workflow.active = "launching", s => s.operationManager.queue.push("queued"),
    s => s.operationManager.persistChains.set("job", {}), s => s.operationManager.running++,
    s => s.operationManager.list = () => [{ status: "cancelling" }],
    s => s.imageServiceManager.activeTasks = () => [{}],
    s => s.restorationManager.activeTasks = () => [{}],
    s => s.imageServiceInitializationError = new Error(), s => delete s.jobManager.locks,
    s => s.operationManager.list = () => { throw new Error("missing"); },
  ]) {
    const server = fixture();
    mutate(server);
    await assert.rejects(stopIfIdle(server), String(mutate));
    assert.ok(!server.isStopping);
  }
});

test("idle stop seals writes synchronously before yielding", async () => {
  const server = fixture();
  const result = stopIfIdle(server);
  assert.equal(server.isStopping, true);
  await assert.rejects(stopIfIdle(server));
  await result;
});
