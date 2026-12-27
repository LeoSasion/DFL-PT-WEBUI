import { terminalJobStates, terminalOperationStates } from "../shared/task-states.mjs";

// Only the supervisor owns this IPC channel. No HTTP route accepts shutdown.
export const MANAGED_STOP_EXIT = 76;

export function assertStopIdle(server) {
  server.assertNoWorkspaceMutation();
  const jobs = server.jobManager;
  if (server.activeJobs().length || jobs.locks.size || jobs.unresolved.size || jobs.pathReservations.size
      || [...jobs.jobs.values()].some(job => !terminalJobStates.has(job.state) || job.exitUnconfirmed))
    throw new Error("任务正在运行、等待输入或尚未确认退出。请在 WebUI 中保存并安全停止任务后再试。");
  const operations = server.operationManager;
  if (server.imageServiceInitializationError || server.pendingWrites !== 0
      || server.workflow.active || operations.running !== 0 || operations.queue.length
      || operations.persistChains.size || operations.list().some(op => !terminalOperationStates.has(op.status))
      || server.imageServiceManager.activeTasks().length || server.restorationManager.activeTasks().length)
    throw new Error("后台操作、写入或任务状态尚未确认。请检查 WebUI 并等待完成后再试。");
}

export async function stopIfIdle(server) {
  // No await between the last check and RuntimeServer.stop setting isStopping.
  // The HTTP gate covers requests still reading bodies or awaiting validation.
  assertStopIdle(server);
  await server.stop();
}

export function installStopHandler(server) {
  const shutdown = async (request) => {
    try {
      if (request && (request.instanceId !== server.instanceId || !(request.deadline >= Date.now())))
        throw new Error("运行实例已变化或请求已过期，请重新检查。");
      await stopIfIdle(server);
      process.exit(request ? MANAGED_STOP_EXIT : 0);
    } catch (error) {
      const reason = error instanceof TypeError ? "任务状态无法确认，请检查运行环境。" : error.message;
      if (request && process.connected) process.send({ type: "stop-refused", reason });
      console.error("[runtime] 未能安全停止", reason);
    }
  };
  if (process.send) process.on("message", request => {
    if (request?.type === "stop-if-idle") void shutdown(request);
  });
  for (const signal of ["SIGINT", "SIGTERM"]) process.on(signal, () => void shutdown(null));
}
