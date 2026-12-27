import { WebSocket } from "ws";

// Only the persisted job stream has sequence numbers. Input acknowledgements
// must survive even when a larger sequence was already drawn by the terminal.
export async function attachTerminal(manager, socket, jobId, url) {
  let cursor = Math.max(Number.parseInt(url.searchParams.get("after"), 10) || 0, 0);
  const send = value => {
    if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(value));
  };
  const stream = event => {
    if (event?.jobId !== jobId || !Number.isSafeInteger(event.sequence) || event.sequence <= cursor) return;
    send(event);
    cursor = event.sequence;
  };
  let queued = [];
  let ready = false;
  const listener = event => {
    if (event.jobId !== jobId) return;
    if (!queued) return stream(event);
    // A stalled disk reader must not turn into an unbounded socket queue.
    if (queued.length >= 4096) return socket.close(1013, "Replay busy");
    queued.push(event);
  };
  manager.on("event", listener);
  socket.once("close", () => manager.off("event", listener));
  socket.on("error", () => socket.terminate());
  socket.on("message", async raw => {
    let requestId;
    try {
      const message = JSON.parse(raw.toString("utf8"));
      if (message.type === "terminal.input") {
        requestId = message.requestId;
        if (!ready) throw Object.assign(new Error("终端正在恢复连接，请核对最新问题后再发送"), { code:"TERMINAL_SYNCING" });
        const result = await manager.sendInput(jobId, message.input, message);
        send({ jobId, type: "terminal.receipt", requestId, payload: { status: "accepted", promptId: message.promptId, sequence: result.sequence } });
      } else if (message.type === "terminal.resize") {
        manager.resize(jobId, message.cols, message.rows);
      } else if (message.type === "job.control") {
        await manager.control(jobId, message.operation);
      } else throw new Error("不支持的 WebSocket 消息");
    } catch (error) {
      send({ jobId, type: "protocol.error", requestId, payload: {
        code: error.code, message: error instanceof Error ? error.message : String(error),
      } });
    }
  });
  try {
    send({ type: "snapshot", payload: manager.get(jobId) });
    const history = await manager.eventsAfter(jobId, cursor);
    // The listener may have captured events also present on disk. Merge once
    // at the handoff, then forward live events synchronously.
    for (const event of [...history, ...queued].sort((a,b) => a.sequence - b.sequence)) stream(event);
    queued = null;
    // A prompt may have changed while the log was being read.
    send({ type: "terminal.ready", payload: manager.get(jobId) });
    ready = true;
  } catch {
    socket.close(1011, "History unavailable");
  }
}
