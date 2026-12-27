import pty from "node-pty";

export class PtyProcessRunner {
  constructor({ executable, args, cwd, env, cols = 120, rows = 30 }) {
    this.closed = false;
    this.process = pty.spawn(executable, args, {
      name: "xterm-256color",
      cols,
      rows,
      cwd,
      env,
      useConpty: true,
      // node-pty 1.1 bundles ConPTY. Its handle-based close avoids spawning
      // a console-enumeration process after the console is already gone.
      useConptyDll: process.platform === "win32",
    });
    this.pid = this.process.pid;
  }

  onData(listener) {
    return this.process.onData(listener);
  }

  onExit(listener) {
    return this.process.onExit(event => {
      this.closed = true;
      listener(event);
    });
  }

  write(value) {
    this.process.write(value);
  }

  resize(cols, rows) {
    this.process.resize(cols, rows);
  }

  kill() {
    if (this.closed) return;
    // Only an exit event closes this handle. Callers must be able to report
    // a failed send and explicitly retry on this same handle.
    return this.process.kill();
  }

  dispose() {
    // A requested kill closes the console but the ConPTY pipe worker can
    // still hold the event loop open. Release it on the actual exit event.
    if (this.disposed) return;
    this.disposed = true;
    this.closed = true;
    const agent = this.process._agent;
    if (agent) {
      try { agent._inSocket?.destroy(); } catch {}
      try { agent._outSocket?.destroy(); } catch {}
      try { agent._conoutSocketWorker?.dispose(); } catch {}
      try { this.process._close?.(); } catch {}
      return;
    }
    try { this.process.kill(); } catch {}
  }
}

export function createPtyRunner(options) {
  return new PtyProcessRunner(options);
}
