// Browser-tab memory only. Keep a single question per job. Delivery holds
// contain request IDs, never a confirmation answer or raw terminal keys.
export function terminalKey(projectId, job) {
  return JSON.stringify([projectId, job?.id]);
}

export function questionKey(job) {
  return JSON.stringify([job.promptInfo?.id, job.promptInfo?.kind, job.latestPrompt]);
}

export function createAnswerStore(limit = 32) {
  const entries = new Map(), listeners = new Set();
  function put(key, value) {
    entries.delete(key);
    if (value) entries.set(key, value);
    // Bound text even when every older draft is awaiting a receipt. Never
    // silently lift a delivery hold to make space for a new answer.
    if (entries.size > limit && value) {
      const drafts = [...entries].filter(([,entry]) => entry.draft || entry.changed);
      if (drafts.length > limit) {
        const [id, victim] = drafts.find(([id,entry]) => id !== key && !entry.pending && !entry.requestId)
          ?? drafts[0];
        if (victim.pending || victim.requestId)
          entries.set(id, { pending:victim.pending, requestId:victim.requestId });
        else entries.delete(id);
      }
    }
    for (const notify of listeners) notify();
  }
  return {
    subscribe(fn) { listeners.add(fn); return () => listeners.delete(fn); },
    read: key => entries.get(key),
    blocked(key) {
      const row = entries.get(key);
      return Boolean(row?.pending || row?.requestId);
    },
    edit(key, job, draft) {
      if (job.promptInfo?.kind === "confirm" || this.blocked(key)) return;
      put(key, draft ? { question: questionKey(job), draft } : null);
    },
    reconcile(key, job) {
      const row = entries.get(key);
      if (!row || row.pending) return;
      if (row.requestId && row.requestId === job.lastInputId) {
        // A direct xterm key is independent of the text in the answer box.
        if (row.raw && row.draft && row.question === questionKey(job)) return this.reviewed(key);
        return put(key, null);
      }
      if (row.draft && (row.question !== questionKey(job) || job.promptInfo?.kind === "confirm"
          || !["running","waiting_input"].includes(job.state))) {
        put(key, { changed:true, requestId:row.requestId });
      }
    },
    reviewed(key) {
      const row = entries.get(key);
      if (row?.requestId) put(key, row.draft ? { question:row.question, draft:row.draft } : null);
    },
    async submit(key, job, send) {
      if (this.blocked(key)) return;
      const row = entries.get(key);
      const question = questionKey(job);
      const draft = job.promptInfo?.kind !== "confirm" && row?.question === question ? row.draft : "";
      const pending = Symbol();
      put(key, { question, draft, pending });
      try {
        await send();
        if (entries.get(key)?.pending === pending) put(key, null);
      } catch (error) {
        const current = entries.get(key);
        if (current?.pending === pending)
          put(key, current.draft || error.requestId ? { question, draft:current.draft, requestId:error.requestId } : null);
        throw error;
      }
    },
    rawUnknown(key, requestId) {
      if (requestId) put(key, { ...entries.get(key), pending:false, requestId, raw:true });
    },
  };
}

export const terminalAnswers = createAnswerStore();

// A socket owns its own receipts. Never replay keys on another connection.
export function inputChannel(socket, timer = window) {
  const pending = new Map();
  function settle(id, error) {
    const write = pending.get(id);
    if (!write) return false;
    timer.clearTimeout(write.timer);
    pending.delete(id);
    if (error) write.reject(error);
    else write.resolve(id);
    return true;
  }
  function unknown(id) {
    settle(id, Object.assign(new Error("输入结果未知，请检查终端后再决定是否重试"), { requestId: id }));
  }
  return {
    send(input, options = {}) {
      if ((typeof input !== "string" || !input.length || input.length > 8192) && typeof options.answer !== "boolean")
        return Promise.reject(new Error("终端输入长度不合法"));
      const requestId = crypto.randomUUID();
      return new Promise((resolve, reject) => {
        pending.set(requestId, { resolve, reject, timer: timer.setTimeout(() => unknown(requestId), 8000) });
        try {
          socket.send(JSON.stringify({ type: "terminal.input", requestId, input,
            promptId: options.promptId, answer: options.answer }));
        } catch { unknown(requestId); }
      });
    },
    receive(message) {
      if (message.type === "terminal.receipt") {
        if (message.payload?.status === "accepted") settle(message.requestId);
        return true;
      }
      if (message.type === "protocol.error") {
        const error = new Error(message.payload?.message || "终端输入被拒绝");
        if (!settle(message.requestId, error)) throw error;
        return true;
      }
      return false;
    },
    close() { for (const id of pending.keys()) unknown(id); },
  };
}
