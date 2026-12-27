import { randomUUID } from "node:crypto";

// Active jobs stay live. A settled job only needs to be sent once per viewer.
// Removing anything invalidates all cursors, including after a partial archive.
export class JobHistory extends Map {
  #epoch = randomUUID();
  #serial = 0;
  #changes = new Map();
  #floor = 0;
  #live = new Map();
  #ordered;
  // createdAt and id never change in place. Keep references to the same
  // mutable job objects, invalidating order only on a membership change.
  ordered() {
    return this.#ordered ??= Object.freeze([...this.values()].sort((a,b) =>
      b.createdAt.localeCompare(a.createdAt) || b.id.localeCompare(a.id)));
  }
  live() { return this.#live.values(); }

  set(id, job) {
    this.#ordered = undefined;
    super.set(id, job);
    this.touch(job);
    return this;
  }
  touch(job) {
    if (this.get(job.id) !== job) return;
    if (job.historyOnly) this.#live.delete(job.id);
    else this.#live.set(job.id,job);
    this.#changes.delete(job.id);
    this.#changes.set(job.id, ++this.#serial);
    if (this.#changes.size > 4096) {
      const oldest = this.#changes.keys().next().value;
      this.#floor = this.#changes.get(oldest);
      this.#changes.delete(oldest);
    }
  }
  delete(id) {
    if (!super.delete(id)) return false;
    this.#ordered = undefined;
    this.#epoch = randomUUID();
    this.#live.delete(id);
    this.#changes.delete(id);
    return true;
  }
  clear() {
    this.#ordered = undefined;
    super.clear();
    this.#epoch = randomUUID();
    this.#live.clear();
    this.#changes.clear();
  }
  snapshot(cursor, instanceId, project, full) {
    const prefix = instanceId + "." + this.#epoch + ".";
    const n = typeof cursor === "string" && cursor.startsWith(prefix)
      ? Number(cursor.slice(prefix.length)) : NaN;
    const retained = Number.isSafeInteger(n) && n >= this.#floor && n <= this.#serial && cursor === prefix+n;
    const jobs = [];
    if (retained) {
      for (const job of this.live()) jobs.push(project(job));
      if (n !== this.#serial) for (const [id,version] of this.#changes) {
        if (version > n && !this.#live.has(id)) jobs.push(project(this.get(id)));
      }
    }
    return {jobs:retained ? jobs : full(), total:this.size, version:prefix + this.#serial, retained};
  }
}
