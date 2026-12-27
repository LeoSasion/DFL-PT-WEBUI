import assert from "node:assert/strict";
import test from "node:test";

import {
  findAdjacentTerminalJobId,
  recoveryBatchIds,
  isTerminalSession,
  selectTerminalTabs,
} from "../src/domain/terminal-sessions.js";

const jobs = Array.from({ length: 14 }, (_, index) => ({
  id: `job-${index + 1}`,
  state: index === 12 ? "running" : "succeeded",
}));

test("terminal tab selection caps history but always keeps active and selected sessions", () => {
  const visible = selectTerminalTabs(jobs, new Set(), {
    limit: 5,
    selectedJobId: "job-12",
  });
  assert.deepEqual(visible.map((job) => job.id), [
    "job-1",
    "job-2",
    "job-3",
    "job-4",
    "job-5",
    "job-12",
    "job-13",
  ]);
});

test("hidden terminal sessions stay out of the rendered tab list", () => {
  const visible = selectTerminalTabs(jobs, new Set(["job-1", "job-2"]), { showAll: true });
  assert.equal(visible.some((job) => ["job-1", "job-2"].includes(job.id)), false);
  assert.equal(visible.length, 12);
});

test("closing a selected tab chooses the adjacent available session", () => {
  assert.equal(findAdjacentTerminalJobId(jobs, new Set(["job-2"]), "job-1"), "job-3");
  assert.equal(findAdjacentTerminalJobId(jobs, new Set(["job-13", "job-14"]), "job-14"), "job-12");
});

test("only completed session states are dismissible", () => {
  assert.equal(isTerminalSession({ state: "failed" }), true);
  assert.equal(isTerminalSession({ state: "cancelled" }), true);
  assert.equal(isTerminalSession({ state: "running" }), false);
  assert.equal(isTerminalSession({ state: "stopping" }), false);
  assert.equal(isTerminalSession({ state: "orphaned", exitUnconfirmed: true }), false);
});

test("stale hidden tab preferences and history limits cannot hide resource holders", () => {
  const blocked = { id: "unknown", state: "orphaned", exitUnconfirmed: true };
  const hidden = new Set(["unknown", "job-13"]);
  assert.deepEqual(selectTerminalTabs([...jobs, blocked], hidden, { limit: 1 }).map(item => item.id),
    ["job-1", "job-13", "unknown"]);
});


test("recovery IDs survive ANSI and PTY splits but not missing or damaged records", () => {
  const id = "faceset-" + "a".repeat(32);
  const out = (sequence, data) => ({type:"terminal.output", sequence, payload:{data}});
  const first = out(1, "\x1b[32m"+id.slice(0,16)+"\r\n");
  const rest = id.slice(16)+"\x1b[0m";
  assert.deepEqual(recoveryBatchIds([first,out(2,rest),out(3,id)]),[id]);
  assert.deepEqual(recoveryBatchIds([first,out(3,rest)]),[]);
  assert.deepEqual(recoveryBatchIds([first,{type:"terminal.incomplete",sequence:2},out(3,rest)]),[]);
});
