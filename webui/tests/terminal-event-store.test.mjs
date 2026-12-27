import assert from "node:assert/strict";
import test from "node:test";
import { createTerminalEventStore } from "../src/runtime/terminal-event-store.js";

const event = (sequence, jobId = "a") => ({ jobId, sequence, type: "terminal.output", payload: { data: String(sequence) } });
function fixture() {
  const scheduled = new Set();
  const store = createTerminalEventStore({ schedule: callback => { scheduled.add(callback); return () => scheduled.delete(callback); } });
  return { store, flush() { for (const callback of [...scheduled]) { scheduled.delete(callback); callback(); } }, scheduled };
}
test("bursts publish once to the selected terminal, preserve sequence order and deduplicate replay", () => {
  const { store, flush, scheduled } = fixture(); let updates = 0; let other = 0;
  const unsubscribe = store.subscribe("a", () => updates++); store.subscribe("b", () => other++);
  for (let sequence = 1; sequence <= 100; sequence++) store.append("a", [event(sequence)]);
  store.append("a", [event(10), event(43), event(42)]);
  assert.equal(scheduled.size, 1); assert.equal(updates, 0);
  flush(); assert.equal(updates, 1); assert.equal(other, 0);
  const value = store.getSnapshot("a"); assert.equal(value.sequence, 100); assert.equal(value.events.length, 100);
  assert.equal(store.getSnapshot("a"), value, "unchanged snapshots keep their React identity");
  unsubscribe(); store.append("a", [event(101)]); flush(); assert.equal(updates, 1);
});
test("bounded buffers keep the newest events even through a large out-of-order replay", () => {
  const { store, flush } = fixture();
  for (let sequence = 1; sequence <= 6000; sequence++) store.append("a", [event(sequence)]);
  for (let sequence = 4000; sequence >= 1; sequence--) store.append("a", [event(sequence)]);
  flush(); const value = store.getSnapshot("a");
  assert.equal(value.events.length, 1400); assert.equal(value.events[0].sequence, 4601); assert.equal(value.sequence, 6000);
});
test("scope reset cancels pending notifications and job pruning removes stale terminal history", () => {
  const { store, flush, scheduled } = fixture(); let updates = 0;
  store.subscribe("a", () => updates++); store.append("a", [event(1)]);
  store.reset(); assert.equal(scheduled.size, 0); flush(); assert.equal(updates, 1);
  assert.equal(store.getSnapshot("a").events.length, 0);
  store.append("a", [event(2)]); store.append("b", [event(3, "b")]); flush();
  store.prune(new Set(["b"])); assert.equal(store.getSnapshot("a").events.length, 0); assert.equal(store.getSnapshot("b").sequence, 3);
});

test("session cache evicts pending and flushed logs together with the reconnect cursor", () => {
  const { store, flush } = fixture();
  for (let i = 0; i < 8; i++) store.append(String(i), [event(i+1, String(i))]);
  assert.equal(store.cursor("0"), 1, "revisiting a cached tab refreshes its recency");
  store.append("8", [event(9, "8")]);
  flush();
  assert.equal(store.getSnapshot("0").sequence, 1);
  assert.equal(store.cursor("1"), 0);
  assert.deepEqual(store.getSnapshot("1").events, []);
  store.append("1", [event(2, "1")]);
  flush();
  assert.equal(store.cursor("1"), 2);
  assert.equal(store.cursor("2"), 0);
  store.reset();
  assert.equal(store.cursor("1"), 0);
});

test("invalid output, status, controls and warnings never masquerade as terminal data", () => {
  const { store, flush } = fixture();
  const malformed = [
    {type:"terminal.output"}, {type:"terminal.output",payload:{data:42}},
    {type:"job.warning",payload:null}, {type:"job.control",payload:{}},
    {type:"job.finished",payload:{state:"running"}}, {type:"job.finished"}
  ].map((row,i) => ({jobId:"a", sequence:i+2, ...row}));
  store.append("a", [event(1), null, event(-1), event(1.25), event(9,"other"), ...malformed, event(8)]);
  flush();
  const snapshot = store.getSnapshot("a");
  assert.equal(snapshot.sequence, 8);
  assert.deepEqual(snapshot.events.map(e=>e.type), ["terminal.output", ...malformed.map(()=>"terminal.incomplete"), "terminal.output"]);
  assert.equal(snapshot.events.at(-1).payload.data, "8");
});

test("an old duplicate followed by a fresh line can append without resetting the renderer", () => {
  const {store} = fixture();
  const first=event(1);
  store.append("a",[first]);
  const before=store.getSnapshot("a");
  store.append("a",[first,event(2)]);
  const after=store.getSnapshot("a");
  assert.equal(after.revision,before.revision);
  assert.deepEqual(after.events.map(e=>e.sequence),[1,2]);
});


test("large live chunks stay bounded without losing the newest sequence, duplicate and out-of-order replay", () => {
  const {store,flush,scheduled} = fixture();
  const data = "a".repeat(65536);
  const chunk = sequence => ({...event(sequence),payload:{data}});
  for (let i=1;i<=200;i++) if (i!==190) store.append("a",[chunk(i)]);
  assert.equal(scheduled.size,1);
  flush();
  const first=store.getSnapshot("a");
  assert.equal(first.events.length,64);
  assert.equal(first.events[0].sequence,136);
  assert.equal(store.cursor("a"),200);
  store.append("a",[chunk(200),chunk(190),chunk(5)]);
  const replay=store.getSnapshot("a");
  assert.equal(replay.events.length,64);
  assert.equal(replay.events[0].sequence,137);
  assert.equal(replay.events.at(-1).sequence,200);
  assert.equal(replay.revision,first.revision+1);
  store.append("a",[chunk(201)]);
  assert.equal(store.getSnapshot("a").events[0].sequence,138);
  assert.equal(store.cursor("a"),201);
});
