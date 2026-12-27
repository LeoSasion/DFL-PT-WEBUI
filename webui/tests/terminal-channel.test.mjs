import test from "node:test";
import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { attachTerminal } from "../server/terminal-channel.mjs";
import { OutputParser } from "../server/output-parser.mjs";
import { createAnswerStore, inputChannel, terminalKey } from "../src/runtime/terminal-input.js";
import { createTerminalEventStore } from "../src/runtime/terminal-event-store.js";
import { canType, canTerminate } from "../shared/terminal-prompts.mjs";

const event = sequence => ({ jobId:"demo", sequence, type:"terminal.output", payload:{data:String(sequence)} });

test("ordinary drafts stay in their project, job and question, with bounded eviction and explicit receipt recovery", async () => {
  const store = createAnswerStore(2);
  const job = {id:"demo",state:"waiting_input",latestPrompt:"[5]",promptInfo:{id:1,kind:"number"}};
  const key = terminalKey("project",job), other = terminalKey("other",job);
  store.edit(key,job,"42");
  assert.equal(store.read(other),undefined);
  store.edit(other,job,"24");
  assert.equal(store.read(key).draft,"42");
  const failed = Promise.withResolvers();
  const submission = store.submit(key,job,()=>failed.promise);
  await store.submit(key,job,()=>assert.fail("duplicate send"));
  failed.reject(Object.assign(new Error("timeout"),{requestId:"lost"}));
  await assert.rejects(submission,/timeout/);
  store.edit(terminalKey("project",{id:"new"}),job,"x");
  assert.equal(store.read(other),undefined);
  assert.equal(store.read(key).draft,"42");
  store.reconcile(key,{...job,lastInputId:"different"});
  assert.ok(store.blocked(key));
  store.reconcile(key,{...job,lastInputId:"lost"});
  assert.equal(store.read(key),undefined);
  store.edit(key,job,"old");
  store.reconcile(key,{...job,promptInfo:{...job.promptInfo,id:2}});
  assert.ok(store.read(key).changed);
  assert.equal(store.read(key).draft,undefined);
});

test("confirmation choices are never cached, even during unknown delivery", async () => {
  const store = createAnswerStore();
  const job = {id:"demo",state:"waiting_input",promptInfo:{kind:"confirm",id:7,action:"pack_delete"}};
  const key = terminalKey("project",job);
  store.edit(key,job,"y");
  assert.equal(store.read(key),undefined);
  await assert.rejects(store.submit(key,job,async () => {
    throw Object.assign(new Error("timeout"),{requestId:"one",answer:true});
  }));
  assert.equal(store.read(key).draft,"");
  assert.equal(store.read(key).answer,undefined);
  await store.submit(key,job,()=>assert.fail("must review first"));
  store.reviewed(key);
  assert.equal(store.read(key),undefined);
});

test("a raw key receipt cannot discard an unsent answer or evict an unresolved hold", () => {
  const store = createAnswerStore(1);
  const job = {id:"first",state:"waiting_input",promptInfo:{kind:"number",id:7}};
  const key = terminalKey("project",job);
  store.edit(key,job,"answer");
  store.rawUnknown(key,"raw");
  store.reconcile(key,{...job,lastInputId:"raw"});
  assert.equal(store.read(key).draft,"answer");
  assert.equal(store.blocked(key),false);
  store.rawUnknown(key,"unconfirmed");
  store.edit("next",job,"new draft");
  assert.equal(store.read(key).draft,undefined);
  assert.equal(store.blocked(key),true);
  assert.equal(store.read("next").draft,"new draft");
});

test("pending replay merges duplicates and catches live events before opening the stream", async () => {
  const manager = new EventEmitter(), socket = new EventEmitter(), frames = [];
  const read = Promise.withResolvers();
  manager.get = () => ({id:"demo",sequence:42});
  manager.eventsAfter = async (id,after) => { assert.equal(after,40); return read.promise; };
  socket.readyState = 1;
  socket.send = raw => frames.push(JSON.parse(raw));
  const listening = attachTerminal(manager,socket,"demo",new URL("http://127.0.0.1/ws?after=40"));
  manager.emit("event", event(43));
  manager.emit("event", {...event(44),jobId:"other"});
  assert.deepEqual(frames.map(frame=>frame.type),["snapshot"]);
  socket.emit("message",JSON.stringify({type:"terminal.input",requestId:"early",input:"\r"}));
  assert.equal(frames.pop().payload.code,"TERMINAL_SYNCING");
  manager.get = () => ({id:"demo",sequence:43,promptInfo:{id:43}});
  read.resolve([event(41),event(42),event(43),{...event(500),jobId:"other"},event(44.5)]);
  await listening;
  const ready = frames.pop();
  assert.equal(ready.type,"terminal.ready");
  assert.equal(ready.payload.promptInfo.id,43);
  manager.emit("event",event(44));
  assert.deepEqual(frames.slice(1).map(frame=>frame.sequence),[41,42,43,44]);
  socket.emit("close");
  assert.equal(manager.listenerCount("event"),0);
});

test("rejection, acknowledgement and unknown delivery are independent of the log and never replayed", async () => {
  const manager = new EventEmitter(), socket = new EventEmitter();
  let writes=0;
  manager.get = () => ({id:"demo",sequence:40});
  manager.eventsAfter = async () => [];
  manager.sendInput = async (id,text) => {
    writes++;
    if (text==="reject") throw new Error("rejected");
    return { sequence:41 };
  };
  const channel = inputChannel({send:raw=>socket.emit("message",raw)},globalThis);
  socket.readyState=1;
  socket.send=raw=>{
    const frame=JSON.parse(raw);
    if (frame.type!=="snapshot") {
      assert.equal(frame.sequence,undefined);
      channel.receive(frame);
    }
  };
  await attachTerminal(manager,socket,"demo",new URL("http://127.0.0.1/ws"));
  await assert.rejects(channel.send("reject"),/rejected/);
  await assert.rejects(channel.send("reject"),/rejected/);
  assert.ok(await channel.send("ok"));
  await assert.rejects(channel.send("x".repeat(8193)),/长度/);
  socket.send=()=>{};
  const pending=channel.send("once");
  channel.close();
  await assert.rejects(pending,/结果未知/);
  assert.equal(writes,4);
  socket.emit("close");
});

test("a delayed missing line triggers a sorted redraw once, duplicate replay never remounts", () => {
  const store=createTerminalEventStore({schedule:()=>()=>{}});
  store.append("demo",[event(43)]);
  const before=store.getSnapshot("demo");
  store.append("demo",[event(41),event(42),event(43)]);
  const after=store.getSnapshot("demo");
  assert.deepEqual(after.events.map(e=>e.sequence),[41,42,43]);
  assert.equal(after.revision,before.revision+1);
  store.append("demo",[event(42)]);
  assert.equal(store.getSnapshot("demo"),after);
});

test("split challenges, ANSI and repeated prompts keep their type; prose never grants consent", () => {
  const parser=new OutputParser();
  assert.deepEqual(parser.push("\x1b[32m[DFL_CON"),[]);
  const marker=parser.push("FIRM:xseg_remove_mask:1234\r\nabcd]\x1b[0m\r\n");
  assert.equal(marker[0].payload.kind,"confirm");
  assert.equal(marker[0].payload.token,"1234abcd");
  assert.equal(parser.push("[DFL_CONFIRM:xseg_remove_mask:1234abcd]\r\n").length,0);
  parser.answered();
  for(const [question,kind] of [["[y] \r\n删除原始文件？ ( y/n ) : ","boolean"],["[5] : ","number"],["按回车继续。 : ","pause"],["[5] : ","number"]]){
    assert.equal(parser.push(question)[0].payload.kind,kind);
    parser.answered();
  }
  assert.equal(parser.push("[DFL_CANCELLED]")[0].type,"terminal.cancelled");
});

test("training and starting tasks are never given a raw input or generic stop", () => {
  for (const job of [{commandId:"train.me",state:"running"},{commandId:"train.tae",state:"running"},
    {state:"starting"},{state:"running",exitUnconfirmed:true},{state:"stopping"},{state:"failed"}]){
    assert.equal(canType(job),false);
    assert.equal(canTerminate(job),false);
  }
  assert.equal(canType({state:"running",inputAllowed:false}),false);
  assert.equal(canType({state:"waiting_input"}),true);
});
