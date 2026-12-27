import { createHash, randomUUID } from "node:crypto";
import { lstatSync, readFileSync } from "node:fs";
import { createServer } from "node:http";
import path from "node:path";
import { parseProjectRegistry, projectDirectories, projectSubdirectories } from "../shared/project-identity.mjs";
import { writeJsonFileAtomic } from "../server/atomic-json.mjs";

// Do not import paths.mjs or initialize a project, job queue or terminal here.
const registryPath = root => path.join(root, "webui/.runtime/projects.json");
const digest = text => createHash("sha256").update(text).digest("hex");
const escape = text => String(text).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");

function inspectDirectory(root, id, requireComplete = false) {
  const parent = path.join(root, "workspaces");
  const base = id === "default" ? path.join(root, "workspace") : path.join(parent, id);
  const stamp = [];
  for (const dir of [...(id === "default" ? [] : [parent]), base,
    ...[...projectDirectories, ...projectSubdirectories].map(name => path.join(base, name))]) {
    const info = lstatSync(dir, { bigint: true, throwIfNoEntry: false });
    if (info && !info.isDirectory()) return { problem: "目录被重定向或不是普通文件夹，请核对原目录。", base };
    if (!info && (dir === base || dir === parent || (requireComplete && id !== "default" && path.dirname(dir) === base)))
      return { problem: "登记的项目目录缺失，请恢复原目录。", base };
    stamp.push(info ? [info.dev, info.ino, info.birthtimeNs].join("/") : "-");
  }
  return { base, revision: digest(stamp.join("|")) };
}

export function projectStartup(root, requireRegistry = false) {
  const file = registryPath(root);
  try {
    const parent = lstatSync(path.dirname(file), { throwIfNoEntry: false });
    if (parent && !parent.isDirectory()) throw new Error("Redirected registry directory");
    const info = lstatSync(file, { throwIfNoEntry: false });
    if (!info && !requireRegistry) return { ready: true };
    if (!info?.isFile() || info.size > 4 * 1024 * 1024) throw new Error("Registry unavailable");
    const text = readFileSync(file, "utf8");
    const registry = parseProjectRegistry(text);
    // parseProjectRegistry adds a compatibility default. Offer only actual records.
    const original = JSON.parse(text.replace(/^\uFEFF/, ""));
    if (original.schemaVersion !== undefined && original.schemaVersion !== 1) throw new Error("Unknown registry version");
    const current = inspectDirectory(root, registry.activeId);
    if (!current.problem) return { ready: true };
    const choices = [];
    for (const { id } of original.projects) {
      if (id === registry.activeId) continue;
      try {
        const target = inspectDirectory(root, id, true);
        if (target.revision) choices.push({ id, revision: target.revision, name: registry.projects.find(p => p.id === id).name });
      } catch { /* Inaccessible directories cannot be selected. */ }
    }
    return { ...current, choices, original, revision: digest(text) };
  } catch {
    return { problem: "无法读取项目清单。请从可信副本恢复原文件后重新检查。", base: file, choices: [] };
  }
}

export async function openRecovery(root, onReady, ports = [4173, 4174]) {
  const token = randomUUID();
  let busy = false;
  let pendingWrites = 0;
  const health = createServer((req, res) => {
    if (req.headers.host !== "127.0.0.1:" + health.address().port || req.method !== "GET" || req.url !== "/api/health")
      return res.writeHead(404).end();
    res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
    res.end(JSON.stringify({ service: "DFL-PT-WEBUI Local Runtime", recovery: true,
      runtime: { current: { dflRoot: path.join(root, "_internal/DeepFaceLab") } } }));
  });
  const page = createServer(async (req, res) => {
    const host = "127.0.0.1:" + page.address().port;
    const origin = "http://" + host;
    res.setHeader("Content-Type", "text/html; charset=utf-8");
    res.setHeader("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'; style-src 'unsafe-inline'; form-action 'self'");
    res.setHeader("Cache-Control", "no-store");
    // Chromium sends Origin: null for native POSTs with no-referrer.
    res.setHeader("Referrer-Policy", "same-origin");
    if (req.headers.host !== host || (req.headers.origin && req.headers.origin !== origin)) return res.writeHead(403).end();
    if (req.method === "GET" && req.url === "/") {
      const state = projectStartup(root, true);
      const button = (value, label) => '<form method="post" action="/resume"><input type="hidden" name="token" value="' + token +
        '"><button name="target" value="' + value + '">' + escape(label) + '</button></form>';
      return res.end('<!doctype html><html lang="zh"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">' +
        '<title>项目恢复 · DFL-PT-WEBUI</title><style>body{font:16px/1.7 system-ui;color:#e8edf6;background:#151a22;max-width:42rem;margin:10vh auto;padding:2rem}code{overflow-wrap:anywhere;color:#afcadf}button{cursor:pointer;border:1px solid #73beb0;background:#203834;color:#bef2e6;padding:.6rem 1rem;border-radius:.4rem;margin:.45rem 0;font:inherit}</style>' +
        '<main><small>DFL-PT-WEBUI · 仅限本机</small><h1>项目恢复</h1><p>' + escape(state.problem || "原项目已可用，请重新检查并进入。") +
        '</p><code>' + escape(state.base || "") + '</code><p>此页面不会创建目录、运行任务或改写损坏的清单。</p>' +
        button("retry", "重新检查并启动") +
        (state.choices?.length ? '<h2>切换到其他已登记项目</h2><p>确认原任务已停止。选择后将更新当前项目并启动工作台。</p>' +
          state.choices.map(item => button([state.revision, item.id, item.revision].join("."), "切换到 " + item.name + " (" + item.id + ")")).join("") : "") +
        '</main></html>');
    }
    if (req.method !== "POST" || req.url !== "/resume") return res.writeHead(404).end();
    if (req.headers.origin !== origin || req.headers["content-type"] !== "application/x-www-form-urlencoded") return res.writeHead(403).end();
    pendingWrites++;
    let acquired = false;
    try {
      let body = "";
      for await (const chunk of req) {
        body += chunk;
        if (body.length > 1024) return res.writeHead(413).end();
      }
      const params = new URLSearchParams(body);
      if (params.get("token") !== token) return res.writeHead(403).end();
      if (busy) return res.writeHead(409).end();
      const state = projectStartup(root, true);
      const target = params.get("target");
      if (target === "retry" && !state.ready) return res.writeHead(303, { Location: "/" }).end();
      if (target !== "retry") {
        const choice = state.choices?.find(item => [state.revision, item.id, item.revision].join(".") === target);
        if (!choice) return res.writeHead(409).end('项目已变化。<a href="/">重新检查</a>');
        acquired = busy = true;
        await writeJsonFileAtomic(registryPath(root), { ...state.original, activeId: choice.id });
      }
      acquired = busy = true;
      if (!projectStartup(root, true).ready) { busy = false; return res.writeHead(303, { Location: "/" }).end(); }
      res.setHeader("Connection", "close");
      res.end('<meta charset="UTF-8"><meta http-equiv="refresh" content="3;url=/">正在启动工作台。<a href="/">打开工作台</a>', async () => {
        await close();
        onReady();
      });
    } catch {
      if (acquired) busy = false;
      res.writeHead(500).end('恢复失败，原项目目录保留。<a href="/">重新检查</a>');
    } finally {
      pendingWrites--;
    }
  });
  const listen = (server, port) => new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, "127.0.0.1", resolve);
  });
  const close = () => Promise.all([page, health].map(server => new Promise(resolve => {
    server.close(resolve);
    server.closeAllConnections();
  })));
  try {
    await listen(health, ports[1]);
    await listen(page, ports[0]);
    return { close, get busy() { return busy || pendingWrites > 0; }, origin: "http://127.0.0.1:" + page.address().port, healthPort: health.address().port };
  } catch (error) { await close(); throw error; }
}
