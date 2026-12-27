import { readFile } from "node:fs/promises";
import { steps } from "../shared/workflow-steps.mjs";
import { validateRecipe } from "../server/workflow-manager.mjs";

// CLI only talks to the loopback service. It never starts a second job manager.
const [action, name, projectId, revision, confirm] = process.argv.slice(2);
const usage = "workflow.mjs catalog | validate <file> | status | save <file> <project> <revision> | start <name> <project> <revision> --confirm | resume|end - <project> <revision> --confirm";
const readRecipe = async () => validateRecipe(JSON.parse((await readFile(name,"utf8")).replace(/^\uFEFF/, "")));
async function run() {
  if (action === "catalog") return steps;
  if (action === "validate") return readRecipe();
  if (!["status","save","start","resume","end"].includes(action)) throw new Error(usage);
  let body;
  if (action !== "status") {
    if (!projectId || !/^\d+$/.test(revision) || (action !== "save" && confirm !== "--confirm")) throw new Error(usage);
    body = JSON.stringify({ action, projectId, revision:Number(revision), name, confirm:confirm==="--confirm",
      recipe: action === "save" ? await readRecipe() : undefined });
  }
  const port = Number(process.env.DFL_WEBUI_PORT ?? 4174);
  if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error("本地服务端口无效");
  const origin = "http://127.0.0.1:" + port;
  const headers = { "Content-Type": "application/json", Origin: origin };
  if (body) {
    // Use the same loopback handshake as the browser. Never persist the
    // session, follow a redirect or replay a POST after a lost response.
    const health = await fetch(origin + "/api/health", { redirect: "error", signal: AbortSignal.timeout(10000) });
    const { data } = await health.json();
    if (!health.ok || !data?.loopbackOnly || data.project?.id !== projectId)
      throw new Error("请刷新并确认当前项目");
    const cookie = health.headers.getSetCookie().map(value => value.split(";")[0])
      .find(value => /^dfl_web_session=[a-f0-9]{64}$/.test(value));
    if (!cookie) throw new Error("无法建立本地服务会话");
    headers.Cookie = cookie;
    headers["X-DFL-Project"] = projectId;
    headers["X-DFL-Instance"] = data.instanceId;
  }
  const result = await fetch(origin + "/api/desk/workflow", {
    method: body ? "POST" : "GET", body, headers, redirect: "error", signal: AbortSignal.timeout(90000),
  });
  const value = await result.json();
  if (!result.ok || !value.ok) throw new Error(value.error?.message ?? "无法确认流程状态");
  return value.data;
}
try { console.log(JSON.stringify(await run(), null, 2)); }
catch (e) { console.error(e.message + "。写入状态不明时先用 status 核对。"); process.exitCode=1; }
