import { execFile } from "node:child_process";
import { readFile, stat } from "node:fs/promises";
import path from "node:path";
import { promisify } from "node:util";
import { coreResources } from "./system-readiness.mjs";
import { PATHS } from "./paths.mjs";
import { sha256File } from "./hash-file.mjs";
import { TAE_VAE_SHA256 } from "./tae-weights.mjs";

// Explicit checks only. Never accept a path, flag or command from the client.
const run = promisify(execFile);
const pythonProbe = [
  "import json, platform",
  "report = {'python': platform.python_version()}",
  "try:",
  "    import torch",
  "    report['torch'] = str(torch.__version__)",
  "    report['cuda'] = bool(torch.cuda.is_available())",
  "except Exception:",
  "    pass",
  "print(json.dumps(report))",
].join("\n");
const resources = {
  ...coreResources,
  sface: "_internal/vision_models/face_recognition_sface_2021dec.onnx",
  yolo: "_internal/vision_models/production/yolo26s-face/yolo26s-face.pt",
  tufa: "_internal/vision_models/production/tufa/weights/model.pth",
  tae: "_internal/DeepFaceLab/tae.py",
  codec: "_internal/DeepFaceLab/pretrained/taeqi2_1.safetensors",
  xseg: "_internal/model_generic_xseg/XSeg_256.pth",
  xsegData: "_internal/model_generic_xseg/XSeg_data.dat",
};
const version = value => typeof value === "string" && /^[\w.+-]{1,100}$/.test(value) ? value : null;

async function inspect(root, key, pins, execute) {
  const file = path.join(root, resources[key]);
  const item = { key, file: resources[key] };
  try {
    const info = await stat(file);
    if (!info.isFile() || !info.size) return { ...item, status: "invalid" };
    if (["python", "ffmpeg", "ffprobe"].includes(key)) {
      const args = key === "python" ? ["-I", "-B", "-c", pythonProbe] : ["-version"];
      const { stdout } = await execute(file, args, { cwd: root, windowsHide: true, timeout: 20000, maxBuffer: 65536 });
      if (key === "python") {
        const parsed = JSON.parse(stdout.trim().split(/\r?\n/).at(-1));
        if (!version(parsed.python)) return { ...item, status: "failed" };
        return { ...item, status: "passed", version: parsed.python, torch: version(parsed.torch),
          cuda: typeof parsed.cuda === "boolean" ? parsed.cuda : null };
      }
      const [name, token, release] = stdout.trim().split(/\s+/, 3);
      return name === key && token === "version" && version(release)
        ? { ...item, status: "passed", version: release } : { ...item, status: "failed" };
    }
    if (Object.hasOwn(pins, key)) {
      if (!/^[a-f0-9]{64}$/.test(pins[key])) return { ...item, status: "unknown" };
      const digest = await sha256File(file);
      const after = await stat(file);
      if (info.ino !== after.ino || info.size !== after.size || info.mtimeMs !== after.mtimeMs) {
        return { ...item, status: "unknown" };
      }
      return { ...item, status: digest === pins[key] ? "verified" : "invalid" };
    }
    return { ...item, status: "present" };
  } catch (error) {
    const status = error.killed ? "timeout" : error.code === "ENOENT" ? "missing"
      : ["EPERM", "EACCES"].includes(error.code) ? "denied" : "failed";
    return { ...item, status };
  }
}

export async function inspectLocalToolchain(root, execute = run) {
  let manifest;
  try {
    manifest = JSON.parse(await readFile(path.join(root, "release/generic-xseg.json"), "utf8"));
  } catch { /* A missing pin cannot establish integrity. */ }
  const pins = { codec: TAE_VAE_SHA256, xseg: manifest?.converted?.sha256, xsegData: manifest?.metadata?.sha256 };
  const items = await Promise.all(Object.keys(resources).map(key => inspect(root, key, pins, execute)));
  const { torch, cuda, ...python } = items[0];
  items[0] = python;
  items.splice(1, 0,
    { key: "torch", version: torch, status: torch ? "passed" : python.status === "passed" ? "failed" : "unknown" },
    { key: "cuda", status: cuda === true ? "available" : cuda === false ? "unavailable" : "unknown" });
  return { checkedAt: new Date().toISOString(), items };
}

let pending;
export function checkLocalToolchain() {
  pending ??= inspectLocalToolchain(PATHS.repositoryRoot).finally(() => { pending = null; });
  return pending;
}
