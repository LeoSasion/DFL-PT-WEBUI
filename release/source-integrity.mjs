import { createHash } from "node:crypto";

const rootEntries = new Set(["requirements.txt", "install-source.bat", "启动 WebUI.bat", "传统命令菜单.bat", "_internal/setenv.bat"]);

export function isSourceSnapshotPath(file) {
  if (rootEntries.has(file)) return true;
  return typeof file === "string" && !/[\\:\x00-\x1f]/.test(file)
    && !file.split("/").some(part => !part || part === "." || part === "..")
    && /^(?:webui\/(?:src|shared|server|scripts|public|worker|python)\/|webui\/(?:index\.html|package\.json|pnpm-lock\.yaml|pnpm-workspace\.yaml|vite\.config\.mjs)$|release\/|launcher\/|tools\/|_internal\/DeepFaceLab\/|legacy-cli\/)/.test(file);
}

// Git archives store LF while Windows checkouts may use CRLF for scripts.
export function sourceFileHash(file, bytes) {
  // Match Git's text-auto boundary without relying on a filename extension.
  // This includes LICENSE, XML manifests and SVGs; binary bytes stay exact.
  const text = !bytes.subarray(0, 8000).includes(0) && Buffer.from(bytes.toString("utf8")).equals(bytes);
  const content = text ? Buffer.from(bytes.toString("utf8").replaceAll("\r\n", "\n")) : bytes;
  return createHash("sha256").update(content).digest("hex");
}
