import { spawn } from "node:child_process";
import { createInterface } from "node:readline";
import { PATHS } from "./paths.mjs";
import { checkEncodeSource, projectStamp } from "./lineage.mjs";

const mode = process.argv[2];
if (!["standard", "lossless", "avi", "mov-lossless", "master", "quality"].includes(mode)) {
  process.stderr.write("[WEB] 编码模式无效；只允许 standard、lossless、avi、mov-lossless、master 或 quality。\r\n");
  process.exit(2);
}
const bitrate = process.argv[3] ?? "";
if (mode === "avi" && bitrate) {
  process.stderr.write("[WEB] AVI 使用 FFV1 RGB 和 PCM，不接受目标码率。\r\n");
  process.exit(2);
}
if (bitrate && (!/^\d{1,3}$/.test(bitrate) || Number(bitrate) < 1 || Number(bitrate) > 200)) {
  process.stderr.write("[WEB] 视频码率必须是 1–200 Mbps 的整数。\r\n");
  process.exit(2);
}

const args = [
  PATHS.dflMain, "videoed", "deliver", "--workspace", PATHS.workspaceRoot, "--mode", mode,
  ...(bitrate ? ["--bitrate", bitrate] : []),
];

if (mode === "avi") {
  process.stdout.write("[WEB] AVI 使用 FFV1 RGB 视频和 PCM 音频，通常比 H.264 播放版更占空间。无法准确表达原时序时将停止导出。\r\n");
} else if (["master", "quality"].includes(mode)) {
  process.stdout.write("[WEB] FFV1 RGB 母版将逐帧回读校验 RGB，原整数 PTS 与输出误差记录在 .media.json。\r\n");
} else if (["lossless", "mov-lossless"].includes(mode)) {
  process.stdout.write("[WEB] H.264 CRF 0 仅保证编码后的 YUV 域无损。YUV420p 转换不保证 RGB 全链路无损。\r\n");
}

try {
  const source = await checkEncodeSource(await projectStamp(), process.env.DFL_ENCODE_SOURCE);
  await new Promise((resolve, reject) => {
    const child = spawn(PATHS.python, args, {
      cwd: PATHS.repositoryRoot,
      env: { ...process.env, DFL_FFMPEG: PATHS.ffmpeg, DFL_FFPROBE: PATHS.ffprobe,
        DFL_ENCODE_SOURCE: source, PYTHONIOENCODING: "utf-8" },
      stdio: ["pipe", "pipe", "inherit"],
      windowsHide: true,
    });
    // Only this process can answer the child's publication check. Keyboard
    // input, terminal replay and paths supplied by callers cannot approve it.
    let requested = false, approved = false, failure;
    child.stdin.on("error", error => { failure ??= error; });
    const output = createInterface({ input:child.stdout, crlfDelay:Infinity });
    output.on("line", async line => {
      if (line !== "[DFL_VERIFY_SOURCE:" + source + "]") {
        process.stdout.write(line + "\r\n");
        return;
      }
      if (requested) return;
      requested = true;
      const timeout = setTimeout(() => {
        failure = new Error("发布前核对合成来源超时，请重新检查素材。");
        child.stdin.end();
      }, 60_000);
      try {
        await checkEncodeSource(await projectStamp(), source);
        if (failure || child.stdin.destroyed) return;
        approved = true;
        child.stdin.end(source + "\n");
      } catch (error) {
        failure = error;
        child.stdin.end();
      } finally { clearTimeout(timeout); }
    });
    child.once("error", reject);
    child.once("close", (code, signal) => {
      if (failure) reject(failure);
      else if (code === 0 && !approved) reject(new Error("未收到发布前的合成来源核对请求。"));
      else if (code === 0) resolve();
      else reject(new Error(signal ? `视频导出被信号 ${signal} 终止` : `视频导出失败（退出码 ${code ?? "unknown"}）`));
    });
  });
  process.stdout.write("[WEB] 视频、遮罩和媒体回执已成组校验并发布。\r\n");
} catch (error) {
  process.stderr.write(`[WEB] ${error instanceof Error ? error.message : String(error)}\r\n`);
  process.exitCode = 1;
}
