// Explicit fixture only. The browser decodes the delivered bytes without a live backend.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { chromium } from "playwright";

const root = process.argv[2];
if (!root) throw new Error("Pass the isolated short video fixture directory");
let browser;
for (const channel of ["msedge", "chrome", undefined]) {
  try {
    browser = await chromium.launch({ headless: true, ...(channel && { channel }) });
    break;
  } catch { /* Installed browsers only. */ }
}
if (!browser) throw new Error("No local Chromium-based browser is available");
try {
  const page = await browser.newPage();
  const records = [];
  for (const file of ["result.mp4", "result_mask.mp4"]) {
    const data = await readFile(path.join(root, file));
    const location = "http://127.0.0.1/" + file;
    await page.route(location, route => route.fulfill({ contentType: "video/mp4", body: data }));
    const record = await page.evaluate(async src => {
      const video = document.createElement("video");
      video.muted = true;
      video.preload = "auto";
      document.body.append(video);
      const ended = new Promise((resolve, reject) => {
        video.onended = resolve;
        video.onerror = () => reject(new Error(video.error?.message ?? "Video load failed"));
      });
      video.src = src;
      try {
        await Promise.race([
          Promise.all([video.play(), ended]),
          new Promise((_, reject) => setTimeout(() => reject(new Error("Short video playback timed out")), 30000)),
        ]);
        const quality = video.getVideoPlaybackQuality();
        return { width: video.videoWidth, height: video.videoHeight, duration: video.duration,
          ended: video.ended, frames: quality.totalVideoFrames, dropped: quality.droppedVideoFrames };
      } finally {
        video.remove();
      }
    }, location);
    assert.ok(record.ended && record.width > 0 && record.height > 0 && record.duration > 0 && record.frames > 0);
    records.push(record);
    console.log(file, browser.version(), JSON.stringify(record));
  }
  assert.equal(records[0].width, records[1].width);
  assert.equal(records[0].height, records[1].height);
  assert.ok(Math.abs(records[0].duration - records[1].duration) < 0.001);
} finally {
  await browser.close();
}
