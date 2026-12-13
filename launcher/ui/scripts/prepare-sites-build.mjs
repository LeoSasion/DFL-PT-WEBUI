#!/usr/bin/env node
import { copyFileSync, existsSync, mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const dist = path.join(root, "dist");
const index = path.join(dist, "client", "index.html");
const worker = path.join(root, "worker", "index.js");
const hosting = path.join(root, ".openai", "hosting.json");

for (const file of [index, worker]) {
  if (!existsSync(file)) throw new Error("Missing Sites build input: " + file);
}

mkdirSync(path.join(dist, "server"), { recursive: true });
mkdirSync(path.join(dist, ".openai"), { recursive: true });
copyFileSync(worker, path.join(dist, "server", "index.js"));
const outputHosting = path.join(dist, ".openai", "hosting.json");
// Public checkouts have no workstation binding. Emit the static-only
// configuration on every clean build, including after a previous bound build.
if (existsSync(hosting)) copyFileSync(hosting, outputHosting);
else writeFileSync(outputHosting, JSON.stringify({ d1: null, r2: null }) + "\n");

console.log("Prepared Sites build: dist/server/index.js and dist/.openai/hosting.json");
