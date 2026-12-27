// Only small receipts are parsed inline. Larger frame inventories use a worker.
import { readFile } from "node:fs/promises";
import { parentPort, workerData } from "node:worker_threads";

const trackCount = tracks => tracks === undefined ? undefined : Array.isArray(tracks) ? tracks.length : -1;

export async function readEvidence(files) {
  const evidence = [];
  for (const file of files) {
    const { delivery, deliveryMember, verification, sequenceVerification, sourceAudio, outputAudio, audioPolicy } =
      JSON.parse(await readFile(file, "utf8"));
    evidence.push({ delivery, member:deliveryMember, digest:verification?.outputSha256,
      sequence:sequenceVerification?.sequenceSha256, audio:trackCount(outputAudio),
      sourceAudio:trackCount(sourceAudio), audioPolicy });
  }
  return evidence;
}
if (parentPort && Array.isArray(workerData)) parentPort.postMessage(await readEvidence(workerData));
