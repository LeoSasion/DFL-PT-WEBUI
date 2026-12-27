"""Compare real PAK/ZIP CLI prompts on synthetic DFL images. Always keep the originals."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Thread
import time

import psutil

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "_internal" / "DeepFaceLab"
SIZES = ((3, "pak"), (128, "zip"), (500, "pak"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run_pack(backend, folder, extension):
    command = [sys.executable, "-B", "-u", str(backend / "main.py"), "util",
               "--input-dir", str(folder), "--pack-faceset", "--archive-type", extension]
    env = dict(os.environ, DFL_WEB_CONFIRM="1", DFL_DISABLE_TQDM="1", DFL_SILENT_INPUT="0",
               PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    prompts, output = [], []

    def decline_removal():
        for line in child.stdout:
            output.append(line)
            if b"[DFL_CONFIRM:pack_delete:" in line:
                prompts.append(time.perf_counter())
                child.stdin.write(b"n\n")
                child.stdin.flush()

    peak = processes = 0
    start = time.perf_counter()
    with subprocess.Popen(command, cwd=backend, env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as child:
        reader = Thread(target=decline_removal, daemon=True)
        reader.start()
        probe = psutil.Process(child.pid)
        while child.poll() is None:
            try:
                group = [probe, *probe.children(recursive=True)]
                processes = max(processes, len(group))
                peak = max(peak, sum(p.memory_info().rss for p in group))
            except psutil.NoSuchProcess:
                pass
            if time.perf_counter() - start > 150:
                for worker in probe.children(recursive=True):
                    try:
                        worker.kill()
                    except psutil.NoSuchProcess:
                        pass
                child.kill()
                raise TimeoutError("Faceset test exceeded 150 seconds")
            try:
                child.wait(timeout=.08)
            except subprocess.TimeoutExpired:
                pass
        end = time.perf_counter()
        reader.join(timeout=3)
    trace = b"".join(output).decode("utf-8", errors="replace")
    if child.returncode or len(prompts) != 1 or "已保留原始图片" not in trace:
        raise RuntimeError(trace[-1400:])
    return dict(promptMs=round(1000 * (prompts[0] - start), 1), totalMs=round(1000 * (end - start), 1),
                peakMiB=round(peak / 2**20, 2), peakProcesses=processes)


def benchmark(baseline, rounds):
    sys.path.insert(0, str(BACKEND))
    from samplelib import PackedFaceset
    from tests.me_fixtures import make_aligned

    reference = {}
    with tempfile.TemporaryDirectory(prefix="dfl-bench-pack-") as root:
        basis = make_aligned(Path(root) / "basis", count=3, size=256)
        templates = [p.read_bytes() for p in sorted(basis.glob("*.jpg"))]
        versions = [("before", baseline), ("after", BACKEND)]
        for i in range(rounds):
            order = versions if i % 2 == 0 else reversed(versions)
            for turn, (revision, backend) in enumerate(order):
                for count, ext in (SIZES if turn == 0 else reversed(SIZES)):
                    folder = Path(root) / f"{revision}-{i}-{count}" / "aligned"
                    folder.mkdir(parents=True)
                    expected = {}
                    for n in range(count):
                        image = folder / f"{n:05d}.jpg"
                        data = templates[n % len(templates)]
                        image.write_bytes(data)
                        expected[image.name] = digest(data)
                    result = run_pack(backend, folder, ext)
                    packed = PackedFaceset.load(folder)
                    if [s.filename for s in packed] != list(expected):
                        raise ValueError("Archive file order or count changed")
                    if any(digest(s.read_raw_file()) != expected[s.filename] for s in packed):
                        raise ValueError("Archived files differ from input")
                    if expected != {p.name: digest(p.read_bytes()) for p in folder.glob("*.jpg")}:
                        raise ValueError("An original changed")
                    config = json.dumps([s.get_config() for s in packed], sort_keys=True, default=lambda obj: obj.tolist())
                    signature = digest(config.encode()), digest(json.dumps(expected, sort_keys=True).encode())
                    if reference.setdefault((count, ext), signature) != signature:
                        raise ValueError("Metadata or image sequence changed")
                    archive = folder / f"faceset.{ext}"
                    print(json.dumps(dict(revision=revision, count=count, ext=ext, **result,
                                          bytes=archive.stat().st_size, sha=digest(archive.read_bytes()),
                                          configSha=signature[0], namesAndContent=signature[1])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="Source snapshot made by benchmark-recovery.py --capture")
    parser.add_argument("--rounds", default=4, type=int)
    args = parser.parse_args()
    scratch = (ROOT / ".validation").resolve()
    snapshot = (scratch / args.baseline).resolve()
    if args.rounds < 1 or snapshot.parent != scratch or not (snapshot / "snapshot.json").is_file():
        parser.error("Use a snapshot directly under .validation and a positive round count")
    backend = snapshot / "_internal" / "DeepFaceLab"
    manifest = json.loads((snapshot / "snapshot.json").read_bytes())
    # Only compare code from the recorded baseline, including imported modules.
    originals = {k: v for k, v in manifest.items() if k.startswith("_internal/DeepFaceLab/") and k.endswith(".py")}
    files = {p.relative_to(snapshot).as_posix(): digest(p.read_bytes()) for p in backend.rglob("*.py")}
    if "_internal/DeepFaceLab/main.py" not in originals or originals != files:
        parser.error("Baseline Python sources differ from the snapshot")
    benchmark(backend, args.rounds)
