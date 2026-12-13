"""Deterministic motion and occlusion probes for the real CPU mask compositor.

The predictor is a mathematical fixture. No training, model or user input.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "_internal/DeepFaceLab"))
from facelib import LandmarksProcessor
from merger import FrameInfo, MergerConfigMasked
from merger.MergeMasked import MergeMaskedFace
from merger.temporal_geometry import hard_cut_thumbnail, stabilize_geometry


SHOTS = ("frontal", "occlusion", "profile", "after-cut")
LENGTH, FPS = 10, 25
SIZE = 256
Y, X = np.mgrid[:SIZE, :SIZE].astype(np.float32)


def fixture(index):
    """Translation is known exactly, independent of the noisy observed landmarks."""
    shot, frame = divmod(index, LENGTH)
    dx = (frame - 5) * (2 if shot % 2 == 0 else -2)
    center = np.array([128 + dx, 128])
    yaw = np.deg2rad(52 if shot == 2 else 0)
    points = LandmarksProcessor.landmarks_68_3D
    jitter = [1, -2, 1, 2, -1, 0, -1, 2, -2, 0][frame]
    noisy = center + [jitter, -jitter * .5]
    aligned = np.column_stack((points[:, 0] * np.cos(yaw) + points[:, 2] * np.sin(yaw),
                               points[:, 1])) * .85 + noisy
    u, v = X - center[0], Y - center[1]
    radius = (u / (47 if shot == 2 else 64)) ** 2 + (v / 79) ** 2
    image = np.full((SIZE, SIZE, 3), 210 if shot % 2 else 31, np.uint8)
    skin = np.stack((113 + u * .25, 160 + v * .23, 201 - 22 * radius), axis=-1)
    image[radius < 1] = skin[radius < 1].astype(np.uint8)
    occluded = (shot == 1) & (np.abs(u - (frame - 5) * 7) < 10) & (np.abs(v) < 54)
    image[occluded] = [160, 45, 24]
    record = dict(seconds=index / FPS, sourceFrameIndex=index, segmentIndex=0, shotId=shot,
                  faces=[dict(center=noisy.tolist(), scale=128.)])
    return image, aligned.astype(np.float32), record, dx, radius < .4, occluded


def synthetic_predictor(face):
    """A fixed, textured replacement and two soft masks with an occluder hole."""
    y, x = np.mgrid[-1:1:complex(face.shape[0]), -1:1:complex(face.shape[1])].astype(np.float32)
    mask = np.clip((.52 - x ** 2 - (y * .86) ** 2) * 20, 0, 1)
    visible = (face[..., 2] >= face[..., 0]).astype(np.float32)
    texture = np.sin(19 * x + 7 * y)[..., None] * .06
    replacement = np.array([.46, .59, .74], np.float32) + texture + y[..., None] * .04
    return replacement, mask, mask * visible


def changes(before, after):
    """Compare only foreground visible in both motion-compensated frames."""
    def field(item, key):
        return np.roll(item[key], -item["dx"], axis=1)

    visible = ~(field(before, "occlusion") | field(after, "occlusion"))
    interior = field(before, "skin") & field(after, "skin") & visible
    a, b = (field(item, "mask") for item in (before, after))
    edge = ((a > .05) | (b > .05)) & ((a < .95) | (b < .95)) & visible
    if not edge.any() or not interior.any():
        raise ValueError("Synthetic motion probe lost its comparison region")
    left, right = (field(item, "merged")[interior] for item in (before, after))
    lab = [cv2.cvtColor(image.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).mean(axis=(0, 1))
           for image in (left, right)]
    return dict(edgeAlphaMae=float(np.abs(a - b)[edge].mean()),
                skinLabMeanShift=float(np.linalg.norm(lab[0] - lab[1])),
                compensatedRgbMae=float(np.abs(left - right).mean()))


def write_png(path, image):
    buffer = cv2.imencode(".png", image)[1].tobytes()
    path.write_bytes(buffer)
    return hashlib.sha256(buffer).hexdigest()


def run(output, *, video=True):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    frames = [fixture(i) for i in range(len(SHOTS) * LENGTH)]
    records = [item[2] for item in frames]
    cuts = [i for i in range(1, len(frames)) if hard_cut_thumbnail(frames[i - 1][0], frames[i][0])]
    if cuts != list(range(LENGTH, len(frames), LENGTH)):
        raise ValueError("Unexpected hard cut detection")
    for i in cuts:
        records[i]["cutBefore"] = True
    report = dict(schemaVersion=1, scope="synthetic predictor, CPU MergeMaskedFace, no identity or real-video evidence",
                  fps=FPS, frames=len(frames), cuts=cuts, predictor="fixed-texture-v1", maskMode=4,
                  colorTransfer="rct", inputs=[], variants={})
    (output / "source").mkdir()
    for i, (image, points, *_) in enumerate(frames):
        report["inputs"].append(dict(png=write_png(output / "source" / f"{i:04}.png", image),
                                     landmarks=hashlib.sha256(points.tobytes()).hexdigest()))

    for variant, strength in (("off", 0), ("bounded-center-scale", 50)):
        folder = output / variant
        folder.mkdir()
        cfg = MergerConfigMasked(geometry_mode=variant, geometry_strength=strength)
        tracked = stabilize_geometry(deepcopy(records), strength)
        results, rows = {}, []
        previous = None
        for i, (image, points, _, dx, skin, occ) in enumerate(frames):
            geometry = tracked[i]["faces"]
            if any(j // LENGTH != i // LENGTH for j in geometry[0]["contributors"]):
                raise ValueError("Stabilization crossed a hard cut")
            frame = FrameInfo(geometry=geometry)
            original = image.astype(np.float32) / 255.
            merged, mask = MergeMaskedFace(synthetic_predictor, (96, 96, 3), None, None, cfg,
                                            frame, image, original, points)
            mask = mask[..., 0]
            if not np.isfinite(merged).all() or not np.isfinite(mask).all() or not mask.any():
                raise ValueError("Missing or non-finite compositor output")
            merged = np.clip(merged, 0., 1.)
            current = dict(merged=merged, mask=mask, dx=dx, skin=skin, occlusion=occ)
            row = dict(index=i, shot=SHOTS[i // LENGTH], track=geometry[0]["trackId"],
                       merged=write_png(folder / f"{i:04}.png", np.rint(255 * merged).astype(np.uint8)),
                       mask=write_png(folder / f"{i:04}.mask.png", np.rint(255 * mask).astype(np.uint8)))
            if occ.any():
                row["occlusionAlpha"] = float(mask[occ].mean())
            if previous is not None and i not in cuts:
                row["change"] = changes(previous, current)
                results.setdefault(row["shot"], []).append(row["change"])
            rows.append(row)
            previous = current
        means = {shot: {key: float(np.mean([pair[key] for pair in pairs])) for key in pairs[0]}
                 for shot, pairs in results.items()}
        report["variants"][variant] = dict(strength=strength, frameResults=rows, meanByShot=means)
        if video:
            ffmpeg = ROOT / "_internal/ffmpeg/ffmpeg.exe"
            subprocess.run([str(ffmpeg), "-loglevel", "error", "-nostdin", "-n", "-framerate", str(FPS),
                            "-i", str(folder / "%04d.png"), "-frames:v", str(len(frames)), "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", str(folder / "preview.mp4")], check=True, timeout=60)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New isolated evidence directory")
    args = parser.parse_args()
    result = run(args.output)
    print(json.dumps({key: item["meanByShot"] for key, item in result["variants"].items()}))
