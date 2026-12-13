"""Read-only TAE evaluation using the WebUI's pose probes and snapshot protocol."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import unicodedata

import numpy as np
import cv2
import torch

from core.file_hash import file_sha256
from me_backend.data import FACE_TYPES, _ImageReference, decode_aligned, read_aligned
from me_backend.model_lock import model_write_lock, protect_pretrained_parent
from me_backend.web_bridge import atomic_json, network_weights_sha256, validate_model_name
from .checkpoint import FORMAT, VERSION, read_checkpoint
from .config import TrainConfig
from .data import _pretraining_group, _pretraining_holdout
from .engine import TAEEngine
from .initialization import _identity, _source_directory
from .pretraining_publication import DATA_FILES, PENDING

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "webui" / "python"))
from dfl_asset_tool import pose_probe_from_inventory
from pose_bins import PITCH_TICKS, YAW_TICKS, nearest_tick, pose_cell_id
from pose_probe_contract import probe_dataset_inventory
from training_evaluation import (AtomicEvaluationSnapshot, METRIC_SCHEMA_VERSION,
                                 load_evaluation_manifest, manifest_content_id,
                                 reconstruction_metrics, swap_metrics)


SIDES = ("src", "dst")


def model_key(name):
    """Mirror createTrainingModelKey(name, 'TAE'), including non-ASCII names."""
    slug = unicodedata.normalize("NFKD", name + "-TAE")
    slug = re.sub("[^a-zA-Z0-9]+", "-", slug).strip("-").lower()[:50]
    return slug + "-" + hashlib.sha256((name + "\0TAE").encode()).hexdigest()[:12]


def _holdout(directory, payload):
    """Bind saved validation members to both samplers without loading the training images."""
    manifest, receipt_file = (directory / item for item in DATA_FILES)
    _identity(manifest)
    _identity(receipt_file)
    receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
    fingerprint = receipt.get("fingerprint")
    if (payload.get("training_mode") != "pretraining" or not receipt.get("pool")
            or receipt["pool"] != payload.get("pretraining_data")
            or receipt.get("splitPolicy") != "source-group-sha256-5percent-v1"
            or not re.fullmatch("[a-f0-9]{64}", fingerprint or "")):
        raise ValueError("Invalid TAE pretraining holdout receipt")
    for side in SIDES:
        state = payload["data_state"][side]
        if (state.get("fingerprint") != fingerprint
                or len(state["exposures"]) != receipt.get("trainingFaces")):
            raise ValueError("Pretraining receipt and sampler differ")
    digest, counts = hashlib.sha256(), Counter()
    seen, selected = set(), {}
    with manifest.open("rb") as stream:
        while line := stream.readline(65537):
            if len(line) > 65536 or not line.endswith(b"\n"):
                raise ValueError("Incomplete pretraining selection record")
            digest.update(line)
            row = json.loads(line)
            split = row["split"]
            counts[split] += 1
            if split == "excluded":
                continue
            member, sha, group = row["file"].replace("\\", "/"), row["sha256"], row["group"]
            expected = "duplicate" if sha in seen else "validation" if _pretraining_holdout(group) else "train"
            if split != expected or not re.fullmatch("[a-f0-9]{64}", sha):
                raise ValueError("Invalid pretraining source-group split")
            seen.add(sha)
            if split == "validation":
                selected[member] = (sha, group)
    digest = digest.hexdigest()
    if (not counts["train"] or not selected or len(selected) != counts["validation"]
            or sum(counts.values()) != receipt.get("total")
            or receipt.get("manifest_sha256", digest) != digest
            or any(counts[key] != receipt.get(field) for key, field in (
                ("train", "trainingFaces"), ("validation", "validationFaces"),
                ("excluded", "excludedFaces"), ("duplicate", "duplicateFiles")))):
        raise ValueError("Pretraining holdout and receipt differ")
    return selected, digest


def _catalog(paths, held):
    if held is None:
        catalog = {side: probe_dataset_inventory(paths[side]) for side in SIDES}
        if {image.sha256 for image in catalog["src"][2]} & {image.sha256 for image in catalog["dst"][2]}:
            raise ValueError("Fixed SRC and DST contain identical files")
        return catalog
    inventory = probe_dataset_inventory(paths["src"], members=held)
    images = inventory[2]
    if len(images) != len(held) or any(image.sha256 != held[image.member][0] for image in images):
        raise ValueError("Recorded validation members changed or are missing")
    return dict.fromkeys(SIDES, inventory)


def _create_manifest(root, name, key, mode, catalog, split_digest):
    probes = {"src": pose_probe_from_inventory(catalog["src"], "src")}
    if split_digest:
        # Both domains receive exactly the same held-out inputs.
        src = probes["src"]
        probes["dst"] = {**src, "samples": [{**s, "side": "dst", "id": "dst" + s["id"][3:]}
                                             for s in src["samples"]]}
    else:
        probes["dst"] = pose_probe_from_inventory(catalog["dst"], "dst")
    datasets = {}
    for side, probe in probes.items():
        if not probe["sampleCount"]:
            raise ValueError(f"No valid {side} pose probes")
        datasets[side] = dict(kind=probe["datasetKind"], fingerprint=probe["datasetFingerprint"],
                              sampleCount=probe["sampleCount"], atlasLinkable=False,
                              totalCount=probe["totalCount"], validCount=probe["validCount"],
                              occupiedCells=sum(c["count"] > 0 for c in probe["cells"]))
    manifest = dict(schemaVersion=1, modelName=name, modelKey=key, modelClass="TAE",
                    evaluationMode=mode, identityIndependentHoldoutVerified=False,
                    poseBins=dict(yaw=list(YAW_TICKS), pitch=list(PITCH_TICKS)), datasets=datasets,
                    samples=[s for side in SIDES for s in probes[side]["samples"]])
    if split_digest:
        manifest["holdoutManifestSha256"] = split_digest
    manifest["manifestId"] = manifest_content_id(manifest)
    manifest["createdAt"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    target = root / "manifests" / (manifest["manifestId"] + ".json")
    if not target.exists():
        target.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root, prefix="_pending-manifest-") as staging:
            staged = Path(staging) / target.name
            staged.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(staged, target)
    return target


def _load_manifest(path, root, key, name, paths, catalog, mode, split_digest):
    if path.is_symlink() or path.suffix != ".json":
        raise ValueError("Select a fixed TAE manifest JSON file")
    manifest, samples = load_evaluation_manifest(path, root, key, paths, model_class="TAE", catalog=catalog)
    if (manifest.get("modelName") != name or manifest.get("evaluationMode", "fixed") != mode
            or manifest.get("identityIndependentHoldoutVerified", False) is not False
            or manifest.get("holdoutManifestSha256") != split_digest
            or manifest.get("poseBins") != dict(yaw=list(YAW_TICKS), pitch=list(PITCH_TICKS))):
        raise ValueError("Evaluation manifest does not select this TAE model and split")
    members = {}
    for side, rows in samples.items():
        members[side] = {s.get("member", s["name"]) for s in rows}
        if len(members[side]) != len(rows) or len(rows) > 180:
            raise ValueError("Too many or duplicate TAE pose probes")
        for row in rows:
            if not math.isfinite(row["pitch"]) or not math.isfinite(row["yaw"]):
                raise ValueError("Nonfinite TAE evaluation pose")
            cell = pose_cell_id(nearest_tick(row["pitch"], PITCH_TICKS), nearest_tick(row["yaw"], YAW_TICKS))
            if row["cellId"] != cell or not row["id"].startswith(side + "-" + cell + "-"):
                raise ValueError("TAE evaluation pose bin mismatch")
    if split_digest and members["src"] != members["dst"]:
        raise ValueError("Pretraining evaluation requires the same validation samples on both sides")
    return manifest, samples


@torch.inference_mode()
def _infer(engine, sample, held, pool, assess=None):
    side, path = sample["side"], sample["path"]
    member = sample.get("member", sample["name"])
    if held is not None:
        base = pool.parent if pool.is_file() else pool
        path = _ImageReference(str(base / member), path if hasattr(path, "read_raw_file") else None)
    decoded = decode_aligned(path, include_metadata=held is not None)
    digest = hashlib.sha256(decoded.payload).hexdigest()
    if not digest.startswith(sample["sha256Prefix"]) or (held is not None and
            (digest, _pretraining_group(path, decoded.metadata)) != held[member]):
        raise ValueError("TAE evaluation member or holdout group changed")
    image = decoded.image
    if (image is None or image.shape[0] != image.shape[1] or image.shape[0] < engine.config.resolution
            or decoded.face_type != FACE_TYPES[engine.config.face_type]):
        raise ValueError("TAE evaluation requires native aligned resolution and matching face type")
    image, full, encoded = read_aligned(path, engine.config, decoded=decoded)
    if not np.isfinite(full).all() or not full.any():
        raise ValueError("Invalid TAE evaluation face mask")
    rgb = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None])
    x = torch.as_tensor(rgb, device=engine.device)

    def pixels(value):
        result = value[0].float().cpu().numpy().transpose(1, 2, 0)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite TAE evaluation prediction")
        return np.clip(result[:, :, ::-1], 0., 1.)

    with engine.autocast():
        output = engine.network.reconstruct(x, domain=side)
        reconstruction, mask = pixels(output["image"]), pixels(output["mask"])
        metrics = reconstruction_metrics(image, reconstruction, full, np.clip(encoded - 1, 0, 1), mask)
        variants = {"input": image, "reconstruction": reconstruction, "target-mask": full, "predicted-mask": mask}
        if side == "dst":
            swap = engine.network.predict(x)
            variants["swap"] = pixels(swap["swap"])
            metrics["swap"] = swap_metrics(image, variants["swap"], full, pixels(swap["swap_mask"]))
    if assess is not None:
        metrics.update(assess(image, reconstruction, full, mask))
    return variants, metrics


def _assessor(device, deep):
    from vision_restoration import OfflineLpips, quality_metrics
    perceptual = identity = None
    if deep:
        from vision_identity import IdentityPredictor
        assets = Path(__file__).resolve().parents[3] / 'workspace/.vision-models/restoration'
        perceptual = OfflineLpips(assets, device)
        identity = IdentityPredictor('sface', device=device)

    def assess(image, reconstruction, full, mask):
        def rgb(face):
            return np.rint(255 * face[..., ::-1]).astype(np.uint8)
        original, restored = rgb(image), rgb(reconstruction)
        quality = quality_metrics(original, restored, perceptual=perceptual)
        edge = cv2.morphologyEx((full[..., 0] >= .5).astype(np.uint8),
                                cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)).astype(bool)
        boundary = float(np.abs(full - mask)[edge].mean()) if edge.any() else None
        cosine = None
        if identity is not None:
            # Compare like-for-like aligned reconstructions, never swap identity claims.
            def descriptor(face):
                return identity.predict(cv2.resize(face, (112, 112), interpolation=cv2.INTER_AREA))['embedding']
            cosine = float(np.clip(np.dot(descriptor(original), descriptor(restored)), -1, 1))
        return dict(ssim=quality['ssim'], lpips=quality['lpips'], maskBoundaryMae=boundary,
                    reconstructionCosine=cosine)
    return assess


def _compute_seconds(directory, iteration):
    if not iteration:
        return 0.
    try:
        with (directory / 'loss-history.jsonl').open(encoding='utf-8') as stream:
            total = 0.
            for number in range(1, iteration + 1):
                item = json.loads(stream.readline(1024 * 1024))
                seconds = item['seconds']
                if item['iteration'] != number or not math.isfinite(seconds) or seconds <= 0:
                    return None
                total += seconds
            return total
    except (OSError, UnicodeError, ValueError, KeyError, TypeError):
        return None


def _report(manifest, snapshot, mode, checkpoint_sha):
    basis = [snapshot.model_key, snapshot.manifest_id, snapshot.model_signature, METRIC_SCHEMA_VERSION, mode]
    comparison = hashlib.sha256(json.dumps(basis, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    missing, pose, coverage, reconstruction, masks = [], {}, {}, {}, {}

    def mean(values, label):
        if any(value is None for value in values):
            missing.append(label)
            return None
        return math.fsum(values) / len(values)

    for side in SIDES:
        rows = [s for s in snapshot.samples if s["side"] == side]
        pose[side] = dict(Counter(row["cellId"] for row in rows))
        dataset = manifest["datasets"][side]
        coverage[side] = {field: dataset.get(field) for field in ("totalCount", "validCount", "occupiedCells")}
        coverage[side].update(sampleCount=len(rows), selectedCells=len(pose[side]),
                              cellCount=len(YAW_TICKS) * len(PITCH_TICKS))
        reconstruction[side] = {key: mean([row["metrics"][key] for row in rows], f"reconstruction.{side}.{key}")
                                for key in ("maskedMse", "eyesMouthMse", "sharpnessRatio")}
        for key in ('ssim', 'lpips', 'maskBoundaryMae', 'reconstructionCosine'):
            values = [row['metrics'].get(key) for row in rows]
            reconstruction[side][key] = math.fsum(values) / len(values) if None not in values else None
        masks[side + "Dice"] = mean([row["metrics"]["maskDice"] for row in rows], "masks." + side + "Dice")
    swapped = [row["metrics"]["swap"] for row in snapshot.samples if row["side"] == "dst"]
    masks["swapDice"] = mean([m["maskDice"] for m in swapped], "masks.swapDice")
    swap = {"sharpnessRatio": mean([m["sharpnessRatio"] for m in swapped], "swap.sharpnessRatio")}
    return dict(mode=mode, identityIndependentHoldoutVerified=False, checkpointSha256=checkpoint_sha,
                comparisonKey=comparison, nonComparableMetrics=missing, reconstruction=reconstruction,
                swap=swap, masks=masks, pose=pose, coverage=coverage)


def run_evaluation(args):
    if not 1 <= args.timeout_seconds <= 3600:
        raise ValueError("TAE evaluation timeout must be 1..3600 seconds")
    if args.pretraining_holdout:
        if args.src or args.dst:
            raise ValueError("Use --pool alone with --pretraining-holdout")
    elif args.pool or not args.src or not args.dst:
        raise ValueError("Fixed evaluation requires --src and --dst without --pool")
    directory = _source_directory(args.model)
    name = validate_model_name(directory.name)
    key = model_key(name)
    if args.model_key is not None and args.model_key != key:
        raise ValueError("Evaluation model key must select this TAE model")
    with model_write_lock(directory):
        return _evaluate_locked(args, directory, name, key)


def _evaluate_locked(args, directory, name, key):
    checkpoint, metadata_file = directory / "tae.pt", directory / "metadata.json"
    if (directory / "me.pt").exists() or (directory / PENDING).exists():
        raise ValueError("Select a stopped TAE model without pending writes")
    tracked = [checkpoint, metadata_file]
    if args.pretraining_holdout:
        tracked.extend(directory / file for file in DATA_FILES)
    for path in tracked:
        _identity(path)
    digests = {path: file_sha256(path) for path in tracked}
    sha = digests[checkpoint]
    if args.checkpoint_sha256 is not None and args.checkpoint_sha256.lower() != sha:
        raise ValueError("TAE checkpoint SHA-256 differs from --checkpoint-sha256")
    metadata = json.loads(metadata_file.read_text(encoding="utf-8-sig"))
    payload = read_checkpoint(checkpoint, mmap=True)
    if (metadata.get("model_class") != "TAE" or metadata.get("modelClass", "TAE") != "TAE"
            or metadata.get("name") != name or metadata.get("checkpoint") != "tae.pt"
            or metadata.get("format") != FORMAT or metadata.get("version") != VERSION
            or any(metadata.get(k) != payload.get(k) for k in (
                "iteration", "config", "architecture", "training_mode", "vae_sha256", "vae_contract", "initialization"))):
        raise ValueError("Evaluation checkpoint and metadata differ")
    held, split_digest = None, None
    mode = "pretraining-holdout" if args.pretraining_holdout else "fixed"
    if args.pretraining_holdout:
        held, split_digest = _holdout(directory, payload)
        paths = dict.fromkeys(SIDES, Path(args.pool or payload["pretraining_data"]).resolve(strict=True))
    else:
        paths = {side: Path(getattr(args, side)).resolve(strict=True) for side in SIDES}
    root = Path(args.evaluation_root).resolve()
    for data in (directory, *paths.values()):
        if root.is_relative_to(data) or data.is_relative_to(root):
            raise ValueError("TAE evaluation root overlaps an input or model directory")
    protect_pretrained_parent(root)
    for folder in (root / "manifests", root / "snapshots"):
        if folder.is_symlink() or folder.is_junction():
            raise ValueError("TAE evaluation output must use ordinary directories")
        if folder.exists():
            protect_pretrained_parent(folder)
    result_file = None
    if args.result_file is not None:
        target = Path(args.result_file)
        result_file = target.resolve()
        if (target.is_symlink() or target.exists() or result_file.suffix.lower() != ".json"
                or not result_file.parent.is_dir()
                or any(result_file.is_relative_to(folder) for folder in (directory, root, *paths.values()))):
            raise ValueError("Use a new isolated JSON job result file")
        protect_pretrained_parent(result_file.parent)
    config = TrainConfig.from_dict(payload["config"])
    engine = TAEEngine._restore(payload, config, args.device, args.vae_weights, None, False)
    del payload
    catalog = _catalog(paths, held)
    if args.create_manifest:
        root.mkdir(exist_ok=True, parents=True)
        path = _create_manifest(root, name, key, mode, catalog, split_digest)
    else:
        path = Path(args.manifest)
    manifest, samples = _load_manifest(path, root, key, name, paths, catalog, mode, split_digest)
    del catalog
    signature = dict(modelClass="TAE", archi=config.archi, resolution=config.resolution, faceType=config.face_type,
                     dataFormat="NCHW", interDims=config.inter_dims, hiddenDims=config.hidden_dims,
                     bottleneckGrid=engine.network.architecture["bottleneck_grid"], vaeSha256=engine.vae_sha256,
                     vaeSourceSha256=engine.vae_contract["source_sha256"], computeMode=engine.vae_contract["compute_mode"])
    deep = getattr(args, 'deep_metrics', False)
    assess = _assessor(engine.device, deep)
    snapshot = AtomicEvaluationSnapshot(root, key, manifest["manifestId"], engine.iteration, signature,
                                        model_weights_sha256=network_weights_sha256(engine.network))
    try:
        deadline = time.monotonic() + args.timeout_seconds
        for side in SIDES:
            for sample in samples[side]:
                variants, metrics = _infer(engine, sample, held, paths[side], assess)
                snapshot.add_sample(sample, variants, metrics)
                if time.monotonic() > deadline:
                    raise TimeoutError("TAE evaluation inference timed out")
        report = _report(manifest, snapshot, mode, sha)
        report.update(deepMetrics=deep, computeSeconds=_compute_seconds(directory, engine.iteration),
                      initialization=metadata.get('initialization'))
        _load_manifest(path, root, key, name, paths, _catalog(paths, held), mode, split_digest)
        if any(file_sha256(file) != digest for file, digest in digests.items()):
            raise RuntimeError("TAE model changed during evaluation")
        result = dict(modelKey=key, manifestId=manifest["manifestId"], iteration=engine.iteration, checkpointSha256=sha)
        attestation = dict(**result, schemaVersion=1, modelClass="TAE", checkpoint=str(checkpoint),
                           vaeSha256=engine.vae_sha256, evaluationMode=mode,
                           datasets={side: {"path": str(paths[side]), **manifest["datasets"][side]} for side in SIDES})
        (snapshot.pending / "attestation.json").write_text(
            json.dumps(attestation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        summary = snapshot.publish(evaluation=report)
    except BaseException:
        snapshot.abort()
        raise
    result["snapshotId"] = summary["snapshotId"]
    if result_file is not None:
        atomic_json(result_file, result)
    return result
