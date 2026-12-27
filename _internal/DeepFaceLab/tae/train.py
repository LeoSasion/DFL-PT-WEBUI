"""TAE entry into the existing WebUI controls/heartbeat/preview trainer."""
import math
import json
import os
import shutil
import tempfile
from pathlib import Path
from datetime import datetime
from core.file_hash import file_sha256
from me_backend.model_lock import model_write_lock, protect_pretrained_parent
from me_backend.checkpoint_backup import TAE_RESTORE_PENDING
from me_backend.checkpoint_publication import generation
from me_backend.web_bridge import (TrainingHeartbeat, WebControl, _run_training,
                                   load_config_options, validate_model_name)
from .config import TrainConfig
from .data import build_pair
from .engine import TAEEngine
from .initialization import check_destination
from .pretraining_publication import (DATA_FILES as _DATA_FILES, PENDING, digest as _digest,
                                      recover_pretraining_publication)


_MANIFEST, _RECEIPT = _DATA_FILES


def _publish_pretraining(directory, data):
    """Stage the manifest and receipt together after sampler and history checks."""
    directory.mkdir(parents=True, exist_ok=True)
    pending = directory / PENDING
    recover_pretraining_publication(directory)
    with tempfile.TemporaryDirectory(dir=directory, prefix=".pretraining-") as root:
        root = Path(root)
        stage = root / "stage"
        stage.mkdir()
        with (stage / _MANIFEST).open("w", encoding="utf-8") as stream:
            for record in data.pretraining_manifest:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        receipt = {**data.pretraining_receipt, "manifest_sha256": file_sha256(stage / _MANIFEST)}
        (stage / _RECEIPT).write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        state = {}
        for name in _DATA_FILES:
            target = directory / name
            old = _digest(target)
            if old is not None:
                backup = stage / ("old-" + name)
                shutil.copyfile(target, backup)
                if _digest(backup) != old:
                    raise ValueError(f"Pretraining data changed during backup: {name}")
            state[name] = (old, receipt["manifest_sha256"] if name == _MANIFEST else _digest(stage / name))
        (stage / "state.json").write_text(json.dumps(state), encoding="utf-8")
        for path in stage.iterdir():
            with path.open("r+b") as stream:
                os.fsync(stream.fileno())
        # A pending directory is the rollback marker until both names commit.
        stage.rename(pending)
        try:
            for name in _DATA_FILES:
                if _digest(directory / name) != state[name][0]:
                    raise ValueError(f"Pretraining data changed before publication: {name}")
                os.replace(pending / name, directory / name)
            pending.rename(root / "committed")
        except Exception:
            recover_pretraining_publication(directory)
            raise
    print('[TAE pretraining data] ' + json.dumps(data.pretraining_receipt), flush=True)


def train_web(args):
    protect_pretrained_parent(args.model)
    check_destination(args)
    with model_write_lock(args.model):
        return _train_web(args)


def _train_web(args):
    name = validate_model_name("TAE" if args.name is None else args.name)
    initialize = getattr(args, "initialize_from", None)
    interval = getattr(args, "save_interval_minutes", None)
    backup_every = getattr(args, "backup_every", None)
    keep = getattr(args, "backup_keep", 3)
    if interval is not None and (type(interval) is not int or not 1 <= interval <= 1440 or args.save_every is not None):
        raise ValueError("TAE save-interval-minutes must be 1..1440 and cannot be combined with save-every")
    if backup_every is not None and (type(backup_every) is not int or backup_every < 1):
        raise ValueError("TAE backup-every must be a positive iteration interval")
    if type(keep) is not int or not 2 <= keep <= 32:
        raise ValueError("TAE backup-keep must be 2..32")
    if (args.steps < 0 or (args.save_every is not None and args.save_every < 1)
            or args.preview_every < 1 or args.target_iterations < 0):
        raise ValueError("Invalid step/save/preview/target limits")
    if not math.isfinite(args.max_minutes) or args.max_minutes <= 0:
        raise ValueError("TAE max-minutes must be finite and positive")
    stop_at_utc = None
    if getattr(args, 'stop_at_utc', None):
        stop_at_utc = datetime.fromisoformat(args.stop_at_utc.replace('Z', '+00:00'))
        if stop_at_utc.tzinfo is None or stop_at_utc.utcoffset() is None:
            raise ValueError('TAE stop-at-utc requires an explicit timezone')
    if type(args.seed) is not int or args.seed < 0:
        raise ValueError("seed must be nonnegative")
    directory = Path(args.model).resolve()
    if (directory / TAE_RESTORE_PENDING).exists():
        raise RuntimeError("TAE restore is pending; retry restore-backup before resuming training")
    checkpoint = directory / "tae.pt"
    initial_generation = generation(checkpoint)
    if (directory / "me.pt").exists():
        raise ValueError("Select a separate TAE model directory; this directory contains an ME checkpoint")
    options = load_config_options(args)
    pretraining = bool(getattr(args, "pretraining", False))
    mode = "pretraining" if pretraining else "identity"
    if pretraining and Path(args.src).resolve() != Path(args.dst).resolve():
        raise ValueError("Pretraining requires the same SRC and DST pool")
    if pretraining:
        import cv2
        cv2.setNumThreads(1)
    for key in ("resolution", "batch_size"):
        if getattr(args, key, None) is not None:
            options[key] = getattr(args, key)
    heartbeat = TrainingHeartbeat(WebControl._path("DFL_WEB_HEARTBEAT_FILE"), 0)
    heartbeat.start()
    pair, completed = None, False
    try:
        with heartbeat.phase("loading-model"):
            if args.resume:
                engine, previous_config = TAEEngine.load_for_resume(
                    checkpoint, args.device, options, weights=args.vae_weights)
                if engine.training_mode != mode:
                    raise ValueError("Resume must preserve pretraining/identity mode")
                requested = engine.config
                if requested != previous_config:
                    print(f"[TAE new optimization stage] precision={requested.precision} lr={requested.learning_rate} eyes_mouth={requested.eyes_mouth_weight} batch={requested.batch_size} ct={requested.ct_mode} mask={requested.training_mask_mode} warp={requested.random_warp} decoder={requested.decoder_mode}; AdamW and warmup reset; weights, iteration and sampler retained", flush=True)
            elif initialize is not None:
                engine = TAEEngine.from_pretraining(
                    initialize, args.device, options, seed=args.seed, weights=args.vae_weights,
                    expected_sha256=getattr(args, "initialize_sha256", None))
                origin = engine.initialization
                print(f"[TAE initialized] parent={origin['model_name']} iteration={origin['iteration']} "
                      f"sha256={origin['checkpoint_sha256']} new identity iteration=0", flush=True)
            else:
                if checkpoint.exists():
                    raise FileExistsError("TAE checkpoint exists; choose Resume")
                engine = TAEEngine(TrainConfig.from_dict(options), args.device, args.seed, args.vae_weights)
                engine.training_mode = mode
        with heartbeat.phase("preparing"):
            engine.pretraining_data = str(Path(args.src).resolve()) if pretraining else None
            pair = build_pair(args.src, args.dst, engine.config, args.seed, pretraining=pretraining,
                              previous_config=previous_config if args.resume else None,
                              device=None if pretraining or getattr(args, "debug_samples", False) else engine.device)
            if engine.data_state is not None and not args.reset_data_state:
                pair.load_state_dict(engine.data_state)
        heartbeat.update(iteration=engine.iteration)
        if initialize is not None:
            # Reserve the name exclusively after both model and dataset validation.
            directory.mkdir(exist_ok=False)
            owned = directory.stat()
        try:
            _run_training(args, engine, name, directory, pair, heartbeat, stop_at_utc=stop_at_utc,
                          save_interval_seconds=(interval or 60) * 60 if args.save_every is None else None,
                          save_on_start=not args.resume, initial_generation=initial_generation,
                          on_prepared=(lambda: _publish_pretraining(directory, pair.source_data)) if pretraining else None)
        except BaseException:
            if initialize is not None and engine.iteration == 0:
                _rollback_new_identity(directory, owned)
            raise
        completed = True
    finally:
        try:
            if pair is not None:
                pair.close()
        finally:
            heartbeat.close("finished" if completed else "failed")


def _rollback_new_identity(directory, owned):
    """Clean failed first publication only, never an existing or advanced model."""
    if directory.is_symlink() or directory.is_junction() or not os.path.samestat(owned, directory.stat()):
        raise RuntimeError("TAE initialization directory changed; preserving files")
    outputs = {"tae.pt", "tae.pt.tmp", "metadata.json", "preview.png",
               f"metadata.json.{os.getpid()}.tmp", f"preview.png.{os.getpid()}.tmp"}
    files = list(directory.iterdir())
    if any(item.name not in outputs or item.is_symlink() or not item.is_file() for item in files):
        raise RuntimeError("Unexpected files after TAE initialization failure; preserving the directory")
    for item in files:
        item.unlink()
    directory.rmdir()
