"""Local ME training bridge shared by the CLI and fixed WebUI command registry."""
from datetime import datetime, timezone
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from tempfile import mkdtemp

import cv2
import numpy as np
import torch

from .config import MEConfig
from .batch_timing import training_telemetry
from .checkpoint_backup import create_backup
from .data import AlignedDataset, read_aligned, require_distinct_facesets
from .engine import MEEngine
from .loss_console import LossConsole
from .model_lock import model_write_lock, protect_pretrained_parent
from .loss_history import HISTORY_FILE, reconcile_history


def utc_now():
    return datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')


def _publish_tae(checkpoint, write, metadata):
    """A failed metadata replace must leave the previous checkpoint usable."""
    rollback = Path(mkdtemp(prefix='.previous-', dir=checkpoint.parent))
    previous = rollback / checkpoint.name
    retain = False
    try:
        if checkpoint.exists():
            try:
                os.link(checkpoint, previous)
            except OSError:
                from .checkpoint_backup import _durable_copy
                _durable_copy(checkpoint, previous)
        write()
        try:
            atomic_json(checkpoint.parent / 'metadata.json', metadata)
        except BaseException:
            if previous.exists():
                try:
                    os.replace(previous, checkpoint)
                except OSError as error:
                    # Leave an independently accessible recovery copy.
                    retain = True
                    raise RuntimeError(f'Could not restore prior checkpoint at {previous}') from error
            else:
                checkpoint.unlink(missing_ok=True)
            raise
    finally:
        if not retain:
            previous.unlink(missing_ok=True)
            rollback.rmdir()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for attempt in range(10):
        try:
            os.replace(temporary, path)
            return
        except PermissionError as error:
            # Windows readers can briefly deny replacement of the destination.
            if os.name != 'nt' or getattr(error, 'winerror', None) not in (5, 32) or attempt == 9:
                raise
            time.sleep(0.02 * (attempt + 1))


def atomic_image(path, value):
    atomic_images((path,), value)


def atomic_images(paths, value):
    """Publish one preview to its destinations, encoding once per file type."""
    encoded_by_suffix = {}
    for target in paths:
        path = Path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix not in encoded_by_suffix:
            ok, encoded = cv2.imencode(path.suffix, np.round(np.clip(value, 0, 1) * 255).astype(np.uint8))
            if not ok:
                raise IOError(f'Cannot encode {path}')
            encoded_by_suffix[path.suffix] = encoded
        temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
        encoded_by_suffix[path.suffix].tofile(temporary)
        os.replace(temporary, path)


def validate_model_name(name):
    if not isinstance(name, str) or not name.strip() or len(name) > 64:
        raise ValueError('ME model name must contain 1..64 characters')
    if name != name.strip() or re.search(r'[<>:"/\\|?*\x00-\x1f]', name) or name.endswith(('.', ' ')):
        raise ValueError('Invalid ME model name')
    if re.fullmatch(r'(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?', name, re.I):
        raise ValueError('Reserved Windows model name')
    return name


class WebControl:
    OPERATIONS = {'save', 'backup', 'preview', 'evaluate', 'close'}

    def __init__(self):
        self.control = self._path('DFL_WEB_CONTROL_FILE')
        self.preview = self._path('DFL_WEB_PREVIEW_FILE')
        self.ack = self._path('DFL_WEB_CONTROL_ACK_FILE')
        self.offset = 0
        self.pending = b''

    @staticmethod
    def _path(name):
        value = os.environ.get(name, '').strip()
        return Path(value) if value else None

    def poll(self):
        if self.control is None or not self.control.exists():
            return []
        with self.control.open('rb') as stream:
            stream.seek(self.offset)
            new = stream.read(1024 * 1024)
            self.offset = stream.tell()
        lines = (self.pending + new).split(b'\n')
        self.pending = lines.pop()
        if len(self.pending) > 8192:
            raise ValueError('Oversized control request')
        requests = []
        for line in lines:
            if not line.strip():
                continue
            try:
                request = json.loads(line)
                if not isinstance(request, dict) or request.get('operation') not in self.OPERATIONS:
                    raise ValueError('Unknown control operation')
                requests.append(request)
            except (ValueError, UnicodeError) as error:
                print(f'[ME control] rejected request: {error}', flush=True)
        return requests

    def complete(self, request, engine, checkpoint, error=None):
        if self.ack is not None:
            atomic_json(self.ack, dict(operation=request['operation'],
                requestedAt=request.get('requestedAt'), status='failed' if error else 'completed',
                iteration=engine.iteration, checkpoint=str(checkpoint.resolve()),
                completedAt=utc_now(), error=str(error) if error else None))


class TrainingHeartbeat:
    """Process identity, liveness, and progress survive the Web server process."""

    def __init__(self, target, iteration):
        self.target = target
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None
        self.last_error_log_at = 0.0
        now = utc_now()
        self.state = dict(pid=os.getpid(), startedAt=now, at=now,
                          progressAt=now, phaseAt=now, iteration=iteration, phase='starting')

    def _write_locked(self):
        if self.target is not None:
            self.state['at'] = utc_now()
            try:
                atomic_json(self.target, self.state)
            except OSError as error:
                # Heartbeat is an observer. A transient file-sharing error must
                # make the UI show an unknown/stale state, never kill training.
                now = time.monotonic()
                if now - self.last_error_log_at >= 30:
                    print(f'[ME heartbeat] failed: {error}', flush=True)
                    self.last_error_log_at = now

    def start(self):
        if self.target is None:
            return
        with self.lock:
            self._write_locked()

        def pulse():
            while not self.stop_event.wait(5):
                try:
                    with self.lock:
                        self._write_locked()
                except OSError as error:
                    print(f'[ME heartbeat] failed: {error}', flush=True)
        self.thread = threading.Thread(target=pulse, name='me-heartbeat', daemon=True)
        self.thread.start()

    def update(self, phase=None, iteration=None, progressed=False, **metrics):
        if self.target is None:
            return
        with self.lock:
            if phase is not None:
                if phase != self.state['phase']:
                    self.state['phaseAt'] = utc_now()
                self.state['phase'] = phase
            if iteration is not None:
                self.state['iteration'] = iteration
            if progressed:
                self.state['progressAt'] = utc_now()
            self.state.update(metrics)
            self._write_locked()

    @contextmanager
    def phase(self, name):
        if self.target is None:
            yield
            return
        with self.lock:
            previous = self.state['phase']
        self.update(phase=name)
        try:
            yield
        finally:
            self.update(phase=previous)

    def close(self, phase):
        if self.target is None:
            return
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=6)
        self.update(phase=phase)


@torch.inference_mode()
def make_preview(engine, source, destination):
    engine.network.eval()
    outputs = (engine.preview_outputs(source, destination) if hasattr(engine, 'preview_outputs')
               else engine.network(engine.tensors(source)[1], engine.tensors(destination)[1]))
    def nhwc(tensor):
        return tensor.detach().cpu().numpy().transpose(0, 2, 3, 1)
    def targets(value):
        return nhwc(value[:4]) if torch.is_tensor(value) else value[:4].transpose(0, 2, 3, 1)
    src, dst = targets(source[1]), targets(destination[1])
    rows = []
    count = min(len(src), 4)
    mask = nhwc((outputs['swap_mask'] * outputs['dst_mask'])[:count])
    reconstructed_src, reconstructed_dst, swapped = (
        nhwc(outputs[key][:count]) for key in ('src', 'dst', 'swap'))
    for i in range(count):
        rows.append(np.concatenate((src[i], reconstructed_src[i], dst[i],
            reconstructed_dst[i], swapped[i], np.repeat(mask[i], 3, axis=-1)), axis=1))
    return np.concatenate(rows, axis=0)


def network_weights_sha256(network):
    """Hash generator weights independent of state-dict order and device.

    Copy at most one tensor to CPU at a time, so evaluation does not need a
    second full model-sized buffer when the network lives on a GPU.
    """
    digest = hashlib.sha256(b'ME-network-weights-v1\0')
    for name, tensor in sorted(network.state_dict().items()):
        metadata = json.dumps({
            'name': name, 'dtype': str(tensor.dtype), 'shape': list(tensor.shape),
        }, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
        raw = tensor.detach().to('cpu').contiguous().reshape(-1).view(torch.uint8).numpy()
        digest.update(len(metadata).to_bytes(8, 'big'))
        digest.update(metadata)
        digest.update(raw.nbytes.to_bytes(8, 'big'))
        digest.update(memoryview(raw))
    return digest.hexdigest()


@torch.inference_mode()
def evaluate(engine, name, src_directory, dst_directory):
    helper_directory = os.environ.get('DFL_WEBUI_PYTHON')
    if not helper_directory:
        helper_directory = str(Path(__file__).resolve().parents[3] / 'webui' / 'python')
    if helper_directory not in sys.path:
        sys.path.insert(0, helper_directory)
    from training_evaluation import (AtomicEvaluationSnapshot, load_evaluation_manifest,
        reconstruction_metrics, swap_metrics)
    manifest_path = os.environ.get('DFL_WEB_EVAL_MANIFEST')
    root = os.environ.get('DFL_WEB_EVAL_ROOT')
    model_key = os.environ.get('DFL_WEB_EVAL_MODEL_KEY')
    if not all((manifest_path, root, model_key)):
        raise ValueError('Evaluation manifest is not configured for this training job')
    evaluation_src = os.environ.get('DFL_WEB_EVAL_SRC')
    evaluation_dst = os.environ.get('DFL_WEB_EVAL_DST')
    if bool(evaluation_src) != bool(evaluation_dst):
        raise ValueError('Evaluation SRC and DST facesets must be configured together')
    try:
        timeout_seconds = int(os.environ.get('DFL_WEB_EVAL_TIMEOUT_SECONDS', '120'))
    except ValueError as error:
        raise ValueError('Evaluation timeout must be 1..3600 seconds') from error
    if not 1 <= timeout_seconds <= 3600:
        raise ValueError('Evaluation timeout must be 1..3600 seconds')
    manifest, samples = load_evaluation_manifest(manifest_path, root, model_key,
        {'src': evaluation_src or src_directory, 'dst': evaluation_dst or dst_directory})
    if manifest['modelName'] != name or manifest['modelClass'] != 'ME':
        raise ValueError('Evaluation manifest does not select this ME model')
    signature = dict(modelClass='ME', archi=engine.config.archi,
        resolution=engine.config.resolution, faceType=engine.config.face_type, dataFormat='NCHW')
    weights_sha256 = network_weights_sha256(engine.network)
    snapshot = AtomicEvaluationSnapshot(root, model_key, manifest['manifestId'], engine.iteration,
        signature, model_weights_sha256=weights_sha256)
    deadline = time.monotonic() + timeout_seconds
    try:
        engine.network.eval()
        for side in ('src', 'dst'):
            for sample in samples[side]:
                if time.monotonic() > deadline:
                    raise TimeoutError(f'ME evaluation exceeded {timeout_seconds} seconds')
                image, full, encoded = read_aligned(sample['path'], engine.config)
                x = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)[None]), device=engine.device)
                outputs = engine.network(x, x)
                def first(key):
                    return outputs[key][0].cpu().numpy().transpose(1, 2, 0)
                reconstruction = first(side)
                prediction_mask = first(side + '_mask')
                metrics = reconstruction_metrics(image, reconstruction, full,
                    np.clip(encoded - 1, 0, 1), prediction_mask)
                variants = dict(input=image, reconstruction=reconstruction,
                    **{'target-mask': full, 'predicted-mask': prediction_mask})
                if side == 'dst':
                    swap = first('swap')
                    variants['swap'] = swap
                    metrics['swap'] = swap_metrics(image, swap, full, first('swap_mask'))
                snapshot.add_sample(sample, variants, metrics)
        summary = snapshot.publish()
    except BaseException:
        snapshot.abort()
        raise
    print(f"[ME evaluation] snapshot {summary['snapshotId']} completed", flush=True)
    return summary


def load_config_options(args):
    """Read either CLI configuration source, including older bridge Namespaces."""
    config_file = getattr(args, 'config', None)
    config_json = getattr(args, 'config_json', None)
    if config_file is not None and config_json is not None:
        raise ValueError('Use only one of --config and --config-json')
    if config_file is not None:
        options = json.loads(Path(config_file).read_text(encoding='utf-8-sig'))
    elif config_json is not None:
        options = json.loads(config_json)
    else:
        return {}
    if not isinstance(options, dict):
        raise ValueError('ME config must be a JSON object')
    return options


def load_training_engine(args):
    """Strict resume by default; training changes require an explicit flag."""
    checkpoint = Path(args.model).resolve() / 'me.pt'
    options = load_config_options(args)
    options.update({field: getattr(args, field) for field in ('archi', 'use_rg', 'use_fp16', 'use_bf16', 'optimizer_on_cpu', 'pretrain', 'resolution', 'batch_size')
                    if getattr(args, field, None) is not None})
    if args.resume:
        if getattr(args, 'initialize_from', None):
            raise ValueError('Cannot initialize pretrained weights while resuming')
        engine = MEEngine.load(checkpoint, args.device)
        requested = MEConfig.from_dict({**engine.config.to_dict(), **options})
        changed = engine.config.changed_fields(requested)
        if changed and not getattr(args, 'allow_config_change', False):
            raise ValueError('Resume config differs from the checkpoint; use --allow-config-change explicitly: '+', '.join(sorted(changed)))
        if changed or getattr(args, 'reset_optimizer', False):
            engine.reconfigure(requested, getattr(args, 'reset_optimizer', False))
            print('[ME config changed] '+', '.join(sorted(changed)), flush=True)
        return engine
    if checkpoint.exists():
        raise FileExistsError('ME checkpoint already exists; select Resume')
    initialize = getattr(args, 'initialize_from', None)
    pretrained = None
    if initialize:
        pretrained_path = Path(initialize)
        if pretrained_path.is_dir():
            pretrained_path = pretrained_path / 'me.pt'
        pretrained = MEEngine.load(pretrained_path, 'cpu')
        options = {**pretrained.config.to_dict(), 'pretrain': False, **options}
    config = MEConfig.from_dict(options)
    engine = MEEngine(config, args.device, args.seed)
    if pretrained is not None:
        config.assert_compatible_network(pretrained.config)
        engine.network.load_state_dict(pretrained.network.state_dict(), strict=True)
        print('[ME initialized] network weights imported; optimizer and iteration start at zero', flush=True)
    return engine


def train_web(args):
    protect_pretrained_parent(args.model)
    with model_write_lock(args.model):
        return _train_web(args)


def _train_web(args):
    name = validate_model_name(args.name)
    if args.steps < 0 or args.save_every < 1 or args.preview_every < 1:
        raise ValueError('steps must be nonnegative; save/preview intervals must be positive')
    backup_every = getattr(args, 'backup_every', 1000)
    backup_keep = getattr(args, 'backup_keep', 3)
    if backup_every < 1 or not 2 <= backup_keep <= 32:
        raise ValueError('backup interval must be positive and retention must keep 2..32 generations')
    if getattr(args, 'target_iterations', 0) < 0:
        raise ValueError('target-iterations must be nonnegative')
    directory = Path(args.model).resolve()
    if (directory / 'tae.pt').exists():
        raise ValueError('Select a separate ME model directory; this directory contains a TAE checkpoint')
    engine = load_training_engine(args)
    if not getattr(args, 'debug_samples', False):
        # Validate the final resume configuration before touching history or saving.
        engine.validate_training_precision()
    heartbeat = TrainingHeartbeat(WebControl._path('DFL_WEB_HEARTBEAT_FILE'), engine.iteration)
    heartbeat.start()
    source_path, destination_path = args.src, args.dst
    if engine.config.pretrain:
        pretraining = getattr(args, 'pretraining_data_dir', None)
        if not pretraining:
            raise ValueError('Pretraining requires --pretraining-data-dir')
        source_path = destination_path = pretraining
    source_data = destination_data = pair = None
    completed = False
    try:
        from .data import PairDataLoader
        with heartbeat.phase('preparing'):
            if not engine.config.pretrain and Path(source_path).resolve() == Path(destination_path).resolve():
                raise ValueError('SRC and DST require independent facesets for identity training')
            source_data = AlignedDataset(source_path, engine.training_config, True, args.seed)
            destination_data = AlignedDataset(destination_path, engine.training_config, False, args.seed + 1)
            if not engine.config.pretrain:
                require_distinct_facesets(source_data, destination_data)
        if engine.data_state and not args.reset_data_state:
            source_data.load_state_dict(engine.data_state['src'])
            destination_data.load_state_dict(engine.data_state['dst'])
        if args.reset_data_state:
            from .replay import HardSampleReplay
            engine.replay = HardSampleReplay(engine.config.retraining_capacity)
        pair = PairDataLoader(source_data, destination_data)
        _run_training(args, engine, name, directory, pair, heartbeat)
        completed = True
    finally:
        try:
            if pair is not None:
                pair.close()
            else:
                for dataset in (source_data, destination_data):
                    if dataset is not None:
                        dataset.close()
        finally:
            heartbeat.close('finished' if completed else 'failed')


def _run_training(args, engine, name, directory, pair, heartbeat, *, stop_at_utc=None,
                  save_interval_seconds=None, save_on_start=True, on_prepared=None):
    model_class = getattr(engine, 'model_class', 'ME')
    checkpoint_name = getattr(engine, 'checkpoint_name', 'me.pt')
    checkpoint = directory / checkpoint_name
    max_minutes = getattr(args, 'max_minutes', 0)
    now = time.monotonic()
    deadline = now + max_minutes * 60 if max_minutes else None
    if stop_at_utc is not None:
        absolute_deadline = now + (stop_at_utc - datetime.now(timezone.utc)).total_seconds()
        deadline = min(deadline, absolute_deadline) if deadline is not None else absolute_deadline
        print(f'[{model_class} deadline] {stop_at_utc.isoformat()}; original cutoff retained', flush=True)
    # Validate actual image/mask decoding before publishing a new model.
    with heartbeat.phase('preparing'):
        next_data_state = pair.checkpoint_snapshot()
        loading = time.perf_counter()
        source, destination = pair.batch()
        load_seconds = time.perf_counter() - loading
    if getattr(args, 'debug_samples', False):
        def sample_grid(batch):
            rows = []
            for index in range(min(len(batch[0]), 4)):
                panels = [batch[0][index], batch[1][index], np.repeat(batch[2][index], 3, axis=0),
                          np.repeat(batch[3][index] / 3., 3, axis=0)]
                rows.append(np.concatenate(panels, axis=2).transpose(1, 2, 0))
            return np.concatenate(rows, axis=0)
        source_grid, destination_grid = sample_grid(source), sample_grid(destination)
        atomic_image(directory / 'debug-src.png', source_grid)
        atomic_image(directory / 'debug-dst.png', destination_grid)
        preview_path = WebControl._path('DFL_WEB_PREVIEW_FILE')
        if preview_path is not None:
            atomic_image(preview_path, np.concatenate([source_grid, destination_grid], axis=0))
        print('[ME sample debug] wrote warped/target/full/priority-mask grids; no optimizer update', flush=True)
        return
    controls = WebControl()
    directory.mkdir(parents=True, exist_ok=True)
    history_path = directory / HISTORY_FILE
    history_start = 1
    if getattr(args, 'resume', False):
        with heartbeat.phase('preparing'):
            metadata_path = directory / 'metadata.json'
            metadata = {}
            if metadata_path.is_file():
                metadata = json.loads(metadata_path.read_text(encoding='utf-8-sig'))
                if not isinstance(metadata, dict) or metadata.get('checkpoint', checkpoint_name) != checkpoint_name:
                    raise ValueError('Inconsistent checkpoint metadata')
                history_start = metadata.get('historyFirstIteration', 1)
            if not history_path.exists() and engine.iteration:
                if 'historyFirstIteration' in metadata and history_start <= engine.iteration:
                    raise ValueError('Previously recorded loss history is missing; recover it before resuming')
                history_start = engine.iteration + 1
                print(f'[{model_class} history] missing prior log; recording from iteration {history_start}', flush=True)
            archived = reconcile_history(history_path, engine.iteration, first_iteration=history_start)
            if archived is not None:
                print(f'[{model_class} history] unsaved tail preserved in {archived.name}', flush=True)
            heartbeat.update(savedIteration=engine.iteration,
                             savedAt=metadata.get('savedAt') if metadata.get('iteration') == engine.iteration else None)
    elif history_path.exists() or history_path.is_symlink():
        raise FileExistsError('New training requires a directory without an existing loss history')
    if on_prepared is not None:
        on_prepared()
    loss_console = LossConsole()

    pool = None
    pending = {}

    def drain(kind=None, *, ready=False):
        for key, task in list(pending.items()):
            if (kind is None or kind == key) and (not ready or task.done()):
                del pending[key]
                task.result()

    def save(*, background=False, rotate=False):
        drain('save')
        loss_console.flush_latest()
        with heartbeat.phase('saving'):
            started = time.perf_counter()
            # TAE materializes dataset-sized exposure counters only here. The
            # bookmark still precedes any loaded but not yet consumed pair.
            iteration = engine.iteration
            state = next_data_state.materialize()
            metadata = dict(format=getattr(engine, 'checkpoint_format', 'me-pytorch'), version=1,
                schemaVersion=1, name=name, model_class=model_class, modelClass=model_class, iteration=engine.iteration,
                historyFirstIteration=history_start,
                config=engine.config.to_dict(), checkpoint=checkpoint_name,
                **(engine.metadata() if hasattr(engine, 'metadata') else {}))
            write = engine.prepare_save(checkpoint, state) if background else lambda: engine.save(checkpoint, state)

            def commit():
                metadata['savedAt'] = utc_now()
                if model_class == 'TAE' and hasattr(engine, 'prepare_save'):
                    _publish_tae(checkpoint, write, metadata)
                else:
                    write()
                    atomic_json(directory / 'metadata.json', metadata)
                heartbeat.update(savedAt=metadata['savedAt'], savedIteration=iteration,
                                 lastSaveSeconds=time.perf_counter() - started)
                print(f'[{model_class} saved] iteration={iteration} checkpoint={checkpoint}', flush=True)
                if rotate:
                    try:
                        backup('automatic', iteration)
                    except Exception as error:
                        print(f'[{model_class} automatic backup] failed: {error}', flush=True)
            if background:
                pending['save'] = pool.submit(commit)
            else:
                commit()

    def backup(kind, snapshot_iteration=None):
        if not getattr(engine, 'supports_backup', True):
            raise ValueError(f'{model_class} does not support backup generations')
        if snapshot_iteration is None:
            loss_console.finish_line()
        with heartbeat.phase('backup') if snapshot_iteration is None else nullcontext():
            started = time.perf_counter()
            try:
                iteration = engine.iteration if snapshot_iteration is None else snapshot_iteration
                result = create_backup(directory, iteration, kind=kind,
                                       keep=getattr(args, 'backup_keep', 3), family=model_class,
                                       **({'concurrent_history': True} if snapshot_iteration is not None else {}))
            except Exception as error:
                heartbeat.update(backupError=str(error)[:512] or type(error).__name__)
                raise
            heartbeat.update(backupIteration=iteration, backupError=None,
                             lastBackupSeconds=time.perf_counter() - started)
            print(f"[{model_class} backup] {result['id']} iteration={iteration}", flush=True)

    def preview(*, background=False):
        drain('preview')
        with heartbeat.phase('preview'):
            started = time.perf_counter()
            # Only four faces per side are published. The network stays on the
            # training thread, PNG compression and file I/O have no GPU state.
            def visible(batch):
                return tuple(x[:4] for x in batch) if model_class == 'TAE' and hasattr(engine, 'prepare_save') else batch
            value = make_preview(engine, visible(source), visible(destination))
            targets = [directory / 'preview.png']
            if controls.preview is not None:
                targets.append(controls.preview)
            def publish():
                atomic_images(targets, value)
                heartbeat.update(lastPreviewSeconds=time.perf_counter() - started)
            if background:
                pending['preview'] = pool.submit(publish)
            else:
                publish()

    print(f"[{model_class} PyTorch] device={engine.device} model={name} resolution={engine.config.resolution} batch={engine.config.batch_size}", flush=True)
    print(f'[{model_class} resume] iteration={engine.iteration}', flush=True)
    if save_on_start or (history_start > 1 and not history_path.exists()):
        save()
    preview()
    next_save_at = now + save_interval_seconds if save_interval_seconds is not None else None
    backup_every = getattr(args, 'backup_every', None if model_class == 'TAE' else 1000)
    heartbeat.update(phase='training')
    # Count startup batch I/O and subsequent batch, save and preview time.
    # Exclude model initialization and the final shutdown save.
    loop_start = time.perf_counter() - load_seconds
    completed = 0
    stopping = False
    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True
    previous_interrupt = signal.signal(signal.SIGINT, request_stop)
    try:
        if (model_class == 'TAE' and hasattr(engine, 'prepare_save')
                and engine.device.type == 'cuda' and os.getenv('DFL_TAE_ASYNC_IO', '1') != '0'):
            pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='tae-publish')
        while (args.steps == 0 or completed < args.steps) and (not getattr(args, 'target_iterations', 0) or engine.iteration < args.target_iterations):
            drain(ready=True)
            if deadline is not None and time.monotonic() >= deadline:
                print(f'[{model_class} stopping] configured wall-clock budget reached', flush=True)
                break
            if stopping:
                save()
                preview()
                print(f'[{model_class} stopped] checkpoint saved successfully', flush=True)
                return
            for request in controls.poll():
                operation = request['operation']
                try:
                    drain()
                    if operation in ('save', 'close', 'backup'):
                        save()
                    if operation == 'backup':
                        backup('manual')
                    if operation in ('preview', 'close'):
                        preview()
                    if operation == 'evaluate':
                        if not getattr(engine, 'supports_evaluation', True):
                            raise ValueError(f'{model_class} does not use the ME evaluation manifest format')
                        loss_console.finish_line()
                        with heartbeat.phase('evaluate'):
                            evaluate(engine, name, args.src, args.dst)
                    controls.complete(request, engine, checkpoint)
                except Exception as error:
                    controls.complete(request, engine, checkpoint, error)
                    if operation in ('save', 'close'):
                        raise
                    print(f'[{model_class} {operation}] failed: {error}', flush=True)
                if operation == 'close':
                    print(f'[{model_class} stopped] checkpoint saved successfully', flush=True)
                    return
            # Only speculate when another step is possible. A prefetched
            # pair remains outside the sampler until batch() consumes it.
            target = getattr(args, 'target_iterations', 0)
            if ((not args.steps or completed + 1 < args.steps)
                    and (not target or engine.iteration + 1 < target)):
                pair.prefetch_next(engine.device)
            start = time.perf_counter()
            result = engine.train_step(source, destination)
            elapsed = time.perf_counter() - start
            completed += 1
            rate = completed / max(1e-9, time.perf_counter() - loop_start)
            heartbeat.update(iteration=engine.iteration, progressed=True,
                             wallIterationsPerHour=3600 * rate,
                             pairedSamplesPerSecond=2 * engine.config.batch_size * rate,
                             lastLoadSeconds=load_seconds, lastStepSeconds=elapsed,
                             **training_telemetry(pair, engine))
            next_data_state = pair.checkpoint_snapshot()
            with history_path.open('a', encoding='utf-8') as history:
                history.write(json.dumps({**result, 'seconds': elapsed, 'at': utc_now()}) + '\n')
            loss_console.update(engine.iteration, elapsed, result['src_loss'], result['dst_loss'])
            periodic = (engine.iteration % args.save_every == 0 if next_save_at is None
                        else time.monotonic() >= next_save_at)
            automatic_backup = (getattr(engine, 'supports_backup', True) and
                                (periodic if backup_every is None else engine.iteration % backup_every == 0))
            if periodic or automatic_backup:
                save(background=pool is not None, rotate=automatic_backup and pool is not None)
                if periodic and next_save_at is not None:
                    next_save_at = time.monotonic() + save_interval_seconds
            if automatic_backup and pool is None:
                try:
                    backup('automatic')
                except Exception as error:
                    # The primary checkpoint is already durable. Do not discard
                    # an otherwise healthy long run because rotation failed.
                    print(f'[{model_class} automatic backup] failed: {error}', flush=True)
            if engine.iteration % args.preview_every == 0:
                preview(background=pool is not None)
            if ((args.steps and completed >= args.steps) or
                    (getattr(args, 'target_iterations', 0) and engine.iteration >= args.target_iterations) or
                    (deadline is not None and time.monotonic() >= deadline)):
                break
            with heartbeat.phase('loading'):
                loading = time.perf_counter()
                source, destination = pair.batch()
                load_seconds = time.perf_counter() - loading
    except KeyboardInterrupt:
        loss_console.flush_latest()
        print(f'[{model_class} stopping] saving current state after interrupt', flush=True)
        save()
        preview()
        print(f'[{model_class} stopped] checkpoint saved successfully', flush=True)
        return
    finally:
        loss_console.finish_line()
        signal.signal(signal.SIGINT, previous_interrupt)
        if pool is not None:
            pool.shutdown(wait=True)
            drain()
    save()
    preview()
