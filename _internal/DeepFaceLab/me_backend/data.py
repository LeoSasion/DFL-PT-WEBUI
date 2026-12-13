"""Aligned loose/packed facesets with reproducible CPU loading and prefetch.

Only consumed batches advance the checkpoint RNG. Workers receive immutable
sample plans, so their scheduling and already-prefetched results do not change
the next batch after save/resume.
"""
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
import copy
from dataclasses import dataclass
import hashlib
import multiprocessing
import os
from pathlib import Path
import zipfile
import cv2
import numpy as np
from DFLIMG import DFLIMG
from facelib import FaceType, LandmarksProcessor
from core.imagelib.warp import gen_warp_params, warp_by_params
from .batch_timing import measure_pair, timed_decode
from .data_augmentation import (
    CT_MODES, REFERENCE_CT_MODES, distort_input, rotate_lab_color, transfer_color,
)

FACE_TYPES = dict(h=FaceType.HALF, mf=FaceType.MID_FULL, f=FaceType.FULL,
                 wf=FaceType.WHOLE_FACE, head=FaceType.HEAD)


@dataclass(frozen=True)
class _ImageReference:
    path: str
    packed_sample: object = None


@dataclass(frozen=True)
class _DecodedAligned:
    """One read/decode shared by validation and alignment, never a dataset cache."""
    name: str
    payload: bytes
    image: object
    face_type: object
    dfl: object
    packed: object
    metadata: dict


def decode_aligned(path, *, include_metadata=False):
    """Read an aligned sample once, including virtual PAK/ZIP members.

    Loose JPEGs retain IMREAD_UNCHANGED (including grayscale rejection and
    EXIF behavior); packed samples retain their existing IMREAD_COLOR policy.
    Packed training metadata remains authoritative. Embedded metadata is parsed
    only when the TAE startup identity/holdout policy asks for it.
    """
    packed = path.packed_sample if isinstance(path, _ImageReference) else (
        path if hasattr(path, 'read_raw_file') else None)
    name = path.path if isinstance(path, _ImageReference) else str(path)
    if packed is None:
        try:
            payload = Path(name).read_bytes()
        except OSError as error:
            raise ValueError(f'{name}: missing DFL aligned metadata') from error
        dfl = DFLIMG.load(name, loader_func=lambda _: payload)
        if dfl is None or not dfl.has_data():
            raise ValueError(f'{name}: missing DFL aligned metadata')
        try:
            image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_UNCHANGED)
        except cv2.error:
            # DFLJPG.get_img()/cv2_imread previously returned None on decoder
            # errors. Keep malformed loose samples on the ValueError path so
            # TAE pretraining can record/exclude them and continue scanning.
            image = None
        source_type = FaceType.fromString(dfl.get_face_type())
        metadata = dfl.get_dict()
    else:
        payload = packed.read_raw_file()
        image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
        source_type = FaceType(packed.face_type)
        dfl = DFLIMG.load(name, loader_func=lambda _: payload) if include_metadata else None
        metadata = dfl.get_dict() if dfl is not None and dfl.has_data() else {}
    return _DecodedAligned(name, payload, image, source_type, dfl, packed, metadata)


def read_aligned(path, config, *, decoded=None, include_masks=True):
    """Align a decoded face; image-only consumers skip unused mask work.

    Image, landmarks, crop type and supplied XSeg data retain the same input
    validation. Return the usual triple, with None masks when not requested.
    """
    decoded = timed_decode(decode_aligned, path) if decoded is None else decoded
    name, image, source_type = decoded.name, decoded.image, decoded.face_type
    dfl, packed = decoded.dfl, decoded.packed
    if packed is None:
        landmarks = dfl.get_landmarks()
        full = dfl.get_xseg_mask()
        eyebrows = dfl.get_eyebrows_expand_mod()
    else:
        landmarks = packed.landmarks
        full = packed.get_xseg_mask()
        eyebrows = packed.eyebrows_expand_mod
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f'{name}: invalid BGR image')
    byte_image = image.dtype == np.uint8
    image = np.divide(image, np.float32(255), dtype=np.float32)
    landmarks = np.asarray(landmarks, dtype=np.float32)
    if landmarks.shape != (68,2) or not np.isfinite(landmarks).all():
        raise ValueError(f'{name}: expected finite 68-point landmarks')
    if source_type == FaceType.MARK_ONLY:
        raise ValueError(f'{name}: mark_only is not an aligned crop')
    if full is not None and (not np.isfinite(full).all() or full.ndim not in (2, 3) or
                            0 in full.shape[:2] or (full.ndim == 3 and full.shape[2] != 1)):
        raise ValueError(f'{name}: invalid XSeg mask')
    if not include_masks and full is None:
        # Preserve the hull path's eyebrow-metadata validation without
        # allocating or rasterizing its full-resolution mask.
        LandmarksProcessor.expand_eyebrows(landmarks, eyebrows)
    if include_masks:
        if full is None:
            full = LandmarksProcessor.get_image_hull_mask(image.shape,landmarks,eyebrows)
        elif full.shape[:2] != image.shape[:2]:
            full = cv2.resize(full, image.shape[1::-1], interpolation=cv2.INTER_CUBIC)[...,None]
        full = np.clip(full,0,1).reshape(*image.shape[:2], 1)
        # Only nonzero face pixels above the priority threshold overwrite
        # the base mask. Mouth takes precedence where it overlaps the eyes.
        encoded = full.astype(np.result_type(full.dtype, np.float32))
        inside = full != 0
        for offset, draw in ((1, LandmarksProcessor.get_image_eye_mask),
                             (2, LandmarksProcessor.get_image_mouth_mask)):
            priority = draw(image.shape, landmarks)
            np.clip(priority, 0, 1, out=priority)
            np.add(priority, offset, out=encoded, where=inside & (priority > .1))
    target_type = FACE_TYPES[config.face_type]
    size = config.resolution
    if source_type == target_type:
        if image.shape[:2] == (size, size):
            # All outputs already own separate storage at the requested size.
            if not byte_image:
                np.clip(image, 0, 1, out=image)
            return (image, full, encoded) if include_masks else (image, None, None)
        def align(x, interpolation, border):
            return cv2.resize(x,(size,size),interpolation=interpolation)
    else:
        matrix = LandmarksProcessor.get_transform_mat(landmarks,size,target_type)
        def align(x, interpolation, border):
            return cv2.warpAffine(x,matrix,(size,size),flags=interpolation,borderMode=border)
    image = align(image,cv2.INTER_CUBIC,cv2.BORDER_REPLICATE)
    np.clip(image, 0, 1, out=image)
    if not include_masks:
        return image, None, None
    full = align(full,cv2.INTER_LINEAR,cv2.BORDER_CONSTANT).reshape(size,size,1)
    encoded = align(encoded,cv2.INTER_LINEAR,cv2.BORDER_CONSTANT).reshape(size,size,1)
    return image, full, encoded


def _load_inventory(directory, *, allow_large=False):
    from samplelib.PackedFaceset import PackedFaceset, _member
    original = Path(directory).resolve()
    archive = original if original.is_file() and original.suffix.lower() in ('.pak', '.zip') else None
    root = archive.parent if archive else original
    if not root.is_dir():
        raise ValueError(f'Aligned dataset directory does not exist: {directory}')
    samples = PackedFaceset.load(root, archive_path=archive, allow_large=allow_large)
    if samples is not None:
        if not samples:
            raise ValueError(f'Packed aligned faceset is empty: {directory}')
        archive_path = Path(samples[0]._filename_offset_size[0]).resolve()
        samples = sorted(samples, key=_member)
        references = [_ImageReference(str(root.joinpath(*_member(sample).split('/'))), sample)
                      for sample in samples]
        info = archive_path.stat()
        inventory = [('packed', archive_path.name, info.st_size, info.st_mtime_ns,
                      tuple(_member(sample) for sample in samples))]
    else:
        if archive:
            raise FileNotFoundError(f'Packed aligned faceset not found: {archive}')
        paths = sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg'))
        if not paths:
            raise ValueError(f'No aligned JPG images or faceset PAK/ZIP in {directory}')
        references = [_ImageReference(str(p)) for p in paths]
        # Flat directories retain the earlier checkpoint fingerprint exactly.
        inventory = []
        for path in paths:
            info = path.stat()
            inventory.append((path.relative_to(root).as_posix(), info.st_size, info.st_mtime_ns))
    fingerprint = hashlib.sha256(repr(inventory).encode()).hexdigest()
    return root, references, fingerprint


def _face_digests(dataset):
    """Hash raw JPG bytes once, keeping a single handle per packed inventory."""
    from samplelib.PackedFaceset import _member
    with ExitStack() as handles:
        archive = None
        for reference in dataset._references:
            sample = reference.packed_sample
            if sample is None:
                with open(reference.path, 'rb') as stream:
                    digest = hashlib.file_digest(stream, 'sha256')
            else:
                name, offset, size = sample._filename_offset_size
                if offset == size == -1:
                    if archive is None:
                        archive = handles.enter_context(zipfile.ZipFile(name))
                    with archive.open(_member(sample)) as stream:
                        digest = hashlib.file_digest(stream, 'sha256')
                else:
                    if archive is None:
                        archive = handles.enter_context(open(name, 'rb'))
                    archive.seek(offset)
                    digest = hashlib.sha256()
                    remaining = size
                    while remaining > 0:
                        block = archive.read(min(remaining, 1024 * 1024))
                        if not block:
                            raise ValueError('Truncated packed faceset')
                        digest.update(block)
                        remaining -= len(block)
            yield digest.digest()


def require_distinct_facesets(source, destination):
    """Reject byte-identical aligned samples across normal training roles."""
    small, large = sorted((source, destination), key=lambda data: len(data._references))
    known = set(_face_digests(small))
    if any(digest in known for digest in _face_digests(large)):
        raise ValueError('SRC and DST share aligned image content; use independent facesets for identity training')


def _yaw(reference):
    sample = reference.packed_sample
    if sample is not None:
        angles = sample.get_pitch_yaw_roll()
    else:
        dfl = DFLIMG.load(reference.path)
        if dfl is None or not dfl.has_data():
            raise ValueError(f'{reference.path}: missing DFL aligned metadata')
        landmarks = np.asarray(dfl.get_landmarks(), dtype=np.float32)
        if landmarks.shape != (68, 2) or not np.isfinite(landmarks).all():
            raise ValueError(f'{reference.path}: expected finite 68-point landmarks')
        angles = dfl.get_dict().get('pitch_yaw_roll')
        if angles is None:
            angles = LandmarksProcessor.estimate_pitch_yaw_roll(landmarks, size=dfl.get_shape()[1])
    if np.asarray(angles).shape != (3,) or not np.isfinite(angles).all():
        raise ValueError(f'{reference.path}: invalid pitch/yaw/roll metadata')
    return -float(angles[1])


def _initialize_worker():
    cv2.setNumThreads(1)


def _process_sample(reference, config, source, seed, warp_seed, color_reference):
    image, full, encoded = read_aligned(reference, config)
    rnd, warp_rnd = np.random.RandomState(seed), np.random.RandomState(warp_seed)
    flip = config.random_src_flip if source else config.random_dst_flip
    params = gen_warp_params(config.resolution, flip, rotation_range=[-3, 3],
                             scale_range=[-.05, .05], rnd_state=rnd, warp_rnd_state=warp_rnd,
                             generate_warp=config.random_warp)
    def warp(value, random_warp=False, mask=False):
        return warp_by_params(params, value, random_warp, True, True, not mask,
                              cv2.INTER_LINEAR if mask else cv2.INTER_CUBIC)
    mode = getattr(config, 'ct_mode', 'none')
    if not source and mode not in ('fs-aug', 'cc-aug'):
        mode = 'none'
    reference_image = (read_aligned(color_reference, config, include_masks=False)[0]
                       if color_reference is not None else None)
    colored = transfer_color(image, mode, reference_image, seed)
    distorted = distort_input(colored, config, seed ^ 0x31415926)
    target_image, input_image = colored, distorted
    if config.random_hsv_power:
        amount = config.random_hsv_power
        hue = rnd.randint(-max(1, int(360 * amount * .5)), max(1, int(360 * amount * .5)) + 1)
        saturation, value = (rnd.random() - .5) * amount, (rnd.random() - .5) * amount
        def hsv(value_image):
            h, s, v = cv2.split(cv2.cvtColor(value_image, cv2.COLOR_BGR2HSV))
            return np.clip(cv2.cvtColor(cv2.merge(((h + hue) % 360,
                np.clip(s + saturation, 0, 1), np.clip(v + value, 0, 1))), cv2.COLOR_HSV2BGR), 0, 1)
        shared_image = input_image is target_image
        target_image = hsv(target_image)
        # Preserve local ME's destination policy: HSV only changes its target.
        if source:
            input_image = target_image if shared_image else hsv(input_image)
    # With no input distortion or nonlinear warp, both RGB paths consume the
    # same object. Reuse deterministic transforms; public outputs still own
    # separate arrays so changing a warped input cannot alter its target.
    shared_image = not config.random_warp and input_image is target_image
    target = np.clip(warp(target_image), 0, 1)
    if not shared_image:
        warped = np.clip(warp(input_image, config.random_warp), 0, 1)
    if getattr(config, 'random_color', False):
        target = rotate_lab_color(target, seed)
        if not shared_image:
            warped = rotate_lab_color(warped, seed)
    if shared_image:
        warped = target.copy()
    result = (warped, target, np.clip(warp(full, mask=True), 0, 1), warp(encoded, mask=True))
    if not all(np.isfinite(value).all() for value in result):
        raise ValueError(f'{reference.path}: nonfinite ME batch sample')
    return result


def _stack_batch(samples):
    # Write HWC views directly into owned contiguous NCHW storage. Stacking HWC
    # first would allocate and copy a second full batch just to change layout.
    result = []
    for items in zip(*samples):
        height, width, channels = items[0].shape
        batch = np.empty((len(items), channels, height, width), dtype=np.float32)
        np.stack([item.transpose(2, 0, 1) for item in items], out=batch, casting='unsafe')
        result.append(batch)
    return tuple(result)


@dataclass(frozen=True)
class _PreparedBatch:
    samples: tuple
    rng: object
    indexes: tuple = ()


@dataclass(frozen=True)
class _SamplerCheckpoint:
    state: dict

    def materialize(self):
        return copy.deepcopy(self.state)


@dataclass(frozen=True)
class _PairCheckpoint:
    source: object
    destination: object

    def materialize(self):
        return dict(src=self.source.materialize(), dst=self.destination.materialize())


class AlignedDataset:
    def __init__(self, directory, config, source, seed):
        self.config, self.source = config, bool(source)
        self.directory, self._references, self.fingerprint = _load_inventory(
            directory, allow_large=getattr(config, 'allow_large_faceset', False))
        self.paths = [Path(reference.path) for reference in self._references]
        mode = getattr(config, 'ct_mode', 'none')
        if mode not in CT_MODES:
            raise ValueError(f'Unsupported ME ct_mode: {mode}')
        self._requires_reference = self.source and mode in REFERENCE_CT_MODES
        self._color_reference = None
        self._saved_reference_fingerprint = None
        self._workers = getattr(config, 'data_workers', 0)
        if type(self._workers) is not int or not 0 <= self._workers <= 32:
            raise ValueError('data_workers must be an integer between 0 and 32')
        self._executor = None
        self._pending = deque()
        self._scheduled_rng = None
        self.closed = False
        self.rng = np.random.default_rng(seed)
        self.yaw_groups = None
        if getattr(config, 'uniform_yaw', False):
            bins = {}
            boundaries = np.linspace(-1.2, 1.2, 128)
            for index, reference in enumerate(self._references):
                bin_id = int(np.clip(np.searchsorted(boundaries, _yaw(reference), side='right') - 1, 0, 127))
                bins.setdefault(bin_id, []).append(index)
            self.yaw_groups = tuple(tuple(bins[key]) for key in sorted(bins))

    def state_dict(self):
        state = dict(fingerprint=self.fingerprint, rng=copy.deepcopy(self.rng.bit_generator.state))
        if self._requires_reference:
            state['reference_fingerprint'] = (self._color_reference.fingerprint if self._color_reference
                                               else self._saved_reference_fingerprint)
        return state

    def checkpoint_snapshot(self):
        """Capture the next unconsumed batch without changing state_dict's API."""
        return _SamplerCheckpoint(self.state_dict())

    def load_state_dict(self, state):
        if state['fingerprint'] != self.fingerprint:
            raise ValueError('Aligned dataset changed since checkpoint; use --reset-data-state intentionally')
        reference_fingerprint = state.get('reference_fingerprint')
        if self._requires_reference and self._color_reference is not None and reference_fingerprint not in (None, self._color_reference.fingerprint):
            raise ValueError('DST color reference dataset changed since checkpoint')
        next_rng = np.random.default_rng(0)
        next_rng.bit_generator.state = copy.deepcopy(state['rng'])
        self._stop_prefetch()
        self.rng = next_rng
        self._saved_reference_fingerprint = reference_fingerprint
        self.closed = False

    def set_color_reference(self, dataset):
        if self._saved_reference_fingerprint not in (None, dataset.fingerprint):
            raise ValueError('DST color reference dataset changed since checkpoint')
        if self._color_reference is not dataset:
            self._stop_prefetch()
            self._color_reference = dataset

    def _plan_batch(self, rng):
        if self._requires_reference and self._color_reference is None:
            raise ValueError('Source color transfer requires a DST reference dataset; use PairDataLoader')
        plan = []
        for _ in range(self.config.batch_size):
            if self.yaw_groups is None:
                index = int(rng.integers(len(self._references)))
            else:
                group = self.yaw_groups[int(rng.integers(len(self.yaw_groups)))]
                index = group[int(rng.integers(len(group)))]
            seed, warp_seed = int(rng.integers(2**31)), int(rng.integers(2**31))
            reference = None
            if self._requires_reference:
                reference = self._color_reference._references[int(rng.integers(len(self._color_reference._references)))]
            plan.append((self._references[index], self.config, self.source, seed, warp_seed, reference))
        return plan

    def _schedule(self):
        if self._executor is None:
            self._executor = ProcessPoolExecutor(max_workers=self._workers,
                mp_context=multiprocessing.get_context('spawn'), initializer=_initialize_worker)
            self._scheduled_rng = np.random.default_rng(0)
            self._scheduled_rng.bit_generator.state = copy.deepcopy(self.rng.bit_generator.state)
        # At most two batches hold arrays or in-flight work, even for 32 workers.
        while len(self._pending) < 2:
            plan = self._plan_batch(self._scheduled_rng)
            futures = [self._executor.submit(_process_sample, *arguments) for arguments in plan]
            self._pending.append((futures, copy.deepcopy(self._scheduled_rng.bit_generator.state)))

    def _prepare_batch(self):
        """Read and transform on a private RNG. Only the consumer commits it."""
        next_rng = np.random.default_rng(0)
        next_rng.bit_generator.state = copy.deepcopy(self.rng.bit_generator.state)
        plan = self._plan_batch(next_rng)
        result = _stack_batch([_process_sample(*arguments) for arguments in plan])
        return _PreparedBatch(result, next_rng)

    def _commit_batch(self, rng, indexes):
        self.rng.bit_generator.state = copy.deepcopy(rng.bit_generator.state)

    def _materialize(self, prepared):
        # A device-backed dataset only prepares CPU sampling decisions on
        # workers. Run its tensor operations on the trainer's current stream.
        return prepared.samples

    def batch(self):
        if self.closed:
            raise RuntimeError('AlignedDataset is closed')
        if not self._workers:
            prepared = self._prepare_batch()
            samples = self._materialize(prepared)
            self._commit_batch(prepared.rng, prepared.indexes)
            return samples
        try:
            self._schedule()
            futures, next_state = self._pending.popleft()
            result = _stack_batch([future.result() for future in futures])
            self.rng.bit_generator.state = next_state
            self._schedule()
            return result
        except BaseException:
            self.close()
            raise

    @property
    def worker_pids(self):
        processes = getattr(self._executor, '_processes', None) or {}
        return tuple(process.pid for process in processes.values())

    def _stop_prefetch(self):
        for futures, _ in self._pending:
            for future in futures:
                future.cancel()
        self._pending.clear()
        executor, self._executor = self._executor, None
        self._scheduled_rng = None
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    def close(self):
        self.closed = True
        self._stop_prefetch()

    def __enter__(self):
        if self.closed:
            raise RuntimeError('AlignedDataset is closed')
        return self

    def __exit__(self, *_):
        self.close()


def _prefetch_budget(config):
    # 2 sides, each with two RGB and two mask arrays in float32. Leave room
    # for the current pair, temporary HWC images and per-sample transforms.
    pair_bytes = 2 * (3 + 3 + 1 + 1) * 4 * config.resolution ** 2 * config.batch_size
    return _host_budget(pair_bytes)


def _host_budget(pair_bytes):
    if pair_bytes > 256 * 2**20:
        return False
    try:
        import psutil
    except ImportError:
        return False
    try:
        return (len(psutil.Process().cpu_affinity()) >= 4
                and psutil.virtual_memory().available >= 2 * 2**30 + 6 * pair_bytes)
    except (AttributeError, OSError, ValueError, NotImplementedError, psutil.Error):
        return False


class PairDataLoader:
    """Coordinate SRC color references while preserving each side's RNG state."""
    def __init__(self, source_data, destination_data):
        if not source_data.source or destination_data.source:
            raise ValueError('PairDataLoader requires SRC followed by DST datasets')
        if (source_data.config.resolution, source_data.config.batch_size) != (
                destination_data.config.resolution, destination_data.config.batch_size):
            raise ValueError('SRC and DST batch sizes and resolutions must match')
        self.source_data, self.destination_data = source_data, destination_data
        source_data.set_color_reference(destination_data)
        self._pool = None
        self._next_pair = None
        self._pool_failed = False

    def _can_prefetch(self):
        return _prefetch_budget(self.source_data.config)

    def prefetch_next(self, device):
        """Overlap one CPU pair with this GPU step, without advancing either sampler."""
        if (self._next_pair is not None or self._pool_failed
                or str(getattr(device, 'type', device)).partition(':')[0] != 'cuda'
                or os.getenv('DFL_TRAIN_PREFETCH', 'auto').strip().lower() not in ('auto', '1', 'true', 'on')
                or any(side.closed or side._workers for side in (self.source_data, self.destination_data))
                or not self._can_prefetch()):
            return False
        try:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='dfl-prefetch')
            self._next_pair = (self._pool.submit(self.source_data._prepare_batch),
                               self._pool.submit(self.destination_data._prepare_batch))
        except (RuntimeError, OSError):
            # Thread creation is optional. A read/decode error, in contrast,
            # must surface at batch() and must not be silently retried.
            self._pool_failed = True
            self._stop_prefetch()
            return False
        return True

    def _stop_prefetch(self):
        self._next_pair = None
        pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)

    def batch(self):
        source_rng = copy.deepcopy(self.source_data.rng.bit_generator.state)
        destination_rng = copy.deepcopy(self.destination_data.rng.bit_generator.state)
        try:
            if self._next_pair is not None:
                self.last_batch_timing = {}
                source, destination = (future.result() for future in self._next_pair)
                self._next_pair = None
                samples = self.source_data._materialize(source), self.destination_data._materialize(destination)
                self.source_data._commit_batch(source.rng, source.indexes)
                self.destination_data._commit_batch(destination.rng, destination.indexes)
                # The parent measures only the remaining wait. Clear the
                # synchronous first batch's breakdown from the heartbeat.
                self.last_batch_timing = dict(lastReadSeconds=None, lastPreprocessSeconds=None)
                return samples
            with measure_pair(self):
                return self.source_data.batch(), self.destination_data.batch()
        except BaseException:
            # The trainer did not receive a pair. Save/resume must therefore
            # still point at its first unconsumed batch on both sides.
            try:
                self.close()
            finally:
                self.source_data.rng.bit_generator.state = source_rng
                self.destination_data.rng.bit_generator.state = destination_rng
            raise

    def state_dict(self):
        return dict(src=self.source_data.state_dict(), dst=self.destination_data.state_dict())

    def checkpoint_snapshot(self):
        """Capture after consuming a pair, before loading its successor.

        Materialize at save time. TAE snapshots support at most one subsequently
        loaded, unconsumed pair; the bridge renews this bookmark after each step.
        """
        return _PairCheckpoint(self.source_data.checkpoint_snapshot(),
                               self.destination_data.checkpoint_snapshot())

    def load_state_dict(self, state):
        self._stop_prefetch()
        self.source_data.load_state_dict(state['src'])
        self.destination_data.load_state_dict(state['dst'])

    def close(self):
        self._stop_prefetch()
        try:
            self.source_data.close()
        finally:
            self.destination_data.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
