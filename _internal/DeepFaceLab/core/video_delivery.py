"""Commit verified video pairs and receipts together, retaining the preceding files."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import uuid

from .media_timeline import encode_sequence, file_sha256
from .merge_sequence import validate_merge_sequence


MODES = {
    'standard': ('mp4',), 'lossless': ('mp4',), 'avi': ('avi',),
    'mov-lossless': ('mov',), 'master': ('nut',), 'quality': ('nut', 'mp4'),
}
PENDING = '.video-delivery-pending.json'


def _videos(mode):
    return tuple(f'{base}.{ext}' for ext in MODES[mode] for base in ('result', 'result_mask'))


def _members(mode):
    return tuple(name + suffix for name in _videos(mode) for suffix in ('', '.media.json'))


def _plain(path):
    if path.is_symlink() or path.is_junction():
        raise ValueError('Refusing a redirected video delivery path: ' + path.name)
    return path


@contextmanager
def _locked(workspace):
    root = _plain(Path(workspace)).resolve(strict=True)
    lock = _plain(root / '.video-delivery.lock')
    # Keep the lock file. The OS releases the descriptor on process exit.
    with lock.open('a+b') as stream:
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError('Another video export or recovery is running') from exc
        yield root


def _digest(target):
    if not _plain(target).exists():
        return None
    if not target.is_file():
        raise ValueError('Video delivery requires a regular file: ' + target.name)
    return file_sha256(target)


def _inventory(root, members):
    return {name: digest for name in members if (digest := _digest(root / name)) is not None}


def _sync(path):
    with path.open('r+b') as stream:
        os.fsync(stream.fileno())


def _copy(source, destination, expected):
    shutil.copyfile(_plain(source), destination)
    _sync(destination)
    if _digest(destination) != expected:
        raise ValueError('Video delivery backup changed: ' + source.name)


def _recover(root):
    """Resolve an interrupted group even if its sources are no longer available."""
    marker = _plain(root / PENDING)
    if not marker.exists():
        return False
    if not marker.is_file() or marker.stat().st_size > 16384:
        raise ValueError('Invalid video delivery journal')
    journal = json.loads(marker.read_text(encoding='utf-8'))
    if (not isinstance(journal, dict) or type(journal.get('schemaVersion')) is not int or journal['schemaVersion'] != 1
            or not isinstance(journal.get('mode'), str) or journal['mode'] not in MODES
            or not isinstance(journal.get('id'), str) or not re.fullmatch('[a-f0-9]{32}', journal['id'])):
        raise ValueError('Invalid video delivery journal')
    names = _members(journal['mode'])
    old, new = journal.get('old'), journal.get('new')
    if (not isinstance(old, dict) or not isinstance(new, dict) or not set(old).issubset(names)
            or set(new) != set(names) or any(not isinstance(digest, str) or not re.fullmatch('[a-f0-9]{64}', digest)
                                             for digest in (*old.values(), *new.values()))):
        raise ValueError('Invalid video delivery inventory')
    backup = _plain(root / ('.video-export-backup-' + journal['id']))
    if (not backup.is_dir() or _digest(backup / 'delivery.json') != _digest(marker)
            or _inventory(backup, names) != old):
        raise ValueError('Video delivery rollback copy is missing or changed')
    current = _inventory(root, names)
    if any(current.get(name) not in (old.get(name), new[name]) for name in names):
        raise ValueError('Video delivery changed externally; journal and backup retained')
    with tempfile.TemporaryDirectory(dir=root, prefix='.video-recovery-') as tmp:
        for name in names:
            if current.get(name) == old.get(name):
                continue
            target = root / name
            staged = Path(tmp) / name
            if name in old:
                _copy(backup / name, staged, old[name])
            if _digest(target) != new[name]:
                raise ValueError('Video delivery changed during recovery')
            if name in old:
                os.replace(staged, target)
            else:
                target.unlink()
    if _inventory(root, names) != old:
        raise RuntimeError('Video rollback incomplete; retry recovery')
    marker.unlink()
    return True


def recover_delivery(workspace):
    with _locked(workspace) as root:
        return _recover(root)


@contextmanager
def guard_single_output(target):
    """Keep the legacy single-file CLI from changing a pending group."""
    target = Path(target)
    if not any(target.name.lower() in _videos(mode) for mode in MODES) or not target.parent.exists():
        yield
        return
    with _locked(target.parent) as root:
        if _plain(root / PENDING).exists():
            raise RuntimeError('Video delivery pending; run videoed recover-delivery before writing individual outputs')
        yield


def _commit(root, stage, mode, token, old, new):
    names = _members(mode)
    if set(new) != set(names) or _inventory(stage, names) != new or _inventory(root, names) != old:
        raise ValueError('Video delivery inputs changed before publication')
    journal = dict(schemaVersion=1, id=token, mode=mode, old=old, new=new)
    pending = stage / PENDING
    pending.write_text(json.dumps(journal), encoding='utf-8')
    _sync(pending)
    # Keep a second copy of the inventory even on first publication. A damaged
    # journal must never be able to classify an existing file as newly created.
    backup = stage / 'previous'
    backup.mkdir()
    for name, digest in old.items():
        _copy(root / name, backup / name, digest)
    _copy(pending, backup / 'delivery.json', file_sha256(pending))
    backup.rename(root / ('.video-export-backup-' + token))
    marker = root / PENDING
    if _plain(marker).exists():
        raise ValueError('Previous video delivery still pending')
    os.replace(pending, marker)
    try:
        for name in names:
            if _digest(root / name) != old.get(name):
                raise ValueError('Video destination changed during publication: ' + name)
            os.replace(stage / name, root / name)
        if _inventory(root, names) != new:
            raise ValueError('Video delivery verification failed')
        marker.unlink()
    except Exception:
        _recover(root)
        raise


def _check_export(path, report, sequence, mask):
    proof = report['verification']
    images = sequence.masks if mask else sequence.paths
    frames = report['frames']
    master = path.suffix in ('.nut', '.avi')
    expected_audio = 0 if mask else len(report['sourceAudio'])
    if (report.get('sequenceVerification') != sequence.verification
            or len(frames) != len(images) or proof['frameCount'] != len(images)
            or any(frame['inputFile'] != image.name or frame['inputImageSha256'] != sequence.hashes[image]
                   for frame, image in zip(frames, images))
            or not 0 <= proof['maxPtsErrorSeconds'] <= proof['ptsToleranceSeconds']
            or path.suffix != '.nut' and not 0 <= proof['terminalPtsErrorSeconds'] <= proof['ptsToleranceSeconds']
            or len(report['outputAudio']) != expected_audio
            or master and (not proof['rgbReadbackExact'] or expected_audio and
                           not (proof['audioPacketReadbackExact'] and proof['audioDecodedTimingVerified']))
            or _digest(path) != proof['outputSha256']):
        raise ValueError('Staged video failed group verification: ' + path.name)


def deliver(workspace, mode, ffmpeg, ffprobe, *, bitrate=None):
    """The fixed outputs are visible as a complete generation only after marker removal."""
    if mode not in MODES or (bitrate is not None and (type(bitrate) is not int or not 1 <= bitrate <= 200)):
        raise ValueError('Invalid delivery mode or bitrate')
    if mode == 'avi' and bitrate is not None:
        raise ValueError('FFV1 RGB AVI does not accept a target bitrate')
    with _locked(workspace) as root:
        _recover(root)
        source = root / 'data_dst'
        references = sorted((p for p in root.iterdir() if p.is_file() and p.suffix and p.stem.lower() == 'data_dst'),
                            key=lambda p: p.name.lower())
        if not references:
            raise FileNotFoundError('Missing reference video data_dst.*')
        reference = _plain(references[0])
        reference_hash = file_sha256(reference)
        # Overlap first opens only. The independent check before commit rereads
        # every member serially, avoiding thread overhead on hot files.
        sequence = validate_merge_sequence(source, reference=reference, parallel_hash=True)
        old = _inventory(root, _members(mode))
        token = uuid.uuid4().hex
        delivery = dict(id=token, mode=mode, videos=list(_videos(mode)), referenceSha256=reference_hash)
        with tempfile.TemporaryDirectory(prefix='.video-delivery-', dir=root) as tmp:
            stage = Path(tmp)
            new = {}
            reference_cache = {}
            for index, name in enumerate(_videos(mode), 1):
                print(f'[WEB {index}/{len(delivery["videos"])}] {name}', flush=True)
                target = stage / name
                mask = name.startswith('result_mask.')
                report = encode_sequence(sequence.masks if mask else sequence.paths, target, ffmpeg, ffprobe,
                    reference=reference, include_audio=not mask, bitrate=bitrate or (25 if mode == 'quality' else 16),
                    lossless=mask or target.suffix == '.nut' or mode in ('lossless', 'mov-lossless', 'avi'),
                    merge_sequence=sequence, _reference_cache=reference_cache)
                _check_export(target, report, sequence, mask)
                sidecar = stage / (name + '.media.json')
                if json.loads(_plain(sidecar).read_text(encoding='utf-8')) != report:
                    raise ValueError('Staged media receipt is inconsistent: ' + name)
                report['delivery'] = delivery
                sidecar.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
                _sync(target)
                _sync(sidecar)
                new[name] = report['verification']['outputSha256']
                new[sidecar.name] = file_sha256(sidecar)
            if (validate_merge_sequence(source, reference=reference).verification != sequence.verification
                    or _digest(reference) != reference_hash):
                raise ValueError('Merge sequence or reference changed during video delivery')
            _commit(root, stage, mode, token, old, new)
        return delivery
