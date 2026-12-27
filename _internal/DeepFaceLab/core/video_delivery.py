"""Commit verified video pairs and receipts together, retaining the preceding files."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import uuid

from .media_timeline import encode_sequence, file_sha256, resolve_sequence_timeline
from .merge_sequence import MANIFEST_NAME, validate_merge_sequence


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


def _apply_member(staged, target, *, current, replacement):
    """Retry only a blocked Windows file operation, never the delivery."""
    for attempt in range(6):
        # Editors and players can briefly deny FILE_SHARE_DELETE. A user may
        # have replaced either file while we waited. Never overwrite a change.
        if _digest(target) != current or (attempt and replacement is not None and _digest(staged) != replacement):
            raise ValueError('Video delivery changed during replacement: ' + target.name)
        try:
            if replacement is None:
                target.unlink()
            else:
                os.replace(staged, target)
            return
        except OSError as error:
            if getattr(error, 'winerror', None) not in (5, 32, 33) or attempt == 5:
                raise
            time.sleep(0.01 * 2**attempt)


def _recover(root, *, preview=False, expected=None):
    """Resolve an interrupted group even if its sources are no longer available."""
    marker = _plain(root / PENDING)
    if not marker.exists():
        if expected:
            # Reconcile an uncertain HTTP response without mutating a second batch.
            token, revision = expected
            backup = _plain(root / ('.video-export-backup-' + token))
            receipt = _plain(backup / ('recovered-' + revision + '.json'))
            if receipt.is_file() and receipt.stat().st_size < 16384:
                proof = json.loads(receipt.read_text(encoding='utf-8'))
                if (proof['id'], proof['revision']) == expected and _inventory(root, _members(proof['mode'])) == proof['old']:
                    return dict(id=token, revision=revision, recovered=True)
            raise ValueError('No matching recovery receipt')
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
    if preview or expected:
        revision = hashlib.sha256(json.dumps([journal, current], sort_keys=True).encode()).hexdigest()
        changed = [name for name in names if current.get(name) != old.get(name)]
        if preview:
            return dict(id=journal['id'], mode=journal['mode'], revision=revision,
                        restore=[n for n in changed if n in old], remove=[n for n in changed if n not in old],
                        unchanged=[n for n in names if n not in changed])
        if expected != (journal['id'], revision):
            raise ValueError('Delivery changed after recovery preview')
    with tempfile.TemporaryDirectory(dir=root, prefix='.video-recovery-') as tmp:
        for name in names:
            if current.get(name) == old.get(name):
                continue
            target = root / name
            staged = Path(tmp) / name
            if name in old:
                _copy(backup / name, staged, old[name])
            _apply_member(staged, target, current=new[name], replacement=old.get(name))
    if _inventory(root, names) != old:
        raise RuntimeError('Video rollback incomplete; retry recovery')
    if _digest(marker) != _digest(backup / 'delivery.json'):
        raise ValueError('Video delivery journal changed during recovery')
    if expected:
        proof = dict(id=journal['id'], mode=journal['mode'], revision=revision, old=old)
        receipt = _plain(backup / ('recovered-' + revision + '.json'))
        with tempfile.TemporaryDirectory(dir=backup, prefix='.proof-') as tmp:
            staged = Path(tmp) / 'proof.json'
            staged.write_text(json.dumps(proof), encoding='utf-8')
            _sync(staged)
            os.replace(staged, receipt)
    marker.unlink()
    if expected:
        return dict(id=journal['id'], revision=revision, recovered=True)
    return True


def review_delivery(workspace, token=None, revision=None):
    """Preview or confirm the exact interrupted publication under the encoder lock."""
    if token is not None or revision is not None:
        if not re.fullmatch('[0-9a-f]{32}', token or '') or not re.fullmatch('[0-9a-f]{64}', revision or ''):
            raise ValueError('Invalid delivery preview')
        with _locked(workspace) as root:
            return _recover(root, expected=(token, revision))
    with _locked(workspace) as root:
        return _recover(root, preview=True)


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


def _verify_web_source():
    # WebUI supplies a private pipe from its fixed encoder process. An absent
    # parent or rejected check produces EOF and must leave the old files alone.
    # The standalone Python CLI has no WebUI session or inherited pipe.
    expected = os.environ.get('DFL_ENCODE_SOURCE')
    if expected is None:
        return
    if not re.fullmatch('[a-f0-9]{64}', expected):
        raise ValueError('Invalid video source revision')
    print(f'\n[DFL_VERIFY_SOURCE:{expected}]', flush=True)
    if sys.stdin.readline(66) != expected + '\n':
        raise ValueError('Video source verification failed before publication')


def _commit(root, stage, mode, token, old, new):
    names = _members(mode)
    if set(new) != set(names) or _inventory(stage, names) != new or _inventory(root, names) != old:
        raise ValueError('Video delivery inputs changed before publication')
    # Encoding and staging can consume the entire original headroom.
    # Recheck before publishing a journal or copying any previous version.
    previous_bytes = sum(_plain(root / name).stat().st_size for name in old)
    if shutil.disk_usage(root).free < previous_bytes + 5 * 1024 ** 3:
        raise OSError("Insufficient space for the previous delivery and the 5 GiB reserve")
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
    _verify_web_source()
    backup.rename(root / ('.video-export-backup-' + token))
    marker = root / PENDING
    if _plain(marker).exists():
        raise ValueError('Previous video delivery still pending')
    os.replace(pending, marker)
    try:
        for name in names:
            _apply_member(stage / name, root / name, current=old.get(name), replacement=new[name])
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


def workspace_video(root, stem):
    """Resolve one fixed SRC/DST video without guessing from a wildcard."""
    if stem not in ('data_src', 'data_dst'):
        raise ValueError('Invalid workspace video slot')
    for kind in ('material', 'frame'):
        pending = _plain(root / '.webui') / f'{kind}-intent-{stem[5:]}.json'
        if pending.is_symlink() or pending.exists():
            raise ValueError('Pending video operation requires verification for ' + stem)
    extensions = {'.mp4', '.mkv', '.mov', '.webm', '.m4v', '.avi', '.nut'}
    candidates = [p for p in root.iterdir() if p.stem.lower() == stem and p.suffix.lower() in extensions]
    if not candidates:
        raise FileNotFoundError('Missing reference video ' + stem + '.*')
    if len(candidates) != 1:
        raise ValueError('Multiple workspace videos for ' + stem)
    video = _plain(candidates[0])
    if not video.is_file() or video.stat().st_nlink != 1:
        raise ValueError('Expected a single regular video file for ' + stem)
    return video


def deliver(workspace, mode, ffmpeg, ffprobe, *, bitrate=None):
    """The fixed outputs are visible as a complete generation only after marker removal."""
    if mode not in MODES or (bitrate is not None and (type(bitrate) is not int or not 1 <= bitrate <= 200)):
        raise ValueError('Invalid delivery mode or bitrate')
    if mode == 'avi' and bitrate is not None:
        raise ValueError('FFV1 RGB AVI does not accept a target bitrate')
    with _locked(workspace) as root:
        _recover(root)
        source = root / 'data_dst'
        reference = workspace_video(root, 'data_dst')
        reference_hash = file_sha256(reference)
        # Overlap first opens only. The independent check before commit rereads
        # every member serially, avoiding thread overhead on hot files.
        sequence = validate_merge_sequence(source, parallel_hash=True)
        # Bind the manifest to the full digest already read for this pass.
        # Each encoder also checks the reference before and after encoding.
        if sequence.source_video_sha256 and sequence.source_video_sha256 != reference_hash:
            raise ValueError('Reference video differs from the frame manifest; refusing mismatched source audio')
        old = _inventory(root, _members(mode))
        token = uuid.uuid4().hex
        delivery = dict(schemaVersion=2, id=token, mode=mode, videos=list(_videos(mode)),
                        referenceSha256=reference_hash, sequenceSha256=sequence.verification['sequenceSha256'])
        with tempfile.TemporaryDirectory(prefix='.video-delivery-', dir=root) as tmp:
            stage = Path(tmp)
            new = {}
            reference_cache = {}
            # Each leg has its own private target and encoder directory. Only
            # the coordinator may build the inventory or publish the group.
            parallel = ((os.cpu_count() or 1) >= 4 and len(sequence.paths) <= 10000
                        and os.environ.get('DFL_SERIAL_DELIVERY') != '1')
            if parallel and not (source / MANIFEST_NAME).exists():
                # Populate the legacy probe before workers share the read-only
                # cache. Each leg still checks reference bytes independently.
                resolve_sequence_timeline(sequence.paths, reference, ffprobe, reference_cache=reference_cache)

            def encode_member(name):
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
                report['deliveryMember'] = dict(name=name, role='mask' if mask else 'video',
                                                sha256=report['verification']['outputSha256'])
                sidecar.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
                _sync(target)
                _sync(sidecar)
                return {name: report['verification']['outputSha256'], sidecar.name: file_sha256(sidecar)}

            # Join both encoders, even on failure, before the staging area or
            # workspace lease can be released. Do not run two formats at once.
            with (ThreadPoolExecutor(max_workers=2) if parallel else nullcontext()) as pool:
                names = delivery['videos']
                for offset in range(0, len(names), 2):
                    pair = names[offset:offset + 2]
                    for index, name in enumerate(pair, offset + 1):
                        print(f'[WEB {index}/{len(names)}] {name}', flush=True)
                    for inventory in (pool.map(encode_member, pair) if pool else map(encode_member, pair)):
                        new.update(inventory)
            # The verification includes the entire timeline digest. Check it
            # again, then reread the reference once, even for legacy projects.
            if (workspace_video(root, 'data_dst') != reference
                    or validate_merge_sequence(source).verification != sequence.verification):
                raise ValueError('Merge sequence or reference changed during video delivery')
            if _digest(reference) != reference_hash:
                raise ValueError('Reference video changed between outputs')
            _commit(root, stage, mode, token, old, new)
        return delivery
