"""Crash-recoverable ME/TAE checkpoint publication. Writers hold model_write_lock."""
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import time
from uuid import uuid4

from core.file_hash import file_sha256
from .model_lock import SAVE_PENDING, model_write_lock, protect_pretrained_parent, require_save_complete

CHECKPOINTS = {'ME': 'me.pt', 'TAE': 'tae.pt'}
METADATA = 'metadata.json'
STATE = 'state.json'
MAX_METADATA = 65536
LEGACY_METADATA_LIMIT = 8 * 1024 * 1024


def stage_summary(history):
    if not isinstance(history, list) or not history:
        raise ValueError('Missing TAE stage history')
    data = json.dumps(history, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return dict(count=len(history), sha256=hashlib.sha256(data).hexdigest(), latest=history[-1])


def verify_stages(metadata, payload):
    history = payload.get('stage_history')
    if 'stage_summary' in metadata:
        if 'stage_history' in metadata or metadata['stage_summary'] != stage_summary(history):
            raise ValueError('TAE stage summary differs from checkpoint')
    elif 'stage_history' not in metadata or metadata['stage_history'] != history:
        raise ValueError('TAE checkpoint and metadata differ: stage_history')


def _identity(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
        raise ValueError(f'Unexpected checkpoint file type: {path.name}')
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def generation(checkpoint):
    return {p.name: _identity(p) for p in (checkpoint, checkpoint.with_name(METADATA))}


def _check(directory, family):
    if directory.is_symlink() or directory.is_junction() or not directory.is_dir():
        raise ValueError('Expected an ordinary model directory')
    protect_pretrained_parent(directory)
    other = 'me.pt' if family == 'TAE' else 'tae.pt'
    for name in (other, '.pretraining-pending', '.me-restore.json', '.tae-restore.json'):
        try:
            (directory / name).lstat()
        except FileNotFoundError:
            continue
        raise ValueError(f'Conflicting model file or journal: {name}')


def _metadata_bytes(metadata, identity, digest):
    _, inode, size, modified = identity
    data = dict(metadata, checkpointReceipt=dict(sha256=digest, bytes=size, inode=str(inode), mtimeNs=str(modified)))
    if data['model_class'] == 'TAE':
        data['stage_summary'] = stage_summary(data.pop('stage_history'))
    # Hash the exact UTF-8 suffix. Readers need not reserialize floats or Unicode.
    body = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2).encode()[1:] + b'\n'
    raw = b'{"metadataSha256":"' + hashlib.sha256(body).hexdigest().encode() + b'",' + body
    if len(raw) > MAX_METADATA or not size:
        raise ValueError('Empty checkpoint or oversized checkpoint summary')
    return raw


def verify_receipt(raw, metadata, digest):
    if 'metadataSha256' not in metadata and 'checkpointReceipt' not in metadata:
        return
    head, _, body = raw.partition(b',')
    if (head != b'{"metadataSha256":"' + hashlib.sha256(body).hexdigest().encode() + b'"'
            or not isinstance(metadata.get('checkpointReceipt'), dict)
            or metadata['checkpointReceipt'].get('sha256') != digest):
        raise ValueError('Checkpoint or metadata changed since publication')


def read_metadata(path):
    with path.open('rb') as stream:
        raw = stream.read(LEGACY_METADATA_LIMIT + 1)
    if len(raw) > LEGACY_METADATA_LIMIT:
        raise ValueError('Oversized checkpoint metadata')
    metadata = json.loads(raw.decode('utf-8-sig'))
    if not isinstance(metadata, dict):
        raise ValueError('Invalid checkpoint metadata')
    if len(raw) > MAX_METADATA:
        summary = metadata.copy()
        if (metadata.get('model_class') != 'TAE' or not isinstance(summary.pop('stage_history', None), list)
                or len(json.dumps(summary, ensure_ascii=False, separators=(',', ':')).encode()) > MAX_METADATA):
            raise ValueError('Oversized checkpoint summary')
    return raw, metadata


def read_model_checkpoint(path, *, mmap=False):
    """Guard path-based model loads, retaining standalone and stream compatibility."""
    from core.torch_checkpoint import load_weights_checkpoint
    if not isinstance(path, (str, os.PathLike)) or Path(path).name.lower() not in CHECKPOINTS.values():
        return load_weights_checkpoint(path, mmap=mmap)
    path = Path(path)
    require_save_complete(path.parent)
    before = generation(path)
    metadata = None
    if before[METADATA] is not None:
        raw, metadata = read_metadata(path.with_name(METADATA))
        if 'checkpointReceipt' in metadata or 'metadataSha256' in metadata:
            verify_receipt(raw, metadata, file_sha256(path))
            if metadata.get('checkpoint') != path.name.lower():
                raise ValueError('Checkpoint filename differs from metadata')
    payload = load_weights_checkpoint(path, mmap=mmap)
    if isinstance(payload, dict) and metadata:
        if 'iteration' in metadata and metadata['iteration'] != payload.get('iteration'):
            raise ValueError('Checkpoint iteration differs from metadata')
        if 'stage_summary' in metadata:
            verify_stages(metadata, payload)
    if generation(path) != before:
        raise ValueError('Checkpoint changed during load')
    require_save_complete(path.parent)
    return payload


def _write(path, data):
    with path.open('xb') as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())


def _replace(source, destination):
    os.replace(source, destination)


def _finish(directory, family, record, current, staged):
    """Recheck both paths at each boundary. The journal stays until both agree."""
    checkpoint = directory / CHECKPOINTS[family]
    pending = directory / SAVE_PENDING
    journal = pending / STATE
    expected = json.dumps(record).encode()
    attempts = 0
    while True:
        _check(directory, family)
        if (pending.is_symlink() or pending.is_junction() or _identity(journal) is None
                or journal.read_bytes() != expected or generation(checkpoint) != current
                or generation(pending / checkpoint.name) != staged
                or {p.name for p in pending.iterdir()} != {STATE, *(k for k, v in staged.items() if v)}):
            raise ValueError('Checkpoint publication changed externally; recovery files retained')
        name = next((k for k, v in staged.items() if v), None)
        if name is None:
            break
        try:
            _replace(pending / name, directory / name)
            current[name], staged[name] = staged[name], None
            attempts = 0
        except PermissionError as error:
            # Check every path again if a Windows reader briefly denied replacement.
            if getattr(error, 'winerror', None) not in (5, 32) or attempts == 9:
                raise
            attempts += 1
            time.sleep(.02 * attempts)
    # Removing the marker is one rename even if the process dies during cleanup.
    done = directory / ('.published-' + uuid4().hex)
    pending.rename(done)
    if not done.is_symlink() and not done.is_junction() and (done / STATE).read_bytes() == expected:
        (done / STATE).unlink()
        done.rmdir()
    return current


def publish_checkpoint(checkpoint, write, metadata, previous):
    """Only the engine's normal temporary weight file occupies extra disk space."""
    directory = checkpoint.parent
    family = metadata['model_class']
    if checkpoint.name != CHECKPOINTS[family] or metadata['checkpoint'] != checkpoint.name:
        raise ValueError('Checkpoint family mismatch')
    require_save_complete(directory)
    _check(directory, family)
    if generation(checkpoint) != previous:
        raise ValueError('Checkpoint changed externally before save')
    with tempfile.TemporaryDirectory(prefix='.saving-', dir=directory) as tmp:
        stage = Path(tmp)
        target = stage / checkpoint.name
        write(target)
        identity = _identity(target)
        if not identity:
            raise ValueError('No checkpoint written')
        digest = file_sha256(target)
        raw = _metadata_bytes(metadata, identity, digest)
        _write(stage / METADATA, raw)
        old = {name: file_sha256(directory / name) if info else None for name, info in previous.items()}
        new = {checkpoint.name: digest, METADATA: hashlib.sha256(raw).hexdigest()}
        record = dict(version=1, family=family, old=old, new=new)
        _write(stage / STATE, json.dumps(record).encode())
        staged = generation(target)
        if (staged[checkpoint.name] != identity or generation(checkpoint) != previous
                or (stage / METADATA).read_bytes() != raw):
            raise ValueError('Checkpoint changed during save')
        require_save_complete(directory)
        stage.rename(directory / SAVE_PENDING)
    return _finish(directory, family, record, previous.copy(), staged)


def recover_save(directory, family, *, expected_journal=None):
    """Roll forward only the exact remaining old -> new transitions, including first save."""
    directory = Path(directory)
    if directory.is_symlink() or directory.is_junction() or not directory.is_dir():
        raise ValueError('Expected an ordinary model directory')
    directory = directory.resolve()
    protect_pretrained_parent(directory)
    with model_write_lock(directory, recovering_save=True):
        _check(directory, family)
        pending = directory / SAVE_PENDING
        if pending.is_symlink() or pending.is_junction() or not pending.is_dir():
            raise ValueError('No ordinary pending checkpoint save')
        protect_pretrained_parent(pending)
        journal = pending / STATE
        if not _identity(journal) or journal.stat().st_size > 4096:
            raise ValueError('Invalid checkpoint save journal')
        raw_journal = journal.read_bytes()
        if expected_journal is not None and hashlib.sha256(raw_journal).hexdigest() != expected_journal:
            raise ValueError('Checkpoint recovery request is stale')
        record = json.loads(raw_journal)
        checkpoint = directory / CHECKPOINTS[family]
        current, staged = generation(checkpoint), generation(pending / checkpoint.name)
        if (not isinstance(record, dict) or record.get('version') != 1 or record.get('family') != family
                or any(not isinstance(record.get(key), dict) or record[key].keys() != current.keys()
                       for key in ('old', 'new'))):
            raise ValueError('Invalid checkpoint save journal or family')
        for name in current:
            old, new = record['old'][name], record['new'][name]
            if any(not re.fullmatch('[a-f0-9]{64}', str(value)) for value in ([new] if old is None else [old, new])):
                raise ValueError('Invalid checkpoint journal digest')
            actual = file_sha256(directory / name) if current[name] else None
            if (actual != (old if staged[name] else new)
                    or staged[name] and file_sha256(pending / name) != new):
                raise ValueError('Checkpoint changed externally; recovery files retained')
        raw, metadata = read_metadata((pending if staged[METADATA] else directory) / METADATA)
        if (metadata.get('checkpoint') != checkpoint.name or metadata.get('model_class') != family
                or type(metadata.get('iteration')) is not int or metadata['iteration'] < 0
                or 'checkpointReceipt' not in metadata or staged[checkpoint.name] and not staged[METADATA]):
            raise ValueError('Inconsistent staged checkpoint')
        verify_receipt(raw, metadata, record['new'][checkpoint.name])
        _finish(directory, family, record, current, staged)
        return dict(modelClass=family, recoveredIteration=metadata['iteration'])
