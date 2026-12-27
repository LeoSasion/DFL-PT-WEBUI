"""Verified, bounded backup generations for a single ME or TAE model directory."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from core.file_hash import file_sha256 as _sha256
from .model_lock import model_write_lock, protect_pretrained_parent, ME_RESTORE_PENDING, TAE_RESTORE_PENDING
from .loss_history import HISTORY_FILE, MAX_RECORD_BYTES
from .checkpoint_publication import verify_receipt, verify_stages
from .model_lock import require_save_complete


BACKUP_ID = re.compile(r'^(automatic|manual|legacy)/iter-(\d{8,12})-(\d{10,20})$')
BACKUP_FILES = ('me.pt', 'metadata.json')
ME_FILES = ('me.pt', HISTORY_FILE, 'metadata.json')
TAE_DATA = ('pretraining-manifest.jsonl', 'pretraining-data.json')
TAE_FILES = ('tae.pt', HISTORY_FILE, *TAE_DATA, 'metadata.json')


def _files(metadata, family):
    if not isinstance(metadata, dict) or family not in ('ME', 'TAE') or metadata.get('modelClass') != family:
        raise ValueError('Checkpoint and backup family differ')
    if family == 'ME':
        return BACKUP_FILES
    mode = metadata.get('training_mode', 'identity')
    if (mode not in ('identity', 'pretraining') or metadata.get('checkpoint') != 'tae.pt'
            or metadata.get('format') != 'tae-liae-pytorch' or metadata.get('version') != 1):
        raise ValueError('Invalid TAE backup metadata')
    return ('tae.pt', 'metadata.json') + (TAE_DATA if mode == 'pretraining' else ())


def _plain(path):
    if path.is_symlink() or path.is_junction():
        raise ValueError(f'Unexpected backup link: {path}')
    return path


def _verify_tae(directory, metadata, *, restoring=False):
    """Bind the staged bytes to the training state without loading a GPU or mutating RNGs."""
    from tae.checkpoint import read_checkpoint
    from tae.engine import TAEEngine
    payload = read_checkpoint(directory / 'tae.pt', mmap=True)
    for key in ('iteration', 'config', 'vae_sha256', 'vae_contract', 'architecture',
                'optimizer_updates', 'stage_index', 'stage_updates'):
        if key not in payload or payload[key] != metadata.get(key):
            raise ValueError(f'TAE checkpoint and metadata differ: {key}')
    mode = metadata.get('training_mode', 'identity')
    if (payload.get('training_mode', 'identity') != mode or not payload.get('model')
            or payload['optimizer_updates'] != payload['iteration']
            or not isinstance(payload.get('optimizer'), dict)
            or not isinstance(payload.get('rng'), dict)):
        raise ValueError('Incomplete TAE training checkpoint')
    verify_stages(metadata, payload)
    TAEEngine.validate_backup(payload, verify_network=restoring)
    if mode != 'pretraining':
        return
    receipt = json.loads((directory / 'pretraining-data.json').read_text(encoding='utf-8'))
    fingerprint = receipt.get('fingerprint')
    if (not isinstance(fingerprint, str) or not re.fullmatch('[a-f0-9]{64}', fingerprint)
            or not receipt.get('pool') or receipt['pool'] != payload.get('pretraining_data')
            or receipt['pool'] != metadata.get('pretraining_data')):
        raise ValueError('TAE pretraining receipt does not match the checkpoint')
    for side in ('src', 'dst'):
        state = payload['data_state'][side]
        if (state.get('fingerprint') != fingerprint
                or len(state['exposures']) != receipt.get('trainingFaces')):
            raise ValueError('TAE pretraining sampler and receipt differ')
    counts = dict(train=0, validation=0, excluded=0, duplicate=0)
    manifest = directory / 'pretraining-manifest.jsonl'
    if 'manifest_sha256' in receipt and _sha256(manifest) != receipt['manifest_sha256']:
        raise ValueError('TAE pretraining manifest digest mismatch')
    with manifest.open('rb') as reader:
        while line := reader.readline(MAX_RECORD_BYTES + 1):
            if len(line) > MAX_RECORD_BYTES or not line.endswith(b'\n'):
                raise ValueError('Incomplete TAE pretraining manifest')
            row = json.loads(line)
            if (not isinstance(row, dict) or not row.get('file') or row.get('split') not in counts
                    or (row['split'] != 'excluded' and not re.fullmatch('[a-f0-9]{64}', row.get('sha256', '')))):
                raise ValueError('Invalid TAE pretraining manifest record')
            counts[row['split']] += 1
    if (not counts['train'] or not counts['validation'] or sum(counts.values()) != receipt.get('total')
            or any(counts[key] != receipt.get(field) for key, field in (
                ('train', 'trainingFaces'), ('validation', 'validationFaces'),
                ('excluded', 'excludedFaces'), ('duplicate', 'duplicateFiles')))):
        raise ValueError('TAE pretraining manifest and receipt counts differ')


def _atomic_json(target, value):
    temporary = target.with_name(f'.{target.name}.{os.getpid()}.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, target)


def _durable_copy(source, destination):
    digest = hashlib.sha256()
    with Path(source).open('rb') as reader, Path(destination).open('wb') as writer:
        while block := reader.read(1024 * 1024):
            digest.update(block)
            writer.write(block)
        writer.flush()
        os.fsync(writer.fileno())
    return digest.hexdigest()


def _backup_root(model_directory):
    return _plain(Path(model_directory).resolve() / 'backups')


def _copy_history_prefix(source, destination, iteration, require_exact=False, *, first_iteration=1):
    """Copy a consecutive history through iteration without copying newer records."""
    if type(first_iteration) is not int or not 1 <= first_iteration <= iteration + 1:
        raise ValueError('Backup history start is invalid')
    digest = hashlib.sha256()
    expected = first_iteration
    with Path(source).open('rb') as reader, Path(destination).open('wb') as writer:
        while line := reader.readline(MAX_RECORD_BYTES + 1):
            if expected > iteration:
                if require_exact:
                    raise ValueError('Backup history extends past its checkpoint')
                break
            if len(line) > MAX_RECORD_BYTES or not line.endswith(b'\n'):
                raise ValueError('Loss history has an incomplete record')
            try:
                record = json.loads(line)
            except (UnicodeError, json.JSONDecodeError) as error:
                raise ValueError('Loss history has an invalid record') from error
            if not isinstance(record, dict) or type(record.get('iteration')) is not int or record['iteration'] != expected:
                raise ValueError('Loss history does not match its checkpoint')
            digest.update(line)
            writer.write(line)
            expected += 1
        if expected != iteration + 1:
            raise ValueError('Loss history ends before its checkpoint')
        writer.flush()
        os.fsync(writer.fileno())
    return digest.hexdigest()


def _verify_backup_directory(backup, expected_iteration=None, *, family='ME', verify=True):
    _plain(backup)
    metadata = json.loads(_plain(backup / 'metadata.json').read_text(encoding='utf-8'))
    required = _files(metadata, family)
    if backup.parent.name == 'backups':
        if family != 'ME':
            raise ValueError('Legacy backup directories are ME only')
        # Backups made by the previous Web bridge have no checksum manifest.
        # Recompute their digests and validate the checkpoint before restore.
        manifest = dict(schemaVersion=1, kind='legacy', iteration=metadata.get('iteration'),
                        createdAt=datetime.fromtimestamp(backup.stat().st_mtime, timezone.utc).isoformat().replace('+00:00', 'Z'),
                        sha256={name: _sha256(backup / name) for name in (*BACKUP_FILES, HISTORY_FILE)
                                if (backup / name).is_file()})
    else:
        manifest = json.loads(_plain(backup / 'backup.json').read_text(encoding='utf-8'))
        if (not isinstance(manifest, dict) or manifest.get('schemaVersion') != 1
                or manifest.get('kind') != backup.parent.name or manifest.get('modelClass', 'ME') != family):
            raise ValueError('Backup manifest is invalid')
    iteration = manifest.get('iteration')
    if type(iteration) is not int or iteration < 0 or metadata.get('iteration') != iteration:
        raise ValueError(f'{family} backup iteration does not match its metadata')
    if expected_iteration is not None and iteration != expected_iteration:
        raise ValueError(f'{family} backup ID and iteration differ')
    digests = manifest.get('sha256', {})
    if not isinstance(digests, dict) or set(digests) - {*required, HISTORY_FILE}:
        raise ValueError('Invalid backup file inventory')
    if family == 'TAE':
        start = metadata.get('historyFirstIteration', 1)
        if type(start) is not int or not 1 <= start <= iteration + 1:
            raise ValueError('Invalid TAE history start')
        if start <= iteration and HISTORY_FILE not in digests:
            raise ValueError('TAE backup is missing its history')
    for name in (*required, *([HISTORY_FILE] if HISTORY_FILE in digests else [])):
        if not _plain(backup / name).is_file() or not re.fullmatch(r'[a-f0-9]{64}', digests.get(name, '')):
            raise ValueError(f'{family} backup is missing {name} or its digest')
        if verify and _sha256(backup / name) != digests[name]:
            raise ValueError(f'{family} backup {name} failed checksum verification')
    verify_receipt((backup / 'metadata.json').read_bytes(), metadata, digests[required[0]])
    return manifest


def list_backups(model_directory, verify=False, *, family='ME'):
    if family not in ('ME', 'TAE'):
        raise ValueError('Unknown checkpoint family')
    kinds = ('automatic', 'manual', 'legacy') if family == 'ME' else ('automatic', 'manual')
    return _list_generations(_backup_root(model_directory), kinds, family, verify)


def _list_generations(root, kinds, family, verify):
    backups = []
    for kind in kinds:
        group = root if kind == 'legacy' else _plain(root / kind)
        if not group.is_dir():
            continue
        for directory in group.iterdir():
            if not directory.is_dir():
                continue
            backup_id = f'{kind}/{directory.name}'
            match = BACKUP_ID.fullmatch(backup_id)
            if not match:
                continue
            try:
                manifest = _verify_backup_directory(directory, int(match[2]), family=family, verify=verify)
                backups.append({**manifest, 'id': backup_id})
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                continue
    return sorted(backups, key=lambda item: (item['iteration'], item['id']), reverse=True)


def create_backup(model_directory, iteration, kind='automatic', keep=3, *, family='ME',
                  concurrent_history=False):
    """Copy a completed checkpoint atomically, then prune only older automatic generations."""
    protect_pretrained_parent(model_directory)
    require_save_complete(model_directory)
    if kind not in ('automatic', 'manual') or type(iteration) is not int or iteration < 0:
        raise ValueError('Invalid backup kind or iteration')
    if type(keep) is not int or not 2 <= keep <= 32:
        raise ValueError('Backup retention must keep 2..32 generations')
    model_directory = Path(model_directory).resolve()
    metadata = json.loads(_plain(model_directory / 'metadata.json').read_text(encoding='utf-8'))
    required = _files(metadata, family)
    if metadata.get('iteration') != iteration:
        raise ValueError(f'{family} checkpoint metadata does not match the backup iteration')
    if family == 'TAE' and (model_directory / '.pretraining-pending').exists():
        raise ValueError('Unresolved TAE pretraining publication')
    if family == 'TAE' and (model_directory / TAE_RESTORE_PENDING).exists():
        raise ValueError('Unresolved TAE restore')
    if (model_directory / ('me.pt' if family == 'TAE' else 'tae.pt')).exists():
        raise ValueError('Mixed ME and TAE checkpoint directory')
    group = _plain(_backup_root(model_directory) / kind)
    return _publish_generation(model_directory, group, metadata, required, family, keep, concurrent_history)


def _publish_generation(model_directory, group, metadata, required, family, keep,
                        concurrent_history, *, evaluation=None):
    iteration, kind = metadata['iteration'], group.name
    group.mkdir(parents=True, exist_ok=True)
    backup_id = f'iter-{iteration:08d}-{time.time_ns()}'
    destination = group / backup_id
    staging = Path(tempfile.mkdtemp(prefix=f'.{backup_id}-', dir=group))
    try:
        sha256 = {}
        for name in required:
            sha256[name] = _durable_copy(_plain(model_directory / name), staging / name)
        if _plain(model_directory / HISTORY_FILE).is_file():
            sha256[HISTORY_FILE] = _copy_history_prefix(
                model_directory / HISTORY_FILE, staging / HISTORY_FILE, iteration,
                require_exact=not concurrent_history, first_iteration=metadata.get('historyFirstIteration', 1))
        manifest = dict(schemaVersion=1, modelClass=family, kind=kind, iteration=iteration,
                        createdAt=datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
                        sha256=sha256)
        if evaluation:
            snapshot_id, digest, source_hashes = evaluation
            if sha256['tae.pt'] != digest or (source_hashes and source_hashes != sha256):
                raise ValueError('Evaluation source changed while retaining the checkpoint')
            manifest['evaluationSnapshotId'] = snapshot_id
        _atomic_json(staging / 'backup.json', manifest)
        _verify_backup_directory(staging, iteration, family=family)
        if family == 'TAE':
            _verify_tae(staging, metadata, restoring=bool(evaluation))
        os.replace(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    if kind == 'automatic':
        generations = _list_generations(group.parent, ('automatic',), family, verify=True)
        # A resumed branch may save a newer generation at a lower iteration.
        published = f'{kind}/{backup_id}'
        generations.sort(key=lambda item: (item['id'] == published, int(item['id'].rsplit('-', 1)[1])), reverse=True)
        if not generations or generations[0]['id'] != published:
            raise ValueError('Published backup failed verification; rotation cancelled')
        for old in generations[keep:]:
            old_path = _plain(group / old['id'].split('/', 1)[1])
            if old_path != destination and {p.name for p in old_path.iterdir()} == {*old['sha256'], 'backup.json'}:
                shutil.rmtree(old_path)
    return dict(manifest, id=f'{kind}/{backup_id}', path=str(destination))


def retain_evaluation(model_directory, snapshot_id, checkpoint_sha256):
    """Keep one exact stopped TAE generation outside automatic rotation."""
    match = re.fullmatch(r'iter-(\d{8,12})-[a-f0-9]{24}', snapshot_id)
    if not match or not re.fullmatch(r'[a-f0-9]{64}', checkpoint_sha256):
        raise ValueError('Invalid anchored TAE evaluation')
    iteration = int(match[1])
    directory = _plain(Path(model_directory)).resolve(strict=True)
    protect_pretrained_parent(directory)
    with model_write_lock(directory):
        if _plain(directory / '.pretraining-pending').exists() or _plain(directory / 'me.pt').exists():
            raise ValueError('Unresolved or mixed model')
        root = _backup_root(directory)
        group = _plain(root / 'manual')
        source, hashes = None, None
        # Metadata is only a filter. Check the bytes again before reuse or publication.
        for kind in ('manual', 'automatic'):
            generations = _list_generations(root, (kind,), 'TAE', verify=False)
            if kind == 'manual':
                # A restore can add a newer rollback with the same bytes. Prefer
                # the existing snapshot, keeping newest-first order otherwise.
                generations.sort(key=lambda item: item.get('evaluationSnapshotId') != snapshot_id)
            for item in generations:
                if item['iteration'] != iteration or item['sha256']['tae.pt'] != checkpoint_sha256:
                    continue
                candidate = _plain(root / item['id'])
                manifest = _verify_backup_directory(candidate, iteration, family='TAE')
                if (manifest['sha256']['tae.pt'] != checkpoint_sha256
                        or manifest.get('evaluationSnapshotId') != item.get('evaluationSnapshotId')):
                    raise ValueError('Evaluation backup changed')
                if kind == 'manual' and manifest.get('evaluationSnapshotId') == snapshot_id:
                    _verify_tae(candidate, json.loads((candidate / 'metadata.json').read_bytes()), restoring=True)
                    return dict(manifest, id=item['id'])
                source, hashes = candidate, manifest['sha256']
                break
            if source is not None:
                break
        if source is None:
            source = directory
            checkpoint = _plain(source / 'tae.pt')
            if not checkpoint.is_file() or _sha256(checkpoint) != checkpoint_sha256:
                raise ValueError('EVALUATION_GENERATION_UNAVAILABLE')
        metadata = json.loads(_plain(source / 'metadata.json').read_bytes())
        required = _files(metadata, 'TAE')
        if metadata.get('iteration') != iteration:
            raise ValueError('Evaluation and checkpoint iterations differ')
        result = _publish_generation(source, group, metadata, required, 'TAE', None, False,
                                     evaluation=(snapshot_id, checkpoint_sha256, hashes))
        result.pop('path')
        return result


def restore_backup(model_directory, backup_id, *, family='ME'):
    """Restore one explicitly selected, verified generation; retain a rollback copy."""
    protect_pretrained_parent(model_directory)
    with model_write_lock(model_directory, restoring=family):
        if family == 'TAE':
            return _restore_tae(Path(model_directory).resolve(), backup_id)
        if family != 'ME' or (Path(model_directory) / 'tae.pt').exists():
            raise ValueError('Cannot restore a different model family as ME')
        return _restore_backup(model_directory, backup_id)


def _digests(directory, files):
    return {name: _sha256(directory / name) for name in files if _plain(directory / name).exists()}


def _tae_digests(directory):
    return _digests(directory, TAE_FILES)


def _matches_me_config(metadata, config):
    # Older v1 checkpoints predate BF16. Compare in memory only, keeping
    # every other field and the original backup bytes strictly unchanged.
    recorded = metadata.get('config')
    if not isinstance(recorded, dict):
        return False
    expected = config.to_dict()
    if 'use_bf16' not in recorded and expected.get('use_bf16') is False:
        recorded = {**recorded, 'use_bf16': False}
    return recorded == expected


def _preserve_primary(directory, original, family):
    """Keep a manual generation, or quarantine every damaged primary byte."""
    try:
        current = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
        if family == 'ME':
            from .engine import MEEngine
            engine = MEEngine.load(directory / 'me.pt', 'cpu')
            if engine.iteration != current.get('iteration') or not _matches_me_config(current, engine.config):
                raise ValueError('Current ME checkpoint and metadata differ')
        rollback = create_backup(directory, current['iteration'], kind='manual', family=family)
        if rollback['sha256'] == original:
            return rollback['id']
    except Exception as error:
        # A disk or sharing failure is not evidence of a broken checkpoint.
        if isinstance(error, OSError) and not isinstance(error, FileNotFoundError):
            raise
    unsafe = _plain(_backup_root(directory) / 'unsafe')
    unsafe.mkdir(parents=True, exist_ok=True)
    name = f'restore-{time.time_ns()}'
    with tempfile.TemporaryDirectory(dir=unsafe, prefix='.restore-') as tmp:
        stage = Path(tmp) / 'original'
        stage.mkdir()
        for filename in original:
            _durable_copy(directory / filename, stage / filename)
        if _digests(stage, original) != original:
            raise ValueError(f'{family} primary changed during quarantine')
        _atomic_json(stage / 'recovery.json', {'modelClass': family, 'sha256': original})
        os.replace(stage, unsafe / name)
    return 'unsafe/' + name


def _recover_restore(directory, marker, files):
    """Recover only known old/new bytes. A second interruption is recoverable."""
    record = json.loads(_plain(marker).read_text(encoding='utf-8'))
    rollback = record['rollback']
    if (record.get('version') != 1 or not re.fullmatch(
            r'manual/iter-\d{8,12}-\d{10,20}|unsafe/restore-\d{10,20}', rollback)):
        raise ValueError('Invalid recovery journal')
    group, name = rollback.split('/')
    original = _plain(_plain(_backup_root(directory) / group) / name)
    old, new = record['old'], record['new']
    if (not isinstance(old, dict) or not isinstance(new, dict) or set(new) - set(files)
            or not {files[0], 'metadata.json'} <= set(new)
            or any(not isinstance(value, str) or not re.fullmatch('[a-f0-9]{64}', value) for value in new.values())
            or not original.is_dir() or _digests(original, files) != old):
        raise ValueError('Rollback generation changed; recovery files retained')
    current = _digests(directory, files)
    if any(current.get(name) not in (old.get(name), new.get(name)) for name in files):
        raise ValueError('Restore target changed externally; recovery files retained')
    with tempfile.TemporaryDirectory(dir=directory, prefix='.rollback-') as tmp:
        for name in files:
            if current.get(name) == old.get(name):
                continue
            if name not in old:
                (directory / name).unlink()
                continue
            staged = Path(tmp) / name
            if _durable_copy(original / name, staged) != old[name] or _sha256(staged) != old[name]:
                raise ValueError('Rollback checksum changed')
            os.replace(staged, directory / name)
    if _digests(directory, files) != old:
        raise ValueError('Rollback incomplete; retry restore-backup')
    marker.unlink()


def _publish_restore(directory, marker, files, stage, rollback, old, new):
    """A durable journal blocks training until all family files agree."""
    if _digests(stage, files) != new or _digests(directory, files) != old:
        raise ValueError('Restore inputs changed during staging')
    _atomic_json(marker, dict(version=1, rollback=rollback, old=old, new=new))
    try:
        for name in files:
            if new.get(name) == old.get(name):
                continue
            if name in new:
                os.replace(stage / name, directory / name)
            else:
                (directory / name).unlink()
        if _digests(directory, files) != new:
            raise ValueError('Restore checksum verification failed')
        marker.unlink()
    except Exception:
        _recover_restore(directory, marker, files)
        raise


def _restore_tae(directory, backup_id):
    match = BACKUP_ID.fullmatch(str(backup_id))
    if not match or match[1] == 'legacy':
        raise ValueError('Invalid TAE backup ID')
    if (directory / 'me.pt').exists():
        raise ValueError('Cannot restore into an ME model')
    try:
        primary = json.loads(_plain(directory / 'metadata.json').read_text(encoding='utf-8'))
    except (FileNotFoundError, UnicodeError, json.JSONDecodeError):
        primary = None
    if isinstance(primary, dict) and primary.get('modelClass', 'TAE') != 'TAE':
        raise ValueError('Cannot restore into a different model family')
    marker = _plain(directory / TAE_RESTORE_PENDING)
    if marker.exists():
        if _plain(directory / '.pretraining-pending').exists():
            raise ValueError('Conflicting TAE restore and pretraining journals; recovery files retained')
        _recover_restore(directory, marker, TAE_FILES)
    group = _plain(_backup_root(directory) / match[1])
    source = _plain(group / f'iter-{match[2]}-{match[3]}')
    manifest = _verify_backup_directory(source, int(match[2]), family='TAE')
    metadata = json.loads((source / 'metadata.json').read_text(encoding='utf-8'))
    _verify_tae(source, metadata, restoring=True)
    from tae.pretraining_publication import recover_pretraining_publication
    recover_pretraining_publication(directory)
    new = manifest['sha256']
    old = _tae_digests(directory)
    rollback = _preserve_primary(directory, old, 'TAE')
    with tempfile.TemporaryDirectory(dir=directory, prefix='.restore-') as tmp:
        stage = Path(tmp)
        for name in new:
            if name == HISTORY_FILE:
                _copy_history_prefix(source / name, stage / name, metadata['iteration'], require_exact=True,
                                     first_iteration=metadata.get('historyFirstIteration', 1))
            else:
                _durable_copy(source / name, stage / name)
        _publish_restore(directory, marker, TAE_FILES, stage, rollback, old, new)
    manual = rollback.startswith('manual/')
    return dict(restoredIteration=metadata['iteration'], backupId=backup_id, modelClass='TAE',
                rollbackId=rollback if manual else None,
                quarantinedPrimary=None if manual else str(_backup_root(directory) / rollback),
                historyStatus='backed-up' if HISTORY_FILE in new else 'absent')


def _restore_backup(model_directory, backup_id):
    match = BACKUP_ID.fullmatch(str(backup_id))
    if not match:
        raise ValueError('ME backup ID is invalid')
    model_directory = Path(model_directory).resolve()
    group = _backup_root(model_directory) if match[1] == 'legacy' else _backup_root(model_directory) / match[1]
    marker = _plain(model_directory / ME_RESTORE_PENDING)
    if marker.exists():
        _recover_restore(model_directory, marker, ME_FILES)
    source = _plain(_plain(group) / f'iter-{match[2]}-{match[3]}')
    if not source.is_dir():
        raise FileNotFoundError('ME backup does not exist')
    manifest = _verify_backup_directory(source, int(match[2]))
    from .engine import MEEngine
    restored = MEEngine.load(source / 'me.pt', 'cpu')
    if restored.iteration != manifest['iteration']:
        raise ValueError('ME backup checkpoint iteration does not match its metadata')
    restored_metadata = json.loads((source / 'metadata.json').read_text(encoding='utf-8'))
    if restored_metadata.get('modelClass') != 'ME' or not _matches_me_config(restored_metadata, restored.config):
        raise ValueError('ME backup metadata does not match its checkpoint')
    old = _digests(model_directory, ME_FILES)
    rollback = _preserve_primary(model_directory, old, 'ME')
    new = dict(manifest['sha256'])
    history_status = 'absent'
    with tempfile.TemporaryDirectory(dir=model_directory, prefix='.restore-') as tmp:
        pending = Path(tmp)
        for name in BACKUP_FILES:
            _durable_copy(source / name, pending / name)
        if HISTORY_FILE in new:
            _copy_history_prefix(source / HISTORY_FILE, pending / HISTORY_FILE,
                                 manifest['iteration'], require_exact=True,
                                 first_iteration=restored_metadata.get('historyFirstIteration', 1))
            history_status = 'backed-up'
        elif (model_directory / HISTORY_FILE).is_file():
            new[HISTORY_FILE] = _copy_history_prefix(model_directory / HISTORY_FILE, pending / HISTORY_FILE,
                                 manifest['iteration'], first_iteration=restored_metadata.get('historyFirstIteration', 1))
            history_status = 'reconstructed-from-current'
        _publish_restore(model_directory, marker, ME_FILES, pending, rollback, old, new)
    manual = rollback.startswith('manual/')
    return dict(restoredIteration=restored.iteration, backupId=backup_id,
                rollbackId=rollback if manual else None,
                quarantinedPrimary=None if manual else str(_backup_root(model_directory) / rollback),
                historyStatus=history_status)
