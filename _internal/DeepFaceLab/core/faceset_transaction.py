"""Recoverable file batches for legacy faceset sorting and metadata restore.

All originals and all new bytes are staged and verified before a source is
removed. Independent batches never empty a previous trash/history directory.
Each committed output is recorded by SHA-256; recovery refuses edited output.
"""
import hashlib
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat
import time
import uuid
from core.process_identity import process_identity as _process_identity
from core.file_hash import file_sha256 as sha256


class TransactionConflict(ValueError):
    pass


_MAX_RECEIPT = 128 * 1024 * 1024
_MAX_ENTRIES = 500000
_LOCK = '.faceset-transaction.lock'


def _project_side(directory):
    # A person folder can itself have a name like data_src. Only match the
    # supported project layout (frames, aligned, debug, labels and people).
    if directory.parent.name.casefold() == 'aligned':
        directory = directory.parent
    if directory.name.casefold() in ('aligned', 'aligned_debug', 'aligned_xseg'):
        directory = directory.parent
    if directory.name.casefold() in ('data_src', 'data_dst'):
        return directory.parent / '.webui', directory.name[-3:].lower()
    return None


def _directory_present(path):
    if path.is_symlink() or path.resolve() != path or (path.exists() and not path.is_dir()):
        raise TransactionConflict(f'Unsafe project state directory: {path.name}')
    return path.exists()


def _read_state(path, limit):
    if _regular(path).stat().st_size <= limit:
        try:
            row = json.loads(path.read_bytes())
            if isinstance(row, dict):
                return row
        except ValueError:
            pass
    raise TransactionConflict(f'Invalid project state: {path.name}')


def _check_roles(runtime, side):
    root = runtime / 'role-assignments'
    if not _directory_present(root):
        return
    for folder in root.iterdir():
        if not re.fullmatch(r'[0-9]{14}-[a-f0-9]{10}', folder.name):
            continue
        _directory_present(folder)
        file = folder / 'manifest.json'
        if not file.exists() and not file.is_symlink():
            continue  # WebUI stages the manifest before any move.
        row = _read_state(file, _MAX_RECEIPT)
        pending = row.get('state') in ('preparing', 'recovery-required')
        if (row.get('token') != folder.name or row.get('targetSide') not in ('src', 'dst')
                or not pending and row.get('state') not in ('complete', 'restored', 'rolled-back')):
            raise TransactionConflict('Invalid role assignment journal')
        if pending and row['targetSide'] == side:
            raise TransactionConflict(f'Pending {side.upper()} role assignment requires verification')


def _read_claim(file, runtime):
    claim = _read_state(file, 128 * 1024)
    record = claim.get('record')
    encoded = json.dumps(record, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    workspace = runtime.parent
    project = workspace.name if workspace.parent.name.casefold() == 'workspaces' else 'default'
    if (not isinstance(record, dict) or record.get('version') != 1 or record.get('id') != file.stem
            or record.get('project') != project or type(record.get('held')) is not bool
            or not isinstance(record.get('workspaceAccess'), list) or not isinstance(record.get('pids'), list)
            or not isinstance(record.get('identities', {}), dict)
            or hashlib.sha256(encoded).hexdigest() != claim.get('checksum')):
        raise TransactionConflict('Invalid WebUI job occupancy record')
    return record


def _check_jobs(runtime, directory):
    root = runtime / 'job-occupancy'
    if not _directory_present(root):
        return
    key = directory.relative_to(runtime.parent).as_posix().lower()
    for file in root.iterdir():
        if file.suffix != '.json':
            continue
        record = _read_claim(file, runtime)
        own_job = file.stem == os.environ.get('DFL_WEB_JOB_ID')
        if own_job and record['held'] and not record['pids']:
            # The worker can run before the launcher has persisted its PID.
            deadline = time.monotonic() + 3
            while record['held'] and not record['pids'] and time.monotonic() < deadline:
                time.sleep(.05)
                record = _read_claim(file, runtime)
        if not record['held']:
            continue
        if record.get('unknownScope'):
            raise TransactionConflict('Unknown WebUI job occupancy')
        # A WebUI writer must match its recorded process lifetime. Inherited
        # environment variables alone must never exempt another CLI or editor.
        # The Windows venv redirector remains the parent of the interpreter.
        processes = (os.getpid(), os.getppid()) if os.name == 'nt' else (os.getpid(),)
        identities = record.get('identities', {})
        if own_job and any(pid in record['pids'] and str(identities.get(str(pid))).isdecimal()
                           and identities[str(pid)] == _process_identity(pid) for pid in processes):
            continue
        for access in record['workspaceAccess']:
            if (not isinstance(access, dict) or access.get('mode') not in ('read', 'write')
                    or not isinstance(access.get('path'), str) or type(access.get('direct', False)) is not bool):
                raise TransactionConflict('Invalid WebUI job access')
            path = access['path'].lower()
            if (key == path or path.startswith(key + '/') or
                    not access.get('direct') and (not path or key.startswith(path + '/'))):
                raise TransactionConflict(f'WebUI job occupies this directory: {file.stem}')


def _check_batch_locks(runtime, side):
    frames = runtime.parent / ('data_' + side)
    aligned = frames / 'aligned'
    def check(path):
        if _directory_present(path) and ((path / _LOCK).exists() or (path / _LOCK).is_symlink()):
            raise TransactionConflict('Another faceset transaction owns the mutation lock')
    for folder in (frames, aligned, frames / 'aligned_debug', frames / 'aligned_xseg'):
        check(folder)
    if aligned.exists():
        with os.scandir(aligned) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    check(Path(entry.path))


def _check_intents(project, directory, *, recovering=False):
    if not project:
        return
    runtime, side = project
    _directory_present(runtime)
    for name in ('edit', 'restore', 'quarantine', 'material', 'frame'):
        pending = runtime / f'{name}-intent-{side}.json'
        if pending.is_symlink() or pending.exists():
            raise TransactionConflict(f'Pending {side.upper()} {name} requires verification before batch changes')
    _check_roles(runtime, side)
    _check_jobs(runtime, directory)
    if not recovering:
        _check_batch_locks(runtime, side)


@contextmanager
def _mutation_guard(directory, batch=None):
    """Same OS lock as webui/server/media-mutation.mjs. No media is stored in SQLite."""
    if not directory.is_dir() or directory.resolve() != directory:
        raise TransactionConflict('Faceset must be an ordinary resolved directory')
    project = _project_side(directory)
    if project:
        runtime, side = project
        _directory_present(runtime)
        runtime.mkdir(exist_ok=True)
        guard = runtime / f'media-{side}.sqlite'
    elif batch is not None:
        # Standalone CLI writers already claim the exclusive directory marker.
        # Serialize competing recoveries of the *same* interrupted batch too.
        guard = batch / '.recovery.sqlite'
    else:
        yield
        return
    if guard.is_symlink() or guard.resolve() != guard:
        raise TransactionConflict('Unsafe mutation lock')
    if guard.exists():
        info = _regular(guard).stat()
        if info.st_size or info.st_nlink != 1:
            raise TransactionConflict('Invalid mutation lock')
    db = sqlite3.connect(guard, timeout=0)
    try:
        try:
            db.execute('BEGIN EXCLUSIVE')
        except sqlite3.OperationalError as error:
            raise TransactionConflict('Mutation lock busy; transaction process may still be running') from error
        _check_intents(project, directory, recovering=batch is not None)
        yield
    finally:
        db.close()


def preflight_replacements(directory, names):
    """Reject known capacity or ownership conflicts before expensive work."""
    if (Path(directory) / _LOCK).exists():
        raise TransactionConflict('Another faceset transaction owns the mutation lock')
    directory = Path(directory).absolute()
    _check_intents(_project_side(directory), directory)
    # Two copies of the name, two SHA256s, index, field names and punctuation.
    # Reserve room for the receipt header, details, owner and error fields.
    estimate = sum(320 + 2 * len(json.dumps(name, ensure_ascii=False).encode('utf-8')) for name in names)
    if len(names) > _MAX_ENTRIES or estimate > _MAX_RECEIPT - 2 * 1024 * 1024:
        raise TransactionConflict('Frame batch exceeds recoverable receipt capacity')


@contextmanager
def guard_media_output(directory):
    """Serialize legacy derived-image writers that do not create a batch."""
    folder = Path(directory).absolute()
    with _mutation_guard(folder):
        if (folder / _LOCK).exists() or (folder / _LOCK).is_symlink():
            raise TransactionConflict('Another faceset transaction owns the mutation lock')
        yield folder


def _plain_name(name):
    if (not isinstance(name, str) or not name or name in ('.', '..') or name.casefold() == _LOCK
            or Path(name).name != name or any(c in name for c in '/\\:')):
        raise TransactionConflict('Unsafe transaction filename')
    return name


def _regular(path):
    path = Path(path)
    if path.is_symlink() or path.resolve() != path.absolute() or not path.is_file():
        raise TransactionConflict(f'Transaction requires an ordinary file: {path}')
    return path


def _receipt_stamp(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise TransactionConflict('Unsafe transaction receipt')
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _journal(path, receipt):
    pending = path.with_name('receipt-' + uuid.uuid4().hex + '.tmp')
    with pending.open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        stream.flush()
        if stream.tell() > _MAX_RECEIPT - (65536 if receipt['state'] == 'preparing' else 0):
            raise TransactionConflict('Receipt is too large for recovery')
        os.fsync(stream.fileno())
    # A Windows reader can briefly deny FILE_SHARE_DELETE. Retry just this
    # rename, never replay the batch. Reject replaced receipts or staging files.
    previous = _receipt_stamp(path)
    staged = _receipt_stamp(pending)
    for attempt in range(6):
        try:
            os.replace(pending, path)
            return
        except PermissionError as error:
            if getattr(error, 'winerror', None) not in (5, 32, 33) or attempt == 5:
                raise
            time.sleep(0.01 * (2 ** attempt))
            if _receipt_stamp(path) != previous or _receipt_stamp(pending) != staged:
                raise TransactionConflict('Receipt changed while waiting to publish') from error


def _exclusive_publish(source, target):
    # Atomic no-clobber publication on the same filesystem. The transient
    # staging name is removed immediately: no persistent hardlink aliases to
    # the original or the recovery backup are created.
    try:
        os.link(source, target)
    except FileExistsError:
        raise
    except OSError:
        # Windows rename, unlike POSIX rename, never overwrites a competing
        # creator. It also keeps the staged file ID used to verify additions.
        if os.name != 'nt':
            raise
        os.rename(source, target)
        return
    source.unlink()


def _probe_publication(staging, directory):
    """Test the actual staging -> live route before removing any live file."""
    name = '.faceset-probe-' + uuid.uuid4().hex
    source, target = staging / name, directory / name
    with source.open('xb') as stream:
        stream.write(b'probe')
    identity = source.stat()
    try:
        _exclusive_publish(source, target)
        with _regular(target).open('rb') as stream:
            if not os.path.samestat(identity, os.fstat(stream.fileno())) or stream.read(6) != b'probe':
                raise TransactionConflict('Publication probe changed')
        target.unlink()
    finally:
        source.unlink(missing_ok=True)


def _paths(receipt_path, receipt):
    receipt_path = Path(receipt_path).absolute()
    batch = receipt_path.parent
    if (receipt_path.name != 'receipt.json' or receipt_path.is_symlink()
            or not re.fullmatch(r'faceset-[0-9a-f]{32}', batch.name)
            or receipt.get('id') != batch.name or batch.resolve() != batch
            or receipt.get('schema') != 1):
        raise TransactionConflict('Invalid transaction receipt location/schema')
    name = _plain_name(receipt.get('input_name'))
    if batch.parent.name not in (name + '_trash', name + '_history'):
        raise TransactionConflict('Receipt history does not match its faceset')
    directory = batch.parent.parent / name
    if not directory.is_dir() or directory.resolve() != directory:
        raise TransactionConflict('Faceset path changed or contains a symlink')
    for name in ('originals', 'staging', 'discarded'):
        path = batch / name
        if not path.is_dir() or path.resolve() != path:
            raise TransactionConflict('Transaction subdirectory changed or contains a symlink')
    sources, targets = set(), set()
    entries = receipt.get('entries')
    additions = receipt.get('additions', [])
    if (not isinstance(entries, list) or not isinstance(additions, list)
            or len(entries) + len(additions) > _MAX_ENTRIES):
        raise TransactionConflict('Invalid transaction entries')
    for index, entry in enumerate(entries):
        source_name = _plain_name(entry.get('source'))
        if source_name.casefold() in sources:
            raise TransactionConflict('Duplicate transaction source')
        sources.add(source_name.casefold())
        if entry.get('backup') != f'originals/{index:06d}.bin':
            raise TransactionConflict('Invalid original backup location')
        for key in ('source_sha256', 'target_sha256'):
            if entry.get(key) is not None and not re.fullmatch(r'[0-9a-f]{64}', entry[key]):
                raise TransactionConflict('Invalid receipt digest')
        target = entry.get('target')
        if target is not None:
            location = entry.get('location')
            _plain_name(target)
            if location not in ('input', 'discarded'):
                raise TransactionConflict('Invalid transaction target location')
            target_key = (location, target.casefold())
            if target_key in targets: raise TransactionConflict('Duplicate transaction target')
            targets.add(target_key)
    for item in additions:
        name = _plain_name(item.get('target')).casefold()
        if (name in sources or ('input', name) in targets
                or not re.fullmatch('[0-9a-f]{64}', item.get('target_sha256', ''))
                or type(item.get('published')) is not bool):
            raise TransactionConflict('Invalid addition or collision with original')
        targets.add(('input', name))
    return directory, batch


def _target(directory, batch, entry):
    if entry['target'] is None: return None
    return (directory if entry['location'] == 'input' else batch / 'discarded') / entry['target']


def _affected_names(receipt, include_additions):
    names = {item['source'].casefold() for item in receipt['entries']}
    names.update(item['target'].casefold() for item in receipt['entries']
                 if item.get('target') and item.get('location') == 'input')
    if include_additions:
        names.update(item['target'].casefold() for item in receipt.get('additions', []))
    return names


def _later_batches(directory, batch, receipt, withdraw):
    """A later sort can move the output away, leaving no live hash to compare."""
    def order(folder, record):
        stamp = record.get('committed_ns')
        if type(stamp) is int and stamp > 0:
            return stamp
        # Original receipts have no commit timestamp. Prefer the immutable
        # batch creation time on Windows, even if the journal was re-written.
        return getattr(folder.stat(), 'st_birthtime_ns', None) or (folder / 'receipt.json').stat().st_mtime_ns

    selected = _affected_names(receipt, withdraw)
    if not selected:
        return []
    start = order(batch, receipt)
    blockers = []
    for suffix in ('_history', '_trash'):
        parent = directory.with_name(directory.name + suffix)
        if parent.is_symlink() or parent.resolve() != parent:
            raise TransactionConflict('Unsafe history directory')
        if not parent.exists():
            continue
        for other in parent.iterdir():
            if other == batch or not re.fullmatch('faceset-[0-9a-f]{32}', other.name):
                continue
            file = _regular(other / 'receipt.json')
            if file.stat().st_size > _MAX_RECEIPT:
                raise TransactionConflict('Receipt is too large')
            later = json.loads(file.read_bytes())
            if later.get('state') in ('rolled_back', 'failed_before_commit'):
                continue
            stamp = order(other, later)
            if stamp < start:
                continue
            if _paths(file, later)[0] != directory:
                raise TransactionConflict('Recovery history directory mismatch')
            overlap = selected.intersection(_affected_names(later, True))
            if overlap:
                blockers.append((stamp, {'id': other.name, 'count': len(overlap),
                                         'files': sorted(overlap)[:4]}))
    return [item for _, item in sorted(blockers, key=lambda pair: pair[0], reverse=True)]


def _recovery_conflicts(directory, batch, receipt):
    conflicts = []
    original_hashes = {entry['source'].casefold(): entry['source_sha256'] for entry in receipt['entries']}
    outputs = {str(_target(directory, batch, entry)).casefold(): entry['target_sha256']
               for entry in receipt['entries'] if entry['target'] is not None}
    for entry in receipt['entries']:
        backup = batch / entry['backup']
        if not backup.is_file() or backup.resolve() != backup or sha256(backup) != entry['source_sha256']:
            conflicts.append(f'Original backup changed/missing: {entry["source"]}')
        source = directory / entry['source']
        if source.exists():
            try: digest = sha256(_regular(source))
            except (OSError, ValueError): digest = None
            if digest not in (entry['source_sha256'], outputs.get(str(source).casefold())):
                conflicts.append(f'Source has newer/unknown data: {entry["source"]}')
        target = _target(directory, batch, entry)
        if target is not None and target.exists():
            try: digest = sha256(_regular(target))
            except (OSError, ValueError): digest = None
            allowed = [entry['target_sha256']]
            if entry['location'] == 'input': allowed.append(original_hashes.get(target.name.casefold()))
            if digest not in allowed:
                conflicts.append(f'Published output changed: {entry["target"]}')
    return conflicts


def recovery_summary(result):
    return {**{key: result.get(key) for key in ('id', 'input_name', 'operation', 'state', 'group_id')},
            'original_count': len(result['entries']), 'added_count': len(result.get('additions', [])),
            'withdraw_added': result.get('withdraw_added', False), 'dry_run': result.get('dry_run', False),
            'reused': result.get('reused', False), 'conflicts': result.get('conflicts', []),
            'scope_locked': result.get('scope_locked', False),
            'dependencies': result.get('dependencies', []),
            'affected_count': result.get('affected_count', 0),
            'lock_pending': result.get('lock_pending', False)}


def _check_owner(receipt, *, allow_self=False):
    pid = receipt.get('recovery_pid', receipt.get('owner_pid'))
    expected = receipt.get('recovery_identity', receipt.get('owner_identity'))
    if type(pid) is not int or not 0 < pid <= 2**32 - 1:
        raise TransactionConflict('Incomplete transaction owner identity')
    if allow_self and pid == os.getpid():
        return
    identity = _process_identity(pid)
    if identity is not None and (identity in (expected, 'unknown') or expected in (None, 'unknown')):
        raise TransactionConflict('Transaction process may still be running; stop it before recovery')


def _lock_matches(lock, identifier):
    return lock.exists() and _regular(lock).read_text(encoding='ascii') == identifier


def _claim_lock(lock, batch):
    # A hard exit must never leave a partial ID or an ID with no receipt.
    # Windows rename is exclusive, even on a volume without hard links.
    pending = batch / 'staging' / ('owner-' + uuid.uuid4().hex + '.tmp')
    with pending.open('xb') as stream:
        stream.write(batch.name.encode('ascii'))
        stream.flush()
        os.fsync(stream.fileno())
    if os.name == 'nt':
        os.rename(pending, lock)
    else:
        _exclusive_publish(pending, lock)


def _withdraw_candidates(directory, receipt, *, interrupted):
    candidates, conflicts = [], []
    for index, item in enumerate(receipt.get('additions', [])):
        target = directory / item['target']
        if not target.exists() and not target.is_symlink():
            continue
        try:
            if str(_regular(target).stat().st_ino) != item['file_id']:
                # A competing creator may have won the no-clobber race.
                if interrupted:
                    continue
                raise TransactionConflict('File identity changed')
            if sha256(target) != item['target_sha256']:
                raise TransactionConflict('Content changed')
        except (OSError, ValueError, KeyError):
            conflicts.append(f'Added file changed: {target.name}')
        else:
            candidates.append((index, target, item))
    return candidates, conflicts


def recover_transaction(receipt_path, *, dry_run=False, withdraw_added=False, expected_directory=None,
                        expected_receipt_sha256=None):
    return _recover(receipt_path, dry_run, withdraw_added, expected_directory, expected_receipt_sha256)


def _recover(receipt_path, dry_run, withdraw_added, expected_directory, expected_receipt_sha256, *, guarded=False):
    receipt_path = _regular(Path(receipt_path).absolute())
    if receipt_path.stat().st_size > _MAX_RECEIPT:
        raise TransactionConflict('Receipt is too large')
    raw = receipt_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_receipt_sha256 is not None and digest != expected_receipt_sha256:
        raise TransactionConflict('Receipt changed since preview')
    receipt = json.loads(raw.decode('utf-8'))
    del raw
    directory, batch = _paths(receipt_path, receipt)
    if expected_directory is not None and Path(expected_directory).resolve() != directory:
        raise TransactionConflict('Receipt does not belong to the selected directory')
    if not dry_run and not guarded:
        with _mutation_guard(directory, batch):
            # The receipt can change while an earlier recovery releases its lock.
            if sha256(_regular(receipt_path)) != digest:
                raise TransactionConflict('Receipt changed before recovery')
            return _recover_locked(directory, batch, receipt_path, receipt, False, withdraw_added)
    return _recover_locked(directory, batch, receipt_path, receipt, dry_run, withdraw_added)


def _recover_locked(directory, batch, receipt_path, receipt, dry_run, withdraw_added):
    lock = directory / _LOCK
    own_lock = _lock_matches(lock, receipt['id'])
    state = receipt['state']
    if state == 'rolled_back':
        # A crash after the durable success but before unlink must not strand
        # future operations. Never touch a newer batch's lock or a live owner.
        if own_lock and not dry_run:
            _check_owner(receipt)
            if _lock_matches(lock, receipt['id']):
                lock.unlink()
        return {**receipt, 'receipt_path': str(receipt_path), 'reused': True,
                'lock_pending': own_lock and dry_run, 'dry_run': dry_run, 'conflicts': []}
    if state not in ('preparing', 'failed_before_commit', 'prepared', 'removing', 'publishing', 'recovering',
                     'committed', 'rollback_failed'):
        raise TransactionConflict('Batch has no complete original backup for recovery')
    if state != 'committed' or own_lock:
        _check_owner(receipt, allow_self=True)
    if lock.exists() and not own_lock:
        raise TransactionConflict('Another transaction owns the mutation lock')
    preparing = state in ('preparing', 'failed_before_commit')
    if preparing:
        # No deletion is possible before the prepared state.
        conflicts = []
        for entry in receipt['entries']:
            source = directory / entry['source']
            if not source.is_file() or sha256(_regular(source)) != entry['source_sha256']:
                conflicts.append(f'Original changed during aborted preparation: {entry["source"]}')
    else:
        conflicts = _recovery_conflicts(directory, batch, receipt)
    # Older versions persisted the owner and scope, but still said "committed"
    # until success or a caught exception. A hard exit can leave that journal.
    resuming = state in ('recovering', 'rollback_failed') or (
        state == 'committed' and 'recovery_pid' in receipt)
    if resuming and type(receipt.get('withdraw_added')) is not bool:
        raise TransactionConflict('Missing or invalid recovery scope')
    interrupted = state in ('publishing', 'removing', 'prepared') or (
        resuming and receipt.get('interrupted_publish') is True)
    withdraw = bool(receipt.get('additions') and not preparing and
                    (interrupted or (receipt['withdraw_added'] if resuming else withdraw_added)))
    dependencies = []
    if state == 'committed' and not resuming:
        dependencies = _later_batches(directory, batch, receipt, withdraw)
        conflicts.extend('Restore later batch first: ' + item['id'] for item in dependencies)
    if dry_run:
        try:
            _check_intents(_project_side(directory), directory, recovering=True)
        except TransactionConflict as error:
            conflicts.append(str(error))
    candidates = []
    if withdraw:
        candidates, changed = _withdraw_candidates(directory, receipt, interrupted=interrupted)
        conflicts.extend(changed)
        archive = batch / 'withdrawn'
        if archive.is_symlink() or archive.resolve() != archive or (archive.exists() and not archive.is_dir()):
            raise TransactionConflict('Unsafe withdrawal directory')
        for index, item in enumerate(receipt['additions']):
            saved = archive / f'{index:06d}.bin'
            if saved.is_symlink() or (saved.exists() and sha256(_regular(saved)) != item['target_sha256']):
                conflicts.append(f'Withdrawn copy differs: {item["target"]}')
            elif not (directory / item['target']).exists():
                if saved.exists():
                    item['withdrawn'] = f'withdrawn/{index:06d}.bin'
                elif not interrupted or item.get('withdrawn'):
                    conflicts.append(f'Withdrawn copy missing: {item["target"]}')
    if dry_run:
        return {**receipt, 'receipt_path': str(receipt_path), 'dry_run': True, 'conflicts': conflicts,
                'dependencies': dependencies,
                'affected_count': 0 if preparing else len(_affected_names(receipt, withdraw)),
                'withdraw_added': withdraw, 'scope_locked': resuming, 'lock_pending': own_lock}
    if conflicts:
        raise TransactionConflict('; '.join(conflicts))
    if not own_lock:
        _claim_lock(lock, batch)
    if not preparing and receipt['entries']:
        try:
            _probe_publication(batch / 'staging', directory)
        except BaseException:
            # A user-initiated restore that never began has no changes to
            # reconcile. Existing interrupted batches keep their own lock.
            if not own_lock and _lock_matches(lock, receipt['id']):
                lock.unlink()
            raise
    receipt.update(recovery_pid=os.getpid(), recovery_identity=_process_identity(os.getpid()),
                   withdraw_added=withdraw, interrupted_publish=interrupted)
    try:
        if not preparing:
            receipt['state'] = 'recovering'
        _journal(receipt_path, receipt)
        if not preparing:
            _restore_originals(directory, batch, receipt)
        for index, target, item in candidates:
            # Keep an independent, verified copy of explicitly withdrawn files.
            # Failed publication also uses this path so an interrupted unlink
            # can resume without replacing a previously retained copy.
            archive.mkdir(exist_ok=True)
            if archive.resolve() != archive:
                raise TransactionConflict('Withdrawal directory changed')
            saved = archive / f'{index:06d}.bin'
            if not saved.exists():
                pending = batch / 'staging' / ('withdraw-' + uuid.uuid4().hex)
                shutil.copyfile(_regular(target), pending)
                if sha256(pending) != item['target_sha256']:
                    raise TransactionConflict(f'Added file changed during recovery: {target.name}')
                if os.name == 'nt':
                    # Windows rename is exclusive, including when retrying a failed hard link.
                    os.rename(pending, saved)
                else:
                    _exclusive_publish(pending, saved)
            if sha256(_regular(saved)) != item['target_sha256']:
                raise TransactionConflict('Withdrawal copy verification failed')
            if (str(_regular(target).stat().st_ino) != item['file_id']
                    or sha256(target) != item['target_sha256']):
                raise TransactionConflict(f'Added file changed during recovery: {target.name}')
            target.unlink()
            item['withdrawn'] = f'withdrawn/{index:06d}.bin'
        receipt['state'] = 'rolled_back'
        _journal(receipt_path, receipt)
    except BaseException as error:
        if not preparing:
            receipt['state'] = 'rollback_failed'
        receipt['error'] = str(error)
        _journal(receipt_path, receipt)
        raise
    if _lock_matches(lock, receipt['id']):
        lock.unlink()
    return {**receipt, 'receipt_path': str(receipt_path)}


def _restore_originals(directory, batch, receipt):
    for entry in receipt['entries']:
        target = _target(directory, batch, entry)
        if target is not None and target.exists() and sha256(_regular(target)) == entry['target_sha256']:
            target.unlink()
    for index, entry in enumerate(receipt['entries']):
        source = directory / entry['source']
        if source.exists():
            if sha256(_regular(source)) != entry['source_sha256']:
                raise TransactionConflict(f'Source changed during recovery: {source.name}')
            continue
        pending = batch / 'staging' / ('recover-' + uuid.uuid4().hex + '.bin')
        shutil.copyfile(_regular(batch / entry['backup']), pending)
        if sha256(pending) != entry['source_sha256']:
            raise TransactionConflict('Recovery copy verification failed')
        _exclusive_publish(pending, source)


def execute_plan(input_path, changes, *, operation, dry_run=False, cancel_check=None, details=None,
                 additions=None, group_id=None):
    """changes: source name, target name/None, location input/discarded,
    optional payload bytes or ordinary payload_path for a streamed replacement.
    Both forms bind their exact bytes before staging; only one may be supplied.
    Payload omitted means an unchanged-byte rename.
    Every involved source must be a direct ordinary file in input_path.
    additions maps previously absent names to ordinary staged files.
    """
    directory = Path(input_path).absolute()
    with nullcontext() if dry_run or not (changes or additions) else _mutation_guard(directory):
        return _execute_plan(directory, changes, operation, dry_run, cancel_check, details, additions, group_id)


def _execute_plan(directory, changes, operation, dry_run, cancel_check, details, additions, group_id):
    if not directory.is_dir() or directory.resolve() != directory:
        raise TransactionConflict('Faceset must be an ordinary resolved directory')
    if additions is None:
        additions = {}
    if (not isinstance(changes, list) or not isinstance(additions, dict)
            or len(changes) + len(additions) > _MAX_ENTRIES):
        raise TransactionConflict('Invalid batch change count')
    identifier = 'faceset-' + uuid.uuid4().hex
    history = directory.parent / (directory.name + ('_trash' if operation == 'sort' else '_history'))
    if history.exists() and (not history.is_dir() or history.resolve() != history):
        raise TransactionConflict('History directory contains a symlink or is not a directory')
    batch = history / identifier
    receipt_path = batch / 'receipt.json'
    receipt = {'schema': 1, 'id': identifier, 'input_name': directory.name,
               'operation': operation, 'state': 'preview', 'entries': [],
               'owner_pid': os.getpid(), 'owner_identity': _process_identity(os.getpid())}
    if group_id is not None:
        if not re.fullmatch('[0-9a-f]{32}', group_id):
            raise TransactionConflict('Invalid group id')
        receipt['group_id'] = group_id
    if details is not None:
        encoded = json.dumps(details, allow_nan=False)
        if len(encoded.encode('utf-8')) > 1024 * 1024:
            raise TransactionConflict('Transaction details exceed the supported size')
        receipt['details'] = json.loads(encoded)
    source_names = set()
    target_names = set()
    payloads = []
    for index, change in enumerate(changes):
        source = _plain_name(change['source'])
        if source.casefold() in source_names: raise TransactionConflict('Duplicate batch source')
        source_names.add(source.casefold())
        source_path = _regular(directory / source)
        expected_stat = change.get('source_stat')
        if expected_stat is not None and not os.path.samestat(expected_stat, source_path.stat()):
            raise TransactionConflict('Source file identity changed')
        payload = change.get('payload')
        if payload is not None and not isinstance(payload, bytes):
            raise TransactionConflict('Replacement payload must be bytes')
        payload_path = change.get('payload_path')
        if payload_path is not None:
            if payload is not None or not isinstance(payload_path, (str, os.PathLike)):
                raise TransactionConflict('Supply payload bytes or one ordinary payload path')
            payload_path = _regular(Path(payload_path).absolute())
        replacement_digest = (sha256(payload_path) if payload_path is not None else
                              hashlib.sha256(payload).hexdigest() if payload is not None else None)
        expected_payload = change.get('payload_sha256')
        if expected_payload is not None and (not isinstance(expected_payload, str)
                or not re.fullmatch(r'[0-9a-f]{64}', expected_payload)
                or replacement_digest != expected_payload):
            raise TransactionConflict('Replacement payload differs from its expected SHA256')
        target = change.get('target')
        location = change.get('location', 'input')
        if target is not None:
            _plain_name(target)
            if location not in ('input', 'discarded'): raise TransactionConflict('Invalid batch target')
            target_key = (location, target.casefold())
            if target_key in target_names: raise TransactionConflict('Duplicate batch target')
            target_names.add(target_key)
        digest = sha256(source_path)
        expected_source = change.get('source_sha256')
        if expected_source is not None and (not isinstance(expected_source, str)
                or not re.fullmatch(r'[0-9a-f]{64}', expected_source) or digest != expected_source):
            raise TransactionConflict('Source differs from its expected SHA256')
        receipt['entries'].append({'source': source, 'source_sha256': digest,
                                  'target': target, 'location': location,
                                  'target_sha256': replacement_digest if replacement_digest is not None else digest,
                                  'backup': f'originals/{index:06d}.bin', 'published': False})
        payloads.append((payload, payload_path))
    # Include non-participating files, case-insensitively even on a Unix QA
    # host, because production filesystems and historical names are Windows.
    existing = {path.name.casefold(): path for path in directory.iterdir()}
    receipt['additions'] = []
    for name, payload_path in additions.items():
        key = _plain_name(name).casefold()
        if key in existing or ('input', key) in target_names:
            raise FileExistsError(f'New target already exists or is reserved: {name}')
        target_names.add(('input', key))
        receipt['additions'].append({'target': name, 'target_sha256': sha256(_regular(payload_path)),
                                     'published': False})
    for location, target in target_names:
        if location == 'input' and target in existing and target not in source_names:
            raise TransactionConflict(f'Target collides with an untouched file: {existing[target].name}')
    if dry_run or not (changes or additions):
        return {**receipt, 'dry_run': dry_run, 'receipt_path': None}
    lock = directory / _LOCK
    if lock.exists():
        raise TransactionConflict('Another faceset transaction owns the mutation lock')
    mutated = False
    try:
        history.mkdir(exist_ok=True)
        batch.mkdir()
        (batch / 'originals').mkdir()
        (batch / 'staging').mkdir()
        (batch / 'discarded').mkdir()
        receipt['state'] = 'preparing'; _journal(receipt_path, receipt)
        _claim_lock(lock, batch)
        for index, (entry, (payload, payload_path)) in enumerate(zip(receipt['entries'], payloads)):
            if cancel_check and cancel_check(): raise InterruptedError('Faceset transaction cancelled')
            source = _regular(directory / entry['source'])
            if sha256(source) != entry['source_sha256']:
                raise TransactionConflict(f'Source changed after preview: {source.name}')
            backup = batch / entry['backup']
            shutil.copyfile(source, backup)
            if sha256(backup) != entry['source_sha256']:
                raise TransactionConflict('Original backup verification failed')
            if entry['target'] is not None:
                staged = batch / 'staging' / f'{index:06d}.bin'
                if payload_path is not None:
                    if sha256(_regular(payload_path)) != entry['target_sha256']:
                        raise TransactionConflict('Replacement payload changed after preview')
                    shutil.copyfile(payload_path, staged)
                    if sha256(_regular(payload_path)) != entry['target_sha256']:
                        raise TransactionConflict('Replacement payload changed while staging')
                elif payload is None: shutil.copyfile(source, staged)
                else: staged.write_bytes(payload)
                if sha256(staged) != entry['target_sha256']:
                    raise TransactionConflict('Staged output verification failed')
        for index, item in enumerate(receipt['additions']):
            if cancel_check and cancel_check(): raise InterruptedError('Faceset transaction cancelled')
            staged = batch / 'staging' / f'add-{index:06d}.bin'
            shutil.copyfile(_regular(additions[item['target']]), staged)
            if sha256(staged) != item['target_sha256']:
                raise TransactionConflict('New output changed during staging')
            # Bind the file ID before os.link, including a crash between link and unlink.
            item['file_id'] = str(staged.stat().st_ino)
        receipt['state'] = 'prepared'; _journal(receipt_path, receipt)
        # Check the full batch again before the first source mutation.
        for index, (entry, (_payload, payload_path)) in enumerate(zip(receipt['entries'], payloads)):
            if sha256(_regular(directory / entry['source'])) != entry['source_sha256']:
                raise TransactionConflict('Source changed before batch commit')
            if entry['target'] is not None:
                staged = _regular(batch / 'staging' / f'{index:06d}.bin')
                if sha256(staged) != entry['target_sha256']:
                    raise TransactionConflict('Staged output changed before batch commit')
                if payload_path is not None and sha256(_regular(payload_path)) != entry['target_sha256']:
                    raise TransactionConflict('Replacement payload changed before batch commit')
        if cancel_check and cancel_check(): raise InterruptedError('Faceset transaction cancelled')
        if receipt['entries']:
            _probe_publication(batch / 'staging', directory)
        receipt['state'] = 'removing'; _journal(receipt_path, receipt)
        for entry, change in zip(receipt['entries'], changes):
            source = _regular(directory / entry['source'])
            if (sha256(source) != entry['source_sha256'] or change.get('source_stat') is not None
                    and not os.path.samestat(change['source_stat'], source.stat())):
                raise TransactionConflict('Source changed during batch commit')
            mutated = True
            source.unlink()
        receipt['state'] = 'publishing'; _journal(receipt_path, receipt)
        for index, entry in enumerate(receipt['entries']):
            if cancel_check and cancel_check(): raise InterruptedError('Faceset transaction cancelled')
            target = _target(directory, batch, entry)
            if target is not None:
                staged = _regular(batch / 'staging' / f'{index:06d}.bin')
                if sha256(staged) != entry['target_sha256']:
                    raise TransactionConflict('Staged output changed before publication')
                _exclusive_publish(staged, target)
                if sha256(_regular(target)) != entry['target_sha256']:
                    raise TransactionConflict('Published output verification failed')
                entry['published'] = True
                # During publication recovery checks the actual target digests,
                # never these progress flags. Avoid rewriting and fsyncing the
                # entire manifest per image in large XSeg/extraction batches.
        for index, item in enumerate(receipt['additions']):
            if cancel_check and cancel_check(): raise InterruptedError('Faceset transaction cancelled')
            staged = _regular(batch / 'staging' / f'add-{index:06d}.bin')
            target = directory / item['target']
            if sha256(staged) != item['target_sha256'] or str(staged.stat().st_ino) != item['file_id']:
                raise TransactionConflict('New output changed before publication')
            mutated = True
            _exclusive_publish(staged, target)
            item['published'] = True
            if sha256(_regular(target)) != item['target_sha256']:
                raise TransactionConflict('New output changed during publication')
        receipt['committed_ns'] = time.time_ns()
        receipt['state'] = 'committed'; _journal(receipt_path, receipt)
    except BaseException as error:
        receipt['error'] = str(error)
        if mutated:
            try:
                # The last durable journal already identifies all staged files.
                # Keep the lock if recovery itself fails, even during preflight.
                _recover(receipt_path, False, True, directory, None, guarded=True)
            except BaseException as recovery_error:
                receipt['state'] = 'rollback_failed'
                raise TransactionConflict(f'Batch failed; originals retained at {receipt_path}; recovery failed: {recovery_error}') from error
        else:
            receipt['state'] = 'failed_before_commit'
            if batch.exists(): _journal(receipt_path, receipt)
        raise
    finally:
        if receipt['state'] != 'rollback_failed' and _lock_matches(lock, identifier):
            lock.unlink()
    return {**receipt, 'receipt_path': str(receipt_path), 'archive_path': str(batch)}
