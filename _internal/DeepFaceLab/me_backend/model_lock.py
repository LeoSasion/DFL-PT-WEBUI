"""Cross-process writer exclusion, shared by training and model recovery."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import stat
from core.file_hash import file_sha256

ME_RESTORE_PENDING = '.me-restore.json'
TAE_RESTORE_PENDING = '.tae-restore.json'
SAVE_PENDING = '.checkpoint-save'
RETAINED_TAE = (1_280_237_125, '48b5a4ec4ffb1a0a9948297a60f0f7f2b3a828d44d178a40de4a06c7c575563c')


def protect_pretrained_parent(directory):
    """The retained 1,007,686-step pretraining generation is source-only."""
    # Iteration and metadata are neither unique nor guaranteed to survive a move.
    size, digest = RETAINED_TAE
    directory = Path(directory).resolve()
    for root in (directory, *directory.parents):
        checkpoint = root / 'tae.pt'
        try:
            info = checkpoint.stat()
        except FileNotFoundError:
            continue
        if info.st_size == size and file_sha256(checkpoint) == digest:
            raise PermissionError('Permanent TAE pretraining parent is read-only. Initialize a new identity instead.')


def require_save_complete(directory):
    try:
        (Path(directory) / SAVE_PENDING).lstat()
    except FileNotFoundError:
        return
    raise RuntimeError('Checkpoint save is pending; run recover-save on the stopped model')


@contextmanager
def model_write_lock(directory, *, restoring=None, recovering_save=False):
    # Failed initialization must not leave an empty model that blocks creation.
    directory = Path(directory).resolve()
    # The persistent lock lives beside the model. A nested backup can otherwise
    # leave a lock inside the retained parent even for a read-only operation.
    protect_pretrained_parent(directory.parent)
    directory.parent.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(os.path.normcase(directory.name).encode('utf-8')).hexdigest()
    lock = directory.parent / f'.dfl-writer-{key}.lock'
    try:
        info = lock.lstat()
    except FileNotFoundError:
        pass
    else:
        if not stat.S_ISREG(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise RuntimeError('Unexpected model lock path')
    # Do not unlink the file. Closing the descriptor releases the OS lock,
    # including on abrupt process exit, with no PID-based stale-lock removal.
    with lock.open('a+b') as stream:
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError('Model in use or unavailable for exclusive writing: ' + directory.name) from error
        if not recovering_save:
            require_save_complete(directory)
        for family, name in (('ME', ME_RESTORE_PENDING), ('TAE', TAE_RESTORE_PENDING)):
            marker = directory / name
            if family != restoring and (marker.exists() or marker.is_symlink()):
                raise RuntimeError(f'{family} restore is pending; retry restore-backup before writing')
        yield
