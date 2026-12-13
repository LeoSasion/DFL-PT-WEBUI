"""Recover pretraining metadata without loading a model or pool."""
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

from core.file_hash import file_sha256


DATA_FILES = ("pretraining-manifest.jsonl", "pretraining-data.json")
PENDING = ".pretraining-pending"
_SHA256 = re.compile("[a-f0-9]{64}")


def digest(path):
    if path.is_symlink() or path.is_junction():
        raise ValueError(f"Unexpected link in pretraining data publication: {path}")
    return file_sha256(path) if path.exists() else None


def recover_pretraining_publication(directory):
    """Undo interrupted replacements under the model writer lock. Retain evidence on conflict."""
    pending = directory / PENDING
    if pending.is_symlink() or pending.is_junction():
        raise ValueError(f"Unexpected pretraining recovery link: {pending}")
    if not pending.exists():
        return
    allowed = {"state.json", *DATA_FILES, *("old-" + name for name in DATA_FILES)}
    if (not pending.is_dir() or
            any(p.name not in allowed or p.is_symlink() or p.is_junction() or not p.is_file()
                for p in pending.iterdir())):
        raise ValueError(f"Unexpected pretraining recovery files in {pending}")
    state = json.loads((pending / "state.json").read_text(encoding="utf-8"))
    if not isinstance(state, dict) or set(state) != set(DATA_FILES):
        raise ValueError("Invalid pretraining recovery state")
    restore = []
    for name in DATA_FILES:
        pair = state[name]
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("Invalid pretraining recovery state")
        old, new = pair
        if (not isinstance(new, str) or not _SHA256.fullmatch(new)
                or old is not None and (not isinstance(old, str) or not _SHA256.fullmatch(old))):
            raise ValueError(f"Invalid pretraining recovery checksums: {name}")
        target, backup = directory / name, pending / ("old-" + name)
        current = digest(target)
        # A previous rollback attempt may already have moved the original into place.
        if (current not in (old, new) or digest(pending / name) not in (None, new)
                or ((current != old or backup.exists()) and digest(backup) != old)):
            raise ValueError(f"Pretraining data changed during recovery: {name}")
        if current != old:
            restore.append((target, backup if old is not None else None))
    with tempfile.TemporaryDirectory(dir=directory, prefix=".pretraining-") as root:
        root = Path(root)
        # Keep both originals in the journal until the complete pair is back.
        for target, backup in restore:
            if backup is not None:
                staged = root / target.name
                shutil.copyfile(backup, staged)
                with staged.open("r+b") as stream:
                    os.fsync(stream.fileno())
                if digest(staged) != state[target.name][0]:
                    raise ValueError(f"Pretraining data changed during recovery: {target.name}")
        for target, backup in restore:
            if digest(target) != state[target.name][1]:
                raise ValueError(f"Pretraining data changed during recovery: {target.name}")
            if backup is None:
                target.unlink()
            else:
                os.replace(root / target.name, target)
        if any(digest(directory / name) != state[name][0] for name in DATA_FILES):
            raise ValueError("Pretraining data changed during recovery; recovery files retained")
        pending.rename(root / "recovered")
