"""Iteration audit and recoverable journal alignment shared by ME and TAE."""
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from core.file_hash import file_sha256
from .model_lock import protect_pretrained_parent


HISTORY_FILE = 'loss-history.jsonl'
MAX_RECORD_BYTES = 1_000_000
MAX_REWINDS = 1024


@dataclass(frozen=True)
class Rewind:
    line: int
    previous: int
    resumed: int


@dataclass
class HistoryCheck:
    checkpoint_iteration: int
    first_iteration: int
    status: str = 'aligned'
    records: int = 0
    last_iteration: int | None = None
    prefix_bytes: int | None = None
    partial: bool = False
    rewinds: list[Rewind] = field(default_factory=list)
    issue: str | None = None
    issue_line: int | None = None
    sha256: str | None = None
    retained_lines: list[tuple[int, int]] = field(default_factory=list)

    def conflict(self, issue, line=None):
        self.status, self.issue, self.issue_line = 'conflict', issue, line
        self.prefix_bytes = None
        return self


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def _retained_lines(result):
    """Return inclusive line ranges, replacing each abandoned branch at its fork."""
    starts = [(result.first_iteration, 1)]
    for rewind in result.rewinds:
        while starts and starts[-1][0] >= rewind.resumed:
            starts.pop()
        starts.append((rewind.resumed, rewind.line))
    stop = result.checkpoint_iteration + 1
    for index, (step, line) in enumerate(starts):
        if step >= stop:
            break
        end = min(stop, starts[index + 1][0]) if index + 1 < len(starts) else stop
        yield line, line + end - step - 1


def inspect_history(path, checkpoint_iteration, *, first_iteration=1):
    """Inspect one stopped model. Only a contiguous prefix has a safe byte offset.

    An earlier branch may already have passed the checkpoint. Only the final
    branch's endpoint determines whether the saved iteration is reachable.
    """
    if type(checkpoint_iteration) is not int or checkpoint_iteration < 0:
        raise ValueError('Invalid checkpoint iteration')
    if type(first_iteration) is not int or not 1 <= first_iteration <= checkpoint_iteration + 1:
        raise ValueError('Invalid first recorded iteration')
    result = HistoryCheck(checkpoint_iteration, first_iteration)
    path = Path(path)
    try:
        reader = path.open('rb')
    except FileNotFoundError:
        if path.is_symlink():
            raise ValueError('Broken loss history link')
        result.status = 'absent'
        return result

    previous = first_iteration - 1
    offset = 0
    digest = hashlib.sha256()
    if previous == checkpoint_iteration:
        result.prefix_bytes = 0
    with reader:
        identity = _identity(os.fstat(reader.fileno()))
        while line := reader.readline(MAX_RECORD_BYTES + 1):
            digest.update(line)
            number = result.records + 1
            if len(line) > MAX_RECORD_BYTES:
                return result.conflict('oversized-record', number)
            if not line.endswith(b'\n'):
                result.partial = True
                break
            try:
                row = json.loads(line)
            except (ValueError, RecursionError):
                return result.conflict('invalid-record', number)
            step = row.get('iteration') if isinstance(row, dict) else None
            if type(step) is not int or step < 1:
                return result.conflict('invalid-record', number)
            if (number == 1 and step != first_iteration) or step < first_iteration:
                return result.conflict('unexpected-start', number)
            if step > previous + 1:
                return result.conflict('gap', number)
            if step <= previous:
                if len(result.rewinds) >= MAX_REWINDS:
                    return result.conflict('too-many-rewinds', number)
                result.rewinds.append(Rewind(number, previous, step))
                result.prefix_bytes = None
            offset += len(line)
            if step == checkpoint_iteration and not result.rewinds:
                result.prefix_bytes = offset
            result.records = number
            result.last_iteration = previous = step
        if identity != _identity(path.stat()):
            return result.conflict('changed-during-read')

    result.sha256 = digest.hexdigest()
    if previous < checkpoint_iteration:
        return result.conflict('behind-checkpoint', result.records + 1)
    result.retained_lines = list(_retained_lines(result))
    if result.rewinds:
        result.status = 'review'
    elif previous > checkpoint_iteration or result.partial:
        result.status = 'tail'
    return result


def reconcile_history(path, checkpoint_iteration, *, first_iteration=1, approved_sha256=None):
    """Caller holds the model writer lock. Never guess a branch without approval."""
    path = Path(path)
    if path.is_symlink() or path.is_junction():
        raise ValueError('Refusing a redirected loss history')
    report = inspect_history(path, checkpoint_iteration, first_iteration=first_iteration)
    if report.status == 'conflict':
        raise ValueError(f'Loss history conflict at line {report.issue_line}: {report.issue}')
    if report.status in ('aligned', 'absent'):
        return None
    if report.status == 'review' and approved_sha256 != report.sha256:
        raise ValueError('Loss history contains iteration rewinds; review with tools/training-history-audit.py before resuming')
    if approved_sha256 is not None and approved_sha256 != report.sha256:
        raise ValueError('Loss history changed since review')

    protect_pretrained_parent(path.parent)
    original = _identity(path.stat())
    # Keep an independent, durable copy. Recovery files never count as active
    # history; a crash before the final replacement leaves the original live.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='loss-history-before-',
                                     suffix='.jsonl', delete=False) as saved:
        archive = Path(saved.name)
        with path.open('rb') as source:
            shutil.copyfileobj(source, saved, length=1024 * 1024)
        saved.flush()
        os.fsync(saved.fileno())
    if file_sha256(archive) != report.sha256:
        raise ValueError('Loss history changed during archival')
    with tempfile.TemporaryDirectory(dir=path.parent, prefix='.history-') as staging:
        candidate = Path(staging) / HISTORY_FILE
        with archive.open('rb') as source, candidate.open('xb') as target:
            line = 0
            for start, end in report.retained_lines:
                while line < end:
                    data = source.readline(MAX_RECORD_BYTES + 1)
                    if not data or len(data) > MAX_RECORD_BYTES:
                        raise ValueError('Unexpected archived history content')
                    line += 1
                    if line >= start:
                        target.write(data)
            target.flush()
            os.fsync(target.fileno())
        staged = inspect_history(candidate, checkpoint_iteration, first_iteration=first_iteration)
        if staged.status != 'aligned':
            raise ValueError('Staged loss history failed verification')
        if (file_sha256(archive) != report.sha256 or file_sha256(path) != report.sha256
                or _identity(path.stat()) != original):
            raise ValueError('Loss history changed before publication')
        os.replace(candidate, path)
    return archive
