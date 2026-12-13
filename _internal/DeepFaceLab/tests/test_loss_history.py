"""Synthetic journal fixtures only. No production checkpoints or training."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from me_backend.loss_history import inspect_history


def rows(*iterations, newline=b'\n'):
    return b''.join(json.dumps({'iteration': i}).encode() + newline for i in iterations)


def inspect(tmp_path, data, saved, **options):
    path = tmp_path / 'loss-history.jsonl'
    path.write_bytes(data)
    before = path.stat().st_mtime_ns
    result = inspect_history(path, saved, **options)
    assert path.read_bytes() == data and path.stat().st_mtime_ns == before
    assert list(tmp_path.iterdir()) == [path]
    return result


@pytest.mark.parametrize('newline', [b'\n', b'\r\n'])
def test_contiguous_with_optional_unsaved_tail(tmp_path, newline):
    saved = rows(1, 2, newline=newline)
    assert inspect(tmp_path, saved, 2).status == 'aligned'
    for tail in (rows(3, 4), b'{"iter', rows(3) + b'{"iteration":4}'):
        report = inspect(tmp_path, saved + tail, 2)
        assert report.status == 'tail'
        assert report.prefix_bytes == len(saved)
        assert report.partial == (not tail.endswith(b'\n'))
    assert inspect(tmp_path, saved, 0).prefix_bytes == 0


def test_later_branch_must_reach_saved_iteration(tmp_path):
    data = rows(1, 2, 3, 4, 3)
    report = inspect(tmp_path, data, 4)
    assert report.status == 'conflict'
    assert report.last_iteration == 3 and report.prefix_bytes is None
    assert report.issue == 'behind-checkpoint'
    report = inspect(tmp_path, data + rows(4, 5, 4, 5, 6), 5)
    assert report.status == 'review'
    assert [(r.line, r.previous, r.resumed) for r in report.rewinds] == [(5, 4, 3), (8, 5, 4)]
    assert report.prefix_bytes is None
    assert report.records == 10 and report.last_iteration == 6


@pytest.mark.parametrize('data,reason', [
    (rows(1, 3), 'gap'), (rows(2, 3), 'unexpected-start'),
    (rows(1, 2) + b'{"iteration":3', 'behind-checkpoint'),
    (rows(1) + b'not json\n' + rows(2, 3), 'invalid-record'),
    (b'[]\n', 'invalid-record'), (b'\xff\n', 'invalid-record'),
    (rows(True), 'invalid-record'), (rows(0), 'invalid-record'),
    (rows(-1), 'invalid-record'), (rows(1.0), 'invalid-record'),
    pytest.param(rows(1) + b' ' * 1_000_001 + b'\n', 'oversized-record', id='oversized'),
])
def test_no_guessing_when_damaged(tmp_path, data, reason):
    result = inspect(tmp_path, data, 3)
    assert result.status == 'conflict' and result.issue == reason
    assert result.prefix_bytes is None


def test_missing_legacy_history_and_explicit_start(tmp_path):
    path = tmp_path / 'loss-history.jsonl'
    assert inspect_history(path, 9).status == 'absent' and not path.exists()
    assert inspect(tmp_path, b'', 0).status == 'aligned'
    assert inspect(tmp_path, b'', 9).status == 'conflict'
    assert inspect(tmp_path, rows(10, 11), 11, first_iteration=10).status == 'aligned'
    with pytest.raises(ValueError):
        inspect_history(path, True)
    with pytest.raises(ValueError):
        inspect_history(path, 5, first_iteration=7)


def test_million_steps_two_rewinds(tmp_path):
    path = tmp_path / 'loss-history.jsonl'
    with path.open('wb') as stream:
        for start, stop in ((1, 147682), (147601, 826690), (826151, 1007687)):
            for n in range(start, stop):
                stream.write(b'{"iteration":%d}\n' % n)
    report = inspect_history(path, 1_007_686)
    assert report.status == 'review'
    assert report.records == 1_008_306 and report.last_iteration == 1_007_686
    assert [r.previous + 1 - r.resumed for r in report.rewinds] == [81, 539]


@pytest.mark.parametrize('trailer', [rows(3, 4), rows(3) + b'{"i', b'{"iter'])
def test_reconcile_tail_preserves_original_and_is_idempotent(tmp_path, trailer):
    from me_backend.loss_history import reconcile_history
    history = tmp_path / 'loss-history.jsonl'
    prefix = rows(1, 2, newline=b'\r\n')
    history.write_bytes(prefix + trailer)
    backup = reconcile_history(history, 2)
    assert backup.read_bytes() == prefix + trailer
    assert history.read_bytes() == prefix
    assert reconcile_history(history, 2) is None


def test_branch_recovery_needs_current_digest_and_keeps_latest_sequence(tmp_path):
    from me_backend.loss_history import reconcile_history
    history = tmp_path / 'loss-history.jsonl'
    first = rows(1, 2)
    last = rows(3, 4).replace(b'}', b', "new":1}')
    data = first + rows(3, 4) + last + rows(5)
    history.write_bytes(data)
    for digest in (None, '0'*64):
        with pytest.raises(ValueError, match='review'):
            reconcile_history(history, 4, approved_sha256=digest)
        assert history.read_bytes() == data
    report = inspect_history(history, 4)
    assert report.retained_lines == [(1, 2), (5, 6)]
    backup = reconcile_history(history, 4, approved_sha256=report.sha256)
    assert backup.read_bytes() == data
    assert history.read_bytes() == first + last


def test_nested_rewinds_compute_nonoverlapping_ranges(tmp_path):
    data = rows(1, 2, 3, 4, 3, 4, 5, 2, 3, 4, 5, 4, 5, 6)
    ranges = inspect(tmp_path, data, 5).retained_lines
    assert ranges == [(1, 1), (8, 9), (12, 13)]
    lines = data.splitlines(keepends=True)
    assert b''.join(row for start, end in ranges for row in lines[start-1:end]) == rows(1, 2, 3, 4, 5)


def test_cli_requires_exact_review_and_archives_before_applying(tmp_path):
    import hashlib
    import torch
    header = dict(format='tae-liae-pytorch', version=1, iteration=3)
    torch.save(header, tmp_path / 'tae.pt')
    (tmp_path / 'metadata.json').write_text(json.dumps(dict(header, checkpoint='tae.pt')))
    journal = tmp_path / 'loss-history.jsonl'
    data = rows(1, 2, 3, 2, 3, 4)
    journal.write_bytes(data)
    tool = Path(__file__).resolve().parents[3] / 'tools' / 'training-history-audit.py'
    command = [sys.executable, '-IB', str(tool), '--model', str(tmp_path),
               '--saved-iteration', '3', '--apply-reviewed-sha256']
    def apply(digest):
        return subprocess.run([*command, digest], capture_output=True, text=True, timeout=45)
    assert apply('0'*64).returncode == 1 and journal.read_bytes() == data
    proc = apply(hashlib.sha256(data).hexdigest())
    assert proc.returncode == 0, proc.stdout
    report = json.loads(proc.stdout)
    assert report['status'] == 'aligned'
    assert (tmp_path / report['original_history']).read_bytes() == data
    assert journal.read_bytes() == rows(1, 2, 3)


def test_reconcile_refuses_short_branch_and_preserves_bytes_on_replace_error(tmp_path, monkeypatch):
    import os
    from me_backend.loss_history import reconcile_history
    history = tmp_path / 'loss-history.jsonl'
    data = rows(1, 2, 3, 4, 3)
    history.write_bytes(data)
    with pytest.raises(ValueError, match='behind-checkpoint'):
        reconcile_history(history, 4, approved_sha256=inspect_history(history, 4).sha256)
    assert history.read_bytes() == data
    history.write_bytes(rows(1, 2, 3))
    replace = os.replace
    def deny(source, target):
        if target == history:
            raise PermissionError('locked')
        replace(source, target)
    with monkeypatch.context() as changes:
        changes.setattr(os, 'replace', deny)
        with pytest.raises(PermissionError):
            reconcile_history(history, 2)
    assert history.read_bytes() == rows(1, 2, 3)
    assert reconcile_history(history, 2).read_bytes() == rows(1, 2, 3)


def test_declared_late_start_roundtrips_through_backup(tmp_path):
    from me_backend.checkpoint_backup import create_backup
    (tmp_path / 'me.pt').write_bytes(b'synthetic')
    (tmp_path / 'metadata.json').write_text(json.dumps({
        'modelClass': 'ME', 'iteration': 15, 'historyFirstIteration': 13}))
    (tmp_path / 'loss-history.jsonl').write_bytes(rows(13, 14, 15))
    backup = create_backup(tmp_path, 15)
    assert (Path(backup['path']) / 'loss-history.jsonl').read_bytes() == rows(13, 14, 15)


@pytest.mark.parametrize('name,kind', [('me.pt', 'me-pytorch'), ('tae.pt', 'tae-liae-pytorch')])
def test_cli_uses_checkpoint_not_metadata_or_line_count(tmp_path, name, kind):
    import torch
    torch.save(dict(format=kind, version=1, iteration=2), tmp_path / name)
    (tmp_path / 'metadata.json').write_text('{"iteration":3}', encoding='utf-8')
    (tmp_path / 'loss-history.jsonl').write_bytes(rows(1, 2, 3))
    files = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    tool = Path(__file__).resolve().parents[3] / 'tools' / 'training-history-audit.py'
    proc = subprocess.run([sys.executable, '-IB', str(tool), '--model', str(tmp_path)],
                          capture_output=True, text=True, timeout=45)
    report = json.loads(proc.stdout)
    assert proc.returncode == 2 and report['status'] == 'tail'
    assert report['checkpoint_iteration'] == 2 and report['metadata_matches'] is False
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == files
