"""Only generated media. Exercise the real CLI workers, receipt and side lock."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from core.faceset_transaction import guard_media_output, recover_transaction, TransactionConflict
from core.interact import interact as io
from DFLIMG import DFLJPG
from mainscripts import FacesetResizer
from tests.me_fixtures import make_aligned


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.delenv('DFL_WEB_CONFIRM', raising=False)
    monkeypatch.delenv('DFL_SILENT_INPUT', raising=False)
    monkeypatch.setenv('PYTHONUTF8', '1')
    monkeypatch.setattr(io, 'input_int', lambda *a, **k: 256)
    monkeypatch.setattr(io, 'input_str', lambda *a, **k: 'same')
    return make_aligned(tmp_path.resolve() / 'data_src' / 'aligned', count=2)


def contents(directory):
    return {p.name: p.read_bytes() for p in directory.glob('*.jpg')}


def test_cli_repeats_keep_originals_and_all_previous_outputs(folder):
    before = contents(folder)
    root = make_aligned(folder.parent / 'aligned_resized', count=1)
    previous = contents(root)
    sentinel = root / 'old' / 'saved.txt'
    sentinel.parent.mkdir()
    sentinel.write_text('synthetic')
    for answer in ('n\n', '\n', ''):
        run = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / 'main.py'),
                              'facesettool', 'resize', '--input-dir', str(folder)],
                             input='256\nsame\n' + answer, capture_output=True, encoding='utf8', timeout=40)
        assert run.returncode == 0, run.stderr
        assert '[DFL_CONFIRM:resize_replace:' in run.stdout and '[n]' in run.stdout
        assert contents(folder) == before and contents(root) == previous
        assert sentinel.read_text() == 'synthetic'
    batches = list(root.glob('resize-*'))
    assert len(batches) == 3
    for batch in batches:
        assert contents(batch).keys() == before.keys()
        image = DFLJPG.load(batch / '001.jpg')
        assert image.has_xseg_mask() and image.get_shape()[:2] == (256, 256)
    assert not (folder.parent / 'aligned_history').exists()


@pytest.mark.parametrize('change', ['source', 'copy', 'identity', 'added'])
def test_confirm_refuses_external_changes(folder, monkeypatch, change):
    before = contents(folder)
    def respond(_question):
        batch, = (folder.parent / 'aligned_resized').glob('resize-*')
        target = (batch if change == 'copy' else folder) / '000.jpg'
        if change == 'identity':
            target.rename(folder / 'previous.bin')
            target.write_bytes(before['000.jpg'])
        elif change == 'added':
            before['new.jpg'] = before['000.jpg']
            (folder / 'new.jpg').write_bytes(before['new.jpg'])
        else:
            target.write_bytes(b'external edit')
            if change == 'source':
                before['000.jpg'] = target.read_bytes()
        return 'y'
    monkeypatch.setattr(io, 'input', respond)
    with pytest.raises(TransactionConflict):
        FacesetResizer.process_folder(folder)
    assert contents(folder) == before
    assert not (folder.parent / 'aligned_history').exists()


def test_holds_side_and_rechecks_after_confirmation(folder, monkeypatch):
    before = contents(folder)
    side = folder.parent
    with guard_media_output(side):
        with pytest.raises(TransactionConflict, match='lock busy'):
            FacesetResizer.process_folder(folder)
    assert not (side / 'aligned_resized').exists()
    guard = guard_media_output(side)
    def respond(_question):
        guard.__enter__()
        return 'y'
    monkeypatch.setattr(io, 'input', respond)
    try:
        with pytest.raises(TransactionConflict, match='lock busy'):
            FacesetResizer.process_folder(folder)
    finally:
        guard.__exit__(None, None, None)
    assert contents(folder) == before


def test_killed_after_first_removal_recovers_exact_files_once(folder):
    before = contents(folder)
    script = """
import os,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from mainscripts import FacesetResizer
folder=Path(sys.argv[2])
unlink=Path.unlink
def interrupt(path,*args,**kwargs):
    unlink(path,*args,**kwargs)
    if path.parent==folder and path.suffix=='.jpg':
        os._exit(73)
Path.unlink=interrupt
FacesetResizer.process_folder(folder)
"""
    run = subprocess.run([sys.executable, '-I', '-X', 'utf8', '-c', script,
                          str(Path(__file__).resolve().parents[1]), str(folder)],
                         input='256\nsame\ny\n', capture_output=True, encoding='utf8', timeout=40)
    assert run.returncode == 73, (run.stdout, run.stderr)
    assert len(contents(folder)) == 1
    path, = (folder.parent / 'aligned_history').glob('faceset-*/receipt.json')
    receipt = json.loads(path.read_text(encoding='utf8'))
    assert receipt['operation'] == 'resize_replace' and receipt['state'] == 'removing'
    assert recover_transaction(path, dry_run=True)['conflicts'] == []
    assert recover_transaction(path)['state'] == 'rolled_back'
    assert recover_transaction(path)['reused']
    assert contents(folder) == before
    assert not (folder / '.faceset-transaction.lock').exists()
    copies = folder.parent / 'aligned_resized' / ('resize-' + receipt['group_id'])
    assert len(contents(copies)) == 2
