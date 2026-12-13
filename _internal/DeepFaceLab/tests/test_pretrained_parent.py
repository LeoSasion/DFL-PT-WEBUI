"""Exercise real write boundaries using a tiny, synthetic retained generation."""
import json
from pathlib import Path
import runpy
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch

from dfm_export.exporter import export_dfm
from dfm_export.publication import recover_publication
from me_backend.loss_history import reconcile_history
from core.file_hash import file_sha256
from me_backend import model_lock
from me_backend.model_lock import model_write_lock
from me_backend.tae_adapter import TAEInferenceModel
from merger.session_data import save_session
from tae.checkpoint import atomic_save


def inventory(directory):
    return {p.relative_to(directory): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
            for p in directory.rglob('*')}


@pytest.fixture
def parent(tmp_path, monkeypatch):
    root = tmp_path / 'parent'
    root.mkdir()
    header = dict(format='tae-liae-pytorch', version=1, training_mode='pretraining',
                  iteration=1_007_686, historyFirstIteration=1_007_686, checkpoint='tae.pt')
    torch.save(header, root / 'tae.pt')
    checkpoint = root / 'tae.pt'
    monkeypatch.setattr(model_lock, 'RETAINED_TAE', (checkpoint.stat().st_size, file_sha256(checkpoint)))
    (root / 'metadata.json').write_text(json.dumps(header), encoding='utf-8')
    (root / 'loss-history.jsonl').write_bytes(b'{"iteration":1007686}\n{"iteration":1007687}\n')
    (root / 'merger_session.dat').write_bytes(b'original session')
    before = inventory(root)
    yield root
    assert inventory(root) == before


def test_independent_pretraining_at_same_iteration_is_writable(parent, tmp_path):
    checkpoint = tmp_path / 'other' / 'tae.pt'
    checkpoint.parent.mkdir()
    # Same metadata and byte count, different checkpoint digest.
    checkpoint.write_bytes(b'x' * (parent / 'tae.pt').stat().st_size)
    (checkpoint.parent / 'metadata.json').write_bytes((parent / 'metadata.json').read_bytes())
    atomic_save({'iteration': 1_007_687}, checkpoint)
    assert torch.load(checkpoint, weights_only=True)['iteration'] == 1_007_687


def test_parent_history_allows_audit_but_rejects_even_an_exact_review(parent, monkeypatch, capsys):
    tool = Path(__file__).resolve().parents[3] / 'tools' / 'training-history-audit.py'
    command = [sys.executable, '-IB', str(tool), '--model', str(parent)]
    audit = subprocess.run(command, capture_output=True, text=True, timeout=45)
    report = json.loads(audit.stdout)
    assert audit.returncode == 2 and report['status'] == 'tail' and report['metadata_matches']
    # Run the write path in this process so it sees the synthetic checkpoint pin.
    monkeypatch.setattr(sys, 'argv', [str(tool), '--model', str(parent), '--apply-reviewed-sha256',
                                     report['sha256'], '--saved-iteration', '1007686'])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(tool), run_name='__main__')
    assert result.value.code == 1 and 'read-only' in json.loads(capsys.readouterr().out)['message']


@pytest.mark.parametrize('field', ['output_path', 'output_mask_path'])
def test_merge_cannot_use_unrelated_parent_as_destination(parent, tmp_path, field):
    from mainscripts import Merger
    args = dict(model_class_name='TAE', saved_models_path=tmp_path / 'other-models',
                input_path=tmp_path, aligned_path=tmp_path / 'aligned',
                output_path=tmp_path / 'merged', output_mask_path=tmp_path / 'masks')
    args[field] = parent / 'nested'
    with pytest.raises(PermissionError, match='read-only'):
        Merger.main(**args)
    assert not (tmp_path / 'merged').exists() and not (tmp_path / 'masks').exists()


@pytest.mark.parametrize('mode', ['normal', 'extreme'])
@pytest.mark.parametrize('nested', [False, True])
def test_parent_export_refuses_before_recovery_or_directory_creation(parent, mode, nested):
    output = parent / 'missing' / 'nested' / 'test.dfm' if nested else None
    with patch('dfm_export.exporter.recover_publication', side_effect=AssertionError('entered recovery')):
        with pytest.raises(PermissionError, match='read-only'):
            export_dfm(parent, output, mode=mode, family='TAE')


def test_parent_export_can_read_into_an_independent_directory(parent, tmp_path):
    with patch('dfm_export.exporter.load_network', side_effect=ValueError('reached read-only load')):
        with pytest.raises(ValueError, match='reached read-only load'):
            export_dfm(parent, tmp_path / 'exports' / 'model.dfm', family='TAE')


def test_direct_recovery_and_nested_locks_cannot_write_to_parent(parent):
    with pytest.raises(PermissionError, match='read-only'):
        reconcile_history(parent / 'loss-history.jsonl', 1_007_686, first_iteration=1_007_686)
    with pytest.raises(PermissionError, match='read-only'):
        recover_publication(parent / 'model.dfm')
    with pytest.raises(PermissionError, match='read-only'), model_write_lock(parent / 'backups' / 'copy'):
        pytest.fail('Created a nested writer lock')


def test_parent_interactive_session_refused_before_legacy_backup(parent):
    model = TAEInferenceModel.__new__(TAEInferenceModel)
    model.directory = parent
    with pytest.raises(PermissionError, match='read-only'):
        model.get_strpath_storage_for_file('merger_session.dat')
    with pytest.raises(PermissionError, match='read-only'):
        save_session(parent / 'merger_session.dat', {}, preserve_legacy=True)
