"""Check the compatibility CLI without starting training or probing hardware."""
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import pytest


@pytest.fixture
def invoke(tmp_path, monkeypatch):
    from core.leras import nn
    entry = Path(__file__).resolve().parents[1] / 'main.py'
    args = [str(entry), 'train', '--model', 'TAE', '--cpu-only', '--model-dir', str(tmp_path),
            '--force-model-name', 'sample', '--training-data-src-dir', str(tmp_path / 'src'),
            '--training-data-dst-dir', str(tmp_path / 'dst')]
    monkeypatch.setattr('multiprocessing.set_start_method', lambda method: None)
    monkeypatch.setattr('core.osex.set_process_lowest_prio', lambda: None)
    monkeypatch.setattr(nn, 'initialize_main_env', lambda **kwargs: None)
    monkeypatch.setattr('torch.set_num_threads', lambda count: None)

    def run(*options):
        monkeypatch.setattr(sys, 'argv', [*args, *options])
        with patch('tae.train.train_web') as start, pytest.raises(SystemExit) as result:
            runpy.run_path(str(entry), run_name='__main__')
        assert result.value.code == 0
        start.assert_called_once()
        return start.call_args.args[0]

    return run


def test_main_tae_explicit_backup_policy(invoke):
    args = invoke('--save-every', '100', '--backup-every', '250', '--backup-keep', '10')
    assert (args.save_every, args.backup_every, args.backup_keep) == (100, 250, 10)
    assert not args.resume


def test_main_tae_requires_explicit_resume(invoke, tmp_path):
    model = tmp_path / 'sample'
    model.mkdir()
    checkpoint = model / 'tae.pt'
    checkpoint.write_bytes(b'original')
    with pytest.raises(FileExistsError, match='--resume'):
        invoke()
    args = invoke('--resume')
    assert args.resume and args.backup_every is None and args.backup_keep == 3
    assert checkpoint.read_bytes() == b'original'
