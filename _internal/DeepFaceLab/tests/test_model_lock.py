"""Directory write exclusion, using synthetic names and short-lived processes."""
from pathlib import Path
import subprocess
import sys

import pytest

from me_backend.model_lock import model_write_lock


def test_conflicts_do_not_reserve_an_empty_model(tmp_path):
    model = tmp_path / 'name'
    with model_write_lock(model):
        with model_write_lock(tmp_path / 'unrelated'):
            with pytest.raises(RuntimeError, match='in use'):
                with model_write_lock(model):
                    pytest.fail('second writer acquired a busy model')
    assert not model.exists()
    with model_write_lock(model):
        model.mkdir()


def test_cross_process_and_crash_release(tmp_path):
    root = Path(__file__).resolve().parents[1]
    script = """
import os, sys
from me_backend.model_lock import model_write_lock
with model_write_lock(sys.argv[1]):
    os._exit(0)
"""
    def writer():
        return subprocess.run([sys.executable, '-B', '-c', script, str(tmp_path / 'model')],
                              cwd=root, capture_output=True, text=True, timeout=20)
    with model_write_lock(tmp_path / 'model'):
        proc = writer()
        assert proc.returncode != 0 and 'in use' in proc.stderr
    assert writer().returncode == 0
    with model_write_lock(tmp_path / 'model'):
        pass
