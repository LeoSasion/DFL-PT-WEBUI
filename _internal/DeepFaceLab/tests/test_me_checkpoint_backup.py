import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from me_backend.checkpoint_backup import create_backup, list_backups, restore_backup
from me_backend.config import MEConfig
from me_backend.engine import MEEngine
from me_backend.web_bridge import TrainingHeartbeat
from tests.me_fixtures import make_aligned


ROOT = Path(__file__).resolve().parents[1]


def test_before_bf16_backup_and_primary_roundtrip_without_rewriting_config(tmp_path):
    model = tmp_path / 'old-me'
    config = MEConfig(resolution=64, ae_dims=32, e_dims=16, d_dims=16, d_mask_dims=16, batch_size=1)
    MEEngine(config, 'cpu').save(model / 'me.pt')
    payload = torch.load(model / 'me.pt', map_location='cpu', weights_only=True)
    del payload['config']['use_bf16']
    torch.save(payload, model / 'me.pt')
    metadata = dict(modelClass='ME', iteration=0, config=payload['config'])
    path = model / 'metadata.json'
    path.write_text(json.dumps(metadata))
    selected = create_backup(model, 0)
    path.write_text(json.dumps({**metadata, 'name': 'old-me'}))
    current = path.read_bytes()

    result = restore_backup(model, selected['id'])
    assert result['rollbackId'].startswith('manual/')
    assert (model / 'backups' / result['rollbackId'] / 'metadata.json').read_bytes() == current
    for name in ('me.pt', 'metadata.json'):
        assert (model / name).read_bytes() == (Path(selected['path']) / name).read_bytes()
    assert not MEEngine.load(model / 'me.pt', 'cpu').config.use_bf16

    for mismatch in ({'use_bf16': True}, {'batch_size': 2}):
        path.write_text(json.dumps({**metadata, 'config': {**payload['config'], **mismatch}}))
        invalid = create_backup(model, 0, kind='manual')
        with pytest.raises(ValueError, match='metadata does not match'):
            restore_backup(model, invalid['id'])


@pytest.mark.parametrize('stop_after', ['me.pt', 'loss-history.jsonl', 'metadata.json'])
@pytest.mark.parametrize('externally_changed', [True, False])
def test_interrupted_branch_restore_blocks_writes_until_consistent(tmp_path, monkeypatch, stop_after,
                                                                  externally_changed):
    from me_backend import checkpoint_backup as backups

    def write_branch(tag, iteration):
        (tmp_path / 'me.pt').write_bytes(f'{iteration} {tag}'.encode())
        (tmp_path / 'metadata.json').write_text(json.dumps({
            'modelClass': 'ME', 'config': {}, 'iteration': iteration, 'historyFirstIteration': 1}))
        (tmp_path / backups.HISTORY_FILE).write_text(''.join(
            json.dumps({'iteration': n, 'branch': tag}) + '\n' for n in range(1, iteration + 1)))
        return {name: (tmp_path / name).read_bytes() for name in backups.ME_FILES}

    def synthetic_load(path, device):
        return SimpleNamespace(iteration=int(path.read_bytes().split()[0]), config=SimpleNamespace(to_dict=dict))

    monkeypatch.setattr(MEEngine, 'load', synthetic_load)
    expected = write_branch('selected', 5)
    selected = backups.create_backup(tmp_path, 5)['id']
    old = write_branch('active', 8)
    marker = tmp_path / backups.ME_RESTORE_PENDING
    replace = os.replace

    def interrupt(source, target):
        replace(source, target)
        if target == tmp_path / stop_after:
            raise KeyboardInterrupt()

    with monkeypatch.context() as interrupted, pytest.raises(KeyboardInterrupt):
        interrupted.setattr(os, 'replace', interrupt)
        restore_backup(tmp_path, selected)
    assert marker.is_file()
    with pytest.raises(RuntimeError, match='restore is pending'), backups.model_write_lock(tmp_path):
        pytest.fail('A second writer must not consume a partially restored branch')
    if externally_changed:
        (tmp_path / 'me.pt').write_bytes(b'unknown external change')
        with pytest.raises(ValueError, match='externally'):
            restore_backup(tmp_path, selected)
        assert marker.is_file() and (tmp_path / 'me.pt').read_bytes() == b'unknown external change'
        return
    result = restore_backup(tmp_path, selected)
    rollback = tmp_path / 'backups' / result['rollbackId']
    assert not marker.exists()
    for name in backups.ME_FILES:
        assert (tmp_path / name).read_bytes() == expected[name]
        assert (rollback / name).read_bytes() == old[name]


def _cli(*arguments, env=None):
    result = subprocess.run([sys.executable, str(ROOT / 'me.py'), *map(str, arguments)],
                            capture_output=True, text=True, encoding='utf-8', timeout=120,
                            env={**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONUTF8': '1', **(env or {})})
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def test_automatic_generations_restore_and_heartbeat(tmp_path):
    src, dst = make_aligned(tmp_path / 'src'), make_aligned(tmp_path / 'dst', offset=12)
    model = tmp_path / 'model'
    heartbeat = tmp_path / 'heartbeat.json'
    config = MEConfig(resolution=64, ae_dims=32, e_dims=16, d_dims=16, d_mask_dims=16,
                      batch_size=1)
    common = ['--src', src, '--dst', dst, '--model', model, '--device', 'cpu', '--threads', '2',
              '--save-every', '1', '--backup-every', '1', '--backup-keep', '2']
    _cli('web-train', *common, '--name', 'model', '--config-json', json.dumps(config.to_dict()),
         '--steps', '3', env={'DFL_WEB_HEARTBEAT_FILE': str(heartbeat)})
    status = json.loads(heartbeat.read_text(encoding='utf-8'))
    assert status['phase'] == 'finished' and status['iteration'] == 3
    assert status['pid'] > 0 and status['at'] and status['progressAt'] and status['startedAt']
    backups = list_backups(model, verify=True)
    assert [entry['iteration'] for entry in backups] == [3, 2]
    assert all(entry['kind'] == 'automatic' for entry in backups)
    assert [item['iteration'] for item in json.loads(_cli('list-backups', '--model', model).stdout)['backups']] == [3, 2]
    _cli('web-train', *common, '--name', 'model', '--resume', '--steps', '1')
    assert MEEngine.load(model / 'me.pt', 'cpu').iteration == 4
    selected = next(entry for entry in list_backups(model, verify=True) if entry['iteration'] == 3)
    result = json.loads(_cli('restore-backup', '--model', model, '--backup-id', selected['id']).stdout)
    assert result['restoredIteration'] == 3
    assert result['rollbackId'].startswith('manual/')
    assert result['historyStatus'] == 'backed-up'
    assert MEEngine.load(model / 'me.pt', 'cpu').iteration == 3
    assert json.loads((model / 'metadata.json').read_text(encoding='utf-8'))['iteration'] == 3
    assert [json.loads(line)['iteration'] for line in (model / 'loss-history.jsonl').read_text().splitlines()] == [1, 2, 3]
    assert next(entry for entry in list_backups(model, verify=True) if entry['id'] == result['rollbackId'])['iteration'] == 4
    legacy = model / 'backups' / 'iter-00000003-1234567890123456789'
    legacy.mkdir()
    for filename in ('me.pt', 'metadata.json'):
        shutil.copy2(model / filename, legacy / filename)
    _cli('web-train', *common, '--name', 'model', '--resume', '--steps', '1')
    assert [json.loads(line)['iteration'] for line in (model / 'loss-history.jsonl').read_text().splitlines()] == [1, 2, 3, 4]
    legacy_id = 'legacy/iter-00000003-1234567890123456789'
    assert any(entry['id'] == legacy_id for entry in list_backups(model, verify=True))
    legacy_result = restore_backup(model, legacy_id)
    assert legacy_result['restoredIteration'] == 3
    assert legacy_result['historyStatus'] == 'reconstructed-from-current'
    assert [json.loads(line)['iteration'] for line in (model / 'loss-history.jsonl').read_text().splitlines()] == [1, 2, 3]


def test_corrupt_backup_is_rejected_without_touching_current_checkpoint(tmp_path):
    model = tmp_path / 'model'
    model.mkdir()
    engine = MEEngine(MEConfig(resolution=64, ae_dims=32, e_dims=16, d_dims=16,
                               d_mask_dims=16, batch_size=1), 'cpu')
    engine.save(model / 'me.pt')
    (model / 'metadata.json').write_text(json.dumps({'modelClass': 'ME', 'iteration': 0}), encoding='utf-8')
    backup = create_backup(model, 0)
    current = (model / 'me.pt').read_bytes()
    with (Path(backup['path']) / 'me.pt').open('ab') as stream:
        stream.write(b'corrupt')
    with pytest.raises(ValueError, match='checksum'):
        restore_backup(model, backup['id'])
    assert (model / 'me.pt').read_bytes() == current


def test_verified_generation_recovers_corrupt_primary_and_preserves_raw_bytes(tmp_path):
    model = tmp_path / 'model'
    model.mkdir()
    engine = MEEngine(MEConfig(resolution=64, ae_dims=32, e_dims=16, d_dims=16,
                               d_mask_dims=16, batch_size=1), 'cpu')
    engine.save(model / 'me.pt')
    (model / 'metadata.json').write_text(json.dumps({'modelClass':'ME', 'iteration':0,
        'config':engine.config.to_dict()}), encoding='utf-8')
    backup = create_backup(model, 0)
    (model / 'me.pt').write_bytes(b'broken-checkpoint')
    (model / 'metadata.json').write_text('{broken', encoding='utf-8')
    result = restore_backup(model, backup['id'])
    assert result['restoredIteration'] == 0 and result['rollbackId'] is None
    assert MEEngine.load(model / 'me.pt', 'cpu').iteration == 0
    quarantine = Path(result['quarantinedPrimary'])
    assert (quarantine / 'me.pt').read_bytes() == b'broken-checkpoint'
    assert (quarantine / 'metadata.json').read_text(encoding='utf-8') == '{broken'


def test_transient_heartbeat_write_error_does_not_stop_training(tmp_path, monkeypatch):
    from me_backend import web_bridge
    original = web_bridge.atomic_json
    attempts = 0

    def flaky(target, value):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError('temporary Windows file sharing conflict')
        return original(target, value)

    monkeypatch.setattr(web_bridge, 'atomic_json', flaky)
    target = tmp_path / 'heartbeat.json'
    heartbeat = TrainingHeartbeat(target, 0)
    heartbeat.start()
    heartbeat.update(phase='training', iteration=1, progressed=True)
    heartbeat.close('finished')
    state = json.loads(target.read_text(encoding='utf-8'))
    assert state['iteration'] == 1 and state['phase'] == 'finished'
    assert attempts >= 2
