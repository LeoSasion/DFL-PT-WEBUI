"""Kill the real bridge in a disposable copy. All model bytes and batches are synthetic."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from me_backend import checkpoint_publication as publication, model_lock
from me_backend.checkpoint_backup import create_backup, restore_backup

ROOT = Path(__file__).resolve().parents[3]
NODE = ROOT / '_internal/node/bin/node.exe'
if not NODE.is_file():  # CI provisions the pinned Node runtime on PATH.
    NODE = shutil.which('node') or 'node'
DFL = ROOT / '_internal/DeepFaceLab'
VAE = '6578b31cc5e336233a2c842eba61b56425bbcac97c7088705f7c7db93291887e'


@pytest.fixture
def project(tmp_path):
    for folder, pattern in (('release', '*.mjs'), ('webui/server', '*.mjs'), ('webui/shared', '*.mjs'),
                            ('_internal/DeepFaceLab', '*.py'), ('_internal/DeepFaceLab/me_backend', '*.py'),
                            ('_internal/DeepFaceLab/tae', '*.py')):
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
        for source in (ROOT / folder).glob(pattern):
            shutil.copyfile(source, tmp_path / folder / source.name)
    shutil.copyfile(ROOT / 'release/version.json', tmp_path / 'release/version.json')
    return tmp_path


def run(root, *args, code=0):
    env = {k: v for k, v in os.environ.items() if not k.startswith('DFL_WEB_')}
    env['PYTHONPATH'] = os.pathsep.join(map(str, [root / '_internal/DeepFaceLab', DFL]))
    result = subprocess.run(args, cwd=root, env=env, capture_output=True, timeout=60)
    assert result.returncode == code, result.stdout + result.stderr
    return result.stdout


def node_check(root, family, expected=None, pending=False):
    # Exercise the actual WebUI inventory and the two command checkpoint readers.
    code = """
    import { discoverModels } from './webui/server/workspace-manager.mjs';
    import { getCommandDefinition } from './webui/server/command-registry.mjs';
    const { models } = await discoverModels();
    let status = 'ok';
    try {
      await getCommandDefinition('train.' + process.argv[1]).postflight({parameters:{forceModelName:'demo'}});
    } catch (error) {status = error.code;}
    console.log(JSON.stringify([models.filter(m => m.ready).map(m => m.iteration), status]));
    """
    result = json.loads(run(root, NODE, '--input-type=module', '-e', code, family.lower()))
    assert result == ([[], 'MODEL_SAVE_PENDING' if pending else 'MODEL_INVALID']
                      if expected is None else [[expected], 'ok'])


def synthetic(family, iteration):
    from tae.config import TrainConfig
    from tae.engine import TAEEngine
    config = TrainConfig()
    record = TAEEngine._stage_record(SimpleNamespace(config=config, stage_index=0, iteration=0))
    stages = [{**record, 'index': index} for index in range(500)]
    return dict(name='demo', model_class=family, modelClass=family, iteration=iteration,
                checkpoint=publication.CHECKPOINTS[family], config=config.to_dict(), version=1,
                **(dict(format='tae-liae-pytorch', vae_sha256=VAE, stage_index=499,
                        stage_history=stages) if family == 'TAE' else dict(format='me-pytorch')))


def crash(directory, family, cut):
    from me_backend import web_bridge
    from tae.config import TrainConfig
    from unittest.mock import patch
    assert Path(web_bridge.__file__).resolve().is_relative_to(Path.cwd())
    new = synthetic(family, 2)
    extra = {key: new[key] for key in ('vae_sha256', 'stage_history', 'stage_index') if key in new}
    engine = SimpleNamespace(model_class=family, checkpoint_format=new['format'], config=TrainConfig(),
                             iteration=2, device='cpu', metadata=lambda: extra,
                             save=lambda target, state: target.write_text(json.dumps(new)))
    pair = SimpleNamespace(checkpoint_snapshot=lambda: SimpleNamespace(materialize=dict), batch=lambda: (None, None))
    replace = os.replace

    def kill(source, target):
        replace(source, target)
        if target == directory / cut:
            os._exit(57)

    with model_lock.model_write_lock(directory), patch('os.replace', kill):
        web_bridge._run_training(SimpleNamespace(), engine, 'demo', directory, pair,
                                 web_bridge.TrainingHeartbeat(None, 2))


@pytest.mark.parametrize('family', ['ME', 'TAE'])
@pytest.mark.parametrize('cut', ['weights', 'metadata.json'])
def test_process_death_and_cli_restart(project, family, cut):
    directory = project / 'workspace/model/demo'
    directory.mkdir(parents=True)
    old = synthetic(family, 1)
    checkpoint = directory / old['checkpoint']
    metadata = directory / 'metadata.json'
    if cut == 'weights':
        checkpoint.write_bytes(b'old')
        metadata.write_text(json.dumps(old))
        if family == 'TAE':
            assert metadata.stat().st_size > 65536
        node_check(project, family, 1)
        cut = checkpoint.name
    run(project, sys.executable, '-B', __file__, directory, family, cut, code=57)
    node_check(project, family, pending=True)
    with pytest.raises(RuntimeError, match='save is pending'):
        publication.read_model_checkpoint(checkpoint)
    with pytest.raises(RuntimeError, match='save is pending'):
        create_backup(directory, 2, family=family)
    with pytest.raises(RuntimeError, match='save is pending'):
        restore_backup(directory, 'unused', family=family)
    with pytest.raises(ValueError, match='Conflicting|family'):
        publication.recover_save(directory, 'TAE' if family == 'ME' else 'ME')
    result = run(project, sys.executable, '-B', '_internal/DeepFaceLab/' + family.lower() + '.py',
                 'recover-save', '--model', directory)
    assert json.loads(result)['recoveredIteration'] == 2
    assert {p.name for p in directory.iterdir()} == {checkpoint.name, metadata.name}
    saved = json.loads(metadata.read_bytes())
    assert metadata.stat().st_size <= 65536
    if family == 'TAE':
        payload = json.loads(checkpoint.read_bytes())
        assert len(payload['stage_history']) == saved['stage_summary']['count'] == 500
        assert 'stage_history' not in saved
        publication.verify_stages(saved, payload)
        payload['stage_history'][0]['batch_size'] = 2
        with pytest.raises(ValueError, match='stage summary'):
            publication.verify_stages(saved, payload)
    node_check(project, family, 2)
    original = metadata.read_bytes()
    metadata.write_bytes(original.replace(b'"iteration": 2', b'"iteration": 1'))
    node_check(project, family)
    metadata.write_bytes(original)
    # Restoring identical bytes with a new inode remains valid.
    copy = checkpoint.with_suffix('.copy')
    shutil.copyfile(checkpoint, copy)
    copy.replace(checkpoint)
    node_check(project, family, 2)
    checkpoint.write_bytes(b'x' * checkpoint.stat().st_size)
    node_check(project, family)
    with pytest.raises(ValueError, match='changed since publication'):
        publication.read_model_checkpoint(checkpoint)


@pytest.mark.parametrize('family', ['ME', 'TAE'])
@pytest.mark.parametrize('damage', ['weight', 'metadata', 'staged', 'journal', 'foreign', None])
def test_recovery_interrupted_again_or_externally_modified(tmp_path, family, damage, monkeypatch):
    directory = tmp_path / 'demo'
    directory.mkdir()
    new = synthetic(family, 3)
    checkpoint = directory / new['checkpoint']
    metadata = directory / 'metadata.json'
    checkpoint.write_bytes(b'old')
    metadata.write_text(json.dumps(synthetic(family, 1)))
    pending = directory / model_lock.SAVE_PENDING
    replace = publication._replace

    def stop(*args):
        raise KeyboardInterrupt()

    monkeypatch.setattr(publication, '_replace', stop)
    with pytest.raises(KeyboardInterrupt):
        publication.publish_checkpoint(checkpoint, lambda p: p.write_bytes(b'new'), new, publication.generation(checkpoint))
    assert checkpoint.read_bytes() == b'old'
    with model_lock.model_write_lock(directory, recovering_save=True), pytest.raises(RuntimeError, match='exclusive'):
        publication.recover_save(directory, family)

    def stop_again(source, target):
        replace(source, target)
        stop()

    monkeypatch.setattr(publication, '_replace', stop_again)
    with pytest.raises(KeyboardInterrupt):
        publication.recover_save(directory, family)
    monkeypatch.setattr(publication, '_replace', replace)
    if damage:
        target = {'weight': checkpoint, 'metadata': metadata, 'staged': pending / metadata.name,
                  'journal': pending / 'state.json', 'foreign': pending / 'unknown'}[damage]
        target.write_bytes(b'bad')
        before = {p: p.read_bytes() for p in directory.rglob('*') if p.is_file()}
        with pytest.raises(ValueError):
            publication.recover_save(directory, family)
        assert before == {p: p.read_bytes() for p in directory.rglob('*') if p.is_file()}
    else:
        publication.recover_save(directory, family)
        assert not pending.exists() and checkpoint.read_bytes() == b'new'
        assert json.loads(metadata.read_bytes())['iteration'] == 3


def test_me_backup_restores_matching_receipt_and_checkpoint(tmp_path, monkeypatch):
    import torch
    from me_backend.engine import MEEngine

    def load(path, device):
        payload = publication.read_model_checkpoint(path)
        return SimpleNamespace(iteration=payload['iteration'], config=SimpleNamespace(to_dict=lambda: payload['config']))

    monkeypatch.setattr(MEEngine, 'load', load)
    checkpoint = tmp_path / 'me.pt'
    for iteration in (0, 1):
        metadata = synthetic('ME', iteration)
        publication.publish_checkpoint(checkpoint, lambda p: torch.save(metadata, p), metadata,
                                       publication.generation(checkpoint))
        if iteration == 0:
            selected = create_backup(tmp_path, 0)
    result = restore_backup(tmp_path, selected['id'])
    assert result['restoredIteration'] == 0 and result['rollbackId']
    assert load(checkpoint, 'cpu').iteration == 0
    assert load(tmp_path / 'backups' / result['rollbackId'] / 'me.pt', 'cpu').iteration == 1


def test_recovery_never_writes_retained_parent(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'tae.pt'
    checkpoint.write_bytes(b'pin')
    monkeypatch.setattr(model_lock, 'RETAINED_TAE', (3, publication.file_sha256(checkpoint)))
    with pytest.raises(PermissionError, match='read-only'):
        publication.recover_save(tmp_path, 'TAE')
    with pytest.raises(PermissionError, match='read-only'):
        publication.publish_checkpoint(checkpoint, lambda _: pytest.fail(), synthetic('TAE', 2),
                                       publication.generation(checkpoint))
    assert list(tmp_path.iterdir()) == [checkpoint] and checkpoint.read_bytes() == b'pin'


if __name__ == '__main__':
    crash(Path(sys.argv[1]), *sys.argv[2:])
