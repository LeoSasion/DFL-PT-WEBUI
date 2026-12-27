"""Exercise the GPU scheduling path with CPU-only synthetic data and a fake step."""
import json
import random
from threading import Event
from types import SimpleNamespace

import numpy as np
import psutil
import pytest

from DFLIMG import DFLJPG
from me_backend import data, web_bridge
from tae import data as tae
from tae.config import TrainConfig
from tests.me_fixtures import make_aligned
from tests.test_me_data_features import assert_pair_equal, pack_fixture, small


@pytest.fixture
def enabled(monkeypatch):
    # Exercise the policy without enumerating devices or requiring a large host.
    monkeypatch.delenv('DFL_TRAIN_PREFETCH', raising=False)
    monkeypatch.setattr(data, '_prefetch_budget', lambda config: True)


def loaders(tmp_path, family, extension=None):
    source = make_aligned(tmp_path / 'src', size=256, count=3)
    destination = make_aligned(tmp_path / 'dst', size=256, count=3, offset=49)
    if extension:
        pack_fixture(source, extension)
        pack_fixture(destination, extension)
    if family == 'ME':
        config = small(ct_mode='rct', random_color=True, random_noise=True, uniform_yaw=True,
                       random_blur=True, random_downsample=True, random_jpeg=True, random_hsv_power=.08)
        return lambda seed: data.PairDataLoader(data.AlignedDataset(source, config, True, seed),
                                               data.AlignedDataset(destination, config, False, seed + 1))
    config = TrainConfig(face_type='f', batch_size=3, ct_mode='lct', half_resolution_probability=.5)
    return lambda seed: tae.build_pair(source, destination, config, seed)


@pytest.mark.parametrize('family', ['TAE', 'ME'])
@pytest.mark.parametrize('extension', [None, 'pak', 'zip'])
def test_one_outstanding_pair_preserves_rng_bookmarks_and_resume(enabled, tmp_path, family, extension):
    loader = loaders(tmp_path, family, extension)
    with loader(67) as sync, loader(67) as pair:
        assert_pair_equal(pair.batch(), sync.batch())
        state = sync.state_dict()
        bookmark = pair.checkpoint_snapshot()
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        assert pair.prefetch_next('cuda:0')
        assert not pair.prefetch_next('cuda')
        for future in pair._next_pair:
            future.result(timeout=15)
        assert random.getstate() == python_rng
        np.testing.assert_equal(np.random.get_state(), numpy_rng)
        assert pair.state_dict() == bookmark.materialize() == state
        expected = sync.batch()
        assert_pair_equal(pair.batch(), expected)
        assert pair.state_dict() == sync.state_dict()
        assert bookmark.materialize() == state
        assert pair.last_batch_timing == dict(lastReadSeconds=None, lastPreprocessSeconds=None)
        # The pending third pair must not survive a rewind to the second pair.
        assert pair.prefetch_next('cuda')
        pair.load_state_dict(state)
        assert pair._next_pair is None and pair._pool is None
        assert pair.prefetch_next('cuda')
        assert_pair_equal(pair.batch(), expected)
        assert pair.state_dict() == sync.state_dict()
        assert pair.prefetch_next('cuda')
    assert pair._next_pair is None and pair._pool is None
    assert pair.state_dict() == sync.state_dict()
    with loader(203) as resumed:
        resumed.load_state_dict(state)
        assert_pair_equal(resumed.batch(), expected)
        assert resumed.state_dict() == pair.state_dict()


def test_shared_pretraining_pool_keeps_independent_exposures(enabled, tmp_path):
    folder = make_aligned(tmp_path / 'pool', count=3, size=256)
    for index, path in enumerate(sorted(folder.glob('*.jpg'))):
        face = DFLJPG.load(str(path))
        group = next(str(n) for n in range(1000) if tae._pretraining_holdout('source-id:' + str(n)) == (index == 0))
        face.get_dict()['source_id'] = group
        face.save()
    config = TrainConfig(face_type='f', batch_size=4, ct_mode='rct')
    with tae.build_pair(folder, folder, config, 42, pretraining=True) as pair:
        initial = pair.state_dict()
        expected = pair.batch()
        state = pair.state_dict()
        pair.load_state_dict(initial)
        assert pair.prefetch_next('cuda')
        assert_pair_equal(pair.batch(), expected)
        assert state == pair.state_dict()
        assert all(sum(side['exposures']) == 4 and len(side['exposures']) == 2 for side in state.values())


@pytest.mark.parametrize('failure', ['read', 'commit'])
def test_failure_in_destination_rolls_back_both_samplers_and_closes(enabled, tmp_path, monkeypatch, failure):
    with loaders(tmp_path, 'TAE')(83) as pair:
        initial = pair.state_dict()
        original = pair.checkpoint_snapshot()
        pair.batch()
        state = pair.state_dict()
        bookmark = pair.checkpoint_snapshot()

        def fail(*args):
            raise ValueError('synthetic DST failure')

        monkeypatch.setattr(pair.destination_data, '_prepare_batch' if failure == 'read' else '_commit_batch', fail)
        assert pair.prefetch_next('cuda')
        with pytest.raises(ValueError, match='synthetic DST failure'):
            pair.batch()
        assert pair.source_data.closed and pair.destination_data.closed
        assert pair._pool is None and pair._next_pair is None
        assert pair.state_dict() == state == bookmark.materialize()
        assert original.materialize() == initial
        assert pair.last_batch_timing == {}


def test_background_read_does_not_block_save_or_pollute_a_stop(enabled, tmp_path, monkeypatch):
    with loaders(tmp_path, 'TAE')(59) as pair:
        before = pair.state_dict()
        old = pair.checkpoint_snapshot()
        pair.batch()
        state = pair.state_dict()
        prepare = pair.source_data._prepare_batch
        started, finish = Event(), Event()

        def in_progress():
            started.set()
            assert finish.wait(timeout=10)
            return prepare()

        monkeypatch.setattr(pair.source_data, '_prepare_batch', in_progress)
        try:
            assert pair.prefetch_next('cuda') and started.wait(timeout=10)
            assert old.materialize() == before
            assert pair.checkpoint_snapshot().materialize() == state
        finally:
            finish.set()
    assert pair.state_dict() == state
    assert pair._pool is None and pair._next_pair is None


def test_no_extra_workers_on_cpu_opt_out_or_existing_process_pool(enabled, tmp_path, monkeypatch):
    with loaders(tmp_path, 'ME')(7) as pair:
        assert not pair.prefetch_next('cpu')
        monkeypatch.setenv('DFL_TRAIN_PREFETCH', '0')
        assert not pair.prefetch_next('cuda')
        monkeypatch.setenv('DFL_TRAIN_PREFETCH', '1')
        monkeypatch.setattr(pair.destination_data, '_workers', 1)
        assert not pair.prefetch_next('cuda')
        assert pair._pool is None and pair._next_pair is None
    assert not pair.prefetch_next('cuda')


def test_low_or_unknown_resources_decline_prefetch(monkeypatch):
    config = TrainConfig(resolution=512, batch_size=4)
    process = SimpleNamespace(cpu_affinity=lambda: range(4))
    memory = SimpleNamespace(available=8 * 2**30)
    monkeypatch.setattr(psutil, 'Process', lambda: process)
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: memory)
    assert data._prefetch_budget(config)
    assert not data._prefetch_budget(TrainConfig(resolution=832, batch_size=64))
    process.cpu_affinity = lambda: range(2)
    assert not data._prefetch_budget(config)
    process.cpu_affinity = lambda: range(4)
    memory.available = 2 * 2**30
    assert not data._prefetch_budget(config)

    def unavailable():
        raise psutil.AccessDenied()

    monkeypatch.setattr(psutil, 'virtual_memory', unavailable)
    assert not data._prefetch_budget(config)


def test_thread_creation_failure_leaves_sync_path_available(enabled, tmp_path, monkeypatch):
    loader = loaders(tmp_path, 'ME')
    with loader(12) as pair, loader(12) as sync:
        def unavailable(**kwargs):
            raise RuntimeError('cannot start thread')

        monkeypatch.setattr(data, 'ThreadPoolExecutor', unavailable)
        assert not pair.prefetch_next('cuda')
        assert_pair_equal(pair.batch(), sync.batch())
        assert pair.state_dict() == sync.state_dict()


@pytest.mark.parametrize('end', ['steps', 'target', 'close'])
def test_bridge_overlaps_next_step_and_saves_only_consumed_data(enabled, tmp_path, monkeypatch, end):
    # Real controls, checkpoint bookmarks and image loader. No torch device or optimizer.
    loader = loaders(tmp_path, 'TAE')
    control, ack = tmp_path / 'control.jsonl', tmp_path / 'ack.json'
    monkeypatch.setenv('DFL_WEB_CONTROL_FILE', str(control))
    monkeypatch.setenv('DFL_WEB_CONTROL_ACK_FILE', str(ack))
    monkeypatch.delenv('DFL_WEB_PREVIEW_FILE', raising=False)
    monkeypatch.setattr(web_bridge, 'make_preview', lambda *args: np.zeros((8, 8, 3), np.float32))
    monkeypatch.setattr(web_bridge, 'training_telemetry', lambda pair, engine: pair.last_batch_timing)
    heartbeat = web_bridge.TrainingHeartbeat(tmp_path / 'heartbeat.json', 0)
    args = SimpleNamespace(steps=2 if end == 'steps' else 0, target_iterations=2 if end == 'target' else 0,
                           save_every=10, preview_every=10, backup_every=10)
    saved = []
    with loader(9) as pair, loader(9) as sync:
        engine = SimpleNamespace(device='cuda', config=pair.source_data.tae_config, iteration=0, model_class='TAE')

        def step(*batch):
            assert (pair._next_pair is not None) == (engine.iteration == 0)
            assert_pair_equal(batch, sync.batch())
            engine.iteration += 1
            if end == 'close':
                control.write_text(json.dumps({'operation': 'close', 'requestedAt': 'synthetic'}) + '\n')
            return dict(iteration=engine.iteration, src_loss=.1, dst_loss=.2)

        def save(path, state):
            assert state == sync.state_dict()
            saved.append(engine.iteration)
            path.write_bytes(str(engine.iteration).encode())

        engine.train_step, engine.save = step, save
        engine.metadata = lambda: {'stage_history': [{'index': 0}]}
        web_bridge._run_training(args, engine, 'isolated', tmp_path / 'model', pair, heartbeat)
        if end == 'close':
            assert saved == [0, 1]
            assert json.loads(ack.read_text())['status'] == 'completed'
            assert sum(pair.source_data.exposures) == 2 * engine.config.batch_size
        else:
            assert saved == [0, 2]
            assert heartbeat.state['lastReadSeconds'] is None
            assert heartbeat.state['lastPreprocessSeconds'] is None
