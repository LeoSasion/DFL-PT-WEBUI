"""Use CPU tensors to check CUDA loader semantics independently of local hardware."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from me_backend.web_bridge import make_preview
from tae import data, resident
from tae.config import TrainConfig
from tests.me_fixtures import make_aligned
from tests.test_me_data_features import pack_fixture


@pytest.fixture
def simulate(monkeypatch):
    monkeypatch.delenv('DFL_TAE_GPU_CACHE', raising=False)
    monkeypatch.delenv('DFL_TRAIN_PREFETCH', raising=False)
    monkeypatch.setattr(data, '_host_budget', lambda size: size == 0)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (40 << 30, 48 << 30))
    original = torch.empty

    def allocate(*args, **kwargs):
        if str(kwargs.get('device', '')).startswith('cuda'):
            kwargs['device'] = 'cpu'
        return original(*args, **kwargs)
    monkeypatch.setattr(torch, 'empty', allocate)


def config():
    return TrainConfig(face_type='f', resolution=256, batch_size=5, random_warp=False)


def datasets(tmp_path, ext):
    paths = [make_aligned(tmp_path / str(i), count=3, size=256, offset=i*20) for i in (1, 2)]
    if ext:
        for path in paths:
            pack_fixture(path, ext)
    return paths


def same_batch(actual, reference):
    for domain, expected in zip(actual, reference, strict=True):
        for tensor, array in zip(domain, expected, strict=True):
            assert tensor.is_contiguous() and tensor.dtype == torch.float32
            np.testing.assert_array_equal(tensor.numpy(), array)


@pytest.mark.parametrize('ext', [None, 'pak', 'zip'])
def test_resident_same_samples_masks_rng_and_resume(tmp_path, simulate, ext):
    paths = datasets(tmp_path, ext)
    with data.build_pair(*paths, config(), 23) as plain, data.build_pair(
            *paths, config(), 23, device='cuda:0') as cached:
        assert cached.source_data.resident is not None
        for _ in range(4):
            assert cached.state_dict() == plain.state_dict()
            state = cached.checkpoint_snapshot()
            assert cached.prefetch_next('cuda')
            assert not cached.prefetch_next('cuda')
            assert state.materialize() == plain.state_dict()
            same_batch(cached.batch(), plain.batch())
        assert cached.state_dict() == plain.state_dict()
        saved = cached.state_dict()
        assert cached.prefetch_next('cuda')
        cached.load_state_dict(saved)
        same_batch(cached.batch(), plain.batch())
    assert cached.source_data.resident is cached.destination_data.resident is None


@pytest.mark.parametrize('ext', [None, 'pak'])
def test_changed_source_rejected_before_commit(tmp_path, simulate, ext):
    paths = datasets(tmp_path, ext)
    with data.build_pair(*paths, config(), 21, device='cuda:0') as cached:
        state = cached.state_dict()
        assert cached.prefetch_next('cuda')
        for path in cached.destination_data.resident.paths:
            with path.open('ab') as stream:
                stream.write(b'changed')
        with pytest.raises(ValueError, match='faceset changed'):
            cached.batch()
        assert cached.state_dict() == state


def test_budget_and_unsupported_modes_fall_back(monkeypatch):
    cfg = config()
    assert resident._fits(256, cfg, 12 << 30, 16 << 30)
    assert not resident._fits(256, cfg, 2 << 30, 16 << 30)
    assert not resident._fits(100000, cfg, 32 << 30, 48 << 30)
    assert resident.allocate([], cfg, 'cpu') is None
    for changes in [dict(random_warp=True), dict(ct_mode='lct'),
                    dict(half_resolution_probability=.3), dict(training_mask_mode='expanded_feather')]:
        assert resident.allocate([], replace(cfg, **changes), 'cuda') is None
    monkeypatch.setenv('DFL_TAE_GPU_CACHE', '0')
    assert resident.allocate([], cfg, 'cuda') is None


def test_allocation_failure_uses_streaming(tmp_path, simulate, monkeypatch):
    paths = datasets(tmp_path, None)
    def fail(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError()
    monkeypatch.setattr(torch, 'empty', fail)
    with data.build_pair(*paths, config(), 0, device='cuda') as pair:
        assert pair.source_data.resident is pair.destination_data.resident is None
        assert isinstance(pair.batch()[0][0], np.ndarray)


def test_mixed_tensor_and_numpy_preview():
    target = np.random.default_rng(0).random((5, 3, 8, 8), dtype=np.float32)
    face = torch.from_numpy(target)
    mask = torch.ones_like(face[:, :1])
    outputs = dict(src=face, dst=face, swap=face, swap_mask=mask, dst_mask=mask)
    engine = SimpleNamespace(network=torch.nn.Identity(), preview_outputs=lambda *args: outputs)
    mixed = make_preview(engine, (None, face), (None, target))
    assert mixed.shape == (32, 48, 3)
    np.testing.assert_array_equal(mixed, make_preview(engine, (None, target), (None, target)))
