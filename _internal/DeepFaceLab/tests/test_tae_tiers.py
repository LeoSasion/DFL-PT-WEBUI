from dataclasses import replace

import numpy as np
import pytest
import torch

from tae import data
from tests.test_tae_resident import simulate, config, datasets, same_batch


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_native_uint8_partial_cuda_cache(tmp_path, monkeypatch):
    paths = datasets(tmp_path, 'pak')
    monkeypatch.setenv('DFL_TAE_GPU_MIB', '1')
    monkeypatch.setenv('DFL_TAE_HOST_MIB', '2')
    monkeypatch.setenv('DFL_TAE_COMPACT', 'auto')
    with data.build_pair(*paths, config(), 12) as plain, data.build_pair(
            *paths, config(), 12, device='cuda') as cached:
        cache = cached.source_data.resident
        assert cache.images.is_cuda and cache.images.dtype == torch.uint8
        assert cache.count == 1 and len(cache.host) == 1 and not cache.uncached
        for _ in range(4):
            cached.prefetch_next('cuda')
            for actual, expected in zip(cached.batch(), plain.batch(), strict=True):
                for x, y in zip(actual, expected, strict=True):
                    np.testing.assert_array_equal(x.cpu().numpy(), y)
            assert cached.state_dict() == plain.state_dict()


@pytest.mark.parametrize('compact', ['0', '1'])
@pytest.mark.parametrize('host', ['0', '2'])
def test_partial_cache_deterministic(tmp_path, simulate, monkeypatch, compact, host):
    paths = datasets(tmp_path, 'pak')
    monkeypatch.setenv('DFL_TAE_GPU_MIB', '2' if compact == '0' else '1')
    monkeypatch.setenv('DFL_TAE_HOST_MIB', host)
    monkeypatch.setenv('DFL_TAE_COMPACT', compact)
    with data.build_pair(*paths, config(), 12) as plain, data.build_pair(
            *paths, config(), 12, device='cuda') as cached:
        assert cached.source_data.resident.count == 1
        assert (cached.source_data.resident.host is None) == (host == '0')
        for _ in range(3):
            same_batch(cached.batch(), plain.batch())
            assert cached.state_dict() == plain.state_dict()


@pytest.mark.parametrize('ct', ['none', 'lct', 'rct'])
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_warp_and_degradation(tmp_path, simulate, monkeypatch, ct, device):
    if device == 'cuda':
        monkeypatch.undo()
        if not torch.cuda.is_available():
            pytest.skip('requires CUDA')
    monkeypatch.setenv('DFL_TAE_GPU_LCT', '1')
    monkeypatch.setenv('DFL_TAE_GPU_RCT', '1')
    paths = datasets(tmp_path, None)
    cfg = replace(config(), random_warp=True, half_resolution_probability=.5, ct_mode=ct)
    with data.build_pair(*paths, cfg, 7) as plain, data.build_pair(*paths, cfg, 7, device='cuda') as cached:
        for _ in range(2):
            for actual, expected in zip(cached.batch(), plain.batch()):
                for i, (x, y) in enumerate(zip(actual, expected)):
                    assert isinstance(x, torch.Tensor)
                    np.testing.assert_allclose(x.cpu().numpy(), y, rtol=0,
                                               atol=0 if i >= 2 else (3e-4 if ct == 'lct' else 2e-6))
            assert cached.state_dict() == plain.state_dict()
