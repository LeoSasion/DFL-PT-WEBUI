"""Regression checks for inference startup, dispatch and per-frame work."""
import hashlib
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from core.leras.device import Devices
from facelib import FaceType
from facelib.FANExtractor import FANExtractor, _TFBatchNorm2D, _load_fan_npy
from mainscripts import Extractor


def test_explicit_cpu_cli_skips_device_probe_even_with_inherited_inventory(monkeypatch):
    import os
    monkeypatch.setenv('NN_DEVICES_INITIALIZED', '1')
    monkeypatch.setenv('NN_DEVICES_COUNT', '1')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '-1')
    monkeypatch.setattr(Devices, 'all_devices', object())
    monkeypatch.setattr(Devices, '_enumerate_torch_devices_dict', lambda: pytest.fail('unexpected probe'))
    Devices.initialize_main_env(cpu_only=True)
    assert not len(Devices.getDevices())
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '-1'
    assert os.environ['NN_DEVICES_COUNT'] == '0'


def test_inference_publishes_one_inventory_for_spawned_workers(monkeypatch):
    import os
    calls = []
    for name in ['NN_DEVICES_INITIALIZED', 'NN_DEVICES_COUNT', 'CUDA_CACHE_MAXSIZE',
                 'NN_DEVICE_0_DEV_TYPE', 'NN_DEVICE_0_NAME', 'NN_DEVICE_0_TOTAL_MEM', 'NN_DEVICE_0_FREE_MEM']:
        monkeypatch.setenv(name, '0')
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    monkeypatch.setattr(Devices, 'all_devices', None)
    monkeypatch.setattr(Devices, '_enumerate_torch_devices_dict',
                        lambda: calls.append(1) or {0: ('GPU', 'test', 1024)})
    Devices.initialize_main_env(in_process=True)
    Devices.initialize_main_env()
    assert calls == [1] and os.environ['NN_DEVICES_COUNT'] == '1'
    assert Devices.getDevices()[0].name == 'test'


@pytest.mark.parametrize('cores,frames,workers,threads', [(1, 12, 1, 1), (24, 2, 2, 12), (24, 120, 8, 3)])
def test_extraction_cpu_budget_and_retry_order(monkeypatch, cores, frames, workers, threads):
    monkeypatch.setattr(Extractor.multiprocessing, 'cpu_count', lambda: 24)
    monkeypatch.setattr(Extractor, '_available_cpus', lambda: cores)
    processor = Extractor.ExtractSubprocessor(list(range(frames)), 'all', 256, 95,
        FaceType.WHOLE_FACE, None, device_config=Extractor.nn.DeviceConfig.CPU())
    assert len(processor.devices) == workers and processor.cpu_threads == threads
    assert processor.get_data({}) == 0
    processor.on_data_return({}, 0)
    assert [processor.get_data({}) for _ in range(frames)] == list(range(frames))
    assert processor.get_data({}) is None


def test_restrict_cpu_pool_after_lazy_detector_initialization(monkeypatch):
    worker = object.__new__(Extractor.ExtractSubprocessor.Cli)
    worker.cpu_threads = 3
    pools = {'torch': 8, 'cv': 1}
    monkeypatch.setattr(torch, 'get_num_threads', lambda: pools['torch'])
    monkeypatch.setattr(torch, 'set_num_threads', lambda n: pools.update(torch=n))
    monkeypatch.setattr(cv2, 'getNumThreads', lambda: pools['cv'])
    monkeypatch.setattr(cv2, 'setNumThreads', lambda n: pools.update(cv=n))
    worker._limit_cpu_threads()
    assert pools == {'torch': 3, 'cv': 1}


def test_frame_digest_survives_failed_decode_between_retries(tmp_path, monkeypatch):
    good, bad = tmp_path / 'frame.png', tmp_path / 'bad.png'
    assert cv2.imwrite(str(good), np.zeros((128, 128, 3), np.uint8))
    bad.write_bytes(b'not an image')
    worker = object.__new__(Extractor.ExtractSubprocessor.Cli)
    worker.type, worker.cached_image, worker.source_map = 'final', (None, None), {}
    worker.landmark_model, worker.face_type = 'fan', FaceType.WHOLE_FACE
    worker.image_size, worker.jpeg_quality = 256, 95
    worker.final_output_path, worker.output_debug_path = tmp_path, None
    worker.tufa_extractor, worker.fan_identity = None, {'model': 'verified'}
    worker.log_err = lambda message: None
    monkeypatch.setattr(Extractor.ExtractSubprocessor.Cli, 'final_stage', lambda **args: args['data'])
    expected = hashlib.sha256(good.read_bytes()).hexdigest()
    reads = []
    read = type(good).read_bytes
    monkeypatch.setattr(type(good), 'read_bytes', lambda path: reads.append(path) or read(path))
    first, broken, retry = [worker.process_data(Extractor.ExtractSubprocessor.Data(p)) for p in (good, bad, good)]
    assert reads == [good, bad] and broken.landmark_provenance is None
    for frame in first, retry:
        assert frame.landmark_provenance['processedSourceSha256'] == expected
        assert frame.landmark_provenance['asset'] == worker.fan_identity


def test_fan_rejects_replaced_weight_bytes_before_numpy_load(monkeypatch):
    monkeypatch.setitem(_load_fan_npy.__globals__, 'fan_asset_path',
                        lambda head: SimpleNamespace(read_bytes=lambda: b'wrong model'))
    monkeypatch.setattr(np, 'load', lambda *a, **kw: pytest.fail('unverified model deserialized'))
    with pytest.raises(ValueError, match='pinned release identity'):
        _load_fan_npy(None, False)


def test_fan_normalization_and_landmarks_are_bit_exact():
    layer = _TFBatchNorm2D(4)
    x = torch.linspace(-3, 4, 2 * 4 * 8 * 8).reshape(2, 4, 8, 8)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([1.1, -1., .02, .0]))
        layer.running_var.copy_(torch.tensor([.001, .8, 4., 11.]))
        layer.bias.fill_(.2)
        layer.running_mean.fill_(-.3)
    original = x.clone()
    expected = layer(x)
    with torch.inference_mode():
        assert torch.equal(layer(x), expected)
    assert torch.equal(x, original)
    extractor = object.__new__(FANExtractor)
    heatmaps = np.zeros((68, 64, 64), np.float32)
    indices = np.arange(68)
    heatmaps[indices, indices % 64, (indices * 5) % 64] = 1
    center = np.array([91.3, 85.1], np.float32)
    actual = extractor.get_pts_from_predict(heatmaps, center, 1.723)
    reference = np.array([extractor.transform([(i * 5) % 64 + .5, i % 64 + .5], center, 1.723, 64)
                          for i in indices])
    np.testing.assert_array_equal(actual, reference)
