"""Finite synthetic runner outputs exercise validation, never TensorRT publication."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dfm_export import validation
from dfm_export.validation import engine_smoke


def channels(images):
    return [images[..., :1].copy(), images.copy(), images[..., 2:].copy()]


def probes():
    # Outputs for the two different inputs are closer than the existing 0.02
    # batch tolerance. Exact cross-row replacement must still be detected.
    first = np.linspace(.125, .625, 48, dtype=np.float32).reshape(1, 4, 4, 3)
    return first, first + np.float32(.0078125)


def validate(runner, *, max_batch=4, reference=channels):
    first, second = probes()
    return engine_smoke(runner, first, reference(first), max_batch=max_batch,
                        extra_probes=[(5, second, reference(second))])


@pytest.mark.parametrize('output', [0, 1, 2])
@pytest.mark.parametrize('failure', ['constant', 'zero', 'nan', 'infinite', 'stale', 'contamination',
                                     'copied-row', 'blended', 'reversed', 'only-reverse', 'only-max'])
def test_each_boundary_rejects_flat_nonfinite_stale_and_crossed_rows(output, failure):
    first, second = probes()

    def runner(batch):
        actual = channels(batch)
        target = actual[output]
        if failure == 'stale':
            target[:] = channels(first)[output]
        elif len(batch) == 1 and np.array_equal(batch, second):
            if failure == 'constant':
                target[:] = .25
            elif failure == 'zero':
                target[:] = 0
            elif failure == 'nan':
                target[:] = np.nan
            elif failure == 'infinite':
                target[:] = np.inf
        elif len(batch) > 1 and not np.array_equal(batch[0], batch[1]):
            if failure == 'contamination':
                target[1] += .03125
            elif failure == 'copied-row':
                target[1] = target[0]
            elif failure == 'blended':
                target[:] = target.mean(axis=0)
            elif failure == 'reversed':
                target[:] = target[::-1].copy()
            elif failure == 'only-reverse' and np.array_equal(batch[:1], second):
                target[0] = target[1]
            elif failure == 'only-max' and len(batch) == 4:
                target[-1] = target[-2]
        return actual

    with pytest.raises((RuntimeError, FloatingPointError), match=validation.OUTPUT_NAMES[output]):
        validate(runner)


def test_float_error_is_reported_separately_from_batch_tolerance(monkeypatch):
    offsets = [.03125, .0625, .125]
    def runner(batch):
        return [value + offset for value, offset in zip(channels(batch), offsets)]

    # No GPU calls. Device and allocator counters are explicit test doubles.
    runner.device = torch.device('cuda:0')
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (120, 350))
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda device: 180)
    monkeypatch.setattr(torch.cuda, 'max_memory_reserved', lambda device: 200)
    ticks = iter(range(0, 1_000_000_000, 10_000_000))
    monkeypatch.setattr(validation, 'time', SimpleNamespace(perf_counter_ns=lambda: next(ticks)))
    report = validate(runner)
    assert report['samples'] == 2 and report['quality_thresholds'] is None
    assert report['outputs'] == ['dst_mask', 'swapped_bgr', 'src_mask']
    assert [p['calibration_index'] for p in report['comparisons']] == [0, 5]
    for item in [report, *report['comparisons']]:
        for metric in ('max_abs_error', 'mean_abs_error', 'rmse'):
            np.testing.assert_allclose(item[metric], offsets, atol=1e-7)
    matrix = report['batch_consistency']
    assert [row['batch'] for row in matrix['batches']] == [1, 2, 4, 1]
    assert [row['calibration_indexes'] for row in matrix['mixed_batches']] == [
        [0, 5], [5, 0], [0, 5, 0, 5], [5, 0, 5, 0], [0]]
    assert all(row['max_abs_error'] == [0., 0., 0.] for row in matrix['mixed_batches'])
    performance = report['performance']
    assert [entry['batch'] for entry in performance['by_batch']] == [1, 2, 4]
    for entry in performance['by_batch']:
        assert entry['mean_latency_ms'] == pytest.approx(10)
        assert entry['images_per_second'] == pytest.approx(entry['batch'] * 100)
    memory = performance['gpu_memory']
    assert memory['torch_peak_allocated_bytes'] == 180 and memory['torch_peak_reserved_bytes'] == 200
    assert memory['device_used_bytes_max_sampled'] == 230 and memory['process_total_peak_bytes'] is None


def test_odd_max_batch_and_cpu_simulation_make_no_gpu_claim():
    report = validate(channels, max_batch=3)
    assert report['performance']['gpu_memory'] is None
    assert [s['batch'] for s in report['batch_consistency']['mixed_batches']] == [2, 2, 3, 3, 1]


@pytest.mark.parametrize('damage', ['zero', 'nonfinite', 'shape', 'dtype', 'duplicate'])
def test_invalid_reference_or_reused_face_never_runs_engine(damage):
    first, second = probes()
    saved = channels(second)
    if damage == 'zero':
        saved[0].fill(0.)
    elif damage == 'nonfinite':
        saved[1].fill(np.nan)
    elif damage == 'shape':
        saved[2] = saved[1]
    elif damage == 'dtype':
        saved[2] = saved[2].astype(np.float16)
    else:
        second = first.copy()
    with pytest.raises((ValueError, RuntimeError, FloatingPointError)):
        engine_smoke(lambda batch: pytest.fail('invalid reference reached the engine'),
                     first, channels(first), extra_probes=[(6, second, saved)])
