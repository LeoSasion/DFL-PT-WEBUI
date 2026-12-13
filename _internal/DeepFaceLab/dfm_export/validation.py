"""Compare compiled DFM outputs with the captured floating-point calibration pass."""
import time

import numpy as np
import torch


OUTPUT_NAMES = ('dst_mask', 'swapped_bgr', 'src_mask')


def _validate(values, shape, label):
    expected = [(*shape, channels) for channels in (1, 3, 1)]
    if len(values) != 3 or any(value.shape != size for value, size in zip(values, expected)):
        raise ValueError(f'{label} returned an incorrect output shape')
    for name, value in zip(OUTPUT_NAMES, values):
        if value.dtype != np.float32:
            raise ValueError(f'{label} returned a non-FP32 boundary: {name}')
        if not np.isfinite(value).all():
            raise FloatingPointError(f'Nonfinite {label} output: {name}')
        for row in value:
            if not row.any():
                raise RuntimeError(f'All-zero {label} output: {name}')
            if np.all(row == row[0, 0]):
                raise RuntimeError(f'Spatially constant {label} output: {name}')


def _errors(actual, reference):
    maxima, means, rms = [], [], []
    for value, base in zip(actual, reference):
        delta = np.subtract(value, base, dtype=np.float64)
        np.abs(delta, out=delta)
        maxima.append(float(delta.max()))
        means.append(float(delta.mean()))
        np.square(delta, out=delta)
        rms.append(float(np.sqrt(delta.mean())))
    return dict(max_abs_error=maxima, mean_abs_error=means, rmse=rms)


def _performance(timings, device, used):
    groups = []
    for batch, durations in sorted(timings.items()):
        elapsed = sum(durations) / 1e9
        groups.append(dict(batch=batch, calls=len(durations), mean_latency_ms=elapsed * 1000 / len(durations),
                           images_per_second=batch * len(durations) / elapsed if elapsed else None))
    memory = None
    if device is not None:
        memory = dict(torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                      device_used_bytes_max_sampled=max(used), process_total_peak_bytes=None,
                      scope='Torch allocator since last reset, excluding direct TensorRT allocations. '
                            'Device use sampled between calls includes other processes.')
    return dict(scope='Synchronous engine calls including first call, transfers and runner checks. '
                      'Excludes preprocessing, building, calibration and reference comparisons.',
                by_batch=groups, gpu_memory=memory)


def engine_smoke(runner, image, reference, *, extra_probes=(), max_batch=4, batch_atol=0.02):
    """Test repeated and mixed rows. Batch tolerance does not certify quantization quality."""
    if type(max_batch) is not int or not 1 <= max_batch <= 64:
        raise ValueError('TensorRT smoke max_batch must be 1..64')
    if not np.isfinite(batch_atol) or batch_atol < 0:
        raise ValueError('Invalid TensorRT batch tolerance')
    probes = [(0, image, reference), *extra_probes]
    height, width = image.shape[1:3]
    for i, (_, pixels, expected) in enumerate(probes):
        if (pixels.shape != (1, height, width, 3) or pixels.dtype != np.float32
                or not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 1):
            raise ValueError('Invalid aligned DST comparison input')
        if any(np.array_equal(pixels, prior[1]) for prior in probes[:i]):
            raise ValueError('Duplicate aligned DST comparison input')
        _validate(expected, (1, height, width), 'FP16 reference')
    timings, used = {}, []
    device = getattr(runner, 'device', None)
    if device is None or torch.device(device).type != 'cuda':
        device = None

    def infer(batch):
        start = time.perf_counter_ns()
        values = runner(batch)
        timings.setdefault(len(batch), []).append(time.perf_counter_ns() - start)
        if device is not None:
            free, total = torch.cuda.mem_get_info(device)
            used.append(total - free)
        _validate(values, batch.shape[:3], 'TensorRT DFM')
        return values

    # Own the single-sample results even when an adapter reuses output buffers.
    def single(i):
        return tuple(value.copy() for value in infer(probes[i][1]))

    singles = [single(0)]

    def compare_rows(order):
        values = infer(np.concatenate([probes[i][1] for i in order]))
        errors = [0., 0., 0.]
        for row, index in enumerate(order):
            for channel, value in enumerate(values):
                expected = singles[index][channel][0]
                result = value[row]
                error = float(np.max(np.abs(result - expected)))
                errors[channel] = max(error, errors[channel])
                if error > batch_atol:
                    raise RuntimeError(f'TensorRT DFM batch consistency failed at batch {len(order)}, '
                                       f'row {row}, {OUTPUT_NAMES[channel]}: {error}')
                # Exact row reuse or a collapsed mixture can hide below the
                # tolerance on similar faces. Compare different baselines only.
                if error:
                    for j, other in enumerate(order):
                        base = singles[other][channel][0]
                        if (other != index and not np.array_equal(expected, base)
                                and (np.array_equal(result, base) or np.array_equal(result, value[j]))):
                            raise RuntimeError(f'TensorRT DFM batch row reuse: {OUTPUT_NAMES[channel]}')
        return dict(batch=len(order), max_abs_error=errors,
                    calibration_indexes=[probes[i][0] for i in order])

    batches = [dict(batch=1, max_abs_error=[0., 0., 0.], calibration_indexes=[0])]
    for batch in [*dict.fromkeys([min(2, max_batch), max_batch]), 1]:
        batches.append(compare_rows([0] * batch))
    singles.extend(single(i) for i in range(1, len(probes)))
    mixed = []
    if len(probes) > 1:
        for channel, name in enumerate(OUTPUT_NAMES):
            if all(np.array_equal(item[channel], singles[0][channel]) for item in singles[1:]):
                raise RuntimeError(f'TensorRT DFM output did not change across distinct inputs: {name}')
        for batch in dict.fromkeys((2, max_batch)):
            if not 2 <= batch <= max_batch:
                continue
            for start in range(0, len(probes), batch):
                order = [(start + i) % len(probes) for i in range(batch)]
                reverse = order[::-1]
                if order == reverse:
                    reverse = [(i + 1) % len(probes) for i in order]
                mixed.append(compare_rows(order))
                mixed.append(compare_rows(reverse))
        mixed.append(compare_rows([0]))

    details = [dict(calibration_index=index, **_errors(actual, expected))
               for actual, (index, _, expected) in zip(singles, probes)]
    return dict(finite=True, samples=len(details), outputs=list(OUTPUT_NAMES),
                reference='export FP16 network before quantization',
                max_abs_error=np.max([item['max_abs_error'] for item in details], axis=0).tolist(),
                mean_abs_error=np.mean([item['mean_abs_error'] for item in details], axis=0).tolist(),
                rmse=np.sqrt(np.mean(np.square([item['rmse'] for item in details]), axis=0)).tolist(),
                comparisons=details, quality_thresholds=None,
                batch_consistency=dict(absolute_tolerance=batch_atol, batches=batches, mixed_batches=mixed),
                performance=_performance(timings, device, used))
