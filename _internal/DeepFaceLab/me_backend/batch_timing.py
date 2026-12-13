"""Per-pair CPU timings and process CUDA allocator peaks for the training heartbeat."""
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter_ns


_active_pair = ContextVar("active_pair_read_timer", default=None)


def timed_decode(decode, reference):
    """Include bytes, DFL metadata, JPEG decoding and archive decompression."""
    timer = _active_pair.get()
    if timer is None:
        return decode(reference)
    start = perf_counter_ns()
    result = decode(reference)
    timer[0] += perf_counter_ns() - start
    return result


@contextmanager
def measure_pair(pair):
    pair.last_batch_timing = {}
    if any(getattr(side, "_workers", 0) for side in (pair.source_data, pair.destination_data)):
        # Worker prefetch overlaps with model compute. The parent's wait time
        # cannot be apportioned into worker I/O and transforms.
        yield
        return
    read_ns = [0]
    token = _active_pair.set(read_ns)
    try:
        start = perf_counter_ns()
        yield
        elapsed = perf_counter_ns() - start
        pair.last_batch_timing = dict(lastReadSeconds=read_ns[0] / 1e9,
                                      lastPreprocessSeconds=(elapsed - read_ns[0]) / 1e9)
    finally:
        _active_pair.reset(token)


def training_telemetry(pair, engine):
    """Do not synchronize the GPU or reset another observer's peak counters."""
    timing = getattr(pair, "last_batch_timing", None)
    result = timing.copy() if isinstance(timing, dict) else {}
    device = getattr(engine, "device", None)
    if getattr(device, "type", None) == "cuda":
        import torch
        for key, counter in (("cudaPeakAllocatedMiB", torch.cuda.max_memory_allocated),
                             ("cudaPeakReservedMiB", torch.cuda.max_memory_reserved)):
            try:
                result[key] = counter(device) / 2**20
            except (RuntimeError, ValueError, AssertionError):
                # A missing optional allocator statistic cannot invalidate a step.
                continue
    return result
