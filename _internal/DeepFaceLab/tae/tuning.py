"""Bounded CUDA throughput probes. No checkpoint or data writes."""
import gc
import json
import math
from pathlib import Path
import time

import torch

from core.file_hash import file_sha256
from me_backend.model_lock import model_write_lock, protect_pretrained_parent
from .data import build_pair
from .engine import TAEEngine


BATCHES = (8, 16, 24, 32, 48, 64)


def recommendations(rows):
    ok = [row for row in rows if row.get('samplesPerSecond', 0) > 0]
    if not ok:
        raise RuntimeError('No batch size completed within the available GPU memory')
    best = max(ok, key=lambda row: row['samplesPerSecond'])
    close = [row for row in ok if row['samplesPerSecond'] >= .95 * best['samplesPerSecond']]
    return dict(throughput=best['batch'], latency=min(ok, key=lambda row: row['ms'])['batch'],
                balanced=min(close, key=lambda row: row['peakMiB'])['batch'])


def _probe(args, checkpoint, batch, deadline):
    # Fresh in-memory network, Adam and sampler per candidate, including same-size resume.
    options = {'batch_size': batch}
    # CPU-created checkpoints can carry the BF16 preference but actually ran FP32.
    metadata = json.loads(checkpoint.with_name('metadata.json').read_text(encoding='utf-8-sig'))
    if metadata.get('vae_contract', {}).get('compute_mode') == 'fp32':
        options['precision'] = 'fp32'
    engine, previous = TAEEngine.load_for_resume(checkpoint, args.device, options,
                                                  weights=args.vae_weights)
    if engine.training_mode != 'identity' or engine.device.type != 'cuda':
        raise ValueError('Choose a stopped TAE identity model and a single GPU')
    device = engine.device
    with build_pair(args.src, args.dst, engine.config, 1212, previous_config=previous, device=device) as pair:
        if engine.data_state is not None:
            pair.load_state_dict(engine.data_state)
        for i in range(4 + args.steps):
            if time.monotonic() >= deadline:
                raise TimeoutError('TAE tuning deadline reached')
            if i == 4:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                start = time.perf_counter()
            values = pair.batch()
            if i not in (3, 3 + args.steps):
                pair.prefetch_next(device)
            result = engine.train_step(*values)
            if not all(math.isfinite(result[key]) for key in ('src_loss', 'dst_loss', 'grad_norm')):
                raise FloatingPointError('Invalid tuning step')
            del values
        torch.cuda.synchronize(device)
        seconds = (time.perf_counter() - start) / args.steps
        engine.assert_frozen()
        return dict(batch=batch, precision=engine.config.precision,
                    ms=round(seconds * 1000, 3), stepsPerSecond=round(1/seconds, 3),
                    samplesPerSecond=round(2*batch/seconds, 2),
                    peakMiB=round(torch.cuda.max_memory_allocated(device)/2**20, 1),
                    reservedMiB=round(torch.cuda.max_memory_reserved(device)/2**20, 1))


def tune(args):
    root = Path(args.model).resolve(strict=True)
    protect_pretrained_parent(root)
    checkpoint = root / 'tae.pt'
    if not 1 <= args.steps <= 20 or not 1 <= args.timeout_seconds <= 1200:
        raise ValueError('Use 1–20 timed steps and 1–1200 seconds')
    deadline = time.monotonic() + args.timeout_seconds
    rows = []
    with model_write_lock(root):
        meta = json.loads((root/'metadata.json').read_text(encoding='utf-8-sig'))
        if meta.get('training_mode') != 'identity' or meta.get('modelClass') != 'TAE':
            raise ValueError('Only stopped TAE identity models can be tuned')
        digest = file_sha256(checkpoint)
        if args.checkpoint_sha256 and digest != args.checkpoint_sha256:
            raise ValueError('Tuning checkpoint changed since preflight')
        for batch in BATCHES:
            if time.monotonic() >= deadline:
                raise TimeoutError('TAE tuning deadline reached')
            try:
                row = _probe(args, checkpoint, batch, deadline)
            except torch.cuda.OutOfMemoryError:
                row = dict(batch=batch, error='CUDA OOM')
            gc.collect()
            torch.cuda.empty_cache()
            rows.append(row)
            print('[TAE Batch] ' + json.dumps(row), flush=True)
        if digest != file_sha256(checkpoint):
            raise RuntimeError('Source checkpoint changed during tuning')
        picks = recommendations(rows)
        print('推荐 Batch · 吞吐 {throughput} · 低延迟 {latency} · 均衡 {balanced} · 未修改模型'.format(**picks),
              flush=True)
        return dict(checkpointSha256=digest, steps=args.steps, warmup=4, results=rows, recommended=picks)
