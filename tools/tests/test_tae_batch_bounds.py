"""Range-reduction boundaries on CPU and CUDA; only explicit synthetic tensors."""
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '_internal/DeepFaceLab'))
sys.path.insert(0, str(Path(__file__).parent))
from tae.engine import TAEEngine
from test_tae_engine import TinyFrozenVAE, batch, config


@pytest.fixture(params=['cpu', 'cuda:0'])
def engine(request):
    if request.param.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    torch.set_num_threads(2)
    return TAEEngine(replace(config(), batch_size=2), request.param, seed=7, vae=TinyFrozenVAE())


def inputs(engine):
    # Two images and a non-contiguous H/W transpose exercise the whole reduction.
    return [torch.from_numpy(np.concatenate([value, value], axis=0)).to(engine.device).transpose(2, 3)
            for value in batch(8)]


@pytest.mark.parametrize('preview', [False, True])
@pytest.mark.parametrize('index', range(4))
@pytest.mark.parametrize('invalid', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_last_pixel_rejected_before_range_error(engine, index, invalid, preview):
    values = inputs(engine)
    values[0][0, 0, 0, 0] = -1  # Nonfinite errors retain priority over range errors.
    values[index][-1, -1, -1, -1] = invalid
    with pytest.raises(FloatingPointError, match='Nonfinite DFL batch'):
        engine._batch(values, for_preview=preview)


@pytest.mark.parametrize('preview', [False, True])
@pytest.mark.parametrize('index', range(4))
def test_exact_bounds_accepted_and_next_float_rejected(engine, index, preview):
    values = inputs(engine)
    upper = np.float32(1 if index < 3 else 3.001)
    values[index][0, 0, 0, 0] = 0
    values[index][-1, -1, -1, -1] = float(upper)
    result = engine._batch(values, for_preview=preview)
    assert tuple(result['target'].shape) == (2, 3, 256, 256)
    values[index][-1, -1, -1, -1] = float(np.nextafter(upper, np.float32(np.inf)))
    with pytest.raises(ValueError, match='values must lie|encoded eyes/mouth'):
        engine._batch(values, for_preview=preview)
    values[index][-1, -1, -1, -1] = 0
    values[index][0, 0, 0, 0] = -0.001
    with pytest.raises(ValueError, match='values must lie|encoded eyes/mouth'):
        engine._batch(values, for_preview=preview)
