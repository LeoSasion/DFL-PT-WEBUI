"""Owned batch buffers and image-only color references, using synthetic faces."""
import copy

import numpy as np
import pytest

from facelib import LandmarksProcessor
from me_backend import data
from me_backend.config import MEConfig
from me_backend.data_augmentation import REFERENCE_CT_MODES
from tests.me_fixtures import make_aligned
from tests.test_me_data_features import pack_fixture


@pytest.mark.parametrize('layout', ['contiguous', 'flipped', 'strided'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.uint8])
@pytest.mark.parametrize('batch_size', [1, 4])
def test_stack_preserves_values_layout_and_independent_ownership(layout, dtype, batch_size):
    rng = np.random.default_rng(71)
    samples = []
    for _ in range(batch_size):
        sample = []
        for channels in (3, 3, 1, 1):
            value = rng.integers(0, 200, (16, 20, channels)).astype(dtype)
            if layout == 'flipped':
                value = value[:, ::-1]
            elif layout == 'strided':
                value = value[::2, ::2]
            sample.append(value)
        samples.append(tuple(sample))
    expected = tuple(np.ascontiguousarray(np.stack(items).transpose(0, 3, 1, 2), dtype=np.float32)
                     for items in zip(*samples))
    original = copy.deepcopy(samples)
    actual = data._stack_batch(samples)
    for left, right in zip(actual, expected):
        np.testing.assert_array_equal(left, right)
        assert left.dtype == np.float32 and left.flags.c_contiguous and left.flags.writeable
        assert left.flags.owndata
        for sample in samples:
            assert all(not np.shares_memory(left, item) for item in sample)
    for index, left in enumerate(actual):
        assert all(not np.shares_memory(left, right) for right in actual[:index])
        left.fill(0)
    for sample, before in zip(samples, original):
        for left, right in zip(sample, before):
            np.testing.assert_array_equal(left, right)


def test_stack_preserves_nonfinite_pixels_for_the_engine_to_reject():
    value = np.array([np.nan, np.inf, -np.inf], dtype=np.float32).reshape(1, 1, 3)
    actual = data._stack_batch([(value,)])[0]
    np.testing.assert_array_equal(actual[0, :, 0, 0], value[0, 0])


def test_stack_still_rejects_inconsistent_sample_shapes():
    with pytest.raises(ValueError):
        data._stack_batch([(np.zeros((4, 4, 3)),), (np.zeros((4, 5, 3)),)])


@pytest.mark.parametrize('extension', [None, 'pak', 'zip'])
@pytest.mark.parametrize('mode', sorted(REFERENCE_CT_MODES))
def test_me_color_reference_skips_masks_without_changing_sample(extension, mode, tmp_path, monkeypatch):
    folder = make_aligned(tmp_path / 'faces', count=2, size=64)
    if extension:
        pack_fixture(folder, extension)
    _, references, _ = data._load_inventory(folder)
    config = MEConfig(resolution=64, ct_mode=mode, random_warp=False)
    args = (references[0], config, True, 19, 47, references[1])
    original_read = data.read_aligned

    def legacy_read(reference, config, **kwargs):
        kwargs['include_masks'] = True
        return original_read(reference, config, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(data, 'read_aligned', legacy_read)
        expected = data._process_sample(*args)
    mask_calls = []
    eye_mask = LandmarksProcessor.get_image_eye_mask

    def count_masks(*args, **kwargs):
        mask_calls.append(1)
        return eye_mask(*args, **kwargs)

    monkeypatch.setattr(LandmarksProcessor, 'get_image_eye_mask', count_masks)
    actual = data._process_sample(*args)
    assert mask_calls == [1], 'only the training sample needs priority masks'
    for left, right in zip(actual, expected):
        np.testing.assert_array_equal(left, right)
