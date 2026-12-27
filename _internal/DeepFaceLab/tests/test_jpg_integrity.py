"""CPU-only regression tests. Each JPEG and all annotations are generated here."""
from contextlib import contextmanager
import errno
from hashlib import sha256
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np
import pytest

from core.imagelib import SegIEPolys, SegIEPolyType
from DFLIMG import DFLJPG


def polygon(count):
    angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
    points = np.stack([32 + 24 * np.cos(angles), 32 + 24 * np.sin(angles)], axis=1)
    polygons = SegIEPolys()
    polygons.add_poly(SegIEPolyType.INCLUDE).set_points(points.astype(np.float32))
    return polygons


@pytest.fixture
def jpeg(tmp_path):
    path = tmp_path / "合成 图片.jpg"
    ok, encoded = cv2.imencode(".jpg", np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3))
    assert ok
    path.write_bytes(encoded.tobytes())
    image = DFLJPG.load(path)
    image.set_source_filename("合成源帧.png")
    image.set_landmarks(np.array([[10, 15], [52, 15], [32, 44]], dtype=np.float32))
    image.set_seg_ie_polys(polygon(8))
    image.set_xseg_mask(np.eye(64, dtype=np.float32)[..., None])
    image.save()
    return path


def assert_intact(path, expected):
    assert path.read_bytes() == expected
    assert DFLJPG.load(path).has_data()
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("count", [3072, 4096])
def test_oversized_annotation_preserves_image_and_can_retry(jpeg, count):
    before = jpeg.read_bytes()
    original_hash = sha256(before).hexdigest()
    image = DFLJPG.load(jpeg)
    original_chunks = [chunk.copy() for chunk in image.chunks]
    image.set_seg_ie_polys(polygon(count))
    with pytest.raises(ValueError, match="65533"):
        image.save(expected_sha256=original_hash, verify=True)
    assert_intact(jpeg, before)
    assert image.chunks == original_chunks
    assert image.get_seg_ie_polys().get_pts_count() == count
    assert DFLJPG.load(jpeg).get_seg_ie_polys().get_pts_count() == 8

    reduced = polygon(64)
    image.set_seg_ie_polys(reduced)
    image.save(expected_sha256=original_hash, verify=True)
    restored = DFLJPG.load(jpeg)
    assert restored.get_seg_ie_polys().identical(reduced)
    assert restored.get_source_filename() == "合成源帧.png"
    np.testing.assert_array_equal(restored.get_landmarks(), image.get_landmarks())
    np.testing.assert_array_equal(restored.get_xseg_mask(), image.get_xseg_mask())
    assert sum(chunk["name"] == "APP15" for chunk in restored.chunks) == 1
    assert [chunk for chunk in restored.chunks if chunk["name"] != "APP15"] == [
        chunk for chunk in original_chunks if chunk["name"] != "APP15"
    ]
    assert list(jpeg.parent.iterdir()) == [jpeg]


@pytest.mark.parametrize("fault", ["partial", "full_disk", "flush", "replace", "decode"])
def test_failed_publish_keeps_original_and_removes_staging(jpeg, monkeypatch, fault):
    before = jpeg.read_bytes()
    image = DFLJPG.load(jpeg)
    image.set_source_filename("pending.png")
    original_temp = tempfile.NamedTemporaryFile

    @contextmanager
    def faulty_writer(**options):
        with original_temp(**options) as stream:
            write = stream.write

            def fail(payload):
                written = write(payload[:10])
                if fault == "full_disk":
                    raise OSError(errno.ENOSPC, "synthetic full disk")
                return written

            stream.write = fail
            yield stream

    def fail_sync(fd):
        raise OSError(errno.ENOSPC, "synthetic flush failure")

    def fail_replace(source, target):
        assert Path(source).parent == jpeg.parent
        assert DFLJPG.load(source).get_source_filename() == "pending.png"
        assert Path(target) == jpeg and jpeg.read_bytes() == before
        raise PermissionError("synthetic replacement denied")

    with monkeypatch.context() as patch:
        if fault in ("partial", "full_disk"):
            patch.setattr(tempfile, "NamedTemporaryFile", faulty_writer)
        elif fault == "flush":
            patch.setattr(os, "fsync", fail_sync)
        elif fault == "decode":
            patch.setattr(cv2, "imdecode", lambda *_: None)
        else:
            patch.setattr(os, "replace", fail_replace)
        with pytest.raises(ValueError if fault == "decode" else OSError):
            image.save(expected_sha256=sha256(before).hexdigest(), verify=True)
    assert_intact(jpeg, before)


def test_concurrent_edit_during_staging_wins_and_draft_is_retained(jpeg, monkeypatch):
    expected = sha256(jpeg.read_bytes()).hexdigest()
    draft = DFLJPG.load(jpeg)
    draft.set_source_filename("pending.png")
    concurrent = DFLJPG.load(jpeg)
    concurrent.set_source_filename("other-editor.png")
    published = concurrent.dump()
    real_fsync = os.fsync

    def edit_after_staging(fd):
        real_fsync(fd)
        assert len(list(jpeg.parent.glob(".dfl-jpg-*.tmp"))) == 1
        jpeg.write_bytes(published)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", edit_after_staging)
        with pytest.raises(ValueError, match="图片已变化"):
            draft.save(expected_sha256=expected, verify=True)
    assert_intact(jpeg, published)
    assert DFLJPG.load(jpeg).get_source_filename() == "other-editor.png"
    assert draft.get_source_filename() == "pending.png"


def test_bounded_metadata_numeric_runs_match_the_single_opcode_reader():
    from dataclasses import replace
    from io import BytesIO
    import pickle
    from core.safe_pickle import _Reader, PROFILES, DataFormatError

    # Supplying a stream uses the general reader, as for multi-record files.
    def outcomes(payload, nodes=100_000):
        results = []
        for stream in (None, BytesIO(payload)):
            reader = _Reader(replace(PROFILES["metadata"], nodes=nodes), "metadata")
            try:
                value = reader.parse(payload, stream=stream)
                results.append((pickle.dumps(value, protocol=4), reader.operations, reader.materialized_nodes))
            except DataFormatError:
                results.append(None)
        assert results[0] == results[1]
        return results[0]

    point = [1.25, -2.5]
    pixels = list(range(256)) * 9
    for protocol in (3, 4, 5):
        blob = pickle.dumps([point, pixels, [point, point], pixels], protocol=protocol)
        assert outcomes(blob) is not None
        for n in [4, 7, 8, 1001, 2010, 3000, 4700]:
            outcomes(blob, n)
    # An alias to a memoized point can receive later APPENDs.
    point_bytes = pickle.dumps(point, protocol=4)[11:-1]
    assert outcomes(point_bytes + b"h\x00K\x0ca0.")
    with_masks = pickle.dumps([point, list(range(12))], protocol=4)[11:]
    for end in range(len(with_masks)):
        assert outcomes(with_masks[:end]) is None
    for offset in range(len(with_masks)):
        mutated = with_masks[:offset] + b"\xff" + with_masks[offset+1:]
        outcomes(mutated)
    for budget in range(1, 40):
        outcomes(with_masks, budget)
