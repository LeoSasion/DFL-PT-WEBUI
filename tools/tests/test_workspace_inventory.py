"""Read-only inventory contracts using only temporary synthetic files."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui/python"))
import dfl_asset_tool as assets
from directory_stats import summarize


def test_page_order_matches_path_order_and_tracks_changes(tmp_path, monkeypatch):
    for name in ["A10.JpG", "a2.jpg", "人物 01.png", ".hidden.jpeg", "1.tif", ".jpg", "info.json"]:
        (tmp_path / name).touch()
    (tmp_path / "folder.jpg").mkdir()
    expected = sorted(p for p in tmp_path.iterdir()
                      if p.is_file() and not p.is_symlink() and p.suffix.lower() in assets.IMAGE_EXTENSIONS)
    assert assets.iter_images(tmp_path) == expected
    calls = []
    monkeypatch.setattr(assets, "describe_list_image", lambda p: calls.append(p) or {"name": p.name})
    result = assets.list_images(tmp_path, 1, 2)
    assert result["total"] == len(expected) and calls == expected[1:3]
    (tmp_path / "000.jpg").touch()
    assert assets.list_images(tmp_path, 999, 2)["total"] == len(expected) + 1
    assert calls == expected[1:3]


def test_quarantine_spans_tokens_but_only_loads_requested_images(tmp_path, monkeypatch):
    tokens = [f"2026010100000{i}-0123456789" for i in (3, 2, 1)]
    for token in [*tokens, "invalid"]:
        (tmp_path / token).mkdir()
        for name in ["10.jpg", "2.jpg", "3.png", "notes.txt"]:
            (tmp_path / token / name).touch()
    calls = []
    monkeypatch.setattr(assets, "describe_list_image", lambda p: calls.append(p) or {"name": p.name})
    page = assets.list_quarantined_images(tmp_path, 2, 3)
    assert page["total"] == 9
    assert [(item["token"], item["name"]) for item in page["items"]] == [
        (tokens[0], "3.png"), (tokens[1], "10.jpg"), (tokens[1], "2.jpg")]
    assert assets.list_quarantined_images(tmp_path, 9, 3)["items"] == []
    assert len(calls) == 3


def test_batch_stats_never_publish_a_partial_or_redirected_selection(tmp_path):
    assert summarize(tmp_path / "absent", []) == {"count": 0, "bytes": 0, "mtimeMs": None}
    (tmp_path / "a.jpg").write_bytes(b"123")
    (tmp_path / "ignore.jpg").write_bytes(b"other")
    (tmp_path / "folder.jpg").mkdir()
    assert summarize(tmp_path, ["a.jpg"])["bytes"] == 3
    for missing in ("gone.jpg", "folder.jpg"):
        with pytest.raises(OSError):
            summarize(tmp_path, ["a.jpg", missing])


def test_symbolic_links_are_not_counted_or_read(tmp_path):
    target = tmp_path / "a.jpg"
    target.write_bytes(b"123")
    try:
        (tmp_path / "link.jpg").symlink_to(target)
    except OSError:
        pytest.skip("File symlinks are unavailable to this account")
    assert assets.iter_images(tmp_path) == [target]
    with pytest.raises(OSError):
        summarize(tmp_path, ["link.jpg"])


def test_metadata_import_skips_scipy_and_deferred_algorithms_still_run():
    # Other tests may already have imported scipy. Exercise a clean interpreter.
    subprocess.run([sys.executable, "-B", "-c", """
import sys
sys.path.insert(0, "webui/python")
import dfl_asset_tool
assert "scipy.spatial" not in sys.modules and "scipy.stats" not in sys.modules
from core.imagelib import color_transfer_idt, morph_by_points
import numpy as np
image = np.random.default_rng(1).random((16, 16, 3), dtype=np.float32)
points = np.array([[0, 0], [0, 15], [15, 0], [15, 15]], dtype=np.float32)
result = morph_by_points(image, points, points)
np.testing.assert_allclose(result, image, atol=1e-6)
transfer = color_transfer_idt(image, image, n_rot=1, seed=2)
assert transfer.shape == image.shape and np.isfinite(transfer).all()
"""], cwd=ROOT, check=True, timeout=30)


def test_adjacent_flow_translates_only_the_draft_and_rejects_cuts():
    import numpy as np
    import cv2
    image = np.random.default_rng(2).integers(0, 200, (256, 256), dtype=np.uint8)
    other = cv2.warpAffine(image, np.float32([[1, 0, 3], [0, 1, 2]]), (256, 256))
    polygons = [{"type": "exclude", "points": [[60, 60], [140, 65], [145, 139]]}]
    tracked = assets.track_polygons(image, other, polygons)
    assert tracked[0]["type"] == "exclude"
    assert np.allclose(tracked[0]["points"], np.asarray(polygons[0]["points"]) + [3, 2], atol=.5)
    with pytest.raises(ValueError):
        assets.track_polygons(image, np.zeros_like(image), polygons)


def test_jpeg_scan_preserves_stuffed_and_restart_bytes():
    from DFLIMG import DFLJPG
    header = b"\xff\xd8\xff\xda\x00\x04ab"
    payload = (b"data\xff\x00\xd9\xff\xd0" * 8192) + b"end"
    raw = header + payload + b"\xff\xd9"
    for data in (raw, bytearray(raw), memoryview(raw)):
        jpg = DFLJPG.load_raw("fixture.jpg", loader_func=lambda _: data)
        assert [c["name"] for c in jpg.chunks] == ["SOI", "SOS", "EOI"]
        assert jpg.chunks[1]["ex_data"] == payload
    partial = DFLJPG.load_raw("partial.jpg", loader_func=lambda _: raw[:-2])
    assert partial.chunks[-1]["ex_data"] == payload
    with pytest.raises(Exception, match="Corrupted JPG"):
        DFLJPG.load_raw("broken.jpg", loader_func=lambda _: raw[:-1])


def test_preview_window_reads_only_the_page_and_preserves_order(tmp_path, monkeypatch):
    from collections import Counter
    from DFLIMG import DFLJPG
    import cv2
    import numpy as np

    for i in range(17):
        path = tmp_path / f"素材{i:02d}.jpg"
        path.write_bytes(cv2.imencode(".jpg", np.full((32, 32, 3), i, np.uint8))[1].tobytes())
        jpg = DFLJPG.load(str(path))
        jpg.set_source_filename(f"帧{i}.png")
        jpg.save()
    (tmp_path / "素材07.jpg").write_bytes(b"bad jpeg")
    original = Path.read_bytes
    reads = []

    def counted(path):
        reads.append(path.name)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", counted)
    items = assets.list_images(tmp_path, 2, 13, thumbnails=True)["items"]
    names = [f"素材{i:02d}.jpg" for i in range(2, 15)]
    assert [item["name"] for item in items] == names
    assert Counter(reads) == Counter(names)
    assert not items[5]["hasDflMetadata"] and "thumbnail" not in items[5]
    for i, item in enumerate(items, start=2):
        if i != 7:
            assert item["sourceFilename"] == f"帧{i}.png"
            assert item["thumbnail"].startswith("data:image/jpeg;")
