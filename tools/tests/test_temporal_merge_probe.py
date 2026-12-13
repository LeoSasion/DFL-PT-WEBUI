import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temporal_merge_probe import changes, run


def test_motion_compensation_removes_known_translation_and_excludes_occlusion():
    rng = np.random.default_rng(11)
    before = dict(mask=rng.random((20, 20)), merged=rng.random((20, 20, 3), dtype=np.float32),
                  skin=np.ones((20, 20), bool), occlusion=np.zeros((20, 20), bool), dx=0)
    after = {key: np.roll(value, 3, axis=1) for key, value in before.items() if key != "dx"}
    after["dx"] = 3
    after["occlusion"][:, :4] = True
    after["merged"][:, :4] = 0
    assert max(changes(before, after).values()) == 0
    after["merged"][:, 8:11] = 0
    assert changes(before, after)["compensatedRgbMae"] > 0
    after["occlusion"][:] = True
    with pytest.raises(ValueError, match="comparison region"):
        changes(before, after)


def test_compositor_probe_preserves_inputs_and_both_variants_without_cut_leakage(tmp_path):
    output = tmp_path / "evidence"
    report = run(output, video=False)
    assert report == json.loads((output / "report.json").read_text())
    assert report["cuts"] == [10, 20, 30]
    assert len(report["inputs"]) == 40
    assert set(report["variants"]) == {"off", "bounded-center-scale"}
    for name, variant in report["variants"].items():
        rows = variant["frameResults"]
        assert len(rows) == 40
        assert [r["index"] for r in rows if "change" not in r] == [0, 10, 20, 30]
        assert len({r["track"] for r in rows}) == 4
        assert sum("occlusionAlpha" in r for r in rows) == 10
        for i, row in enumerate(rows):
            for path, digest in [(output / "source" / f"{i:04}.png", report["inputs"][i]["png"]),
                                 (output / name / f"{i:04}.png", row["merged"]),
                                 (output / name / f"{i:04}.mask.png", row["mask"])]:
                assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    with pytest.raises(FileExistsError):
        run(output, video=False)
