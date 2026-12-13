"""Check extraction prompts and file handling without loading a detector."""

import pytest

from facelib import LandmarkCandidates
from mainscripts import Extractor


@pytest.mark.parametrize("output_debug", [False, None, True])
def test_extraction_debug_mode(tmp_path, monkeypatch, output_debug):
    prompts = []
    monkeypatch.setattr(LandmarkCandidates, "validate_landmark_assets", lambda *_: None)
    monkeypatch.setattr(Extractor.io, "input_bool", lambda question, default: prompts.append(question) or default)
    debug = tmp_path / "aligned_debug"
    if output_debug is not True:
        debug.mkdir()
        (debug / "previous.jpg").write_bytes(b"keep")

    Extractor.main(input_path=tmp_path, output_path=tmp_path / "aligned", detector="s3fd",
                   cpu_only=True, face_type="whole_face", max_faces_from_image=1,
                   image_size=512, jpeg_quality=100, output_debug=output_debug)

    assert len(prompts) == int(output_debug is None)
    assert debug.is_dir()
    if output_debug is not True:
        assert (debug / "previous.jpg").read_bytes() == b"keep"
