import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from me_backend.model_lock import protect_pretrained_parent
from me_backend.checkpoint_publication import generation, publish_checkpoint
from merger.progress import MergeProgress
from tae import tuning


def test_protected_generation_refuses_nested_writes(tmp_path, monkeypatch):
    from core.file_hash import file_sha256
    from me_backend import model_lock
    (tmp_path / "tae.pt").write_bytes(b"retained")
    monkeypatch.setattr(model_lock, 'RETAINED_TAE', (8, file_sha256(tmp_path / 'tae.pt')))
    (tmp_path / "metadata.json").write_bytes(b'broken')
    with pytest.raises(PermissionError):
        protect_pretrained_parent(tmp_path / "backups" / "child")
    assert len(list(tmp_path.iterdir())) == 2


@pytest.mark.parametrize("existing", [True, False])
def test_metadata_failure_rolls_back_weights(tmp_path, existing):
    checkpoint = tmp_path / "tae.pt"
    if existing:
        checkpoint.write_bytes(b"one")
    metadata = dict(iteration=2, checkpoint="tae.pt", model_class="TAE", stage_history=[{"index": 0}])
    with patch("me_backend.checkpoint_publication._write", side_effect=OSError("full")), pytest.raises(OSError):
        publish_checkpoint(checkpoint, lambda path: path.write_bytes(b"two"), metadata, generation(checkpoint))
    assert checkpoint.exists() == existing
    if existing:
        assert checkpoint.read_bytes() == b"one"
    assert len(list(tmp_path.iterdir())) == int(existing)


def test_tune_survives_oom_and_excludes_it_from_all_picks(tmp_path, monkeypatch):
    (tmp_path / "metadata.json").write_text(json.dumps(dict(training_mode="identity", modelClass="TAE")))
    checkpoint = tmp_path / "tae.pt"
    checkpoint.write_bytes(b"stopped")
    def probe(args, path, batch, deadline):
        if batch >= 48:
            raise torch.cuda.OutOfMemoryError()
        return dict(batch=batch, ms=batch, samplesPerSecond=96 if batch == 24 else 100 if batch == 32 else 80,
                    peakMiB=batch)
    monkeypatch.setattr(tuning, "_probe", probe)
    args = SimpleNamespace(model=tmp_path, steps=4, timeout_seconds=60, checkpoint_sha256=None)
    result = tuning.tune(args)
    assert result["recommended"] == dict(throughput=32, latency=8, balanced=24)
    assert result["results"][-1]["error"] == "CUDA OOM"
    assert checkpoint.read_bytes() == b"stopped"
    with patch.object(tuning, "_probe", side_effect=TimeoutError), pytest.raises(TimeoutError):
        tuning.tune(args)


def test_merge_resume_binds_both_files_and_rejects_stale_inputs(tmp_path):
    masks = tmp_path / "masks"
    masks.mkdir()
    frame = SimpleNamespace(frame_info=SimpleNamespace(filepath=tmp_path / "001.jpg"),
                            output_filepath=tmp_path / "001.png")
    def start(model="a"):
        return MergeProgress(tmp_path, masks, {"input": "abc"}, model, ["cuda"])
    job = start()
    assert job.pending([frame]) == [frame]
    frame.output_filepath.write_bytes(b"valid")
    (masks / "001.png").write_bytes(b"alpha")
    job.record(frame)
    with job.path.open("ab") as stream:
        stream.write(b'{"partial":')
    assert start().pending([frame]) == []
    (masks / "001.png").write_bytes(b"bad")
    assert start().pending([frame]) == [frame]
    with pytest.raises(ValueError, match="changed"):
        start("b")
