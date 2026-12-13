"""Isolated TAE pretraining metadata transactions. No model or media required."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_internal" / "DeepFaceLab"))
from me_backend import checkpoint_backup as backup
from tae import train


def sample(tag):
    return SimpleNamespace(pretraining_manifest=[{"file": tag + ".jpg", "split": "train"}],
                           pretraining_receipt={"fingerprint": tag})


def snapshot(directory):
    return {name: (directory / name).read_bytes() for name in train._DATA_FILES
            if (directory / name).exists()}


@pytest.mark.parametrize("failure", ["sampler", "history", None])
def test_entrypoint_waits_for_sampler_and_bridge_before_publication(tmp_path, failure):
    args = SimpleNamespace(name="fixture", model=tmp_path / "model", resume=True,
                           seed=1, vae_weights=None, steps=1, max_minutes=1, save_every=None,
                           preview_every=1, target_iterations=0, device="cpu", reset_data_state=False,
                           pretraining=True, src=tmp_path / "pool", dst=tmp_path / "pool")
    train._publish_pretraining(args.model, sample("old"))
    old = snapshot(args.model)
    settings = train.TrainConfig()
    engine = SimpleNamespace(config=settings, training_mode="pretraining", data_state={"cursor": 4},
                             iteration=2)
    pair = mock.Mock(source_data=sample("new"))
    if failure == "sampler":
        pair.load_state_dict.side_effect = ValueError("sampler mismatch")

    def bridge(*_, on_prepared, **kwargs):
        pair.load_state_dict.assert_called_once_with(engine.data_state)
        assert snapshot(args.model) == old
        if failure == "history":
            raise ValueError("history mismatch")
        on_prepared()

    with mock.patch("cv2.setNumThreads"), mock.patch.object(train, "TrainingHeartbeat"), \
         mock.patch.object(train, "load_config_options", return_value={}), \
         mock.patch.object(train.TAEEngine, "load_for_resume", return_value=(engine, settings)), \
         mock.patch.object(train, "build_pair", return_value=pair), \
         mock.patch.object(train, "_run_training", side_effect=bridge):
        if failure:
            with pytest.raises(ValueError, match=failure):
                train.train_web(args)
            assert snapshot(args.model) == old
        else:
            train.train_web(args)
            receipt = json.loads((args.model / train._RECEIPT).read_bytes())
            assert receipt.pop("manifest_sha256") == train.file_sha256(args.model / train._MANIFEST)
            assert receipt == sample("new").pretraining_receipt
            assert json.loads((args.model / train._MANIFEST).read_bytes()) == sample("new").pretraining_manifest[0]
    pair.close.assert_called_once()


def test_locked_model_does_not_prepare_or_publish(tmp_path):
    directory = tmp_path / "model"
    with train.model_write_lock(directory), mock.patch.object(train, "_train_web") as prepare:
        with pytest.raises(RuntimeError, match="exclusive writing"):
            train.train_web(SimpleNamespace(model=directory))
        prepare.assert_not_called()
    assert not directory.exists()


@pytest.mark.parametrize("existing", [True, False])
@pytest.mark.parametrize("failure", ["disk", "first", "second", "interrupt"])
def test_manifest_and_receipt_restore_as_a_pair_then_retry(tmp_path, existing, failure):
    if existing:
        train._publish_pretraining(tmp_path, sample("old"))
    before = snapshot(tmp_path)
    replace = os.replace

    def fault(source, target):
        if target.name == train._MANIFEST and failure == "first":
            raise PermissionError("first")
        if target.name == train._RECEIPT:
            if failure == "second":
                raise PermissionError("second")
            if failure == "interrupt":
                raise KeyboardInterrupt("interrupt")
        replace(source, target)

    with mock.patch.object(os, "replace", side_effect=fault), \
         mock.patch.object(os, "fsync", side_effect=OSError("disk") if failure == "disk" else None):
        with pytest.raises((OSError, KeyboardInterrupt), match=failure):
            train._publish_pretraining(tmp_path, sample("new"))
    if failure == "interrupt":
        # A failed retry after recovery must still leave the previous pair.
        assert (tmp_path / ".pretraining-pending").exists()
        fsync = os.fsync

        def fail_after_recovery(fd):
            if (tmp_path / train.PENDING).exists():
                return fsync(fd)
            raise OSError("disk")

        with mock.patch.object(os, "fsync", side_effect=fail_after_recovery):
            with pytest.raises(OSError, match="disk"):
                train._publish_pretraining(tmp_path, sample("new"))
    assert snapshot(tmp_path) == before
    assert not (tmp_path / ".pretraining-pending").exists()
    train._publish_pretraining(tmp_path, sample("retry"))
    assert all(b"retry" in value for value in snapshot(tmp_path).values())


def test_interrupted_publication_preserves_external_edits_and_recovery_files(tmp_path):
    train._publish_pretraining(tmp_path, sample("old"))
    replace = os.replace

    def interrupt(source, target):
        if target.name == train._RECEIPT:
            raise KeyboardInterrupt()
        replace(source, target)

    with mock.patch.object(os, "replace", side_effect=interrupt), pytest.raises(KeyboardInterrupt):
        train._publish_pretraining(tmp_path, sample("new"))
    (tmp_path / train._MANIFEST).write_bytes(b"external edit")
    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match="changed during recovery"):
        train._publish_pretraining(tmp_path, sample("retry"))
    assert snapshot(tmp_path) == before
    assert b"old" in (tmp_path / ".pretraining-pending" / ("old-" + train._MANIFEST)).read_bytes()


@pytest.fixture
def selected_backup(tmp_path, monkeypatch):
    # Only the tensor codec is stubbed. The writer lock, digests and disk transactions are real.
    monkeypatch.setattr(backup, "_verify_tae", mock.Mock())
    train._publish_pretraining(tmp_path, sample("selected"))
    (tmp_path / "tae.pt").write_bytes(b"fixture")
    metadata = dict(modelClass="TAE", iteration=0, checkpoint="tae.pt", format="tae-liae-pytorch",
                    version=1, training_mode="pretraining")
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    selected = backup.create_backup(tmp_path, 0, family="TAE")
    for name in backup.TAE_FILES:
        (tmp_path / name).unlink(missing_ok=True)
    (tmp_path / "tae.pt").write_bytes(b"damaged primary")
    return selected


def interrupt_publication(directory, after):
    replace = os.replace

    def interrupt(source, target):
        replace(source, target)
        if target.name == after:
            raise KeyboardInterrupt()

    with mock.patch.object(os, "replace", side_effect=interrupt), pytest.raises(KeyboardInterrupt):
        train._publish_pretraining(directory, sample("interrupted"))
    assert (directory / train.PENDING).exists()


@pytest.mark.parametrize("existing", [True, False])
@pytest.mark.parametrize("after", train._DATA_FILES)
def test_restore_recovers_unfinished_pair_without_primary_or_dataset(tmp_path, selected_backup, existing, after):
    if existing:
        train._publish_pretraining(tmp_path, sample("previous"))
    before = backup._tae_digests(tmp_path)
    interrupt_publication(tmp_path, after)
    with mock.patch.object(train, "build_pair") as sampler, mock.patch.object(train.TAEEngine, "load_for_resume") as load:
        result = backup.restore_backup(tmp_path, selected_backup["id"], family="TAE")
        sampler.assert_not_called()
        load.assert_not_called()
    assert not (tmp_path / train.PENDING).exists()
    assert backup._tae_digests(tmp_path) == selected_backup["sha256"]
    assert backup._tae_digests(Path(result["quarantinedPrimary"])) == before


def test_restore_retries_an_interrupted_rollback_without_losing_either_original(tmp_path, selected_backup):
    train._publish_pretraining(tmp_path, sample("previous"))
    before = snapshot(tmp_path)
    interrupt_publication(tmp_path, train._RECEIPT)
    replace = os.replace

    def interrupt(source, target):
        if target.name == train._RECEIPT:
            raise PermissionError("locked")
        replace(source, target)

    with mock.patch.object(os, "replace", side_effect=interrupt), pytest.raises(PermissionError, match="locked"):
        backup.restore_backup(tmp_path, selected_backup["id"], family="TAE")
    assert (tmp_path / train._MANIFEST).read_bytes() == before[train._MANIFEST]
    for name in train._DATA_FILES:
        assert (tmp_path / train.PENDING / ("old-" + name)).read_bytes() == before[name]
    result = backup.restore_backup(tmp_path, selected_backup["id"], family="TAE")
    assert snapshot(Path(result["quarantinedPrimary"])) == before
    assert not (tmp_path / train.PENDING).exists()
    assert backup._tae_digests(tmp_path) == selected_backup["sha256"]


def test_rollback_disk_failure_retains_pending_transaction(tmp_path, selected_backup):
    train._publish_pretraining(tmp_path, sample("previous"))
    before = snapshot(tmp_path)
    interrupt_publication(tmp_path, train._RECEIPT)
    interrupted = snapshot(tmp_path)
    with mock.patch.object(os, "fsync", side_effect=OSError("disk")), pytest.raises(OSError, match="disk"):
        backup.restore_backup(tmp_path, selected_backup["id"], family="TAE")
    assert snapshot(tmp_path) == interrupted
    for name in train._DATA_FILES:
        assert (tmp_path / train.PENDING / ("old-" + name)).read_bytes() == before[name]
    result = backup.restore_backup(tmp_path, selected_backup["id"], family="TAE")
    assert snapshot(Path(result["quarantinedPrimary"])) == before


@pytest.mark.parametrize("failure", ["external", "old-copy", "staged", "invalid-backup", "both-journals"])
def test_restore_conflict_keeps_files_in_place(tmp_path, selected_backup, failure):
    train._publish_pretraining(tmp_path, sample("previous"))
    interrupt_publication(tmp_path, train._MANIFEST)
    pending = tmp_path / train.PENDING
    target = {"external": tmp_path / train._RECEIPT, "old-copy": pending / ("old-" + train._MANIFEST),
              "staged": pending / train._RECEIPT, "invalid-backup": Path(selected_backup["path"]) / "tae.pt",
              "both-journals": tmp_path / backup.TAE_RESTORE_PENDING}[failure]
    target.write_bytes(b"external edit")

    def files():
        return {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    before = files()
    with pytest.raises(ValueError, match="changed during recovery|checksum verification|Conflicting TAE"):
        backup.restore_backup(tmp_path, selected_backup["id"], family="TAE")
    assert files() == before
