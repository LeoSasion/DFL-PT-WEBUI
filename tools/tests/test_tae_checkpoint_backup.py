"""Disk, rotation and recovery tests with synthetic checkpoints. No training or media."""
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

DFL = Path(__file__).resolve().parents[2] / "_internal" / "DeepFaceLab"
sys.path.insert(0, str(DFL))
sys.path.insert(0, str(Path(__file__).parent))
from me_backend import checkpoint_backup as backup
from tae import train
from tae.engine import TAEEngine
from test_tae_engine import TinyFrozenVAE, config

spec = importlib.util.spec_from_file_location("tae_backup_cli", DFL / "tae.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class BackupCodec(TinyFrozenVAE):
    def contract(self):
        return {**super().contract(), "decoder_tail_start": 1}


@pytest.fixture(autouse=True)
def codec(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setitem(sys.modules, "tae.vae", SimpleNamespace(TAEQI21Codec=lambda *a, **kw: BackupCodec()))


def model(directory, iteration, *, first=1, pretraining=False, decoder="frozen"):
    settings = config()
    settings.warmup_steps = 0
    settings.decoder_mode = decoder
    engine = TAEEngine(settings, "cpu", seed=iteration, vae=BackupCodec())
    engine.iteration = engine.stage_updates = engine.optimizer_updates = iteration
    if iteration:
        for param in engine.parameters:
            engine.optimizer.state[param] = {
                "step": torch.tensor(float(iteration)), "exp_avg": torch.zeros_like(param),
                "exp_avg_sq": torch.ones_like(param)}
    fingerprint = f"{iteration:064x}"
    if pretraining:
        engine.training_mode = "pretraining"
        engine.pretraining_data = "synthetic-pool"
        receipt = dict(pool=engine.pretraining_data, total=2, trainingFaces=1, validationFaces=1,
                       duplicateFiles=0, excludedFaces=0, fingerprint=fingerprint)
        records = [dict(file=f"{index}.jpg", split=split, group=str(index), sha256=f"{iteration + index:064x}")
                   for index, split in enumerate(("train", "validation"))]
        train._publish_pretraining(directory, SimpleNamespace(
            pretraining_receipt=receipt, pretraining_manifest=records))
    engine.save(directory / "tae.pt", {side: dict(fingerprint=fingerprint, exposures=[iteration])
                                       for side in ("src", "dst")})
    metadata = dict(format=engine.checkpoint_format, version=1, modelClass="TAE", model_class="TAE",
                    name=directory.name, checkpoint="tae.pt", iteration=iteration,
                    config=settings.to_dict(), historyFirstIteration=first, **engine.metadata())
    (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    history = directory / backup.HISTORY_FILE
    if first <= iteration:
        history.write_text("".join(json.dumps({"iteration": step}) + "\n"
                                   for step in range(first, iteration + 1)))
    else:
        history.unlink(missing_ok=True)
    return backup._tae_digests(directory)


def create(directory, iteration, kind="automatic"):
    return backup.create_backup(directory, iteration, kind=kind, family="TAE", keep=2)


def restore(directory, selected):
    return backup.restore_backup(directory, selected["id"], family="TAE")


def test_queued_checkpoint_summary_roundtrips_complete_history_and_sampler(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from me_backend.checkpoint_publication import generation, publish_checkpoint
    checkpoint = tmp_path / "tae.pt"
    worker = TAEEngine(config(), "cpu", seed=7, vae=BackupCodec())
    worker.stage_index = 499
    worker.stage_history = [dict(worker._stage_record(), index=i) for i in range(500)]
    metadata = dict(format=worker.checkpoint_format, version=1, modelClass="TAE", model_class="TAE",
                    name=tmp_path.name, checkpoint=checkpoint.name, iteration=0,
                    config=worker.config.to_dict(), historyFirstIteration=1, **worker.metadata())
    state = {side: dict(fingerprint="0" * 64, exposures=[0]) for side in ("src", "dst")}
    write = worker.prepare_save(checkpoint, state)
    state["src"]["exposures"][0] = 7
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(publish_checkpoint, checkpoint, write, metadata, generation(checkpoint)).result()
    raw = (tmp_path / "metadata.json").read_bytes()
    assert len(raw) < 65536 and json.loads(raw)["stage_summary"]["count"] == 500
    selected = create(tmp_path, 0)
    model(tmp_path, 2)
    assert restore(tmp_path, selected)["restoredIteration"] == 0
    assert (tmp_path / "metadata.json").read_bytes() == raw
    restored = TAEEngine.load(checkpoint, "cpu", vae=BackupCodec())
    assert restored.stage_history == worker.stage_history
    assert restored.data_state["src"]["exposures"] == [0]


def test_relocated_backup_uses_bundled_codec_only_when_recorded_file_is_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("TAE_VAE_WEIGHTS", raising=False)
    old = tmp_path / "old.safetensors"
    monkeypatch.setattr(BackupCodec, "weights_path", str(old), raising=False)
    expected = model(tmp_path, 3)
    selected = create(tmp_path, 3)
    current = model(tmp_path, 5)

    def load_codec(weights, **kwargs):
        if weights:
            raise ValueError("weight SHA256 mismatch")
        return BackupCodec()

    monkeypatch.setattr(sys.modules["tae.vae"], "TAEQI21Codec", load_codec)
    old.write_bytes(b"wrong weights")
    with pytest.raises(ValueError, match="weight SHA256 mismatch"):
        restore(tmp_path, selected)
    old.unlink()
    with mock.patch.dict(os.environ, TAE_VAE_WEIGHTS=str(old)):
        with pytest.raises(ValueError, match="weight SHA256 mismatch"):
            restore(tmp_path, selected)
    assert backup._tae_digests(tmp_path) == current
    result = restore(tmp_path, selected)
    assert backup._tae_digests(tmp_path) == expected
    assert backup._tae_digests(tmp_path / "backups" / result["rollbackId"]) == current


def test_pretraining_cli_roundtrip_preserves_original_partial_history_and_rng(tmp_path, capsys):
    expected = model(tmp_path, 12, first=10, pretraining=True)
    selected = create(tmp_path, 12)
    assert set(selected["sha256"]) == set(backup.TAE_FILES)
    current = model(tmp_path, 16, first=10, pretraining=True)
    state = torch.get_rng_state()
    capsys.readouterr()
    cli.main(["list-backups", "--model", str(tmp_path)])
    assert json.loads(capsys.readouterr().out)["backups"][0]["id"] == selected["id"]
    cli.main(["restore-backup", "--model", str(tmp_path), "--backup-id", selected["id"]])
    result = json.loads(capsys.readouterr().out)
    assert result["historyStatus"] == "backed-up"
    assert result["restoredIteration"] == 12 and result["rollbackId"].startswith("manual/")
    assert backup._tae_digests(tmp_path) == expected
    assert backup._tae_digests(tmp_path / "backups" / result["rollbackId"]) == current
    assert torch.equal(state, torch.get_rng_state())
    assert backup.list_backups(tmp_path, verify=True) == []
    with pytest.raises(ValueError, match="family"):
        backup.restore_backup(tmp_path, selected["id"])


def test_rotation_retains_manually_saved_and_new_lower_iterations(tmp_path):
    model(tmp_path, 10)
    manual = create(tmp_path, 10, "manual")
    old = create(tmp_path, 10)
    model(tmp_path, 12)
    recent = create(tmp_path, 12)
    model(tmp_path, 5)
    newest = create(tmp_path, 5)
    entries = backup.list_backups(tmp_path, verify=True, family="TAE")
    assert {entry["id"] for entry in entries} == {manual["id"], recent["id"], newest["id"]}
    assert not Path(old["path"]).exists()
    assert restore(tmp_path, manual)["restoredIteration"] == 10


def test_me_legacy_generation_still_reconstructs_declared_history_prefix(tmp_path):
    def fake_me(directory, iteration):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "me.pt").write_text(str(iteration))
        (directory / "metadata.json").write_text(json.dumps({
            "modelClass": "ME", "config": {}, "iteration": iteration, "historyFirstIteration": 13}))

    def read(path, device):
        return SimpleNamespace(iteration=int(path.read_text()), config=SimpleNamespace(to_dict=dict))

    legacy = "iter-00000015-1234567890123456789"
    fake_me(tmp_path / "backups" / legacy, 15)
    fake_me(tmp_path, 17)
    rows = [{"iteration": step} for step in range(13, 18)]
    history = tmp_path / backup.HISTORY_FILE
    history.write_text("".join(json.dumps(item) + "\n" for item in rows))
    with mock.patch("me_backend.engine.MEEngine.load", side_effect=read):
        result = backup.restore_backup(tmp_path, "legacy/" + legacy)
        assert result["historyStatus"] == "reconstructed-from-current"
        assert [json.loads(row) for row in history.read_text().splitlines()] == rows[:3]
        rollback = backup.restore_backup(tmp_path, result["rollbackId"])
        assert rollback["restoredIteration"] == 17
        assert [json.loads(row) for row in history.read_text().splitlines()] == rows
    assert not backup.list_backups(tmp_path, verify=True, family="TAE")


def test_old_pretraining_receipt_and_model_lock(tmp_path):
    model(tmp_path, 6, pretraining=True)
    receipt = tmp_path / "pretraining-data.json"
    data = json.loads(receipt.read_text())
    data.pop("manifest_sha256")
    receipt.write_text(json.dumps(data))
    selected = create(tmp_path, 6)
    with backup.model_write_lock(tmp_path), pytest.raises(RuntimeError, match="exclusive writing"):
        restore(tmp_path, selected)
    assert restore(tmp_path, selected)["restoredIteration"] == 6


@pytest.mark.parametrize("iteration,first", [(0, 1), (8, 9)])
def test_restore_without_recorded_history_keeps_later_log_in_manual_copy(tmp_path, iteration, first):
    expected = model(tmp_path, iteration, first=first)
    saved = create(tmp_path, iteration)
    current = model(tmp_path, 12, first=first)
    result = restore(tmp_path, saved)
    assert result["historyStatus"] == "absent"
    assert backup._tae_digests(tmp_path) == expected
    assert backup._tae_digests(tmp_path / "backups" / result["rollbackId"]) == current


@pytest.mark.parametrize("filename", backup.TAE_FILES)
def test_corrupt_generation_refused_before_touching_primary(tmp_path, filename):
    model(tmp_path, 3, pretraining=True)
    saved = create(tmp_path, 3)
    current = model(tmp_path, 4, pretraining=True)
    (Path(saved["path"]) / filename).write_bytes(b"broken")
    assert backup.list_backups(tmp_path, verify=True, family="TAE") == []
    with pytest.raises(ValueError):
        restore(tmp_path, saved)
    assert backup._tae_digests(tmp_path) == current
    assert not (tmp_path / "backups/manual").exists()


@pytest.mark.parametrize("failure", ["disk", "manifest", "sampler", "history", "damaged-copy"])
def test_failed_generation_never_prunes_previous_ones(tmp_path, monkeypatch, failure):
    model(tmp_path, 6, pretraining=True)
    before = {create(tmp_path, 6)["id"] for _ in range(2)}
    model(tmp_path, 9, pretraining=True)
    if failure == "disk":
        monkeypatch.setattr(backup, "_durable_copy", mock.Mock(side_effect=OSError(28, "disk full")))
    elif failure == "manifest":
        (tmp_path / "pretraining-manifest.jsonl").write_bytes(b"{}\n")
    elif failure == "sampler":
        path = tmp_path / "pretraining-data.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["fingerprint"] = "b" * 64
        path.write_text(json.dumps(data))
    elif failure == "history":
        (tmp_path / backup.HISTORY_FILE).unlink()
    else:
        original = backup._atomic_json

        def corrupt(target, content):
            original(target, content)
            (target.parent / "tae.pt").write_bytes(b"broken copy")

        monkeypatch.setattr(backup, "_atomic_json", corrupt)
    current = backup._tae_digests(tmp_path)
    with pytest.raises((ValueError, OSError)):
        create(tmp_path, 9)
    assert current == backup._tae_digests(tmp_path)
    assert {item["id"] for item in backup.list_backups(tmp_path, verify=True, family="TAE")} == before


def test_restore_revalidates_optimizer_even_with_matching_file_hash(tmp_path):
    model(tmp_path, 10)
    saved = create(tmp_path, 10)
    folder = Path(saved["path"])
    content = torch.load(folder / "tae.pt", map_location="cpu", weights_only=True)
    content["optimizer"]["state"] = {}
    torch.save(content, folder / "tae.pt")
    manifest = json.loads((folder / "backup.json").read_text())
    manifest["sha256"]["tae.pt"] = backup._sha256(folder / "tae.pt")
    (folder / "backup.json").write_text(json.dumps(manifest))
    current = model(tmp_path, 12)
    with pytest.raises(ValueError, match="AdamW"):
        restore(tmp_path, saved)
    assert backup._tae_digests(tmp_path) == current


@pytest.mark.parametrize("damage", [
    "missing-exp_avg", "negative-exp_avg_sq", "nan", "bad-shape", "step", "lr",
    "empty-rng", "torch-rng", "python-rng", "cuda-rng", "cuda-offset"])
def test_invalid_optimizer_or_rng_blocks_rotation_and_restore(tmp_path, damage):
    def corrupt(path):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        entry = next(iter(payload["optimizer"]["state"].values()))
        if damage == "missing-exp_avg":
            entry.pop("exp_avg")
        elif damage == "negative-exp_avg_sq":
            entry["exp_avg_sq"].view(-1)[0] = -1
        elif damage == "nan":
            entry["exp_avg"].view(-1)[0] = float("nan")
        elif damage == "bad-shape":
            entry["exp_avg"] = torch.zeros(2, 1)
        elif damage == "step":
            entry["step"].add_(1)
        elif damage == "lr":
            payload["optimizer"]["param_groups"][0]["lr"] = 1.
        elif damage == "empty-rng":
            payload["rng"] = {}
        elif damage == "torch-rng":
            payload["rng"]["torch"] = torch.zeros(7, dtype=torch.uint8)
        elif damage == "python-rng":
            payload["rng"]["python"] = (3, (), None)
        elif damage == "cuda-rng":
            payload["rng"]["cuda"] = [torch.zeros(7, dtype=torch.uint8)]
        else:
            payload["rng"]["cuda"] = [torch.ones(16, dtype=torch.uint8)]
        torch.save(payload, path)

    model(tmp_path, 3)
    generations = [create(tmp_path, 3), create(tmp_path, 3)]
    model(tmp_path, 5)
    corrupt(tmp_path / "tae.pt")
    current = backup._tae_digests(tmp_path)
    cpu, python = torch.get_rng_state(), random.getstate()
    with pytest.raises(ValueError, match="AdamW|optimizer|RNG"):
        create(tmp_path, 5)
    assert backup._tae_digests(tmp_path) == current
    assert {item["id"] for item in backup.list_backups(tmp_path, verify=True, family="TAE")} == {
        item["id"] for item in generations}
    # A matching file digest cannot make an unusable training state restorable.
    folder = Path(generations[0]["path"])
    corrupt(folder / "tae.pt")
    manifest = json.loads((folder / "backup.json").read_text())
    manifest["sha256"]["tae.pt"] = backup._sha256(folder / "tae.pt")
    (folder / "backup.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="AdamW|optimizer|RNG"):
        restore(tmp_path, generations[0])
    assert backup._tae_digests(tmp_path) == current
    assert not (tmp_path / "backups/manual").exists()
    assert torch.equal(cpu, torch.get_rng_state()) and python == random.getstate()


@pytest.mark.parametrize("decoder", ["frozen", "tail", "full"])
def test_cpu_validation_leaves_global_state_untouched_and_does_not_require_cuda(tmp_path, decoder):
    model(tmp_path, 8, decoder=decoder)
    path = tmp_path / "tae.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["rng"]["cuda"] = [torch.zeros(16, dtype=torch.uint8)]
    torch.save(payload, path)
    cpu, python = torch.get_rng_state(), random.getstate()
    with mock.patch("torch.cuda.is_available", side_effect=AssertionError("probed a GPU")), \
         mock.patch("torch.cuda.set_rng_state_all", side_effect=AssertionError("changed CUDA RNG")), \
         torch.backends.cudnn.flags(benchmark=True):
        with mock.patch.object(TAEEngine, "__init__", side_effect=AssertionError("allocated a second model")):
            saved = create(tmp_path, 8)
        assert restore(tmp_path, saved)["restoredIteration"] == 8
        assert torch.backends.cudnn.benchmark is True
    assert torch.equal(cpu, torch.get_rng_state()) and python == random.getstate()


def test_corrupt_primary_is_quarantined_byte_for_byte(tmp_path):
    expected = model(tmp_path, 8, pretraining=True)
    selected = create(tmp_path, 8)
    (tmp_path / "tae.pt").write_bytes(b"raw damaged primary")
    (tmp_path / "metadata.json").write_bytes(b"damaged metadata")
    original = backup._tae_digests(tmp_path)
    result = restore(tmp_path, selected)
    assert result["rollbackId"] is None
    assert backup._tae_digests(Path(result["quarantinedPrimary"])) == original
    assert backup._tae_digests(tmp_path) == expected


@pytest.mark.parametrize("failure", ["locked", "interrupted", "edited"])
def test_restore_failure_and_recovery(tmp_path, failure):
    expected = model(tmp_path, 3, pretraining=True)
    selected = create(tmp_path, 3)
    original = model(tmp_path, 9, pretraining=True)
    replace = os.replace

    def fault(source, target):
        if target == tmp_path / "pretraining-data.json":
            if failure == "locked":
                raise PermissionError("fixture locked")
            raise KeyboardInterrupt()
        replace(source, target)

    with mock.patch.object(os, "replace", side_effect=fault), pytest.raises((PermissionError, KeyboardInterrupt)):
        restore(tmp_path, selected)
    marker = tmp_path / backup.TAE_RESTORE_PENDING
    if failure == "locked":
        assert not marker.exists() and backup._tae_digests(tmp_path) == original
    else:
        assert marker.exists()
        with pytest.raises(RuntimeError, match="restore is pending"):
            train.train_web(arguments(tmp_path))
        if failure == "edited":
            (tmp_path / "tae.pt").write_bytes(b"unknown edit")
            with pytest.raises(ValueError, match="externally"):
                restore(tmp_path, selected)
            assert marker.exists() and (tmp_path / "tae.pt").read_bytes() == b"unknown edit"
            return
    result = restore(tmp_path, selected)
    assert backup._tae_digests(tmp_path / "backups" / result["rollbackId"]) == original
    assert not marker.exists() and backup._tae_digests(tmp_path) == expected


def arguments(directory, *options):
    return cli.parser().parse_args(["web-train", "--src", "fake-src", "--dst", "fake-dst",
                                    "--model", str(directory), "--device", "cpu", *options])


@pytest.mark.parametrize("options,seconds,every", [
    ([], 3600, None), (["--save-interval-minutes", "10"], 600, None),
    (["--save-interval-minutes", "1440", "--backup-every", "15"], 86400, 15),
    (["--save-every", "2"], None, None)])
def test_cli_backup_interval_policy(tmp_path, options, seconds, every):
    args = arguments(tmp_path, *options)
    with mock.patch.object(train, "TrainingHeartbeat"), mock.patch.object(train, "build_pair"), \
         mock.patch.object(train, "TAEEngine"), mock.patch.object(train, "_run_training") as runner:
        train.train_web(args)
    assert runner.call_args.kwargs["save_interval_seconds"] == seconds
    assert args.backup_every == every and args.backup_keep == 3


@pytest.mark.parametrize("options", [
    ["--save-interval-minutes", "0"], ["--save-interval-minutes", "1441"],
    ["--backup-every", "0"], ["--backup-keep", "1"], ["--backup-keep", "33"],
    ["--save-every", "1", "--save-interval-minutes", "1"]])
def test_bad_intervals_rejected_before_model_access(tmp_path, options):
    with mock.patch.object(train, "TAEEngine") as engine, pytest.raises((SystemExit, ValueError)):
        train.train_web(arguments(tmp_path, *options))
    engine.assert_not_called()


@pytest.mark.parametrize("from_automatic", [True, False])
def test_retain_exact_evaluation_through_four_rotations_and_restore(tmp_path, from_automatic, capsys):
    snapshot = "iter-00000007-" + "a" * 24
    expected = model(tmp_path, 7)
    digest = expected["tae.pt"]
    if from_automatic:
        create(tmp_path, 7)
        model(tmp_path, 8)
    current = backup._tae_digests(tmp_path)
    with pytest.raises(ValueError, match="GENERATION_UNAVAILABLE"):
        backup.retain_evaluation(tmp_path, snapshot, "f" * 64)
    assert not (tmp_path / "backups" / "manual").exists()
    capsys.readouterr()
    cli.main(["retain-evaluation", "--model", str(tmp_path), "--snapshot-id", snapshot,
              "--checkpoint-sha256", digest])
    retained = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert retained["kind"] == "manual" and retained["evaluationSnapshotId"] == snapshot
    assert retained["sha256"] == expected
    assert backup._tae_digests(tmp_path) == current
    for step in range(9, 13):
        current = model(tmp_path, step)
        backup.create_backup(tmp_path, step, family="TAE")
    assert backup.retain_evaluation(tmp_path, snapshot, digest)["id"] == retained["id"]
    verified = backup.list_backups(tmp_path, verify=True, family="TAE")
    assert len(verified) == 4 and verified[-1] == retained
    result = restore(tmp_path, retained)
    assert backup._tae_digests(tmp_path) == expected
    assert backup._tae_digests(tmp_path / "backups" / result["rollbackId"]) == current


def test_retain_prefers_verified_snapshot_over_newer_rollback(tmp_path):
    snapshot = "iter-00000007-" + "a" * 24
    other = "iter-00000007-" + "b" * 24
    original = model(tmp_path, 7)
    digest = original["tae.pt"]
    kept = backup.retain_evaluation(tmp_path, snapshot, digest)
    distinct = backup.retain_evaluation(tmp_path, other, digest)
    assert distinct["id"] != kept["id"]
    current = model(tmp_path, 8)
    undo = restore(tmp_path, kept)
    redo = restore(tmp_path, {"id": undo["rollbackId"]})
    assert redo["rollbackId"] > kept["id"]
    before = backup.list_backups(tmp_path, family="TAE")
    assert backup.retain_evaluation(tmp_path, snapshot, digest) == kept
    assert backup.retain_evaluation(tmp_path, other, digest) == distinct
    assert backup.list_backups(tmp_path, family="TAE") == before
    assert backup._tae_digests(tmp_path) == current
    # A newer healthy rollback must not hide corruption in the selected copy.
    (tmp_path / "backups" / kept["id"] / "tae.pt").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        backup.retain_evaluation(tmp_path, snapshot, digest)
    assert backup._tae_digests(tmp_path) == current


def test_retain_rejects_same_iteration_other_bytes_and_damaged_generation(tmp_path):
    snapshot = "iter-00000007-" + "b" * 24
    original = model(tmp_path, 7)
    generation = create(tmp_path, 7)
    digest = original["tae.pt"]
    (tmp_path / "tae.pt").write_bytes(b"unrelated")
    (tmp_path / "backups" / generation["id"] / "tae.pt").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        backup.retain_evaluation(tmp_path, snapshot, digest)
    assert not (tmp_path / "backups" / "manual").exists()
    assert (tmp_path / "tae.pt").read_bytes() == b"unrelated"
