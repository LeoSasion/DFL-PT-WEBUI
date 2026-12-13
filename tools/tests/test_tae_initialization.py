"""Isolated CPU derivation from a synthetic, stopped TAE pretraining checkpoint."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

DFL = Path(__file__).resolve().parents[2] / "_internal" / "DeepFaceLab"
sys.path.insert(0, str(DFL))
sys.path.insert(0, str(Path(__file__).parent))
from core.file_hash import file_sha256
from me_backend.model_lock import model_write_lock
from tae import initialization, train
from tae.checkpoint import read_checkpoint
from tae.config import TrainConfig
from tae.engine import TAEEngine
from test_tae_engine import TinyFrozenVAE, batch, config
from tests.me_fixtures import make_aligned

spec = importlib.util.spec_from_file_location("tae_initialize_cli", DFL / "tae.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


@pytest.fixture
def parent(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    for key in ("DFL_WEB_CONTROL_FILE", "DFL_WEB_CONTROL_ACK_FILE", "DFL_WEB_PREVIEW_FILE",
                "DFL_WEB_HEARTBEAT_FILE", "TAE_VAE_WEIGHTS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setitem(sys.modules, "tae.vae", SimpleNamespace(TAEQI21Codec=lambda *a, **kw: TinyFrozenVAE()))
    directory = tmp_path / "底模"
    settings = replace(config(), face_type="f", decoder_mode="full")
    worker = TAEEngine(settings, "cpu", seed=7)
    worker.training_mode = "pretraining"
    worker.pretraining_data = "unavailable-pretraining-pool"
    worker.iteration = worker.stage_updates = worker.optimizer_updates = 5
    for param in worker.parameters:
        worker.optimizer.state[param] = {"step": torch.tensor(5.), "exp_avg": torch.zeros_like(param),
                                         "exp_avg_sq": torch.ones_like(param)}
    with torch.no_grad():
        next(worker.network.vae.decoder.parameters()).add_(.02)
    worker.save(directory / "tae.pt", {key: {"fingerprint": "old", "exposures": [99]} for key in ("src", "dst")})
    metadata = dict(format=worker.checkpoint_format, version=1, model_class="TAE", modelClass="TAE",
                    name=directory.name, checkpoint="tae.pt", iteration=worker.iteration,
                    config=settings.to_dict(), **worker.metadata())
    (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    # Parent history and corpus are not inputs to a weight transfer.
    (directory / "loss-history.jsonl").write_text("old tail")
    (directory / "pretraining-manifest.jsonl").write_text("old data")
    return directory


def fingerprints(directory):
    return {file.name: file_sha256(file) for file in directory.iterdir()}


def command(child, *, data=False):
    src, dst = child.parent / "src", child.parent / "dst"
    if data:
        make_aligned(src, count=2, size=256)
        make_aligned(dst, count=2, size=256, offset=39)
    return ["web-train", "--src", str(src), "--dst", str(dst), "--model", str(child),
            "--device", "cpu", "--threads", "1", "--seed", "32", "--steps", "1", "--name", child.name]


def test_cli_derives_exact_weights_then_resumes_independently(parent, tmp_path, capsys):
    before = fingerprints(parent)
    rng = torch.get_rng_state()
    cli.main(["inspect-pretraining", "--model", str(parent), "--vae-weights", "synthetic"])
    assert torch.equal(rng, torch.get_rng_state())
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    report = json.loads(lines[0])
    old = TAEEngine.load(parent / "tae.pt", "cpu", training=False)
    assert report.pop("config") == old.config.to_dict()
    assert report == dict(model_name=parent.name, iteration=5, checkpoint_sha256=before["tae.pt"],
                          vae_sha256=old.vae_sha256)
    child = tmp_path / "identity"
    args = command(child, data=True)
    # Exercise the actual shared save/preview loop without advancing the initial weights.
    cli.main([*args, "--initialize-from", str(parent), "--initialize-sha256", report["checkpoint_sha256"],
              "--config-json", json.dumps(dict(precision="fp32", warmup_steps=4)),
              "--stop-at-utc", "2000-01-01T00:00:00Z"])
    assert fingerprints(parent) == before
    assert not (child / "loss-history.jsonl").exists() and not (child / "pretraining-manifest.jsonl").exists()
    first = TAEEngine.load(child / "tae.pt", "cpu")
    origin = {"kind": "tae-pretraining", **report}
    assert first.initialization == origin
    assert first.training_mode == "identity" and first.pretraining_data is None
    assert first.config == TrainConfig(face_type="f", inter_dims=8, hidden_dims=8, precision="fp32", warmup_steps=4)
    assert first.iteration == first.stage_index == first.stage_updates == first.optimizer_updates == 0
    assert len(first.stage_history) == 1 and not first.optimizer.state
    assert all(not sum(side["exposures"]) and side["fingerprint"] != "old" for side in first.data_state.values())
    for key, value in old.network.state_dict().items():
        assert torch.equal(first.network.state_dict()[key], value), key
    inputs = batch(31)[0]
    for actual, expected in zip(first.predict(inputs), old.predict(inputs), strict=True):
        np.testing.assert_array_equal(actual, expected)

    # The child may be moved or resumed without access to its parent.
    moved = parent.rename(tmp_path / "offline")
    cli.main([*args, "--resume"])
    resumed = TAEEngine.load(child / "tae.pt", "cpu")
    metadata = json.loads((child / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["initialization"] == resumed.initialization == origin
    assert metadata["historyFirstIteration"] == resumed.iteration == resumed.optimizer_updates == 1
    assert resumed.optimizer.param_groups[0]["lr"] == resumed.config.learning_rate / 4
    assert all(sum(side["exposures"]) == 1 for side in resumed.data_state.values())
    assert json.loads((child / "loss-history.jsonl").read_text())["iteration"] == 1
    assert fingerprints(moved) == before


def test_bf16_parent_uses_new_rng_and_cpu_precision_without_restoring_sampler(parent, monkeypatch):
    metadata_file = parent / "metadata.json"
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    payload = read_checkpoint(parent / "tae.pt")
    for record in (metadata, payload):
        record["vae_contract"]["compute_mode"] = "fp32-master-bf16-autocast"
    torch.save(payload, parent / "tae.pt")
    metadata_file.write_text(json.dumps(metadata), encoding="utf-8")
    monkeypatch.setattr("tae.engine.restore_rng", lambda state: pytest.fail("inherited parent RNG"))
    fresh = TAEEngine.from_pretraining(parent, "cpu", {"precision": "fp32"}, seed=23)
    assert fresh.vae_contract["compute_mode"] == "fp32"
    assert torch.initial_seed() == 23 and fresh.data_state is None
    assert not fresh.optimizer.state and fresh.stage_updates == 0


@pytest.mark.parametrize("key,value", [("resolution", 512), ("hidden_dims", 16),
                                       ("inter_dims", 16), ("face_type", "wf")])
def test_structural_changes_refused(parent, key, value):
    with pytest.raises(ValueError, match=key):
        TAEEngine.from_pretraining(parent, "cpu", {key: value})


@pytest.mark.parametrize("case", ["identity", "me", "pending", "metadata", "grid", "vae_sha256",
                                  "vae_contract", "compute_mode", "missing", "nan", "shape", "dtype"])
def test_damaged_or_incompatible_parent_cannot_pass_preflight_or_launch(parent, tmp_path, case):
    metadata_file = parent / "metadata.json"
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    checkpoint = parent / "tae.pt"
    payload = read_checkpoint(checkpoint)
    state = payload["model"]
    key = next(iter(state))
    if case == "identity":
        metadata["training_mode"] = payload["training_mode"] = "identity"
    elif case == "me":
        (parent / "me.pt").touch()
    elif case == "pending":
        (parent / ".tae-restore.json").touch()
    elif case == "metadata":
        metadata["iteration"] += 1
    elif case == "grid":
        metadata["architecture"]["bottleneck_grid"] = payload["architecture"]["bottleneck_grid"] = 99
    elif case == "vae_sha256":
        metadata[case] = payload[case] = "wrong"
    elif case == "vae_contract":
        metadata[case]["source_sha256"] = payload[case]["source_sha256"] = "wrong"
    elif case == "compute_mode":
        metadata["vae_contract"][case] = payload["vae_contract"][case] = "wrong"
    elif case == "missing":
        del state[key]
    elif case == "nan":
        state[key].fill_(torch.nan)
    elif case == "shape":
        state[key] = torch.zeros(1)
    elif case == "dtype":
        state[key] = state[key].half()
    metadata_file.write_text(json.dumps(metadata), encoding="utf-8")
    torch.save(payload, checkpoint)
    before = fingerprints(parent)
    with pytest.raises((ValueError, RuntimeError)):
        TAEEngine.inspect_pretraining(parent)
    child = tmp_path / "new"
    with pytest.raises((ValueError, RuntimeError)):
        cli.main([*command(child), "--initialize-from", str(parent)])
    assert not child.exists() and fingerprints(parent) == before


def test_preflight_lock_and_parent_replacement(parent, tmp_path, monkeypatch):
    child = tmp_path / "new"
    args = [*command(child), "--initialize-from", str(parent)]
    with model_write_lock(parent):
        with pytest.raises(RuntimeError, match="exclusive writing"):
            TAEEngine.inspect_pretraining(parent)
        with pytest.raises(RuntimeError, match="exclusive writing"):
            cli.main(args)
    digest = TAEEngine.inspect_pretraining(parent)["checkpoint_sha256"]
    checkpoint = parent / "tae.pt"
    payload = read_checkpoint(checkpoint)
    next(iter(payload["model"].values())).add_(.5)
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="changed after preflight"):
        cli.main([*args, "--initialize-sha256", digest])
    checks = iter([file_sha256(checkpoint), digest])
    monkeypatch.setattr(initialization, "file_sha256", lambda path: next(checks))
    with pytest.raises(ValueError, match="changed during initialization"):
        cli.main(args)
    assert not child.exists()


def test_requires_explicit_new_name_and_exclusive_mode(parent, tmp_path):
    before = fingerprints(parent)
    child = tmp_path / "new"
    args = command(child)
    source = ["--initialize-from", str(parent)]
    with pytest.raises(SystemExit):
        cli.parser().parse_args([*args, *source, "--resume"])
    for flag in ("--pretraining", "--reset-data-state", "--debug-samples"):
        with pytest.raises(ValueError, match="new identity"):
            cli.main([*args, *source, flag])
    with pytest.raises(ValueError, match="requires --initialize-from"):
        cli.main([*args, "--initialize-sha256", "a" * 64])
    with pytest.raises(ValueError, match="Invalid --initialize-sha256"):
        cli.main([*args, *source, "--initialize-sha256", "bad"])
    with pytest.raises(ValueError, match="explicit new"):
        cli.main([*args[:-2], *source])
    for target in (parent, parent / "nested" / "child", tmp_path / "other" / parent.name):
        with pytest.raises(ValueError, match="distinct"):
            cli.main([*command(target), *source])
    with pytest.raises(ValueError, match="distinct"):
        cli.main([*args[:-1], "different", *source])
    assert not child.exists()
    child.mkdir()
    with pytest.raises(FileExistsError):
        cli.main([*args, *source])
    assert child.is_dir() and not list(child.iterdir()) and fingerprints(parent) == before


def test_first_publication_failure_rolls_back_only_new_directory(parent, tmp_path, monkeypatch):
    before = fingerprints(parent)
    child = tmp_path / "new"
    args = [*command(child, data=True), "--initialize-from", str(parent)]
    def fail_preview(*unused):
        assert (child / "tae.pt").exists() and (child / "metadata.json").exists()
        raise OSError("preview failed")
    monkeypatch.setattr("me_backend.web_bridge.make_preview", fail_preview)
    with pytest.raises(OSError, match="preview failed"):
        cli.main(args)
    assert not child.exists() and fingerprints(parent) == before
    def unexpected(*unused, **kwargs):
        (child / "external.txt").write_text("keep")
        raise OSError("failed")
    monkeypatch.setattr(train, "_run_training", unexpected)
    with pytest.raises(RuntimeError, match="preserving"):
        cli.main(args)
    assert (child / "external.txt").read_text() == "keep" and fingerprints(parent) == before
