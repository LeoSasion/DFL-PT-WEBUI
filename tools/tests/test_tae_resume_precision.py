"""Checkpoint and device-selection tests with a tiny CPU codec, no GPU training."""
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_internal" / "DeepFaceLab"))
sys.path.insert(0, str(Path(__file__).parent))
from tae import engine, train
from test_tae_engine import TinyFrozenVAE, batch, config


@pytest.fixture
def saved(tmp_path):
    torch.set_num_threads(2)
    worker = engine.TAEEngine(config(), "cpu", vae=TinyFrozenVAE())
    worker.iteration = worker.optimizer_updates = worker.stage_updates = 8
    for parameter in worker.parameters:
        worker.optimizer.state[parameter] = {
            "step": torch.tensor(8.), "exp_avg": torch.zeros_like(parameter),
            "exp_avg_sq": torch.ones_like(parameter)}
    path = tmp_path / "tae.pt"
    worker.save(path, {"src": {"exposures": [3, 5]}, "dst": {"exposures": [4, 4]}})
    payload = engine.read_checkpoint(path)
    payload["vae_contract"]["compute_mode"] = "fp32-master-bf16-autocast"
    torch.save(payload, path)
    return path, payload, worker


@pytest.fixture
def gpu(monkeypatch):
    # Only device policy is simulated. Construct and restore actual CPU tensors.
    probe = mock.Mock(return_value=False)
    monkeypatch.setattr(engine, "resolve_devices", lambda device: (torch.device("cuda:0"), []))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", probe)
    monkeypatch.setattr(engine.LIAEModel, "to", lambda network, device: network)
    return probe


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("changes", [{}, {"decoder_mode": "tail", "batch_size": 2}])
def test_explicit_fp32_restores_old_weights_and_sampler_as_one_new_stage(saved, gpu, legacy, changes):
    path, payload, _ = saved
    if legacy:
        payload["config"].pop("precision")
        payload["stage_history"][0].pop("precision")
        torch.save(payload, path)
    before = path.read_bytes()
    resumed, previous = engine.TAEEngine.load_for_resume(
        path, "cuda:0", {"precision": "fp32", **changes}, vae=TinyFrozenVAE())
    assert previous.precision == "bf16"
    assert resumed.config.precision == resumed.vae_contract["compute_mode"] == "fp32"
    assert resumed.iteration == resumed.optimizer_updates == 8
    assert resumed.stage_index == 1 and resumed.stage_updates == 0
    assert resumed.stage_history[1]["started_at_iteration"] == 8
    assert resumed.stage_history[1]["precision"] == "fp32"
    assert resumed.config.decoder_mode == changes.get("decoder_mode", "frozen")
    assert resumed.data_state == payload["data_state"]
    assert not resumed.optimizer.state
    for name, tensor in resumed.network.trainable_state_dict().items():
        torch.testing.assert_close(tensor, payload["model"][name], rtol=0, atol=0)
    gpu.assert_not_called()
    assert path.read_bytes() == before


def test_gpu_bf16_to_cpu_fp32_preserves_checkpoint_and_rng(saved, monkeypatch):
    path, payload, _ = saved
    payload["rng"]["cuda"] = [torch.zeros(16, dtype=torch.uint8)]
    torch.save(payload, path)
    before = path.read_bytes()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    restore = mock.Mock()
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", restore)

    with pytest.raises(ValueError, match="numerical contract"):
        engine.TAEEngine.load_for_resume(path, "cpu", {}, vae=TinyFrozenVAE())
    restore.assert_not_called()
    resumed, previous = engine.TAEEngine.load_for_resume(
        path, "cpu", {"precision": "fp32"}, vae=TinyFrozenVAE())
    assert previous.precision == "bf16" and resumed.device.type == "cpu"
    assert resumed.config.precision == resumed.vae_contract["compute_mode"] == "fp32"
    assert resumed.iteration == resumed.optimizer_updates == 8
    assert resumed.data_state == payload["data_state"]
    assert resumed.stage_index == 1 and resumed.stage_updates == 0 and not resumed.optimizer.state
    assert resumed.stage_history[:-1] == payload["stage_history"]
    assert resumed.stage_history[-1]["precision"] == "fp32"
    for name, tensor in resumed.network.trainable_state_dict().items():
        torch.testing.assert_close(tensor, payload["model"][name], rtol=0, atol=0)
    restore.assert_called_once()
    torch.testing.assert_close(restore.call_args.args[0], payload["rng"]["cuda"])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(ValueError, match="same CUDA device count"):
        engine.TAEEngine.load_for_resume(path, "cpu", {"precision": "fp32"}, vae=TinyFrozenVAE())
    assert path.read_bytes() == before


def test_cpu_saved_bf16_preference_can_explicitly_resume_fp32_on_gpu(saved, gpu):
    path, payload, _ = saved
    payload["vae_contract"]["compute_mode"] = "fp32"
    torch.save(payload, path)
    before = path.read_bytes()
    restored, _ = engine.TAEEngine.load_for_resume(path, "cuda:0", {"precision": "fp32"}, vae=TinyFrozenVAE())
    assert restored.config.precision == "fp32" and restored.stage_index == 1
    assert restored.data_state == payload["data_state"] and not restored.optimizer.state
    gpu.assert_not_called()
    assert path.read_bytes() == before


@pytest.mark.parametrize("changes", [{}, {"precision": "bf16"}, {"decoder_mode": "full"}])
def test_resume_does_not_implicitly_change_training_precision(saved, gpu, changes):
    path, _, _ = saved
    before = path.read_bytes()
    with pytest.raises(ValueError, match="select FP32"):
        engine.TAEEngine.load_for_resume(path, "cuda:0", changes, vae=TinyFrozenVAE())
    gpu.assert_called_once_with(including_emulation=False)
    assert path.read_bytes() == before


def test_web_entrypoint_applies_precision_before_restoring_the_sampler(saved, gpu):
    path, payload, _ = saved

    class FixtureEngine(engine.TAEEngine):
        def __init__(self, *args, **kwargs):
            kwargs["vae"] = TinyFrozenVAE()
            super().__init__(*args, **kwargs)

    args = SimpleNamespace(name="fixture", model=path.parent, resume=True,
                           seed=1, vae_weights=None, steps=1, max_minutes=1, save_every=None,
                           preview_every=1, target_iterations=0, device="cuda:0", reset_data_state=False,
                           config_json='{"precision":"fp32"}', src="source", dst="destination")
    with mock.patch.object(train, "TrainingHeartbeat"), mock.patch.object(train, "TAEEngine", FixtureEngine), \
         mock.patch.object(train, "build_pair") as build, mock.patch.object(train, "_run_training") as runner:
        train.train_web(args)
    assert build.call_args.args[2].precision == "fp32"
    assert build.call_args.kwargs["previous_config"].precision == "bf16"
    build.return_value.load_state_dict.assert_called_once_with(payload["data_state"])
    assert runner.call_args.args[1].stage_index == 1
    gpu.assert_not_called()


def test_native_resume_keeps_previous_adam_and_warmup(saved, gpu):
    path, payload, _ = saved
    gpu.return_value = True
    model, previous = engine.TAEEngine.load_for_resume(path, "cuda:0", {}, vae=TinyFrozenVAE())
    assert model.config == previous and model.config.precision == "bf16"
    assert model.stage_index == 0 and model.stage_updates == 8
    assert model.data_state == payload["data_state"]
    torch.testing.assert_close(model.optimizer.state_dict(), payload["optimizer"], rtol=0, atol=0)
    gpu.assert_called_once_with(including_emulation=False)


@pytest.mark.parametrize("damage, message", [
    ("mode", "numerical contract"), ("source", "numerical contract"),
    ("optimizer", "AdamW history"), ("stage", "stage/config")])
def test_explicit_switch_still_checks_original_contract(saved, gpu, damage, message):
    path, payload, _ = saved
    if damage == "mode":
        payload["vae_contract"]["compute_mode"] = "fp16"
    elif damage == "source":
        payload["vae_contract"]["source_sha256"] = "wrong"
    elif damage == "optimizer":
        payload["optimizer"]["state"].clear()
    else:
        payload["stage_history"][0]["precision"] = "fp32"
    torch.save(payload, path)
    with pytest.raises(ValueError, match=message):
        engine.TAEEngine.load_for_resume(path, "cuda:0", {"precision": "fp32"}, vae=TinyFrozenVAE())


@pytest.mark.parametrize("native", [True, False])
def test_only_inference_can_use_fp32_without_changing_the_training_stage(saved, gpu, native, capsys):
    path, _, worker = saved
    before = path.read_bytes()
    gpu.return_value = native
    model = engine.TAEEngine.load(path, "cuda:0", training=False, vae=TinyFrozenVAE())
    gpu.assert_called_once_with(including_emulation=False)
    assert model.optimizer is None and model.stage_index == 0
    assert model.config.precision == model.stage_history[0]["precision"] == "bf16"
    assert model.vae_contract["compute_mode"] == (engine.BF16_MODE if native else "fp32")
    assert ("using FP32 for inference only" in capsys.readouterr().out) == (not native)
    with mock.patch("torch.autocast") as autocast:
        model.autocast()
    autocast.assert_called_once_with(device_type="cuda", dtype=torch.bfloat16, enabled=native)
    if not native:
        image = batch(21)[0]
        model.device = torch.device("cpu")
        for result, reference in zip(model.predict(image), worker.predict(image)):
            np.testing.assert_array_equal(result, reference)
    assert path.read_bytes() == before
