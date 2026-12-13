"""Loader timing must preserve consumable batches and the next sampler position."""
from contextlib import nullcontext
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "_internal" / "DeepFaceLab"))
from me_backend import batch_timing as timing, data

spec = importlib.util.spec_from_file_location("training_performance", ROOT / "tools" / "training-performance.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


@pytest.fixture(scope="module")
def formats(tmp_path_factory):
    return benchmark.fixtures(tmp_path_factory.mktemp("synthetic-timing"))


@pytest.mark.parametrize("family", ["ME", "TAE"])
@pytest.mark.parametrize("kind", benchmark.FORMATS)
def test_timing_preserves_samples_color_references_and_resumable_state(monkeypatch, formats, family, kind):
    monkeypatch.setitem(benchmark.CONFIGS, family, replace(benchmark.CONFIGS[family], ct_mode="rct"))
    paths = formats[kind]
    with benchmark.loaders(family, paths, seed=71) as pair:
        with monkeypatch.context() as baseline:
            baseline.setattr(data, "measure_pair", lambda pair: nullcontext())
            baseline.setattr(data, "timed_decode", lambda function, ref: function(ref))
            expected = benchmark._batch_digest(*pair.batch())
            saved = pair.state_dict()
            next_expected = benchmark._batch_digest(*pair.batch())
            final = pair.state_dict()
    with benchmark.loaders(family, paths, seed=71) as pair:
        assert benchmark._batch_digest(*pair.batch()) == expected
        assert pair.state_dict() == pair.checkpoint_snapshot().materialize() == saved
        metrics = timing.training_telemetry(pair, SimpleNamespace(device=torch.device("cpu")))
        assert set(metrics) == {"lastReadSeconds", "lastPreprocessSeconds"}
        assert all(value > 0 for value in metrics.values())
        pair.load_state_dict(saved)
        assert benchmark._batch_digest(*pair.batch()) == next_expected
        assert pair.state_dict() == final


@pytest.mark.parametrize("family", ["ME", "TAE"])
def test_failed_pair_restores_state_and_drops_stale_timing(monkeypatch, formats, family):
    with benchmark.loaders(family, formats["directory"], seed=3) as pair:
        pair.batch()
        saved = pair.state_dict()
        def fail():
            raise ValueError("failed DST")
        monkeypatch.setattr(pair.destination_data, "batch", fail)
        with pytest.raises(ValueError, match="failed DST"):
            pair.batch()
        assert saved == pair.state_dict()
        assert pair.last_batch_timing == {}
        assert timing._active_pair.get() is None


def test_non_overlapping_read_and_preprocessing_clocks(monkeypatch):
    pair = SimpleNamespace(source_data=SimpleNamespace(_workers=0), destination_data=SimpleNamespace(_workers=0))
    ticks = iter((0, 2, 5, 7, 9, 15))
    monkeypatch.setattr(timing, "perf_counter_ns", lambda: next(ticks) * 10**9)
    with timing.measure_pair(pair):
        assert timing.timed_decode(str, 8) == "8"
        assert timing.timed_decode(str, 12) == "12"
    assert pair.last_batch_timing == {"lastReadSeconds": 5., "lastPreprocessSeconds": 10.}
    # Prefetch workers overlap. Neither workload time nor a zero estimate may leak.
    pair.destination_data._workers = 1
    with timing.measure_pair(pair):
        assert timing.timed_decode(str, 3) == "3"
    assert timing.training_telemetry(pair, SimpleNamespace()) == {}


@pytest.mark.parametrize("failure", [None, RuntimeError, ValueError, AssertionError])
def test_peak_counters_are_read_without_reset_or_synchronization(monkeypatch, failure):
    engine = SimpleNamespace(device=torch.device("cuda:0"))
    pair = SimpleNamespace(last_batch_timing={"lastReadSeconds": .02})
    def unexpected(*args, **kwargs):
        pytest.fail("telemetry must not synchronize or reset CUDA")
    def allocated(device):
        assert device == engine.device
        if failure:
            raise failure("counter unavailable")
        return 7 * 2**19
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", unexpected)
    monkeypatch.setattr(torch.cuda, "synchronize", unexpected)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", allocated)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 5 * 2**20)
    report = timing.training_telemetry(pair, engine)
    assert report["cudaPeakReservedMiB"] == 5.
    assert report.get("cudaPeakAllocatedMiB") == (None if failure else 3.5)
    assert pair.last_batch_timing == {"lastReadSeconds": .02}


def test_cli_replays_identical_artificial_batches_without_optimizer_or_cuda(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("performance probes may not start training or use a GPU")
    monkeypatch.setattr(torch.optim.AdamW, "step", unexpected)
    monkeypatch.setattr(torch.cuda, "synchronize", unexpected)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", unexpected)
    output = tmp_path / "evidence.json"
    threads, opencv = torch.get_num_threads(), cv2.getNumThreads()
    try:
        benchmark.main(["--output", str(output), "--trials", "1", "--replays", "1"])
    finally:
        torch.set_num_threads(threads)
        cv2.setNumThreads(opencv)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["device"] == "cpu" and report["cudaPeakAllocatedMiB"] is None
    assert report["cudaPeakReservedMiB"] is None and report["taeCodec"] == "TinyFrozenVAE"
    assert report["exactBatchAndForward"] and report["exactSamplerReplay"]
    assert len(report["observations"]) == len(report["mediansMs"]) == 6
    for family in ("ME", "TAE"):
        cases = [r for r in report["observations"] if r["family"] == family]
        assert {r["format"] for r in cases} == set(benchmark.FORMATS)
        assert len({(r["batchSha256"], r["outputSha256"]) for r in cases}) == 1
        for row in cases:
            assert row["setupMs"] >= 0
            for measure in [row["first"], *row["replay"]]:
                assert measure["readMs"] + measure["preprocessMs"] <= measure["loadMs"] + 1e-6
                assert measure["loadMs"] + measure["tensorMs"] + measure["forwardMs"] == pytest.approx(
                    measure["loadAndForwardMs"])
