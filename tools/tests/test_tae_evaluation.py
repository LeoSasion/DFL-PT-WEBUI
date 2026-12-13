"""Offline TAE evaluation on synthetic DFL samples, no training or production assets."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

DFL = Path(__file__).resolve().parents[2] / "_internal" / "DeepFaceLab"
sys.path.insert(0, str(DFL))
sys.path.insert(0, str(Path(__file__).parent))
from core.file_hash import file_sha256
from DFLIMG import DFLJPG
from me_backend import model_lock
from me_backend.model_lock import model_write_lock
from tae import evaluation as ev
from tae.data import _pretraining_holdout, build_pair
from tae.engine import TAEEngine
from tae.train import _publish_pretraining
from test_tae_engine import TinyFrozenVAE, config
from test_tae_initialization import cli
from tests.me_fixtures import make_aligned
from tests.test_me_data_features import pack_fixture
from training_evaluation import load_evaluation_manifest, manifest_content_id, snapshot_content_suffix


@pytest.fixture
def case(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.delenv("TAE_VAE_WEIGHTS", raising=False)
    monkeypatch.setitem(sys.modules, "tae.vae", SimpleNamespace(TAEQI21Codec=lambda *a, **kw: TinyFrozenVAE()))
    directory = tmp_path / "模型-test"
    engine = TAEEngine(replace(config(), face_type="f"), "cpu", seed=44)
    root = tmp_path / "evaluation" / ev.model_key(directory.name)
    src = make_aligned(tmp_path / "src", count=2, size=256)
    dst = make_aligned(tmp_path / "dst", count=2, offset=33, size=256)
    args = ["evaluate", "--model", str(directory), "--evaluation-root", str(root)]
    fixed = [*args, "--src", str(src), "--dst", str(dst)]
    def save(pool=None):
        state = None
        if pool:
            engine.training_mode = "pretraining"
            engine.pretraining_data = str(pool.resolve())
            with build_pair(pool, pool, engine.config, seed=11, pretraining=True) as pair:
                _publish_pretraining(directory, pair.source_data)
                state = pair.checkpoint_snapshot().materialize()
        engine.save(directory / "tae.pt", state)
        metadata = dict(format=engine.checkpoint_format, version=1, name=directory.name, modelClass="TAE",
                        model_class="TAE", checkpoint="tae.pt", iteration=engine.iteration,
                        config=engine.config.to_dict(), **engine.metadata())
        (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    save()
    return SimpleNamespace(directory=directory, root=root, src=src, dst=dst, args=args, fixed=fixed,
                           engine=engine, save=save)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(args):
    return ev.run_evaluation(cli.parser().parse_args(args))


def verify(case, result):
    snapshot = case.root / "snapshots" / result["snapshotId"]
    summary, attestation = read_json(snapshot / "summary.json"), read_json(snapshot / "attestation.json")
    assert result["snapshotId"].endswith(snapshot_content_suffix(summary))
    assert result["modelKey"] == ev.model_key(case.directory.name)
    assert summary["modelSignature"]["modelClass"] == attestation["modelClass"] == "TAE"
    assert summary["modelSignature"]["vaeSha256"] == attestation["vaeSha256"] == case.engine.vae_sha256
    assert attestation["checkpointSha256"] == result["checkpointSha256"] == file_sha256(case.directory / "tae.pt")
    assert summary["modelWeightsSha256"] == ev.network_weights_sha256(case.engine.network)
    for sample in summary["samples"]:
        for variant in sample["variants"]:
            path = snapshot / "samples" / sample["id"] / (variant + ".webp")
            assert sample["variantSha256"][variant] == file_sha256(path)
    return summary


def test_frozen_checkpoint_exact_replay_and_metric_groups(case, tmp_path, capsys, monkeypatch):
    before = {p: file_sha256(p) for p in case.directory.iterdir()}
    monkeypatch.setattr(TAEEngine, "save", lambda *a: pytest.fail("attempted checkpoint write"))
    monkeypatch.setattr(TAEEngine, "train_step", lambda *a: pytest.fail("attempted training"))
    rng = torch.get_rng_state()
    result_file = tmp_path / "tae-evaluation.json"
    cli.main([*case.fixed, "--create-manifest", "--checkpoint-sha256", before[case.directory / "tae.pt"],
              "--result-file", str(result_file)])
    result = json.loads(capsys.readouterr().out)
    assert read_json(result_file) == result
    assert torch.equal(rng, torch.get_rng_state())
    summary = verify(case, result)
    manifest = case.root / "manifests" / (result["manifestId"] + ".json")
    fingerprint = file_sha256(manifest)
    assert summary["manifestId"] == manifest_content_id(read_json(manifest))
    assert len(summary["samples"]) == 2  # the two synthetic photos share a source filename
    data = summary["evaluation"]
    assert not data["identityIndependentHoldoutVerified"]
    assert set(data["reconstruction"]) == {"src", "dst"}
    assert set(data["swap"]) == {"sharpnessRatio"}
    assert set(data["masks"]) == {"srcDice", "dstDice", "swapDice"}
    assert sum(data["pose"]["src"].values()) == 1
    assert data["coverage"]["src"] == dict(totalCount=2, validCount=2, sampleCount=1, occupiedCells=1,
                                            selectedCells=1, cellCount=117)
    assert data["nonComparableMetrics"] == []
    replay = run([*case.fixed, "--manifest", str(manifest), "--model-key", result["modelKey"]])
    second = verify(case, replay)
    assert summary["samples"] == second["samples"] and data == second["evaluation"]
    assert file_sha256(manifest) == fingerprint
    assert before == {p: file_sha256(p) for p in case.directory.iterdir()}
    with pytest.raises(ValueError, match="identity is invalid"):
        load_evaluation_manifest(manifest, case.root, result["modelKey"], {"src": case.src, "dst": case.dst})


def setup_pool(case, kind):
    held = next(f"g{i}" for i in range(1000) if _pretraining_holdout("source-id:g" + str(i)))
    train = next(f"g{i}" for i in range(1000) if not _pretraining_holdout("source-id:g" + str(i)))
    for index, path in enumerate(sorted(case.src.glob("*.jpg"))):
        dfl = DFLJPG.load(str(path))
        dfl.get_dict()["source_id"] = held if index == 0 else train
        dfl.save()
    pool = case.src if kind == "directory" else pack_fixture(case.src, kind)
    case.save(pool)
    return pool


@pytest.mark.parametrize("kind", ["directory", "pak", "zip"])
def test_pretraining_uses_only_verified_validation_members(case, kind):
    pool = setup_pool(case, kind)
    before = {p: file_sha256(p) for p in case.directory.iterdir()}
    args = [*case.args, "--pretraining-holdout", "--pool", str(pool)]
    result = run([*args, "--create-manifest"])
    data = verify(case, result)["evaluation"]
    manifest = case.root / "manifests" / (result["manifestId"] + ".json")
    selected = read_json(manifest)
    assert data["mode"] == selected["evaluationMode"] == "pretraining-holdout"
    assert data["identityIndependentHoldoutVerified"] is False
    assert selected["holdoutManifestSha256"] == before[case.directory / "pretraining-manifest.jsonl"]
    assert selected["datasets"]["src"]["kind"] == kind
    assert [s["name"] for s in selected["samples"]] == ["000.jpg", "000.jpg"]
    assert data["coverage"]["dst"]["totalCount"] == 1
    assert before == {p: file_sha256(p) for p in case.directory.iterdir()}
    if kind == "directory":
        (pool / "000.jpg").write_bytes((pool / "001.jpg").read_bytes())
        with pytest.raises(ValueError, match="validation members"):
            run([*args, "--manifest", str(manifest)])


def test_holdout_split_and_sampler_are_checked_before_inference(case):
    setup_pool(case, "directory")
    args = [*case.args, "--pretraining-holdout", "--create-manifest"]
    receipt = case.directory / "pretraining-data.json"
    saved = read_json(receipt)
    receipt.write_text(json.dumps({**saved, "fingerprint": "a" * 64}))
    with pytest.raises(ValueError, match="sampler"):
        run(args)
    receipt.write_text(json.dumps(saved))
    path = case.directory / "pretraining-manifest.jsonl"
    path.write_bytes(path.read_bytes().replace(b'"train"', b'"validation"'))
    with pytest.raises(ValueError, match="source-group split"):
        run(args)
    assert not case.root.exists()


def test_fixed_drift_and_me_manifest_never_compare(case):
    first = run([*case.fixed, "--create-manifest"])
    old = verify(case, first)
    path = case.root / "manifests" / (first["manifestId"] + ".json")
    other = {**read_json(path), "modelClass": "ME"}
    other["manifestId"] = manifest_content_id(other)
    wrong = path.with_name(other["manifestId"] + ".json")
    wrong.write_text(json.dumps(other))
    with pytest.raises(ValueError, match="identity is invalid"):
        run([*case.fixed, "--manifest", str(wrong)])
    make_aligned(case.src, count=2, size=256, offset=19)
    with pytest.raises(ValueError, match="dataset changed"):
        run([*case.fixed, "--manifest", str(path)])
    second = verify(case, run([*case.fixed, "--create-manifest"]))
    assert old["evaluation"]["comparisonKey"] != second["evaluation"]["comparisonKey"]


def test_missing_metric_reports_noncomparable_without_inventing_zero(case, monkeypatch):
    original = ev.reconstruction_metrics
    monkeypatch.setattr(ev, "reconstruction_metrics", lambda *a: {**original(*a), "eyesMouthMse": None})
    data = verify(case, run([*case.fixed, "--create-manifest"]))["evaluation"]
    assert data["nonComparableMetrics"] == ["reconstruction.src.eyesMouthMse", "reconstruction.dst.eyesMouthMse"]
    assert data["reconstruction"]["src"]["eyesMouthMse"] is None


@pytest.mark.parametrize("change", ["checkpoint", "dataset", "timeout"])
def test_mid_evaluation_failure_never_publishes_partial_snapshot(case, tmp_path, monkeypatch, change):
    infer = ev._infer
    def inject(*args):
        result = infer(*args)
        if change == "checkpoint":
            with (case.directory / "tae.pt").open("ab") as stream:
                stream.write(b"changed")
        elif change == "dataset":
            make_aligned(case.src, count=2, size=256, offset=55)
        else:
            raise TimeoutError("timeout")
        return result
    monkeypatch.setattr(ev, "_infer", inject)
    result_file = tmp_path / "tae-evaluation.json"
    with pytest.raises((RuntimeError, ValueError, TimeoutError), match="changed|timeout"):
        run([*case.fixed, "--create-manifest", "--result-file", str(result_file)])
    assert not result_file.exists()
    assert not list((case.root / "snapshots").iterdir())


@pytest.mark.parametrize("destination", ["root", "nested", "receipt", "nested-receipt", "manifests", "snapshots"])
def test_child_evaluation_never_writes_in_retained_parent(case, tmp_path, monkeypatch, destination):
    output = tmp_path / "outputs"
    parent = output / (destination if destination in ("manifests", "snapshots") else "retained")
    (parent / "history").mkdir(parents=True)
    checkpoint = parent / "tae.pt"
    checkpoint.write_bytes(b"independent synthetic parent")
    (parent / "history" / "original").write_bytes(b"untouched")
    monkeypatch.setattr(model_lock, "RETAINED_TAE", (checkpoint.stat().st_size, file_sha256(checkpoint)))
    if destination in ("manifests", "snapshots"):
        extra = ["--evaluation-root", str(output)]
    elif destination.endswith("receipt"):
        folder = parent / "history" if destination == "nested-receipt" else parent
        extra = ["--result-file", str(folder / "result.json")]
    else:
        extra = ["--evaluation-root", str(parent if destination == "root" else parent / "new" / "eval")]
    def inventory():
        return {p.relative_to(parent): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
                for p in parent.rglob("*")}
    before = inventory()
    with pytest.raises(PermissionError, match="read-only"):
        run([*case.fixed, "--create-manifest", *extra])
    assert inventory() == before
    assert not case.root.exists()


def test_model_lock_expected_sha_and_path_guards(case):
    args = [*case.fixed, "--create-manifest"]
    with model_write_lock(case.directory), pytest.raises(RuntimeError, match="exclusive writing"):
        run(args)
    for extra, message in ((["--model-key", "fixture-me"], "model key"),
                           (["--checkpoint-sha256", "a" * 64], "SHA-256"),
                           (["--evaluation-root", str(case.directory / "eval")], "overlaps"),
                           (["--evaluation-root", str(case.src)], "overlaps"),
                           (["--result-file", str(case.directory / "result.json")], "isolated"),
                           (["--result-file", str(case.src / "result.json")], "isolated"),
                           (["--pretraining-holdout"], "pool alone"),
                           (["--timeout-seconds", "3601"], "timeout")):
        with pytest.raises(ValueError, match=message):
            run([*args, *extra])
    assert not case.root.exists()
