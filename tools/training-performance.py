"""Compare fresh and reused synchronous ME/TAE loaders on temporary artificial faces.

No input or checkpoint paths. The compute probe is a CPU forward pass only.
"""
from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
import hashlib
import json
from pathlib import Path
import platform
import shutil
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "_internal" / "DeepFaceLab"))
sys.path.insert(0, str(ROOT / "tools" / "tests"))
from me_backend.config import MEConfig
from me_backend.data import AlignedDataset, PairDataLoader, require_distinct_facesets
from me_backend.network import MENetwork
from me_backend.profile import _batch_digest
from tae.config import TrainConfig
from tae.data import build_pair
from tae.model import LIAEModel
from test_tae_engine import TinyFrozenVAE
from tests.me_fixtures import make_aligned
from tests.test_me_data_features import pack_fixture


FORMATS = ("directory", "pak", "zip")
CONFIGS = {
    "ME": MEConfig(resolution=64, ae_dims=32, e_dims=16, d_dims=16, d_mask_dims=16,
                   batch_size=2, data_workers=0).effective(),
    "TAE": TrainConfig(resolution=256, face_type="f", inter_dims=8, hidden_dims=8,
                       batch_size=2, precision="fp32"),
}


def fixtures(root):
    inputs = {"directory": [make_aligned(root / "directory" / side, count=8, offset=offset, size=256)
                            for side, offset in (("src", 0), ("dst", 39))]}
    for kind in FORMATS[1:]:
        inputs[kind] = [pack_fixture(shutil.copytree(folder, root / kind / folder.name),
                                     kind, delete_images=False) for folder in inputs["directory"]]
    return inputs


@contextmanager
def loaders(family, paths, seed):
    src, dst = paths
    config = CONFIGS[family]
    if family == "TAE":
        with build_pair(src, dst, config, seed) as pair:
            yield pair
    else:
        with ExitStack() as stack:
            first = stack.enter_context(AlignedDataset(src, config, True, seed))
            second = stack.enter_context(AlignedDataset(dst, config, False, seed + 1))
            require_distinct_facesets(first, second)
            yield PairDataLoader(first, second)


def _network(family, seed):
    config = CONFIGS[family]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        network = (MENetwork(config) if family == "ME" else
                   LIAEModel(TinyFrozenVAE(), config.inter_dims, config.hidden_dims, config.resolution))
    return network.eval()


@torch.inference_mode()
def measure(family, pair, network):
    begin = perf_counter_ns()
    batch = pair.batch()
    loaded = perf_counter_ns()
    inputs = [torch.from_numpy(side[0]) for side in batch]
    if family == "TAE":
        inputs = [image[:, [2, 1, 0]] for image in inputs]
    ready = perf_counter_ns()
    output = network(*inputs, include_swap=True)
    end = perf_counter_ns()
    if family == "TAE":
        network.vae.encoded_inputs.clear()
    timing = pair.last_batch_timing
    times = dict(readMs=timing["lastReadSeconds"] * 1000,
                 preprocessMs=timing["lastPreprocessSeconds"] * 1000,
                 loadMs=(loaded - begin) / 1e6, tensorMs=(ready - loaded) / 1e6,
                 forwardMs=(end - ready) / 1e6, loadAndForwardMs=(end - begin) / 1e6)
    digest = hashlib.sha256()
    for key, result in sorted(output.items()):
        if not torch.isfinite(result).all():
            raise FloatingPointError(f"Nonfinite {family} output: {key}")
        digest.update(key.encode())
        digest.update(result.numpy().tobytes())
    return times, (_batch_digest(*batch), digest.hexdigest())


def _trial(family, paths, network, seed, repeats):
    begin = perf_counter_ns()
    with loaders(family, paths, seed) as pair:
        setup = (perf_counter_ns() - begin) / 1e6
        initial = pair.checkpoint_snapshot()
        cold, signature = measure(family, pair, network)
        state = initial.materialize()
        expected = pair.state_dict()
        warm = []
        for _ in range(repeats):
            # Replay identical samples and transforms, without re-opening the inventory.
            pair.load_state_dict(state)
            times, replay = measure(family, pair, network)
            if replay != signature or pair.state_dict() != expected:
                raise AssertionError("Batch, forward output or next sampler state changed on replay")
            warm.append(times)
    return dict(setupMs=setup, first=cold, replay=warm, batchSha256=signature[0], outputSha256=signature[1])


def _medians(records):
    return {key: median(row[key] for row in records) for key in records[0]}


def benchmark(trials=3, repeats=4, seed=17):
    if trials < 1 or repeats < 1 or seed < 0:
        raise ValueError("Use positive trial/replay counts and a nonnegative seed")
    rows = []
    with TemporaryDirectory(prefix="dfl-synthetic-loader-") as directory:
        formats = fixtures(Path(directory))
        for family in CONFIGS:
            network = _network(family, seed)
            for trial in range(trials):
                offset = trial % len(FORMATS)
                signatures = set()
                for kind in FORMATS[offset:] + FORMATS[:offset]:
                    row = _trial(family, formats[kind], network, seed + trial, repeats)
                    signatures.add((row["batchSha256"], row["outputSha256"]))
                    rows.append(dict(family=family, format=kind, seed=seed + trial, **row))
                if len(signatures) != 1:
                    raise AssertionError(f"{family} data or forward result changed across formats")
    summary = []
    for family in CONFIGS:
        for kind in FORMATS:
            selected = [row for row in rows if row["family"] == family and row["format"] == kind]
            summary.append(dict(family=family, format=kind, setupMs=median(row["setupMs"] for row in selected),
                                first=_medians([row["first"] for row in selected]),
                                replay=_medians([warm for row in selected for warm in row["replay"]])))
    return dict(schemaVersion=1, device="cpu", cudaPeakAllocatedMiB=None, cudaPeakReservedMiB=None,
                scope="Synthetic synchronous loader and CPU forward only. OS page cache is uncontrolled.",
                cache="New loader first pair versus same-loader sampler replay. No cache flush.",
                python=platform.python_version(), torch=str(torch.__version__), opencv=cv2.__version__,
                numpy=np.__version__, torchThreads=torch.get_num_threads(), opencvThreads=cv2.getNumThreads(),
                sampleCountPerSide=8, sourceResolution=256, trials=trials, replaysPerTrial=repeats, seed=seed,
                configs={family: config.to_dict() for family, config in CONFIGS.items()},
                taeCodec="TinyFrozenVAE", exactBatchAndForward=True, exactSamplerReplay=True,
                mediansMs=summary, observations=rows)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--replays", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Choose a new report filename")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    report = benchmark(args.trials, args.replays, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report["mediansMs"], allow_nan=False))


if __name__ == "__main__":
    main()
