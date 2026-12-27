"""Read a stopped pretraining checkpoint without opening its corpus or history."""
from contextlib import contextmanager
import json
from pathlib import Path
import re

from core.file_hash import file_sha256
from me_backend.model_lock import model_write_lock
from me_backend.checkpoint_publication import verify_stages
from me_backend.web_bridge import validate_model_name
from .checkpoint import FORMAT, VERSION, read_checkpoint
from .config import IDENTITY_FIELDS, TrainConfig
from .pretraining_publication import PENDING


def validate_origin(origin, vae_sha256):
    if (not isinstance(origin, dict) or origin.get("kind") != "tae-pretraining"
            or not isinstance(origin.get("checkpoint_sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", origin["checkpoint_sha256"])
            or type(origin.get("iteration")) is not int or origin["iteration"] < 0
            or not isinstance(vae_sha256, str) or not vae_sha256 or origin.get("vae_sha256") != vae_sha256):
        raise ValueError("Invalid TAE pretraining initialization record")
    validate_model_name(origin.get("model_name"))
    return dict(origin)


def _source_directory(path):
    directory = Path(path)
    if not directory.is_dir() or directory.is_symlink() or directory.is_junction():
        raise ValueError("Select an ordinary TAE model directory")
    return directory.resolve()


def check_destination(args):
    """Check nesting before acquiring the child lock, which creates its parent."""
    source = getattr(args, "initialize_from", None)
    if source is None:
        if getattr(args, "initialize_sha256", None) is not None:
            raise ValueError("--initialize-sha256 requires --initialize-from")
        return
    if any(getattr(args, flag, False) for flag in ("resume", "pretraining", "reset_data_state", "debug_samples")):
        raise ValueError("TAE initialization requires a new identity model without resume, pretraining, reset or debug")
    if not source or not getattr(args, "name", None):
        raise ValueError("TAE initialization requires --initialize-from and an explicit new --name")
    name = validate_model_name(args.name)
    parent, child = _source_directory(source), Path(args.model)
    target = child.resolve()
    if (target.name != name or name.casefold() == parent.name.casefold()
            or target.is_relative_to(parent) or parent.is_relative_to(target)):
        raise ValueError("Choose a distinct TAE model name and separate matching directory")
    if child.exists() or child.is_symlink() or child.is_junction():
        raise FileExistsError("TAE initialization requires a new model directory")


def _identity(path):
    if not path.is_file() or path.is_symlink() or path.is_junction():
        raise ValueError(f"Expected an ordinary TAE source file: {path.name}")
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


@contextmanager
def pretraining_source(directory, expected_sha256=None):
    """Keep the parent locked until all mapped tensors have been copied."""
    directory = _source_directory(directory)
    if expected_sha256 is not None and not re.fullmatch("[a-fA-F0-9]{64}", expected_sha256):
        raise ValueError("Invalid --initialize-sha256")
    with model_write_lock(directory):
        if any(path.exists() or path.is_symlink() or path.is_junction()
               for path in (directory / "me.pt", directory / PENDING)):
            raise ValueError("Cannot initialize TAE from ME or a pending pretraining publication")
        checkpoint, metadata_file = directory / "tae.pt", directory / "metadata.json"
        identity = _identity(checkpoint), _identity(metadata_file)
        metadata = json.loads(metadata_file.read_text(encoding="utf-8-sig"))
        if (not isinstance(metadata, dict) or metadata.get("format") != FORMAT
                or metadata.get("version") != VERSION or metadata.get("model_class") != "TAE"
                or metadata.get("modelClass", "TAE") != "TAE" or metadata.get("checkpoint") != "tae.pt"
                or metadata.get("name") != directory.name or metadata.get("training_mode") != "pretraining"
                or type(metadata.get("iteration")) is not int or "initialization" in metadata):
            raise ValueError("Select a saved TAE pretraining model with matching metadata")
        digest = file_sha256(checkpoint)
        if expected_sha256 is not None and expected_sha256.lower() != digest:
            raise ValueError("TAE parent SHA256 changed after preflight")
        payload = read_checkpoint(checkpoint, mmap=True)
        for key in ("training_mode", "iteration", "config", "vae_sha256", "vae_contract", "architecture"):
            if key not in payload or payload[key] != metadata.get(key):
                raise ValueError(f"TAE parent metadata and checkpoint differ: {key}")
        if "stage_history" in metadata or "stage_summary" in metadata:
            verify_stages(metadata, payload)
        for key in ("optimizer_updates", "stage_index", "stage_updates", "pretraining_data"):
            if key in metadata and metadata[key] != payload.get(key):
                raise ValueError(f"TAE parent metadata and checkpoint differ: {key}")
        config = TrainConfig.from_dict(payload["config"])
        origin = validate_origin(dict(kind="tae-pretraining", model_name=directory.name,
            iteration=payload["iteration"], checkpoint_sha256=digest, vae_sha256=payload["vae_sha256"]),
            payload["vae_sha256"])
        yield payload, config, origin
        if (identity != (_identity(checkpoint), _identity(metadata_file))
                or file_sha256(checkpoint) != digest):
            raise ValueError("TAE parent changed during initialization")
