"""Audit a stopped ME or TAE journal. Read-only unless explicitly applying a reviewed plan."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '_internal' / 'DeepFaceLab'))
from me_backend.loss_history import HISTORY_FILE, inspect_history, reconcile_history
from me_backend.model_lock import model_write_lock, protect_pretrained_parent, require_save_complete
from me_backend.checkpoint_publication import read_metadata, verify_receipt, verify_stages
from core.file_hash import file_sha256


def audit(directory):
    require_save_complete(directory)
    from core.torch_runtime_switch import assert_runtime_available
    assert_runtime_available(ROOT)
    from core.torch_checkpoint import load_weights_checkpoint
    formats = {'me.pt': 'me-pytorch', 'tae.pt': 'tae-liae-pytorch'}
    checkpoints = [directory / name for name in formats if (directory / name).is_file()]
    if len(checkpoints) != 1:
        raise ValueError('Select one model directory containing either me.pt or tae.pt')
    checkpoint = checkpoints[0]
    before = checkpoint.stat()
    data = load_weights_checkpoint(checkpoint, mmap=True)
    if (not isinstance(data, dict) or data.get('format') != formats[checkpoint.name]
            or data.get('version') != 1):
        raise ValueError('Unsupported checkpoint family or version')
    iteration = data.get('iteration')
    metadata = directory / 'metadata.json'
    first = 1
    try:
        raw, info = read_metadata(metadata)
        if 'checkpointReceipt' in info or 'metadataSha256' in info:
            verify_receipt(raw, info, file_sha256(checkpoint))
        if 'stage_summary' in info:
            verify_stages(info, data)
        matches = (isinstance(info, dict) and type(info.get('iteration')) is int
                   and info['iteration'] == iteration and info.get('checkpoint') == checkpoint.name
                   and info.get('format') == formats[checkpoint.name])
        if matches:
            first = info.get('historyFirstIteration', 1)
    except (FileNotFoundError, ValueError, RecursionError):
        matches = False
    del data
    report = inspect_history(directory / HISTORY_FILE, iteration, first_iteration=first)
    after = checkpoint.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise RuntimeError('Checkpoint changed during audit; inspect a stopped model')
    require_save_complete(directory)
    return dict(asdict(report), checkpoint=checkpoint.name, metadata_matches=matches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True, help='Directory of a single stopped model')
    parser.add_argument('--apply-reviewed-sha256', help='Approve the exact journal digest after checking retained_lines')
    parser.add_argument('--saved-iteration', type=int, help='Checkpoint iteration confirmed during review')
    args = parser.parse_args()
    if (args.apply_reviewed_sha256 is None) != (args.saved_iteration is None):
        parser.error('Explicit recovery requires both the reviewed digest and the saved iteration')
    try:
        if args.apply_reviewed_sha256 is None:
            report = audit(args.model)
        else:
            if not args.model.is_dir():
                raise ValueError('Select an existing model directory')
            protect_pretrained_parent(args.model)
            with model_write_lock(args.model):
                report = audit(args.model)
                if (not report['metadata_matches'] or report['checkpoint_iteration'] != args.saved_iteration
                        or report['status'] not in ('review', 'tail')
                        or report['sha256'] != args.apply_reviewed_sha256):
                    raise ValueError('No matching reviewed history plan; no file replaced')
                archive = reconcile_history(args.model / HISTORY_FILE, args.saved_iteration,
                                            first_iteration=report['first_iteration'],
                                            approved_sha256=args.apply_reviewed_sha256)
                report = audit(args.model)
                report['original_history'] = archive.name
    except Exception as error:
        print(json.dumps({'status': 'error', 'message': str(error)}))
        return 1
    print(json.dumps(report, indent=2))
    return 0 if report['status'] == 'aligned' and report['metadata_matches'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
