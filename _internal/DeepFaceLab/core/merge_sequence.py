"""One frame identity, source timeline and merge receipt contract for CLI and WebUI."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


MANIFEST_NAME = 'frames.timeline.json'
AUDIT_NAME = 'merge.audit.json'
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}


def frame_key(path):
    """Numeric runs belong to the stem. Segment prefixes are part of the ID."""
    stem = path.stem if isinstance(path, Path) else Path(path).stem
    parts = re.split(r'([0-9]+)', stem.lower())
    return tuple(int(value) if index % 2 else value for index, value in enumerate(parts))


def check_order(paths):
    previous = None
    for path in paths:
        key = frame_key(path)
        if previous is not None and key <= previous:
            reason = 'Duplicate frame identifier' if key == previous else 'Frame order runs backwards'
            raise ValueError(f'{reason}: {Path(path).name}')
        previous = key


def _regular(path):
    # A single no-follow stat checks both properties for every frame on
    # each independent verification pass.
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError('Expected an ordinary file: ' + path.name)


def _sha(path):
    _regular(path)
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _frame_hashes(source, paths, masks, *, parallel):
    """Hash every file on each pass. Keep adjacent reads together even on cold storage."""
    digests = {}
    # At most two open frames and a small fixed queue, never one future per
    # frame of an entire film. Do not interleave three different directories.
    workers = ThreadPoolExecutor(max_workers=2) if parallel and len(source) >= 8 else nullcontext()
    with workers as pool:
        for sequence in (source, paths, masks):
            for start in range(0, len(sequence), 32):
                group = sequence[start:start + 32]
                values = pool.map(_sha, group) if pool else map(_sha, group)
                digests.update(zip(group, values, strict=True))
    return digests


def _document(path, kind):
    _regular(path)
    data = path.read_bytes()
    payload = json.loads(data)
    if (not isinstance(payload, dict) or type(payload.get('schemaVersion')) is not int
            or payload['schemaVersion'] != 1 or payload.get('kind') != kind
            or not isinstance(payload.get('frames'), list)
            or not all(isinstance(item, dict) for item in payload['frames'])):
        raise ValueError(f'Invalid {kind} document: {path.name}')
    return payload, hashlib.sha256(data).hexdigest()


def _check_directory(directory):
    if directory.is_symlink() or directory.is_junction():
        raise ValueError('Redirected frame directory: ' + directory.name)


def check_merge_directories(source, merged, masks):
    # A merger may clear its output directories. Check them before any writes.
    directories = [Path(directory) for directory in (source, merged, masks)]
    for directory in directories:
        _check_directory(directory)
    if len({directory.resolve() for directory in directories}) != 3:
        raise ValueError('Source, merged frames and masks require three distinct directories')


def frame_inventory(directory):
    directory = Path(directory)
    _check_directory(directory)
    try:
        entries = os.scandir(directory)
    except FileNotFoundError:
        return ()
    paths = []
    with entries:
        for entry in entries:
            if entry.name.startswith('.') or os.path.splitext(entry.name)[1].lower() not in IMAGE_EXTENSIONS:
                continue
            # Reject image-shaped links and directories instead of silently
            # omitting them. _sha still rechecks each file before reading it.
            if not entry.is_file(follow_symlinks=False):
                raise ValueError('Expected an ordinary file: ' + entry.name)
            paths.append(directory / entry.name)
    return tuple(sorted(paths, key=frame_key))


def read_timeline(marker, paths, *, require_all=False):
    """Check original indices and rational times, allowing gaps and variable rates."""
    payload, digest = _document(marker, 'extracted-frames')
    source = payload.get('source')
    if (not isinstance(source, dict) or not isinstance(source.get('sha256'), str)
            or not re.fullmatch(r'[0-9a-f]{64}', source['sha256'])):
        raise ValueError('Merge timeline must record its original source SHA256')
    by_stem = {}
    source_count = payload.get('sourceFrameCount')
    if source_count is not None and (type(source_count) is not int or source_count <= 0):
        raise ValueError('Invalid original source frame count')
    previous_time = previous_index = previous_segment = None
    for row in payload['frames']:
        name = row.get('file')
        if not isinstance(name, str) or Path(name).name != name or Path(name).suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError('Invalid frame name in timing manifest')
        stem = Path(name).stem.lower()
        if stem in by_stem:
            raise ValueError('Duplicate frame identifier in timing manifest: ' + name)
        by_stem[stem] = row
        pts, tb, index = row.get('pts'), row.get('timeBase'), row.get('sourceFrameIndex')
        duration, segment = row.get('durationPts'), row.get('segmentIndex', 0)
        if (type(pts) is not int or not isinstance(tb, list) or len(tb) != 2
                or any(type(x) is not int or x <= 0 for x in tb) or type(index) is not int or index < 0
                or (source_count is not None and index >= source_count)
                or type(segment) is not int or segment < 0
                or (duration is not None and (type(duration) is not int or duration <= 0))):
            raise ValueError('Original integer PTS, positive time base and source index required: ' + name)
        timestamp = Fraction(pts) * Fraction(*tb)
        if previous_time is not None and (timestamp <= previous_time or index <= previous_index or segment < previous_segment):
            raise ValueError('Source timestamps and frame indices must strictly increase: ' + name)
        previous_time, previous_index, previous_segment = timestamp, index, segment
    check_order(row['file'] for row in payload['frames'])
    if (require_all and len(paths) != len(by_stem)) or any(path.stem.lower() not in by_stem for path in paths):
        raise ValueError('Images do not match their source timing manifest; refusing guessed FPS')
    return payload, [by_stem[path.stem.lower()] for path in paths], digest


def bind_timeline(paths, *, require_all=False, hashes=None):
    paths = tuple(map(Path, paths))
    check_order(paths)
    marker = paths[0].parent / MANIFEST_NAME
    if not marker.exists() and not marker.is_symlink():
        return [None] * len(paths), {'status': 'missing-timeline', 'motionDisabled': True}
    payload, frames, digest = read_timeline(marker, paths, require_all=require_all)
    bound = []
    for path, frame in zip(paths, frames):
        if path.name != frame['file'] or (hashes[path] if hashes is not None else _sha(path)) != frame.get('imageSha256'):
            raise ValueError('Merge source frame differs from its timing manifest: ' + path.name)
        seconds = float(Fraction(frame['pts']) * Fraction(*frame['timeBase']))
        bound.append({**frame, 'seconds': seconds})
    return bound, {'status': 'bound', 'path': str(marker), 'sha256': digest,
                   'sourceSha256': payload['source']['sha256'], 'motionDisabled': False}


@dataclass(frozen=True)
class MergeSequence:
    source: tuple
    paths: tuple
    masks: tuple
    verification: dict
    hashes: dict
    source_video_sha256: str | None = None


def _check_pairing(source, paths, masks):
    if not source:
        raise ValueError('No original DST frames for merge verification')
    check_order(source)
    for label, sequence in (('merged', paths), ('merged_mask', masks)):
        check_order(sequence)
        if len(sequence) != len(source):
            raise ValueError(f'{label} frame count differs from DST: {len(sequence)} / {len(source)}')
        shadow = sequence[0].parent / MANIFEST_NAME
        if shadow.exists() or shadow.is_symlink():
            raise ValueError('A merge output must use the original DST timing manifest')
        for original, result in zip(source, sequence):
            if original.stem.lower() != result.stem.lower():
                raise ValueError(f'{label} frame identifier mismatch: {original.name} / {result.name}')


def _validate(source, paths, masks, audit_path, *, require_audit=False, reference=None, parallel_hash=False):
    _check_pairing(source, paths, masks)
    audit = audit_hash = None
    if audit_path.exists() or audit_path.is_symlink():
        audit, audit_hash = _document(audit_path, 'merge-quality-audit')
        if audit.get('status') != 'complete' or 'preview' in audit or len(audit['frames']) != len(source):
            raise ValueError('A complete full-sequence merge.audit.json is required')
    elif require_audit:
        raise ValueError('Missing merge.audit.json after formal merge')

    hashes = _frame_hashes(source, paths, masks, parallel=parallel_hash)
    timings, binding = bind_timeline(source, require_all=True, hashes=hashes)
    if reference and binding.get('sourceSha256') and _sha(Path(reference)) != binding['sourceSha256']:
        raise ValueError('Reference video differs from the frame manifest; refusing mismatched source audio')
    if audit:
        original = audit.get('timeline')
        if not isinstance(original, dict) or any(original.get(k) != binding.get(k) for k in ('status', 'sha256', 'sourceSha256')):
            raise ValueError('Merge receipt no longer matches the source timeline')
    digest = hashlib.sha256()
    digest.update(json.dumps([audit_hash, binding.get('sha256')]).encode())
    for index, (original, result, mask) in enumerate(zip(source, paths, masks)):
        if audit:
            row = audit['frames'][index]
            if (row.get('file') != original.name or result.name != original.stem + '.png'
                    or mask.name != result.name or row.get('timing') != timings[index]):
                raise ValueError('Merge receipt frame name, order or timing mismatch: ' + original.name)
            for path, field in ((original, 'sourceSha256'), (result, 'outputSha256'), (mask, 'outputMaskSha256')):
                if row.get(field) != hashes[path]:
                    raise ValueError(f'Merge receipt {field} mismatch: {path.name}')
        digest.update(json.dumps([(path.name, hashes[path]) for path in (original, result, mask)]).encode())
    verification = {'schemaVersion': 1, 'frameCount': len(source), 'sequenceSha256': digest.hexdigest(),
                    'auditSha256': audit_hash, 'timelineSha256': binding.get('sha256'),
                    'provenance': 'verified' if audit else 'unverified'}
    return MergeSequence(source, paths, masks, verification, hashes, binding.get('sourceSha256'))


def validate_merge_sequence(source_dir, *, merged_dir=None, mask_dir=None, require_audit=False, reference=None,
                            parallel_hash=False):
    source_dir = Path(source_dir)
    merged_dir = Path(merged_dir) if merged_dir else source_dir / 'merged'
    mask_dir = Path(mask_dir) if mask_dir else source_dir / 'merged_mask'
    check_merge_directories(source_dir, merged_dir, mask_dir)
    return _validate(frame_inventory(source_dir), frame_inventory(merged_dir), frame_inventory(mask_dir),
                     merged_dir / AUDIT_NAME, require_audit=require_audit, reference=reference,
                     parallel_hash=parallel_hash)


def validate_encode_inputs(images, merge_sequence=None):
    """Standalone image folders remain valid. Formal outputs always require both legs."""
    folder = images[0].parent
    if any(image.parent != folder for image in images):
        raise ValueError('An image sequence cannot mix frame directories')
    check_order(images)
    if merge_sequence is None and folder.name.lower() not in ('merged', 'merged_mask') and not (folder / AUDIT_NAME).exists():
        return None
    is_mask = folder.name.lower() == 'merged_mask'
    sequence = merge_sequence or validate_merge_sequence(folder.parent, merged_dir=None if is_mask else folder,
                                                          mask_dir=folder if is_mask else None)
    if tuple(images) != (sequence.masks if is_mask else sequence.paths):
        raise ValueError('Encoding a partial or reordered merge sequence is not allowed')
    return sequence


def review_sequence(source_dir, offset, limit, *, browse=False):
    source, paths, masks = (frame_inventory(directory) for directory in
                            (source_dir, source_dir / 'merged', source_dir / 'merged_mask'))
    try:
        audit = source_dir / 'merged' / AUDIT_NAME
        if any(marker.exists() or marker.is_symlink() for marker in (audit, source_dir / MANIFEST_NAME)):
            if browse:
                _check_pairing(source, paths, masks)
                verification = {'provenance': 'pending'}
            else:
                verification = _validate(source, paths, masks, audit).verification
        else:
            # Legacy browsing has no receipt or timeline to compare bytes to.
            # Still check the entire sequence. Encoding always uses _validate.
            _check_pairing(source, paths, masks)
            verification = {'schemaVersion': 1, 'frameCount': len(source), 'provenance': 'unverified',
                            'sequenceSha256': None, 'auditSha256': None, 'timelineSha256': None}
    except (ValueError, OSError) as error:
        verification = {'schemaVersion': 1, 'frameCount': len(source), 'provenance': 'invalid', 'error': str(error)}
    else:
        # Both successful paths checked all three sequences for unique IDs,
        # order and matching stems. Only incomplete sets need lookup tables.
        page = range(max(0, offset), min(len(source), offset + limit))
        items = [{'name': source[i].name, 'merged': paths[i].name, 'mask': masks[i].name,
                  'complete': True} for i in page]
        return {'total': len(source), 'offset': offset, 'limit': limit, 'items': items,
                'completeCount': len(source), 'missingMergedCount': 0, 'missingMaskCount': 0,
                'sequenceVerification': verification}

    # Keep incomplete projects reviewable. Never choose an arbitrary duplicate.
    def unique(sequence):
        names = {}
        for item in sequence:
            key = frame_key(item)
            names[key] = item if key not in names else None
        return names

    def matched(original, candidate):
        if original and candidate and candidate.stem.lower() == original.stem.lower():
            return candidate.name
        return None

    originals, results, mattes = map(unique, (source, paths, masks))
    complete = missing_results = missing_masks = 0
    items = []
    for i, item in enumerate(source):
        key = frame_key(item)
        result_name = matched(originals[key], results.get(key))
        mask_name = matched(originals[key], mattes.get(key))
        paired = bool(result_name and mask_name)
        complete += paired
        missing_results += not result_name
        missing_masks += not mask_name
        if offset <= i < offset + limit:
            items.append({'name': item.name, 'merged': result_name, 'mask': mask_name, 'complete': paired})
    return {'total': len(source), 'offset': offset, 'limit': limit, 'items': items, 'completeCount': complete,
            'missingMergedCount': missing_results, 'missingMaskCount': missing_masks, 'sequenceVerification': verification}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--browse', action='store_true')
    parser.add_argument('--review', type=int, nargs=2)
    parser.add_argument('--require-audit', action='store_true')
    args = parser.parse_args()
    try:
        if args.review:
            report = review_sequence(args.source_dir, *args.review, browse=args.browse)
        else:
            report = validate_merge_sequence(args.source_dir, require_audit=args.require_audit, reference=args.reference).verification
    except (ValueError, OSError) as exc:
        print(json.dumps({'error': str(exc)}))
        raise SystemExit(1)
    print(json.dumps(report))
