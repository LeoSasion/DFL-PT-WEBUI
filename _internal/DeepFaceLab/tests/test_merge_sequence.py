"""Only synthetic frame bytes; actual FFmpeg round trips live in test_media_timeline."""
import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from core.media_timeline import encode_sequence, resolve_sequence_timeline
from core.merge_sequence import bind_timeline, frame_inventory, review_sequence, validate_merge_sequence


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_legacy_review_paging_checks_pairing_without_reading_pixels(outputs, monkeypatch):
    from core import merge_sequence
    reads = []
    monkeypatch.setattr(merge_sequence, '_sha', lambda path: reads.append(path) or digest(path))
    for offset in (0, 1):
        page = review_sequence(outputs, offset, 1)
        assert len(page['items']) == 1 and page['completeCount'] == 3
        assert page['sequenceVerification']['provenance'] == 'unverified'
        assert not page['sequenceVerification'].get('sequenceSha256')
    assert not reads
    sequence = validate_merge_sequence(outputs)
    assert len(reads) == 9 and sequence.verification['sequenceSha256']
    (outputs / 'merged_mask' / 's002_1.png').rename(outputs / 'merged_mask' / 's002_4.png')
    assert review_sequence(outputs, 0, 1)['sequenceVerification']['provenance'] == 'invalid'
    assert len(reads) == 9


def test_timeline_without_audit_still_checks_frames_beyond_current_page(outputs, timeline):
    (outputs / 's002_1.jpg').write_bytes(b'changed')
    verification = review_sequence(outputs, 0, 1)['sequenceVerification']
    assert verification['provenance'] == 'invalid' and 'timing manifest' in verification['error']


def test_bounded_hash_pass_rechecks_every_frame_and_mask_across_batches(tmp_path):
    folders = [tmp_path, tmp_path / 'merged', tmp_path / 'merged_mask']
    for folder in folders:
        folder.mkdir(exist_ok=True)
        for index in range(35):
            (folder / f'{index:05d}.png').write_bytes(f'{folder.name}-{index}'.encode())
    first = validate_merge_sequence(tmp_path, parallel_hash=True)
    assert len(first.hashes) == 105
    assert all(value == digest(path) for path, value in first.hashes.items())
    first.masks[-1].write_bytes(b'changed')
    second = validate_merge_sequence(tmp_path)
    assert first.verification != second.verification
    assert second.hashes[first.masks[-1]] == digest(first.masks[-1])


@pytest.fixture()
def outputs(tmp_path):
    root = tmp_path / 'data_dst'
    (root / 'merged').mkdir(parents=True)
    (root / 'merged_mask').mkdir()
    for stem in ('s001_10', 's002_1', 's001_2'):
        (root / (stem + '.jpg')).write_bytes(('source-' + stem).encode())
        (root / 'merged' / (stem + '.png')).write_bytes(('merge-' + stem).encode())
        (root / 'merged_mask' / (stem + '.png')).write_bytes(('mask-' + stem).encode())
    return root


@pytest.fixture()
def timeline(outputs):
    manifest = outputs / 'frames.timeline.json'
    rows = [{'file': path.name, 'imageSha256': digest(path), 'sourceFrameIndex': index, 'timeBase': [1, 1000],
             'pts': pts, 'durationPts': 40, 'segmentIndex': segment}
            for path, index, pts, segment in zip(frame_inventory(outputs), (0, 2, 8), (-5, 80, 275), (0, 0, 1))]
    manifest.write_text(json.dumps({'schemaVersion': 1, 'kind': 'extracted-frames', 'source': {'sha256': 'a' * 64},
                                    'frames': rows}))
    return manifest


@pytest.fixture()
def receipt(outputs, timeline):
    sequence = validate_merge_sequence(outputs)
    timings, binding = bind_timeline(sequence.source)
    rows = [{'file': path.name, 'sourceSha256': digest(path), 'timing': timing,
             'outputSha256': digest(result), 'outputMaskSha256': digest(mask)}
            for path, timing, result, mask in zip(sequence.source, timings, sequence.paths, sequence.masks)]
    audit = outputs / 'merged' / 'merge.audit.json'
    audit.write_text(json.dumps({'schemaVersion': 1, 'kind': 'merge-quality-audit', 'status': 'complete',
                                 'timeline': binding, 'frames': rows}))
    return audit


def test_legacy_review_maps_extensions_in_natural_order_and_marks_unknown_origin(outputs):
    report = review_sequence(outputs, 1, 2)
    assert report['completeCount'] == 3 and report['sequenceVerification']['provenance'] == 'unverified'
    assert report['items'][0] == {'name': 's001_10.jpg', 'merged': 's001_10.png', 'mask': 's001_10.png', 'complete': True}
    assert report['items'][1]['name'] == 's002_1.jpg'
    with pytest.raises(ValueError, match='Missing merge.audit'):
        validate_merge_sequence(outputs, require_audit=True)


def test_review_past_end_still_checks_full_inventory_and_rejects_image_directories(outputs):
    page = review_sequence(outputs, 30, 2)
    assert page['items'] == [] and page['completeCount'] == page['total'] == 3
    assert page['missingMergedCount'] == page['missingMaskCount'] == 0
    (outputs / 'merged_mask' / 's003_1.png').mkdir()
    with pytest.raises(ValueError, match='ordinary file'):
        review_sequence(outputs, 30, 2)


@pytest.mark.parametrize('slot', ['merged', 'merged_mask'])
def test_equal_counts_with_shifted_id_and_missing_or_extra_member_refuse_both_encoders(outputs, slot):
    other = 'merged_mask' if slot == 'merged' else 'merged'
    target = outputs / 'stable.mp4'
    target.write_bytes(b'previous')
    item = outputs / slot / 's001_2.png'
    moved = item.with_name('s001_3.png')
    item.rename(moved)
    for folder in (slot, other):
        with pytest.raises(ValueError, match='identifier mismatch'):
            encode_sequence(frame_inventory(outputs / folder), target, None, None, fps=25)
    review = review_sequence(outputs, 0, 3)
    assert review['sequenceVerification']['provenance'] == 'invalid'
    assert review['items'][0]['complete'] is False
    moved.unlink()
    with pytest.raises(ValueError, match='count differs'):
        validate_merge_sequence(outputs)
    assert target.read_bytes() == b'previous'


@pytest.mark.parametrize('slot', ['', 'merged', 'merged_mask'])
def test_multiple_extensions_or_zero_padding_cannot_collide(outputs, slot):
    (outputs / slot / 'S001_02.tiff').write_bytes(b'duplicate')
    with pytest.raises(ValueError, match='Duplicate frame'):
        validate_merge_sequence(outputs)
    assert review_sequence(outputs, 0, 3)['items'][0]['complete'] is False


def test_encode_rejects_reordering_subset_and_mask_local_timeline_override(outputs, receipt):
    sequence = validate_merge_sequence(outputs)
    assert sequence.verification['provenance'] == 'verified'
    assert sequence.verification['auditSha256'] == digest(receipt)
    assert sequence.verification['timelineSha256'] == digest(outputs / 'frames.timeline.json')
    for images in (sequence.paths[::-1], sequence.paths[1:], sequence.masks[:-1]):
        with pytest.raises(ValueError, match='backwards|partial'):
            encode_sequence(images, outputs / 'out.mp4', None, None, fps=25)
    (outputs / 'merged_mask' / 'frames.timeline.json').write_bytes(b'{}')
    with pytest.raises(ValueError, match='original DST'):
        encode_sequence(sequence.masks, outputs / 'out.mp4', None, None, fps=25)


@pytest.mark.parametrize('field,value', [('pts', -5), ('timeBase', [True, 1000]), ('durationPts', -1),
                                         ('sourceFrameIndex', 0), ('file', 's001_2.png'), ('segmentIndex', -1)])
def test_invalid_original_timing_stops_merge_and_export(outputs, timeline, field, value):
    payload = json.loads(timeline.read_text())
    payload['frames'][1][field] = value
    timeline.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        bind_timeline(frame_inventory(outputs))
    with pytest.raises(ValueError):
        resolve_sequence_timeline(frame_inventory(outputs / 'merged'), None, None)


@pytest.mark.parametrize('slot,field', [('', 'timing manifest'), ('merged', 'outputSha256'),
                                        ('merged_mask', 'outputMaskSha256')])
def test_mutating_any_image_invalidates_review_and_encode(outputs, receipt, slot, field):
    frame_inventory(outputs / slot)[0].write_bytes(b'changed pixels')
    assert field in review_sequence(outputs, 0, 1)['sequenceVerification']['error']
    with pytest.raises(ValueError, match=field):
        encode_sequence(frame_inventory(outputs / 'merged'), outputs / 'out.mp4', None, None)


@pytest.mark.parametrize('damage', ['order', 'timing', 'status', 'malformed', 'preview', 'timeline', 'source'])
def test_corrupt_audit_never_falls_back_to_legacy(outputs, receipt, damage):
    audit = json.loads(receipt.read_text())
    if damage == 'order':
        audit['frames'].reverse()
    elif damage == 'timing':
        audit['frames'][0]['timing']['pts'] += 1
    elif damage == 'status':
        audit['status'] = 'prepared'
    elif damage == 'preview':
        audit['preview'] = {}
    elif damage == 'timeline':
        (outputs / 'frames.timeline.json').unlink()
    elif damage == 'source':
        audit['frames'][0]['sourceSha256'] = 'f' * 64
    receipt.write_text('{' if damage == 'malformed' else json.dumps(audit))
    with pytest.raises(ValueError):
        validate_merge_sequence(outputs)
    assert review_sequence(outputs, 0, 1)['sequenceVerification']['provenance'] == 'invalid'


def test_formal_merge_refuses_alias_and_duplicate_before_loading_a_model(outputs):
    from mainscripts import Merger
    original = frame_inventory(outputs)[0]
    args = dict(model_class_name='ME', saved_models_path=outputs / 'missing', input_path=outputs,
                aligned_path=outputs / 'aligned', output_mask_path=outputs / 'merged_mask', cpu_only=True)
    with pytest.raises(ValueError, match='distinct directories'):
        Merger.main(**args, output_path=outputs)
    original.with_suffix('.png').write_bytes(b'duplicate')
    with pytest.raises(ValueError, match='Duplicate frame'):
        Merger.main(**args, output_path=outputs / 'merged')
    assert original.is_file() and len(frame_inventory(outputs / 'merged')) == 3
    assert not (outputs / 'merged' / 'merge.audit.json').exists()


@pytest.mark.parametrize('output', ['output_path', 'output_mask_path'])
@pytest.mark.parametrize('unsafe', ['model', 'model/sample', 'model/sample/nested', 'faces', 'faces/nested',
                                    'other-me', 'other-tae/nested', 'xseg', '.'])
def test_merge_rejects_output_overlap_before_any_write(tmp_path, output, unsafe, monkeypatch):
    from mainscripts import Merger
    for folder in ('model/sample', 'faces', 'frames'):
        directory = tmp_path / folder
        directory.mkdir(parents=True)
        (directory / '1.png').write_bytes(b'original')
    for family in ('me', 'tae'):
        other = tmp_path / ('other-' + family)
        other.mkdir()
        (other / (family + '.pt')).write_bytes(b'original')
    args = dict(model_class_name='TAE', saved_models_path=tmp_path / 'model', input_path=tmp_path / 'frames',
                xseg_models_path=tmp_path / 'xseg',
                aligned_path=tmp_path / 'faces', output_path=tmp_path / 'out', output_mask_path=tmp_path / 'mask')
    args[output] = tmp_path / unsafe
    monkeypatch.setitem(sys.modules, 'models', SimpleNamespace(import_model=lambda _: pytest.fail('loaded model')))
    before = set(tmp_path.rglob('*'))
    with pytest.raises(ValueError, match='overlap'):
        Merger.main(**args)
    assert set(tmp_path.rglob('*')) == before
    assert all(p.read_bytes() == b'original' for p in before if p.is_file())


@pytest.mark.parametrize('drop_mask', [False, True])
def test_formal_worker_publishes_only_a_complete_checked_receipt(tmp_path, monkeypatch, drop_mask):
    from mainscripts import Merger
    root = tmp_path / 'data_dst'
    (root / 'aligned').mkdir(parents=True)
    for number in ('10', '2'):
        (root / (number + '.JPG')).write_bytes(b'original')

    config = SimpleNamespace(type=Merger.MergerConfig.TYPE_MASKED, get_config=lambda: {'mode': 'overlay'})
    model = SimpleNamespace(get_MergerConfig=lambda: (None, (256, 256, 3), config), get_iter=lambda: 2,
                            get_strpath_storage_for_file=lambda name: pytest.fail('Guided merge requested a model session'),
                            finalize=lambda: None)

    class Worker:
        Frame = Merger.InteractiveMergerSubprocessor.Frame

        def __init__(self, **args):
            self.args = args

        def run(self):
            for frame in self.args['frames']:
                output = frame.frame_info.filepath.stem + '.png'
                (self.args['output_path'] / output).write_bytes(b'output')
                if not (drop_mask and output == '2.png'):
                    (self.args['output_mask_path'] / output).write_bytes(b'mask')

    monkeypatch.setitem(sys.modules, 'models', SimpleNamespace(import_model=lambda _: lambda **kwargs: model))
    monkeypatch.setattr(Merger, 'InteractiveMergerSubprocessor', Worker)
    monkeypatch.setattr(Merger, 'MPFunc', lambda *args: None)
    monkeypatch.setattr(Merger, 'MPClassFuncOnDemand', lambda *args, **kwargs: None)
    monkeypatch.setattr(Merger.nn, 'getCurrentDeviceConfig', lambda: SimpleNamespace(devices=[]))
    monkeypatch.setattr(Merger.samplelib.PackedFaceset, 'load', lambda path: None)
    monkeypatch.setenv('DFL_WEB_MERGE_CONFIG', '{"mode":"overlay","workers":1}')
    (tmp_path / 'model').mkdir()
    args = dict(model_class_name='TAE', saved_models_path=tmp_path / 'model', input_path=root, aligned_path=root / 'aligned',
                output_path=root / 'merged', output_mask_path=root / 'merged_mask', cpu_only=True)
    if drop_mask:
        with pytest.raises(ValueError, match='frame count'):
            Merger.main(**args)
    else:
        Merger.main(**args)
        assert validate_merge_sequence(root).verification['provenance'] == 'verified'
    audit = json.loads((root / 'merged' / 'merge.audit.json').read_text())
    assert audit['status'] == ('failed' if drop_mask else 'complete')
    assert [item['file'] for item in audit['frames']] == ['2.JPG', '10.JPG']
