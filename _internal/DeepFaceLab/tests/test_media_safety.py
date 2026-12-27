"""Destructive prompts and rollback using generated, isolated media only."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

from core import media_safety
from core.faceset_transaction import recover_transaction, TransactionConflict
from core.imagelib import SegIEPolys, SegIEPolyType
from core.interact import interact as io
from DFLIMG import DFLJPG
from facelib import LandmarkCandidates
from mainscripts import Extractor, XSegUtil
from samplelib import PackedFaceset
from samplelib.SampleLoader import FaceSamplesLoaderSubprocessor
from tests.me_fixtures import make_aligned


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.delenv('DFL_WEB_CONFIRM', raising=False)
    monkeypatch.delenv('DFL_SILENT_INPUT', raising=False)
    monkeypatch.setenv('DFL_DISABLE_TQDM', '1')
    monkeypatch.setattr(LandmarkCandidates, 'validate_landmark_assets', lambda *_: None)
    monkeypatch.setattr(io, 'input', lambda *_: pytest.fail('Unexpected prompt'))


@pytest.fixture
def face(tmp_path):
    path = make_aligned(tmp_path / 'aligned', count=2) / '001.jpg'
    image = DFLJPG.load(path)
    polygons = SegIEPolys()
    polygons.add_poly(SegIEPolyType.INCLUDE).set_points([[1, 1], [60, 1], [32, 64]])
    image.set_seg_ie_polys(polygons)
    image.save()
    assert DFLJPG.load(path).has_xseg_mask() and DFLJPG.load(path).has_seg_ie_polys()
    return path


def reply(monkeypatch, *answers):
    sequence = iter(answers)

    def read(question):
        assert question.startswith('[n] ') and question.endswith(' ( y/n ) : ')
        answer = next(sequence, None)
        if answer is None:
            pytest.fail('Repeated prompt')
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr(io, 'input', read)


def receipt(directory):
    # Unpack records new images independently of moving the verified package.
    path, = (p for p in directory.with_name(directory.name + '_history').glob('faceset-*/receipt.json')
             if json.loads(p.read_text(encoding='utf-8'))['entries'])
    assert json.loads(path.read_text(encoding='utf-8'))['state'] == 'committed'
    return path


def restore(directory):
    path = receipt(directory)
    assert recover_transaction(path, dry_run=True)['conflicts'] == []
    assert recover_transaction(path)['state'] == 'rolled_back'
    assert recover_transaction(path)['reused']


@pytest.mark.parametrize('action', [XSegUtil.remove_xseg, XSegUtil.remove_xseg_labels])
@pytest.mark.parametrize('answer', ['', 'n', 'N', 'Y ', 'yes', '1', 'y\ny', '?', True,
                                    EOFError(), KeyboardInterrupt(), OSError()])
def test_no_explicit_consent_never_touches_original(action, answer, face, monkeypatch, capsys):
    before = face.read_bytes()
    reply(monkeypatch, answer)
    assert action(face.parent) is False
    assert '[DFL_CANCELLED]' in capsys.readouterr().out
    assert face.read_bytes() == before
    assert not (face.parent.parent / 'aligned_history').exists()


@pytest.mark.parametrize('action', [XSegUtil.remove_xseg, XSegUtil.remove_xseg_labels])
def test_single_change_preserves_other_field_and_restores_exactly(action, face, monkeypatch):
    before = face.read_bytes()
    reply(monkeypatch, 'Y')
    action(face.parent)
    image = DFLJPG.load(face)
    assert image.has_seg_ie_polys() == (action is XSegUtil.remove_xseg)
    assert image.has_xseg_mask() == (action is XSegUtil.remove_xseg_labels)
    restore(face.parent)
    assert face.read_bytes() == before


def test_web_token_cannot_be_pretyped_or_reused(face, monkeypatch, capsys):
    monkeypatch.setenv('DFL_WEB_CONFIRM', '1')
    tokens = iter(['abcd1234', 'deadcafe', '1234beef'])
    monkeypatch.setattr(media_safety.secrets, 'token_hex', lambda _: next(tokens))
    reply(monkeypatch, 'y', 'y:deadcafe', 'y:deadcafe')
    assert XSegUtil.remove_xseg(face.parent) is False
    XSegUtil.remove_xseg(face.parent)
    assert XSegUtil.remove_xseg_labels(face.parent) is False
    output = capsys.readouterr().out
    assert len(re.findall(r'^\[DFL_CONFIRM:xseg_remove_\w+:[0-9a-f]{8}\]$', output, re.M)) == 3
    assert output.count('[DFL_CANCELLED]') == 2
    assert DFLJPG.load(face).has_seg_ie_polys() and not DFLJPG.load(face).has_xseg_mask()


def test_cli_cancel_no_false_success(face):
    result = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / 'main.py'),
                             'xseg', 'remove', '--input-dir', str(face.parent)],
                            input='n\ny\n', capture_output=True, encoding='utf-8', timeout=45,
                            env={**os.environ, 'PYTHONUTF8': '1'})
    assert result.returncode == 2, result.stderr
    assert '[DFL_CANCELLED]' in result.stdout and '完成。' not in result.stdout
    assert DFLJPG.load(face).has_xseg_mask()


def test_xseg_metadata_tools_do_not_load_neural_runtime():
    root = Path(__file__).resolve().parents[1]
    subprocess.run([
        sys.executable, '-I', '-B', '-c',
        "import sys; sys.path.insert(0, sys.argv[1]); from mainscripts import XSegUtil; "
        "assert not {'torch', 'core.leras.nn', 'facelib.XSegNet'}.intersection(sys.modules)",
        str(root),
    ], check=True, timeout=30)


@pytest.mark.parametrize('silent', ['1', 'true', 'unknown'])
def test_silent_has_no_destructive_fallback(face, monkeypatch, silent):
    monkeypatch.setenv('DFL_SILENT_INPUT', silent)
    before = face.read_bytes()
    assert XSegUtil.remove_xseg(face.parent) is False
    XSegUtil.fetch_xseg(face.parent)
    assert face.read_bytes() == before


def test_conflicting_newer_data_blocks_recovery(face, monkeypatch):
    reply(monkeypatch, 'y')
    XSegUtil.remove_xseg_labels(face.parent)
    face.write_bytes(b'newer')
    path = receipt(face.parent)
    assert recover_transaction(path, dry_run=True)['conflicts']
    with pytest.raises(TransactionConflict):
        recover_transaction(path)
    assert face.read_bytes() == b'newer'


@pytest.mark.parametrize('answer', ['n', '', 'unknown', EOFError(), 'y'])
def test_fetch_deletes_only_approved_copies(face, monkeypatch, answer, capsys):
    before = face.read_bytes()
    reply(monkeypatch, answer)
    XSegUtil.fetch_xseg(face.parent)
    assert (face.parent.parent / 'aligned_xseg' / face.name).read_bytes() == before
    assert '[DFL_CANCELLED]' not in capsys.readouterr().out
    assert (face.parent / '000.jpg').exists()
    if answer == 'y':
        assert not face.exists()
        restore(face.parent)
    assert face.read_bytes() == before


def test_fetched_labels_and_originals_share_one_recovery_group(face, monkeypatch):
    reply(monkeypatch, 'y')
    XSegUtil.fetch_xseg(face.parent)
    group_ids = []
    for relative in ['aligned_xseg_history', 'aligned_history']:
        record, = (face.parent.parent / relative).glob('faceset-*/receipt.json')
        group_ids.append(json.loads(record.read_text(encoding='utf8'))['group_id'])
    assert re.fullmatch('[0-9a-f]{32}', group_ids[0]) and group_ids[0] == group_ids[1]


def test_fetch_existing_copy_requires_own_consent(face, monkeypatch):
    copy = face.parent.parent / 'aligned_xseg' / face.name
    copy.parent.mkdir()
    copy.write_bytes(b'previous')
    reply(monkeypatch, 'n')
    assert XSegUtil.fetch_xseg(face.parent) is False
    assert copy.read_bytes() == b'previous' and face.exists()
    reply(monkeypatch, 'y', '')
    XSegUtil.fetch_xseg(face.parent)
    assert copy.read_bytes() == face.read_bytes()
    restore(copy.parent)
    assert copy.read_bytes() == b'previous'


@pytest.fixture
def pack_files(monkeypatch):
    # Run the actual DFL reader. A small pack should not spawn extra interpreters
    # before the terminal can offer to keep the originals.
    monkeypatch.setattr(FaceSamplesLoaderSubprocessor, 'run',
                        lambda self: pytest.fail('Unexpected worker pool for a small pack'))


@pytest.mark.parametrize('extension', ['pak', 'zip'])
def test_pack_refuses_incomplete_batch_before_publish(pack_files, face, extension):
    bad = face.with_name('broken.jpg')
    bad.write_bytes(b'broken')
    originals = {p: p.read_bytes() for p in face.parent.iterdir()}
    with pytest.raises(ValueError, match='readable DFL images'):
        PackedFaceset.pack(face.parent, ext=extension)
    assert {p: p.read_bytes() for p in face.parent.iterdir()} == originals


@pytest.mark.parametrize('extension', ['pak', 'zip'])
@pytest.mark.parametrize('answer', ['n', '', 'invalid', EOFError(), 'y'])
def test_packed_originals_recoverable_only_deleted_after_yes(pack_files, face, monkeypatch, extension, answer):
    before = {path: path.read_bytes() for path in face.parent.glob('*.jpg')}
    reply(monkeypatch, answer)
    archive = PackedFaceset.pack(face.parent, ext=extension)
    assert archive.is_file()
    packed = PackedFaceset.load(face.parent)
    assert [sample.filename for sample in packed] == sorted(path.name for path in before)
    assert {sample.filename: sample.read_raw_file() for sample in packed} == {
        path.name: content for path, content in before.items()}
    assert packed[1].seg_ie_polys.has_polys() and packed[1].xseg_mask_compressed is not None
    if answer == 'y':
        assert not face.exists()
        restore(face.parent)
    assert all(path.read_bytes() == data for path, data in before.items())


def test_pack_overwrite_and_delete_independent(pack_files, face, monkeypatch):
    archive = face.parent / 'faceset.pak'
    archive.write_bytes(b'old archive')
    reply(monkeypatch, '')
    assert PackedFaceset.pack(face.parent) is False
    assert archive.read_bytes() == b'old archive'
    reply(monkeypatch, 'y', 'n')
    PackedFaceset.pack(face.parent)
    assert face.exists() and archive.read_bytes() != b'old archive'
    restore(face.parent)
    assert archive.read_bytes() == b'old archive'


@pytest.fixture
def packed_only(pack_files, face, tmp_path):
    def create(extension='pak'):
        archive = PackedFaceset.pack(face.parent, ext=extension, delete_original=False)
        folder = tmp_path / '解包 测试'
        folder.mkdir(exist_ok=True)
        return archive.rename(folder / archive.name)
    return create


@pytest.mark.parametrize('answer', ['n', '', 'yes', EOFError(), KeyboardInterrupt()])
def test_unpack_cancel_never_extracts(packed_only, monkeypatch, answer, capsys):
    archive = packed_only()
    before = archive.read_bytes()
    reply(monkeypatch, answer)
    assert PackedFaceset.unpack(archive.parent) is False
    output = capsys.readouterr().out
    assert '[DFL_CONFIRM:unpack_archive:' in output and '[DFL_CANCELLED]' in output
    assert list(archive.parent.iterdir()) == [archive] and archive.read_bytes() == before


def test_unpack_cli_eof_reports_cancellation(packed_only):
    archive = packed_only()
    before = archive.read_bytes()
    result = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / 'main.py'),
                             'util', '--unpack-faceset', '--input-dir', str(archive.parent)],
                            input='', capture_output=True, encoding='utf-8', timeout=45,
                            env={**os.environ, 'PYTHONUTF8': '1'})
    assert result.returncode == 2, result.stderr
    assert '[DFL_CANCELLED]' in result.stdout and '完成。' not in result.stdout
    assert list(archive.parent.iterdir()) == [archive] and archive.read_bytes() == before


def test_unpack_refuses_ambiguous_archive(packed_only):
    archives = [packed_only(ext) for ext in ('pak', 'zip')]
    before = media_safety.snapshot(archives)
    with pytest.raises(ValueError, match='PAK 和 ZIP'):
        PackedFaceset.unpack(archives[0].parent)
    assert media_safety.snapshot(archives) == before


@pytest.mark.parametrize('extension', ['pak', 'zip'])
def test_unpack_archives_only_after_verified_publication(packed_only, face, monkeypatch, extension):
    archive = packed_only(extension)
    before = archive.read_bytes()
    folder = archive.parent
    existing = folder / face.name
    existing.write_bytes(face.read_bytes())
    previous_temp = folder / '000.jpg.unpack.tmp'
    previous_temp.write_bytes(b'keep')
    reply(monkeypatch, 'y')
    assert PackedFaceset.unpack(folder) is True
    assert not PackedFaceset.path_contains(folder)
    assert previous_temp.read_bytes() == b'keep'
    for image in face.parent.glob('*.jpg'):
        assert (folder / image.name).read_bytes() == image.read_bytes()
    restore(folder)
    assert archive.read_bytes() == before


def test_unpack_conflict_keeps_archive_and_existing_images(packed_only, face, monkeypatch):
    archive = packed_only()
    before = archive.read_bytes()
    existing = archive.parent / face.name
    existing.write_bytes(b'newer')
    reply(monkeypatch, 'y')
    with pytest.raises(FileExistsError):
        PackedFaceset.unpack(archive.parent)
    assert existing.read_bytes() == b'newer' and archive.read_bytes() == before
    assert not (archive.parent / '000.jpg').exists()


def test_unpack_changed_archive_is_never_removed(packed_only, monkeypatch):
    archive = packed_only('zip')

    def change(_):
        archive.write_bytes(archive.read_bytes() + b'changed')
        return 'y'

    monkeypatch.setattr(io, 'input', change)
    with pytest.raises(ValueError, match='人脸包已改变'):
        PackedFaceset.unpack(archive.parent)
    assert archive.read_bytes().endswith(b'changed')
    assert list(archive.parent.iterdir()) == [archive]


def test_unpack_publish_race_preserves_newer_image_and_archive(packed_only, monkeypatch):
    archive = packed_only()
    before = archive.read_bytes()
    publish = media_safety.publish

    def race(folder, operation, originals, outputs, **kwargs):
        (folder / '000.jpg').write_bytes(b'newer')
        return publish(folder, operation, originals, outputs, **kwargs)

    monkeypatch.setattr(media_safety, 'publish', race)
    reply(monkeypatch, 'y')
    with pytest.raises(FileExistsError):
        PackedFaceset.unpack(archive.parent)
    assert (archive.parent / '000.jpg').read_bytes() == b'newer'
    assert archive.read_bytes() == before


def test_unpack_interrupted_publication_can_resume_with_new_consent(packed_only, face, monkeypatch):
    archive = packed_only()
    before = archive.read_bytes()
    link = os.link

    def interrupted(source, target):
        link(source, target)
        raise KeyboardInterrupt()

    reply(monkeypatch, 'y', 'n', 'y')
    with monkeypatch.context() as patch:
        patch.setattr(os, 'link', interrupted)
        with pytest.raises(KeyboardInterrupt):
            PackedFaceset.unpack(archive.parent)
    assert PackedFaceset.unpack(archive.parent) is False
    assert not list(archive.parent.glob('*.jpg')) and archive.read_bytes() == before
    assert PackedFaceset.unpack(archive.parent) is True
    for image in face.parent.glob('*.jpg'):
        assert (archive.parent / image.name).read_bytes() == image.read_bytes()
    restore(archive.parent)
    assert archive.read_bytes() == before


def extract(directory, debug=False):
    return Extractor.main(input_path=directory.parent, output_path=directory, detector='s3fd',
                          cpu_only=True, face_type='whole_face', max_faces_from_image=1,
                          image_size=512, jpeg_quality=100, output_debug=debug)


@pytest.mark.parametrize('count', [1, 128, 129])
@pytest.mark.parametrize('answer', ['n', '', 'invalid', EOFError()])
def test_reextract_decline_keeps_all_images(tmp_path, monkeypatch, count, answer):
    directory = tmp_path / 'aligned'
    directory.mkdir()
    for i in range(count):
        (directory / f'{i:03d}_0.jpg').write_bytes(b'original')
    monkeypatch.setattr(io, 'input_bool', lambda *a, **kw: False)
    reply(monkeypatch, answer)
    assert extract(directory) is False
    assert [p.read_bytes() for p in directory.iterdir()] == [b'original'] * count
    assert not (tmp_path / 'aligned_history').exists()


@pytest.mark.parametrize('outcome', ['empty', 'failed', 'success'])
def test_reextract_archives_old_results_and_debug_only_on_success(tmp_path, monkeypatch, outcome):
    aligned = tmp_path / 'aligned'
    debug = tmp_path / 'aligned_debug'
    for directory in (aligned, debug):
        directory.mkdir()
        (directory / 'old.jpg').write_bytes(b'old')
        (directory / 'kept.jpg').write_bytes(b'previous')

    def detect(frames, detector, size, quality, face_type, staged_debug, staged_aligned, *args):
        if outcome == 'empty':
            return
        for directory in (staged_debug, staged_aligned):
            (directory / 'kept.jpg').write_bytes(b'new')
        if outcome == 'failed':
            raise RuntimeError('detector failed')

    monkeypatch.setattr(Extractor, '_run_extraction', detect)
    reply(monkeypatch, 'y')
    if outcome == 'failed':
        with pytest.raises(RuntimeError):
            extract(aligned, debug=True)
    else:
        extract(aligned, debug=True)
    for directory in (aligned, debug):
        if outcome == 'success':
            assert (directory / 'kept.jpg').read_bytes() == b'new'
            assert not (directory / 'old.jpg').exists()
            restore(directory)
        assert (directory / 'kept.jpg').read_bytes() == b'previous'
        assert (directory / 'old.jpg').read_bytes() == b'old'


def test_pack_nested_person_order_and_restoration(pack_files, tmp_path, monkeypatch):
    root = tmp_path / 'aligned'
    people = [make_aligned(root / name, count=1) for name in ('one', 'two')]
    saved = {person: (person / '000.jpg').read_bytes() for person in people}
    monkeypatch.setattr(io, 'input_bool', lambda *args: True)
    reply(monkeypatch, 'y')
    PackedFaceset.pack(root)
    for person in people:
        assert not (person / '000.jpg').exists()
        restore(person)
        assert (person / '000.jpg').read_bytes() == saved[person]


@pytest.mark.parametrize('withdraw', [False, True])
def test_reextract_tracks_new_files_and_related_debug_receipt(tmp_path, withdraw):
    aligned, debug = tmp_path / 'aligned', tmp_path / 'aligned_debug'
    for folder in (aligned, debug):
        folder.mkdir()
        (folder / 'one.jpg').write_bytes(b'original')
    originals = [media_safety.snapshot([folder / 'one.jpg']) for folder in (aligned, debug)]
    with Extractor._extraction_outputs(aligned, debug, *originals, replace_all=True) as stages:
        for stage in stages:
            (stage / 'one.jpg').write_bytes(b'changed')
            (stage / 'two.jpg').write_bytes(b'new')
    groups = []
    for folder in (aligned, debug):
        path = receipt(folder)
        preview = recover_transaction(path, dry_run=True, withdraw_added=withdraw)
        assert preview['conflicts'] == [] and preview['withdraw_added'] is withdraw
        assert [item['target'] for item in preview['additions']] == ['two.jpg']
        groups.append(preview['group_id'])
        assert (folder / 'one.jpg').read_bytes() == b'changed'
        assert (folder / 'two.jpg').read_bytes() == b'new'
        recover_transaction(path, withdraw_added=withdraw)
        assert (folder / 'one.jpg').read_bytes() == b'original'
        assert (folder / 'two.jpg').exists() is not withdraw
    assert groups[0] == groups[1] and re.fullmatch('[0-9a-f]{32}', groups[0])


def test_debug_conflict_rolls_back_completed_aligned_publication(tmp_path):
    aligned, debug = tmp_path / 'aligned', tmp_path / 'aligned_debug'
    for folder in (aligned, debug):
        folder.mkdir()
        (folder / 'one.jpg').write_bytes(b'original')
    originals = [media_safety.snapshot([folder / 'one.jpg']) for folder in (aligned, debug)]
    with pytest.raises(TransactionConflict):
        with Extractor._extraction_outputs(aligned, debug, *originals, replace_all=True) as stages:
            for stage in stages:
                (stage / 'one.jpg').write_bytes(b'changed')
                (stage / 'two.jpg').write_bytes(b'new')
            (debug / 'one.jpg').write_bytes(b'external')
    assert {p.name: p.read_bytes() for p in aligned.iterdir()} == {'one.jpg': b'original'}
    assert {p.name: p.read_bytes() for p in debug.iterdir()} == {'one.jpg': b'external'}


def test_withdrawal_refuses_edit_even_when_size_unchanged(tmp_path):
    folder = tmp_path / 'aligned'
    folder.mkdir()
    original, added = folder / 'one.jpg', folder / 'two.jpg'
    original.write_bytes(b'old')
    staged = tmp_path / 'staged'
    staged.write_bytes(b'new')
    result = media_safety.publish(folder, 'extract_overwrite', media_safety.snapshot([original]),
                                  {original: staged, added: staged})
    path = result['receipt_path']
    added.write_bytes(b'XXX')
    assert recover_transaction(path, dry_run=True, withdraw_added=True)['conflicts']
    with pytest.raises(TransactionConflict, match='Added file changed'):
        recover_transaction(path, withdraw_added=True)
    assert original.read_bytes() == b'new'
    recover_transaction(path)
    assert original.read_bytes() == b'old' and added.read_bytes() == b'XXX'


def test_competing_creator_keeps_even_matching_bytes(tmp_path, monkeypatch):
    folder = tmp_path / 'aligned'
    folder.mkdir()
    staged = tmp_path / 'staged'
    staged.write_bytes(b'same')
    link = os.link
    def race(source, target):
        if target.name == 'two.jpg':
            target.write_bytes(b'same')
        link(source, target)
    monkeypatch.setattr(os, 'link', race)
    with pytest.raises(FileExistsError):
        media_safety.publish(folder, 'extract_overwrite', {}, {folder / name: staged for name in ('one.jpg', 'two.jpg')})
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == {'two.jpg': b'same'}


def test_recovery_summary_cli_validates_directory_and_explicit_withdrawal(tmp_path):
    folder = tmp_path / 'aligned'
    folder.mkdir()
    added = folder / 'two.jpg'
    staged = tmp_path / 'staged'
    staged.write_bytes(b'new')
    result = media_safety.publish(folder, 'extract_overwrite', {}, {added: staged})
    cmd = [sys.executable, '-B', str(Path(__file__).resolve().parents[1] / 'main.py'), 'util',
           '--recover-receipt', result['receipt_path'], '--withdraw-added', '--recovery-summary', '--input-dir']
    def invoke(directory, *args):
        return subprocess.run([*cmd, str(directory), *args], capture_output=True, cwd=tmp_path,
                              timeout=20, env={**os.environ, 'PYTHONUTF8': '1'})
    assert invoke(tmp_path).returncode != 0
    preview = invoke(folder, '--dry-run')
    assert preview.returncode == 0, preview.stderr
    summary = json.loads(preview.stdout)
    assert summary['dry_run'] and summary['added_count'] == 1 and summary['original_count'] == 0
    assert summary['withdraw_added'] and summary['conflicts'] == []
    assert added.read_bytes() == b'new'
    actual = invoke(folder)
    assert actual.returncode == 0, actual.stderr
    assert json.loads(actual.stdout)['state'] == 'rolled_back' and not added.exists()
    assert (Path(result['archive_path']) / 'withdrawn' / '000000.bin').read_bytes() == b'new'


def test_hard_exit_between_link_and_unlink_is_recoverable(tmp_path):
    folder = tmp_path / 'aligned'
    folder.mkdir()
    staged = tmp_path / 'staged'
    staged.write_bytes(b'new')
    code = """import os,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from core import faceset_transaction as tx
real = os.link
def crash(source,target):
    real(source,target)
    os._exit(72)
os.link = crash
tx.execute_plan(sys.argv[2], [], operation='extract_overwrite', additions={'two.jpg':Path(sys.argv[3])})
"""
    outcome = subprocess.run([sys.executable, '-B', '-c', code, str(Path(__file__).resolve().parents[1]),
                              str(folder), str(staged)], cwd=tmp_path, timeout=10)
    assert outcome.returncode == 72
    path, = (tmp_path / 'aligned_history').glob('faceset-*/receipt.json')
    assert recover_transaction(path, dry_run=True)['withdraw_added']
    assert (folder / 'two.jpg').read_bytes() == b'new'
    assert recover_transaction(path)['state'] == 'rolled_back'
    assert not list(folder.iterdir()) and staged.read_bytes() == b'new'


def test_crash_after_recovery_receipt_releases_only_own_stale_lock(tmp_path):
    folder = tmp_path / 'aligned'
    folder.mkdir()
    original = folder / 'old.jpg'
    original.write_bytes(b'old')
    path = media_safety.publish(folder, 'extract_overwrite', media_safety.snapshot([original]),
                                {}, remove_missing=True)['receipt_path']
    code = """import os,sys
sys.path.insert(0,sys.argv[1])
from core import faceset_transaction as tx
real = tx._journal
def crash(path,receipt):
    real(path,receipt)
    if receipt['state'] == 'rolled_back':
        print('ready',flush=True)
        sys.stdin.readline()
        os._exit(73)
tx._journal = crash
tx.recover_transaction(sys.argv[2])
"""
    process = subprocess.Popen([sys.executable, '-B', '-c', code, str(Path(__file__).resolve().parents[1]), path],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=tmp_path)
    lock = folder / '.faceset-transaction.lock'
    try:
        assert process.stdout.readline().strip() == 'ready'
        with pytest.raises(TransactionConflict, match='may still be running'):
            recover_transaction(path)
        assert lock.exists()
    finally:
        process.communicate('exit\n', timeout=10)
    assert process.returncode == 73 and original.read_bytes() == b'old'
    assert recover_transaction(path, dry_run=True)['lock_pending'] and lock.exists()
    assert recover_transaction(path)['reused'] and not lock.exists()
    lock.write_text('another-batch')
    assert recover_transaction(path)['reused'] and lock.read_text() == 'another-batch'


def test_changed_original_while_awaiting_answer_is_preserved(face, monkeypatch):
    def edit(_):
        face.write_bytes(b'edited after copy')
        return 'y'
    monkeypatch.setattr(io, 'input', edit)
    with pytest.raises(TransactionConflict):
        XSegUtil.fetch_xseg(face.parent)
    assert face.read_bytes() == b'edited after copy'


def test_failed_archive_writes_leave_originals_untouched(face, monkeypatch):
    from core import faceset_transaction
    before = face.read_bytes()
    reply(monkeypatch, 'y')

    def fail(*_):
        raise OSError('disk full')
    monkeypatch.setattr(faceset_transaction.shutil, 'copyfile', fail)
    with pytest.raises(OSError, match='disk full'):
        XSegUtil.remove_xseg_labels(face.parent)
    assert face.read_bytes() == before


def test_debug_only_overwrite_asks_before_running(tmp_path, monkeypatch):
    debug = tmp_path / 'aligned_debug'
    debug.mkdir()
    previous = debug / 'old.jpg'
    previous.write_bytes(b'keep')
    reply(monkeypatch, '')
    assert extract(tmp_path / 'aligned', debug=True) is False
    assert previous.read_bytes() == b'keep'


def test_resume_does_not_authorize_overwrite(tmp_path, monkeypatch):
    directory = tmp_path / 'aligned'
    directory.mkdir()
    (tmp_path / '001.jpg').write_bytes(b'input')
    for i in range(129):
        (directory / f'{i:03d}_0.jpg').write_bytes(b'original')
    monkeypatch.setattr(io, 'input_bool', lambda *a, **kw: True)
    reply(monkeypatch, 'n')
    assert extract(directory) is False
    assert [p.read_bytes() for p in directory.iterdir()] == [b'original'] * 129


def test_short_temp_alias_and_reparse_guard(face, monkeypatch):
    if os.name == 'nt':
        import ctypes
        short = ctypes.create_unicode_buffer(32768)
        assert ctypes.windll.kernel32.GetShortPathNameW(str(face.parent), short, len(short))
        folder = Path(short.value)
    else:
        folder = face.parent
    assert media_safety.ordinary_directory(folder) == face.parent.resolve()
    reply(monkeypatch, 'n')
    assert XSegUtil.remove_xseg(folder) is False
    linked = face.parent.parent / 'linked'
    if os.name == 'nt':
        import _winapi
        _winapi.CreateJunction(str(face.parent), str(linked))
    else:
        linked.symlink_to(face.parent, target_is_directory=True)
    with pytest.raises(TransactionConflict):
        XSegUtil.remove_xseg(linked)
    assert DFLJPG.load(face).has_xseg_mask()


@pytest.mark.parametrize("legacy", [False, True])
def test_recovery_hard_exit_keeps_scope_and_checks_first_withdrawal(tmp_path, legacy):
    folder = tmp_path / 'aligned'
    folder.mkdir()
    old = folder / 'old.jpg'
    old.write_bytes(b'old')
    stage = tmp_path / 'staged'
    stage.write_bytes(b'new')
    result = media_safety.publish(folder, 'extract_overwrite', media_safety.snapshot([old]),
                                  {old: stage, folder/'one.jpg': stage, folder/'two.jpg': stage})
    path = Path(result['receipt_path'])
    code = """import os,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from core import faceset_transaction as tx
original = Path.unlink
def crash(self, *a, **kw):
    original(self, *a, **kw)
    if self.name == 'one.jpg':
        os._exit(73)
Path.unlink = crash
tx.recover_transaction(sys.argv[2], withdraw_added=True)
"""
    proc = subprocess.run([sys.executable, '-B', '-c', code, str(Path(__file__).resolve().parents[1]), str(path)],
                          cwd=tmp_path, timeout=10)
    assert proc.returncode == 73
    record = json.loads(path.read_bytes())
    assert record['state'] == 'recovering' and record['withdraw_added'] is True
    if legacy:
        record['state'] = 'committed'
        path.write_text(json.dumps(record), encoding='utf-8')
    preview = recover_transaction(path, dry_run=True)
    assert preview['scope_locked'] and preview['withdraw_added'] and preview['conflicts'] == []
    first = path.parent / 'withdrawn' / '000000.bin'
    assert first.read_bytes() == b'new' and (folder / 'two.jpg').read_bytes() == b'new'
    first.write_bytes(b'bad')
    with pytest.raises(TransactionConflict, match='Withdrawn copy differs'):
        recover_transaction(path)
    first.unlink()
    assert recover_transaction(path, dry_run=True)['conflicts']
    first.write_bytes(b'new')
    restored = recover_transaction(path)
    assert restored['state'] == 'rolled_back' and restored['withdraw_added']
    assert [item['withdrawn'] for item in restored['additions']] == ['withdrawn/000000.bin','withdrawn/000001.bin']
    assert all((path.parent / item['withdrawn']).read_bytes() == b'new' for item in restored['additions'])
    assert list(folder.iterdir()) == [old] and old.read_bytes() == b'old'
    assert recover_transaction(path)['reused']


def test_no_exclusive_publish_stops_before_removing_originals(tmp_path, monkeypatch):
    folder = tmp_path / 'aligned'
    folder.mkdir()
    original = folder / 'a.jpg'
    original.write_bytes(b'original')
    stage = tmp_path / 'staged'
    stage.write_bytes(b'new')
    previous = media_safety.publish(folder, 'xseg_apply', media_safety.snapshot([original]), {original:stage})
    identity = original.stat()
    stage.write_bytes(b'next')
    def deny(*args):
        raise OSError('no exclusive publication')
    monkeypatch.setattr(os, 'link', deny)
    monkeypatch.setattr(os, 'rename', deny)
    with pytest.raises(OSError, match='no exclusive publication'):
        media_safety.publish(folder, 'xseg_apply', media_safety.snapshot([original]), {original:stage})
    with pytest.raises(OSError, match='no exclusive publication'):
        recover_transaction(previous['receipt_path'])
    assert json.loads(Path(previous['receipt_path']).read_bytes())['state'] == 'committed'
    assert list(folder.iterdir()) == [original] and original.read_bytes() == b'new'
    assert os.path.samestat(identity, original.stat())


def test_no_hardlinks_windows_exclusive_rename_and_no_clobber(tmp_path, monkeypatch):
    from core.faceset_transaction import _exclusive_publish
    folder = tmp_path / 'aligned'
    folder.mkdir()
    original = folder / 'old.jpg'
    original.write_bytes(b'old')
    stage = tmp_path / 'stage'
    stage.write_bytes(b'new')
    def deny(*args):
        raise OSError('no hard links')
    monkeypatch.setattr(os, 'link', deny)
    with pytest.raises(OSError):
        _exclusive_publish(stage, original)
    assert stage.read_bytes() == b'new' and original.read_bytes() == b'old'
    if os.name == 'nt':
        result = media_safety.publish(folder, 'extract_overwrite', media_safety.snapshot([original]),
                                      {original:stage, folder/'extra.jpg':stage})
        assert original.read_bytes() == (folder/'extra.jpg').read_bytes() == b'new'
        recover_transaction(result['receipt_path'], withdraw_added=True)
        assert list(folder.iterdir()) == [original] and original.read_bytes() == b'old'
        assert (Path(result['archive_path'])/'withdrawn/000000.bin').read_bytes() == b'new'


@pytest.mark.parametrize('case', ['success', 'error', 'invalid', 'cancel', 'cancel_publish', 'replace', 'stage_edit'])
def test_xseg_apply_one_recoverable_batch(tmp_path, monkeypatch, case):
    from types import SimpleNamespace
    folder = make_aligned(tmp_path/'aligned', count=3)
    skipped = folder/'skip.png'
    skipped.write_bytes(b'non-DFL')
    before = {p:p.read_bytes() for p in folder.iterdir()}
    calls = 0
    def extract(_):
        nonlocal calls
        calls += 1
        if calls == 3:
            assert all(p.read_bytes() == data for p, data in before.items())
            if case == 'error':
                raise RuntimeError('injected failure')
            if case == 'invalid':
                return np.full((128, 128, 1), np.nan)
            if case == 'replace':
                (folder/'000.jpg').write_bytes(b'external')
            if case == 'stage_edit':
                next(tmp_path.glob('.xseg-apply-*/000.jpg')).write_bytes(b'external')
        return np.zeros((128, 128, 1), np.float32)
    monkeypatch.setattr(XSegUtil, '_load_xseg', lambda *_: (SimpleNamespace(extract=extract), None, 128))
    def cancel():
        return ((case == 'cancel' and calls == 2) or
                (case == 'cancel_publish' and (folder/'000.jpg').exists() and not (folder/'001.jpg').exists()))
    if case == 'success':
        notices = []
        monkeypatch.setattr(XSegUtil.io, 'log_info', notices.append)
        result = XSegUtil.apply_xseg(folder, tmp_path, cancel_check=cancel)
        assert any('有效图片 3 张' in line and '已有遮罩 1 张' in line and '可用空间' in line for line in notices)
        assert result['operation'] == 'xseg_apply' and len(result['entries']) == 3
        assert calls == 3 and skipped.read_bytes() == b'non-DFL'
        for p in folder.glob('*.jpg'):
            assert p.read_bytes() != before[p] and DFLJPG.load(p).get_xseg_mask().sum() == 0
        restore(folder)
    else:
        expected = {'error': RuntimeError, 'cancel': InterruptedError, 'cancel_publish': InterruptedError,
                    'invalid': ValueError}.get(case, TransactionConflict)
        with pytest.raises(expected):
            XSegUtil.apply_xseg(folder, tmp_path, cancel_check=cancel)
        assert calls == (2 if case == 'cancel' else 3)
        if case == 'replace':
            before[folder/'000.jpg'] = b'external'
        if case == 'cancel_publish':
            path, = tmp_path.glob('aligned_history/*/receipt.json')
            assert json.loads(path.read_bytes())['state'] == 'rolled_back'
        else:
            assert not (tmp_path/'aligned_history').exists()
    assert {p:p.read_bytes() for p in folder.iterdir()} == before
    assert not list(tmp_path.glob('.xseg-apply-*'))


def test_xseg_apply_preflight_rejects_zero_inputs_and_lock_before_loading(tmp_path, monkeypatch):
    folder = tmp_path/'aligned'
    folder.mkdir()
    monkeypatch.setattr(XSegUtil, '_load_xseg', lambda *_: pytest.fail('Model initialization'))
    for empty in (True, False):
        if not empty:
            (folder/'skip.png').write_bytes(b'non-DFL')
        with pytest.raises(ValueError, match='没有可应用'):
            XSegUtil.apply_xseg(folder, tmp_path)
    make_aligned(folder, count=1)
    (folder/'.faceset-transaction.lock').write_bytes(b'busy')
    with pytest.raises(TransactionConflict, match='mutation lock'):
        XSegUtil.apply_xseg(folder, tmp_path)
    assert not (tmp_path/'aligned_history').exists()


def test_receipt_retry_while_reader_denies_replace(tmp_path, monkeypatch):
    from core import faceset_transaction as tx
    receipt = tmp_path / 'receipt.json'
    tx._journal(receipt, {'state': 'preparing'})
    delays = []
    with receipt.open('rb') as reader:
        def release(delay):
            delays.append(delay)
            assert json.loads(reader.read()) == {'state': 'preparing'}
            reader.close()

        monkeypatch.setattr(tx.time, 'sleep', release)
        tx._journal(receipt, {'state': 'committed'})
    if os.name == 'nt':
        assert delays == [0.01]
    assert json.loads(receipt.read_text()) == {'state': 'committed'}
    assert not list(tmp_path.glob('*.tmp'))


@pytest.mark.parametrize('changed', ['receipt', 'pending', 'locked', 'unrelated'])
def test_receipt_retry_refuses_changed_files_and_persistent_failures(tmp_path, monkeypatch, changed):
    from core import faceset_transaction as tx
    receipt = tmp_path / 'receipt.json'
    tx._journal(receipt, {'state': 'preparing'})
    attempts = []

    def denied(source, target):
        attempts.append(source)
        error = PermissionError('test lock')
        error.winerror = 123 if changed == 'unrelated' else 5
        raise error

    def interfere(_):
        if changed in ('receipt', 'pending'):
            (receipt if changed == 'receipt' else attempts[0]).write_bytes(b'externally changed')

    monkeypatch.setattr(tx.os, 'replace', denied)
    monkeypatch.setattr(tx.time, 'sleep', interfere)
    with pytest.raises(PermissionError if changed in ('locked', 'unrelated') else TransactionConflict):
        tx._journal(receipt, {'state': 'committed'})
    assert len(attempts) == (6 if changed == 'locked' else 1)
    assert len(set(attempts)) == 1
    if changed == 'receipt':
        assert receipt.read_bytes() == b'externally changed'
    else:
        assert json.loads(receipt.read_text()) == {'state': 'preparing'}


@pytest.mark.parametrize('web_confirm', ['1', '0'])
@pytest.mark.parametrize('args, handler, background', [
    (('util', '--pack-faceset'), 'samplelib.PackedFaceset.pack', 'delivery'),
    (('util', '--unpack-faceset'), 'samplelib.PackedFaceset.unpack', 'delivery'),
    (('xseg', 'remove'), 'mainscripts.XSegUtil.remove_xseg', 'idle'),
    (('xseg', 'remove_labels'), 'mainscripts.XSegUtil.remove_xseg_labels', 'idle'),
    (('xseg', 'fetch'), 'mainscripts.XSegUtil.fetch_xseg', 'idle'),
    (('util', '--save-faceset-metadata'), 'mainscripts.Util.save_faceset_metadata_folder', 'idle'),
])
def test_web_media_prompt_priority(tmp_path, monkeypatch, web_confirm, args, handler, background):
    import multiprocessing
    import runpy
    from core import osex

    # Exercise CLI routing without changing the runner's priority or touching media.
    events = []
    monkeypatch.setenv('DFL_WEB_CONFIRM', web_confirm)
    monkeypatch.setattr(multiprocessing, 'set_start_method', lambda *_: None)
    monkeypatch.setattr(osex, 'set_process_lowest_prio', lambda: events.append('idle'))
    monkeypatch.setattr(osex, 'set_delivery_priority', lambda: events.append('delivery'))
    monkeypatch.setattr(handler, lambda *a, **kw: events.append('dispatch'))
    cli = str(Path(__file__).resolve().parents[1] / 'main.py')
    monkeypatch.setattr(sys, 'argv', [cli, *args, '--input-dir', str(tmp_path)])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(cli, run_name='__main__')
    assert result.value.code == 0
    keep_inherited = sys.platform == 'win32' and web_confirm == '1' and args[-1] != '--save-faceset-metadata'
    assert events == (['dispatch'] if keep_inherited else [background, 'dispatch'])
