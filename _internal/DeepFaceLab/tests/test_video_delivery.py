"""Small synthetic media only. Never resolve the workstation's active project."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

import pytest

from core import video_delivery as delivery
from core.media_timeline import extract_frames, file_sha256
from core.merge_sequence import AUDIT_NAME, bind_timeline, validate_merge_sequence
from .test_media_timeline import FFMPEG, FFPROBE, command, vfr_source


DFL = Path(__file__).resolve().parents[1]
ROOT = DFL.parents[1]
NODE = ROOT / '_internal/node/bin/node.exe'


def staged(root, mode, *, missing=()):
    stage = root / 'stage'
    stage.mkdir()
    names = delivery._members(mode)
    for i, name in enumerate(names):
        if i not in missing:
            (root / name).write_bytes(b'old-' + name.encode())
        (stage / name).write_bytes(b'new-' + name.encode())
    return (root, stage, mode, uuid.uuid4().hex, delivery._inventory(root, names),
            delivery._inventory(stage, names))


def interrupt_at(monkeypatch, job, index, *, crash):
    root, stage, mode, token, old, new = job
    replace = os.replace
    stop_at = stage / (delivery.PENDING if index == -1 else delivery._members(mode)[index])
    if crash:
        # A hard exit bypasses exception handlers, stream teardown and finally
        # blocks. The next process must be able to reacquire the OS-level lock.
        child = """
import json, os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from core import video_delivery
root, stage, stop_at = map(Path, sys.argv[2:5])
mode, token, old, new = json.loads(sys.argv[5])
replace = os.replace
def interrupt(src, dst):
    replace(src, dst)
    if src == stop_at:
        os._exit(73)
os.replace = interrupt
with video_delivery._locked(root):
    video_delivery._commit(root, stage, mode, token, old, new)
"""
        result = subprocess.run([sys.executable, '-B', '-I', '-c', child, DFL, root, stage, stop_at,
                                 json.dumps([mode, token, old, new])], capture_output=True, timeout=15)
        assert result.returncode == 73, result.stderr
        assert (root / delivery.PENDING).exists()
        return

    def replace_one(src, dst):
        if src == stop_at:
            raise PermissionError('replacement failed')
        replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, 'replace', replace_one)
        with pytest.raises(PermissionError):
            delivery._commit(*job)
    assert not (root / delivery.PENDING).exists()


@pytest.mark.parametrize('mode,index', [(m, i) for m in ('quality', 'standard')
                                        for i in range(-1, len(delivery._members(m)))])
@pytest.mark.parametrize('crash', [False, True], ids=['failure', 'restart'])
def test_every_replacement_is_recoverable(tmp_path, monkeypatch, mode, index, crash):
    job = staged(tmp_path, mode, missing=(1, 2))
    _, _, _, token, old, new = job
    interrupt_at(monkeypatch, job, index, crash=crash)
    if crash:
        journal = json.loads((tmp_path / delivery.PENDING).read_bytes())
        assert (journal['mode'], journal['id']) == (mode, token)
        assert delivery.recover_delivery(tmp_path) is True
    assert delivery.recover_delivery(tmp_path) is False
    assert delivery._inventory(tmp_path, new) == old
    assert delivery._inventory(tmp_path / ('.video-export-backup-' + token), new) == old


@pytest.mark.parametrize('conflict', ['external', 'backup', 'journal', 'missing-prior-entry'])
def test_recovery_refuses_unknown_data_and_keeps_journal(tmp_path, monkeypatch, conflict):
    job = staged(tmp_path, 'quality')
    interrupt_at(monkeypatch, job, 5, crash=True)
    journal = tmp_path / delivery.PENDING
    backup = tmp_path / ('.video-export-backup-' + job[3])
    if conflict == 'external':
        (tmp_path / 'result.mp4').write_bytes(b'external change')
    elif conflict == 'backup':
        (backup / 'result.mp4').write_bytes(b'invalid backup')
    else:
        record = json.loads(journal.read_bytes())
        if conflict == 'journal':
            record['new']['../result.mp4'] = record['new'].pop('result.mp4')
        else:
            del record['old']['result.mp4']
        journal.write_text(json.dumps(record))
    before = delivery._inventory(tmp_path, job[-1])
    with pytest.raises(ValueError):
        delivery.recover_delivery(tmp_path)
    assert delivery._inventory(tmp_path, job[-1]) == before
    assert journal.exists() and backup.is_dir()


def test_restart_while_rolling_back_without_source(tmp_path, monkeypatch):
    job = staged(tmp_path, 'quality')
    interrupt_at(monkeypatch, job, 7, crash=True)
    replace = os.replace

    def stop_restore(src, dst):
        replace(src, dst)
        if dst == tmp_path / 'result_mask.nut':
            raise KeyboardInterrupt('crash in recovery')

    with monkeypatch.context() as patch:
        patch.setattr(os, 'replace', stop_restore)
        with pytest.raises(KeyboardInterrupt):
            delivery.recover_delivery(tmp_path)
    assert (tmp_path / delivery.PENDING).exists()
    for _ in range(2):
        result = subprocess.run([sys.executable, '-B', DFL / 'main.py', 'videoed', 'recover-delivery',
                                 '--workspace', tmp_path], capture_output=True, timeout=30)
        assert result.returncode == 0, result.stderr
    assert delivery._inventory(tmp_path, job[-1]) == job[-2]
    assert not (tmp_path / delivery.PENDING).exists()


def test_first_publication_and_duplicate_lock(tmp_path, monkeypatch):
    job = staged(tmp_path, 'standard', missing=range(4))
    interrupt_at(monkeypatch, job, 3, crash=True)
    with delivery._locked(tmp_path):
        with pytest.raises(RuntimeError, match='running'):
            delivery.recover_delivery(tmp_path)
    assert delivery.recover_delivery(tmp_path)
    assert delivery._inventory(tmp_path, job[-1]) == {}


def test_retry_automatically_restores_before_checking_sources(tmp_path, monkeypatch):
    job = staged(tmp_path, 'quality')
    interrupt_at(monkeypatch, job, 4, crash=True)
    with pytest.raises(FileNotFoundError, match='reference video'):
        delivery.deliver(tmp_path, 'quality', FFMPEG, FFPROBE)
    assert delivery._inventory(tmp_path, job[-1]) == job[-2]
    assert not (tmp_path / delivery.PENDING).exists()


def test_legacy_cli_cannot_overwrite_a_pending_group(tmp_path, monkeypatch):
    job = staged(tmp_path, 'quality')
    interrupt_at(monkeypatch, job, 4, crash=True)
    before = delivery._inventory(tmp_path, job[-1])
    result = subprocess.run([sys.executable, '-B', DFL / 'main.py', 'videoed', 'video-from-sequence',
                             '--input-dir', tmp_path, '--output-file', tmp_path / 'result.mp4',
                             '--fps', '25', '--bitrate', '10'], capture_output=True, timeout=30)
    assert result.returncode and b'videoed recover-delivery' in result.stderr
    assert delivery._inventory(tmp_path, job[-1]) == before
    with delivery.guard_single_output(tmp_path / 'custom.mp4'):
        pass
    assert delivery.recover_delivery(tmp_path)
    with delivery.guard_single_output(tmp_path / 'result_mask.NUT'):
        with pytest.raises(RuntimeError, match='running'):
            delivery.recover_delivery(tmp_path)


def test_changed_stage_never_replaces_old_files(tmp_path):
    job = staged(tmp_path, 'standard')
    (job[1] / 'result.mp4.media.json').write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):
        delivery._commit(*job)
    assert delivery._inventory(tmp_path, job[-1]) == job[-2]
    assert not (tmp_path / delivery.PENDING).exists()


@pytest.fixture()
def merged(tmp_path, vfr_source):
    folder = tmp_path / 'data_dst'
    reference = tmp_path / 'data_dst.nut'
    # The original stress fixture rounds audio packet PTS to milliseconds.
    # Build a continuous 48 kHz test signal with the same four VFR frames.
    command('-i', vfr_source, '-map', '0', '-c:v', 'copy', '-c:a', 'pcm_s16le',
            '-af', 'asetpts=N/SR/TB', reference)
    extract_frames(reference, folder, FFMPEG, FFPROBE)
    frames = sorted(folder.glob('*.png'))
    for name in ('merged', 'merged_mask'):
        directory = folder / name
        directory.mkdir()
        for i, frame in enumerate(frames):
            shutil.copyfile(frame if name == 'merged' else frames[-i-1], directory / frame.name)
    seq = validate_merge_sequence(folder, reference=reference)
    timings, binding = bind_timeline(seq.source, require_all=True)
    audit = dict(schemaVersion=1, kind='merge-quality-audit', status='complete', timeline=binding,
                 frames=[dict(file=frame.name, timing=timing, sourceSha256=seq.hashes[frame],
                              outputSha256=seq.hashes[result], outputMaskSha256=seq.hashes[mask])
                         for frame, result, mask, timing in zip(seq.source, seq.paths, seq.masks, timings)])
    (folder / 'merged' / AUDIT_NAME).write_text(json.dumps(audit), encoding='utf-8')
    return validate_merge_sequence(folder, reference=reference)


@pytest.mark.skipif(not FFMPEG.is_file() or not FFPROBE.is_file() or not NODE.is_file(), reason='project runtimes required')
@pytest.mark.parametrize('mode', list(delivery.MODES))
def test_node_to_python_grouped_vfr_export_and_full_decode(tmp_path, merged, mode):
    paths = dict(repositoryRoot=str(ROOT), dflMain=str(DFL / 'main.py'), workspaceRoot=str(tmp_path),
                 python=sys.executable, ffmpeg=str(FFMPEG), ffprobe=str(FFPROBE))
    (tmp_path / 'paths.mjs').write_text('export const PATHS = ' + json.dumps(paths), encoding='utf-8')
    runner = tmp_path / 'encode-mp4.mjs'
    shutil.copyfile(ROOT / 'webui/server/encode-mp4.mjs', runner)
    videos = delivery._videos(mode)
    old = {name: b'previous ' + name.encode() for name in delivery._members(mode)}
    for name, data in old.items():
        (tmp_path / name).write_bytes(data)
    bitrate = ['8'] if mode in ('standard', 'quality') else []
    result = subprocess.run([NODE, runner, mode, *bitrate], capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr.decode('utf-8', 'replace')
    assert not (tmp_path / delivery.PENDING).exists()
    reports = {name: json.loads((tmp_path / (name + '.media.json')).read_bytes()) for name in videos}
    group = reports[videos[0]]['delivery']
    assert group['mode'] == mode and group['videos'] == list(videos)
    assert group['referenceSha256'] == file_sha256(tmp_path / 'data_dst.nut')
    backup = tmp_path / ('.video-export-backup-' + group['id'])
    assert {name: (backup / name).read_bytes() for name in old} == old
    for name, report in reports.items():
        path = tmp_path / name
        proof = report['verification']
        mask = name.startswith('result_mask.')
        assert report['delivery'] == group
        assert report['sequenceVerification'] == merged.verification
        assert merged.verification['provenance'] == 'verified'
        assert proof['outputSha256'] == file_sha256(path)
        assert proof['frameCount'] == 4
        assert 0 <= proof['maxPtsErrorSeconds'] <= proof['ptsToleranceSeconds']
        assert bool(report['outputAudio']) is not mask
        if path.suffix != '.nut':
            assert 0 <= proof['terminalPtsErrorSeconds'] <= proof['ptsToleranceSeconds']
        if path.suffix == '.avi':
            assert report['mode'] == 'ffv1-rgb-avi'
            assert proof['maxPtsErrorSeconds'] == proof['terminalPtsErrorSeconds'] == 0
            if not mask:
                assert report['outputAudio'][0]['codec_name'] == 'pcm_s16le'
        if path.suffix in ('.nut', '.avi'):
            assert proof['rgbReadbackExact']
            if not mask:
                assert proof['audioPacketReadbackExact'] and proof['audioDecodedTimingVerified']
        elif not mask:
            assert report['outputAudio'][0]['codec_name'] == 'aac'
        command('-xerror', '-i', path, '-map', '0:v:0', '-map', '0:a?', '-f', 'null', '-')


@pytest.mark.skipif(not FFMPEG.is_file() or not FFPROBE.is_file(), reason='project FFmpeg required')
def test_avi_refuses_discontinuous_audio_and_unrepresentable_vfr(tmp_path, vfr_source):
    folder = tmp_path / 'frames'
    timeline = extract_frames(vfr_source, folder, FFMPEG, FFPROBE)
    images = sorted(folder.glob('*.png'))
    output = tmp_path / 'result.avi'
    output.write_bytes(b'prior')
    with pytest.raises(RuntimeError, match='audio timestamps'):
        delivery.encode_sequence(images, output, FFMPEG, FFPROBE, reference=vfr_source,
                                 lossless=True, include_audio=True)
    assert output.read_bytes() == b'prior'
    # A last frame lasting 80 ms cannot be an AVI slot for 0,40,160,240 ms.
    timeline['frames'][-1]['durationPts'] = 2 * timeline['frames'][1]['pts']
    (folder / 'frames.timeline.json').write_text(json.dumps(timeline), encoding='utf-8')
    with pytest.raises(ValueError, match='AVI cannot preserve'):
        delivery.encode_sequence(images, output, FFMPEG, FFPROBE, reference=vfr_source, lossless=True)
    assert output.read_bytes() == b'prior'


def test_avi_has_no_target_bitrate(tmp_path):
    with pytest.raises(ValueError, match='bitrate'):
        delivery.deliver(tmp_path, 'avi', FFMPEG, FFPROBE, bitrate=8)
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(not FFMPEG.is_file() or not FFPROBE.is_file(), reason='project FFmpeg required')
@pytest.mark.parametrize('mutate', [False, True])
def test_legacy_pair_shares_probe_only_while_reference_unchanged(tmp_path, merged, monkeypatch, mutate):
    from core import media_timeline
    reference = tmp_path / 'data_dst.nut'
    (tmp_path / 'data_dst' / 'frames.timeline.json').unlink()
    (tmp_path / 'data_dst' / 'merged' / AUDIT_NAME).unlink()
    probes = []
    original_probe = media_timeline.probe_timeline
    original_encode = delivery.encode_sequence

    def probe(path, ffprobe):
        if path == reference:
            probes.append(path)
        return original_probe(path, ffprobe)

    def encode(*args, **kwargs):
        result = original_encode(*args, **kwargs)
        if mutate and args[1].name == 'result.mp4':
            reference.write_bytes(b'changed between outputs')
        return result

    monkeypatch.setattr(media_timeline, 'probe_timeline', probe)
    monkeypatch.setattr(delivery, 'encode_sequence', encode)
    if mutate:
        with pytest.raises(ValueError, match='changed between outputs'):
            delivery.deliver(tmp_path, 'standard', FFMPEG, FFPROBE)
        assert not list(tmp_path.glob('result*'))
    else:
        delivery.deliver(tmp_path, 'standard', FFMPEG, FFPROBE)
    assert probes == [reference]


@pytest.mark.skipif(not FFMPEG.is_file() or not FFPROBE.is_file(), reason='project FFmpeg required')
def test_changed_other_leg_blocks_entire_group(tmp_path, merged, monkeypatch):
    job = staged(tmp_path, 'standard')
    original = delivery.encode_sequence

    def race(*args, **kwargs):
        report = original(*args, **kwargs)
        if args[1].name == 'result_mask.mp4':
            merged.paths[0].write_bytes(b'changes after the first output finished')
        return report

    monkeypatch.setattr(delivery, 'encode_sequence', race)
    with pytest.raises(ValueError, match='mismatch'):
        delivery.deliver(tmp_path, 'standard', FFMPEG, FFPROBE)
    assert delivery._inventory(tmp_path, job[-1]) == job[-2]
    assert not (tmp_path / delivery.PENDING).exists()
