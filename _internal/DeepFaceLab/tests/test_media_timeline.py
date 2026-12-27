"""Real bounded FFmpeg tests; no neural models or user workspaces."""
import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.media_timeline import extract_frames, encode_sequence, probe_timeline, resolve_sequence_timeline
from core.media_timeline import rgb_frame_hashes, publish_verified_export

ROOT = Path(__file__).resolve().parents[2]
FFMPEG = ROOT / 'ffmpeg' / 'ffmpeg.exe'
FFPROBE = ROOT / 'ffmpeg' / 'ffprobe.exe'
pytestmark = pytest.mark.skipif(not FFMPEG.is_file(), reason='project FFmpeg required')


def command(*arguments):
    result = subprocess.run([str(FFMPEG), '-v', 'error', '-nostdin', *map(str, arguments)], capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr.decode('utf-8', 'replace')


def test_workspace_frame_batch_recovers_after_process_exit(tmp_path):
    import sys
    from core.faceset_transaction import recover_transaction, TransactionConflict
    from mainscripts.VideoEd import extract_video
    source = tmp_path / 'data_src.mp4'
    command('-f', 'lavfi', '-i', 'color=size=64x64:rate=3:duration=1', source)
    directory = tmp_path / 'data_src'
    directory.mkdir()
    (directory / 'aligned').mkdir()
    (directory / 'aligned/keep.jpg').write_bytes(b'face')
    (directory / '000001.png').write_bytes(b'old')
    (directory / 'frames.timeline.json').write_text('{}')
    child = """
import sys, os
from pathlib import Path
from mainscripts.VideoEd import extract_video
root = Path(sys.argv[1]).resolve()
unlink = Path.unlink
def kill(self, *args, **kwargs):
    unlink(self,*args,**kwargs)
    if self.parent == root/'data_src' and self.name in ('000001.png','frames.timeline.json'):
        os._exit(73)
Path.unlink = kill
extract_video(root/'data_src.mp4',root/'data_src','png',0)
"""
    result = subprocess.run([sys.executable, '-B', '-c', child, str(tmp_path)],
                            cwd=Path(__file__).resolve().parents[1], timeout=60)
    assert result.returncode == 73
    lock = directory / '.faceset-transaction.lock'
    record = tmp_path / 'data_src_history' / lock.read_text() / 'receipt.json'
    with pytest.raises(TransactionConflict):
        extract_video(source,directory,'png',0)
    assert not recover_transaction(record,dry_run=True)['conflicts']
    assert recover_transaction(record)['state']=='rolled_back'
    assert (directory / '000001.png').read_bytes()==b'old'
    assert (directory / 'frames.timeline.json').read_text()=='{}'
    assert len(extract_video(source,directory,'png',0)['frames'])==3
    assert (directory / 'aligned/keep.jpg').read_bytes()==b'face'
    marker = tmp_path / '.webui/frame-intent-src.json'
    marker.write_text('{}')
    with pytest.raises(TransactionConflict):
        extract_video(source,directory,'png',0)


def test_frame_backup_marker_follows_successful_publication(tmp_path, monkeypatch):
    from mainscripts.VideoEd import extract_video
    source = tmp_path / 'source.mp4'
    command('-f', 'lavfi', '-i', 'color=size=64x64:rate=2:duration=1', source)
    frames = tmp_path / 'data_src'
    extract_video(source, frames, 'png', 0)
    old = {item.name: item.read_bytes() for item in frames.iterdir()}
    assert len(old) == 3 and 'frames.timeline.json' in old
    extract_video(source, frames, 'png', 0)
    backup, = frames.glob('.frame-extract-backup-*')
    marker = json.loads((backup / '.complete.json').read_text())
    assert marker == {'id': backup.name.rsplit('-', 1)[1], 'count': len(old)}
    assert all((backup / name).read_bytes() == data for name, data in old.items())
    original = Path.open
    def fail_marker(self, *args, **kwargs):
        if self.name == '.complete.json':
            raise OSError('simulated full disk')
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', fail_marker)
    extract_video(source, frames, 'png', 0)
    incomplete, = set(frames.glob('.frame-extract-backup-*')) - {backup}
    assert not (incomplete / '.complete.json').exists()
    assert all((incomplete / name).is_file() and (frames / name).is_file() for name in old)


@pytest.mark.parametrize('suffix,lossless,count', [('.mp4', False, 12), ('.mp4', True, 12), ('.mov', True, 1)])
def test_playback_keeps_last_frame_interval(tmp_path, suffix, lossless, count):
    # A correct frame count and even a two-second audio track can hide a
    # one-microsecond final video packet. Inspect the video stream itself.
    images = []
    for number in range(count):
        image = tmp_path / f'{number:05d}.png'
        assert cv2.imwrite(str(image), np.full((32, 48, 3), number * 17, np.uint8))
        images.append(image)
    target = tmp_path / ('sample' + suffix)
    report = encode_sequence(images, target, FFMPEG, FFPROBE, fps=6, lossless=lossless)
    timeline = probe_timeline(target, FFPROBE)
    video, last = timeline['video'], timeline['frames'][-1]
    tick = Fraction(video['time_base'])
    expected = Fraction(count, 6)
    assert len(timeline['frames']) == count
    assert abs(int(video['duration_ts']) * tick - expected) <= tick
    assert abs((last['pts'] + last['durationPts']) * tick - expected) <= tick
    assert report['verification']['terminalPtsErrorSeconds'] <= float(tick)


@pytest.fixture()
def vfr_source(tmp_path):
    inputs = tmp_path / 'inputs'
    inputs.mkdir()
    rng = np.random.default_rng(41)
    for index in range(4):
        assert cv2.imwrite(str(inputs / f'{index+1:05d}.png'), rng.integers(0, 256, (24, 32, 3), dtype=np.uint8))
    concat = tmp_path / 'vfr.ffconcat'
    lines = ['ffconcat version 1.0']
    for index, duration in enumerate((0.04, 0.12, 0.08, 0.04)):
        lines.extend([f"file '{(inputs / f'{index+1:05d}.png').as_posix()}'", 'option framerate 1000', f'duration {duration}'])
    concat.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    source = tmp_path / 'source.nut'
    command('-f', 'concat', '-safe', '0', '-i', concat, '-f', 'lavfi', '-i', 'sine=frequency=500:sample_rate=48000:duration=0.28',
            '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'ffv1', '-pix_fmt', 'bgr0', '-c:a', 'pcm_s16le',
            '-enc_time_base', '1:1000', '-fps_mode', 'passthrough', '-t', '0.28', source)
    return source


def test_extraction_preserves_real_vfr_pts_indices_colour_and_audio(vfr_source, tmp_path):
    source = probe_timeline(vfr_source, FFPROBE)
    frames = extract_frames(vfr_source, tmp_path / 'frames', FFMPEG, FFPROBE)
    assert len(frames['frames']) == 4
    assert [row['pts'] for row in frames['frames']] == [row['pts'] for row in source['frames']]
    assert [row['sourceFrameIndex'] for row in frames['frames']] == list(range(4))
    times = [Fraction(row['pts']) * Fraction(*row['timeBase']) for row in frames['frames']]
    assert times == [Fraction(0), Fraction(4, 100), Fraction(16, 100), Fraction(24, 100)]
    assert frames['audio'][0]['codec_name'] == 'pcm_s16le'
    assert frames['colorContract']['sourceColorAccuracyVerified'] is False
    assert all(isinstance(row['pts'], int) for row in frames['frames'])
    assert (tmp_path / 'frames/frames.timeline.json').is_file()


def test_ffv1_rgb_master_roundtrip_keeps_pixels_vfr_and_audio(vfr_source, tmp_path):
    folder = tmp_path / 'frames'
    timeline = extract_frames(vfr_source, folder, FFMPEG, FFPROBE)
    images = sorted(folder.glob('*.png'))
    target = tmp_path / 'master.nut'
    report = encode_sequence(images, target, FFMPEG, FFPROBE, reference=vfr_source, lossless=True, include_audio=True)
    assert report['mode'] == 'ffv1-rgb-master'
    assert report['verification']['rgbReadbackExact'] is True
    assert report['verification']['maxPtsErrorSeconds'] <= 0.000001
    assert len(report['frames']) == 4
    assert report['audioPolicy'] == 'original-stream-copy'
    assert report['outputAudio'][0]['codec_name'] == 'pcm_s16le'
    assert report['verification']['audioPacketReadbackExact'] is True
    assert report['verification']['audioDecodedTimingVerified'] is True
    assert report['finalDurationPolicy'] == 'inferred-last-interval'
    original_audio = subprocess.check_output([str(FFMPEG), '-v', 'error', '-i', str(vfr_source), '-map', '0:a:0', '-f', 's16le', '-'])
    output_audio = subprocess.check_output([str(FFMPEG), '-v', 'error', '-i', str(target), '-map', '0:a:0', '-f', 's16le', '-'])
    assert output_audio == original_audio
    assert json.loads(Path(str(target)+'.media.json').read_text())['verification']['rgbReadbackExact']


def test_standard_h264_does_not_claim_rgb_losslessness(vfr_source, tmp_path):
    folder = tmp_path / 'frames'
    extract_frames(vfr_source, folder, FFMPEG, FFPROBE)
    report = encode_sequence(sorted(folder.glob('*.png')), tmp_path / 'standard.mp4', FFMPEG, FFPROBE,
                             reference=vfr_source, lossless=True, include_audio=True)
    assert report['mode'] == 'h264-codec-lossless-yuv420p'
    assert report['verification']['rgbReadbackExact'] is False
    assert report['outputAudio'][0]['codec_name'] == 'aac'
    assert report['timingSource'] == 'frame-manifest'
    assert report['verification']['terminalPtsErrorSeconds'] <= 1e-6


@pytest.mark.parametrize('suffix,count', [('.mp4', 48), ('.mov', 4), ('.mp4', 1)])
def test_h264_keeps_the_final_frame_duration_without_audio(tmp_path, suffix, count):
    target = tmp_path / ('playback' + suffix)
    images = []
    for index in range(count):
        images.append(tmp_path / f'{index:05d}.png')
        assert cv2.imwrite(str(images[-1]), np.full((32, 64, 3), 4 * index, dtype=np.uint8))
    report = encode_sequence(images, target, FFMPEG, FFPROBE, fps=24)
    timeline = probe_timeline(target, FFPROBE)
    assert len(timeline['frames']) == count
    tick = Fraction(timeline['video']['time_base'])
    assert abs(timeline['frames'][-1]['durationPts'] * tick - Fraction(1, 24)) <= tick
    assert abs(timeline['video']['duration_ts'] * tick - Fraction(count, 24)) <= tick
    assert report['verification']['terminalPtsErrorSeconds'] <= 1e-6


def test_final_frame_truncation_rejected_before_publish(tmp_path, monkeypatch):
    from core import media_timeline
    image = tmp_path / 'single.png'
    assert cv2.imwrite(str(image), np.full((32, 64, 3), 114, dtype=np.uint8))
    old = tmp_path / 'existing.mp4'
    old.write_bytes(b'previous')

    def truncate_last_duration(path, ffprobe):
        result = probe_timeline(path, ffprobe)
        result['frames'][-1]['durationPts'] = 1
        return result

    monkeypatch.setattr(media_timeline, 'probe_timeline', truncate_last_duration)
    with pytest.raises(RuntimeError, match='final frame duration'):
        encode_sequence([image], old, FFMPEG, FFPROBE, fps=24)
    assert old.read_bytes() == b'previous'


def test_drop_only_sampling_and_segment_selection_preserve_source_indices(vfr_source, tmp_path):
    result = extract_frames(vfr_source, tmp_path / 'sampled', FFMPEG, FFPROBE, fps=10,
                            segments=[{'start': 0.03, 'end': 0.25}])
    assert [row['sourceFrameIndex'] for row in result['frames']] == [1, 2]
    assert [row['file'] for row in result['frames']] == ['s001_00001.png', 's001_00002.png']
    assert result['sampling']['policy'] == 'drop-only-source-pts'


@pytest.mark.parametrize('extension,fps', [('png', 0), ('jpg', 1)])
def test_batched_scene_cuts_restart_sampling_and_keep_exact_pixels(vfr_source, tmp_path, monkeypatch, extension, fps):
    cuts = [{'start': 0, 'end': 0.16}, {'start': 0.16, 'end': 0.27}]
    expected = []
    for index, cut in enumerate(cuts):
        single = extract_frames(vfr_source, tmp_path / str(index), FFMPEG, FFPROBE,
                                extension=extension, fps=fps, segments=[cut])
        for row in single['frames']:
            expected.append({**row, 'file': row['file'].replace('s001_', f's{index+1:03d}_'), 'segmentIndex': index})
    runs = []
    run = subprocess.run

    def observe(args, **kwargs):
        if str(args[0]) == str(FFMPEG):
            runs.append(args)
        return run(args, **kwargs)

    monkeypatch.setattr(subprocess, 'run', observe)
    out = tmp_path / 'batch'
    result = extract_frames(vfr_source, out, FFMPEG, FFPROBE, extension=extension, fps=fps, segments=cuts)
    assert result['frames'] == expected
    assert len(runs) == 1
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(FileExistsError):
        extract_frames(vfr_source, out, FFMPEG, FFPROBE, extension=extension, fps=fps, segments=cuts)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_overlapping_cuts_preserve_requested_order_and_duplicate_frames(vfr_source, tmp_path):
    cuts = [{'start': .04, 'end': .2}, {'start': 0, 'end': .17}]
    result = extract_frames(vfr_source, tmp_path / 'overlap', FFMPEG, FFPROBE, segments=cuts)
    assert [(r['segmentIndex'], r['sourceFrameIndex']) for r in result['frames']] == [
        (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]


def test_probe_preserves_delayed_audio_beyond_initial_packet_window(tmp_path):
    source = tmp_path / 'delayed.nut'
    command('-f', 'lavfi', '-i', 'color=size=16x16:rate=25:duration=6',
            '-itsoffset', '5.5', '-f', 'lavfi', '-i', 'sine=sample_rate=48000:duration=0.3',
            '-c:v', 'ffv1', '-c:a', 'pcm_s16le', source)
    timeline = probe_timeline(source, FFPROBE)
    assert len(timeline['frames']) == 150
    track = timeline['audio'][0]
    assert track['firstPacketPts'] * Fraction(track['time_base']) == Fraction(11, 2)


def test_probe_preserves_a_second_audio_track_after_hundreds_of_first_track_packets(tmp_path):
    source = tmp_path / 'delayed-second.nut'
    command('-f', 'lavfi', '-i', 'color=size=16x16:rate=25:duration=6',
            '-f', 'lavfi', '-i', 'anullsrc=r=48000:d=6',
            '-itsoffset', '5.5', '-f', 'lavfi', '-i', 'anullsrc=r=48000:d=0.3',
            '-map', '0:v', '-map', '1:a', '-map', '2:a', '-c:v', 'ffv1', '-c:a', 'pcm_s16le', source)
    timeline = probe_timeline(source, FFPROBE)
    assert len(timeline['audio']) == 2
    track = timeline['audio'][1]
    assert track['firstPacketPts'] is not None
    assert track['firstPacketPts'] * Fraction(track['time_base']) == Fraction(11, 2)


@pytest.mark.parametrize('start,end', [(0, .5), (1.5, 2)])
def test_aac_cut_without_audio_does_not_replace_a_previous_video_or_receipt(tmp_path, start, end):
    source = tmp_path / 'source.nut'
    command('-f', 'lavfi', '-i', 'testsrc2=s=80x48:r=24:d=2',
            '-itsoffset', '0.75', '-f', 'lavfi', '-i', 'anullsrc=r=48000:d=0.5',
            '-c:v', 'ffv1', '-c:a', 'pcm_s16le', source)
    folder = tmp_path / 'frames'
    extract_frames(source, folder, FFMPEG, FFPROBE, segments=[{'start': start, 'end': end}])
    output = tmp_path / 'out.mp4'
    receipt = tmp_path / 'out.mp4.media.json'
    output.write_bytes(b'old-output')
    receipt.write_bytes(b'old-receipt')
    images = sorted(folder.glob('*.png'))
    with pytest.raises(RuntimeError, match='audio track'):
        encode_sequence(images, output, FFMPEG, FFPROBE, reference=source, include_audio=True)
    assert output.read_bytes() == b'old-output'
    assert receipt.read_bytes() == b'old-receipt'
    silent = encode_sequence(images, tmp_path / 'silent.mp4', FFMPEG, FFPROBE, reference=source, include_audio=False)
    assert silent['audioPolicy'] == 'none'
    assert silent['outputAudio'] == []


def test_jpg_to_png_pair_keeps_vfr_segments_audio_and_shared_receipt(vfr_source, tmp_path):
    from core.media_timeline import file_sha256
    from core.merge_sequence import bind_timeline, frame_inventory, validate_merge_sequence
    from mainscripts.VideoEd import video_from_sequence

    folder = tmp_path / 'data_dst'
    extract_frames(vfr_source, folder, FFMPEG, FFPROBE, extension='jpg',
                   segments=[{'start': 0, 'end': 0.05}, {'start': 0.15, 'end': 0.26}])
    for name in ('merged', 'merged_mask'):
        (folder / name).mkdir()
    paths = frame_inventory(folder)
    timings, binding = bind_timeline(paths)
    rows = []
    for source, timing in zip(paths, timings):
        merged = folder / 'merged' / (source.stem + '.png')
        mask = folder / 'merged_mask' / merged.name
        image = cv2.imread(str(source))
        assert cv2.imwrite(str(merged), image) and cv2.imwrite(str(mask), image[:, :, 0])
        rows.append({'file': source.name, 'timing': timing, 'sourceSha256': file_sha256(source),
                     'outputSha256': file_sha256(merged), 'outputMaskSha256': file_sha256(mask)})
    (folder / 'merged' / 'merge.audit.json').write_text(json.dumps({
        'schemaVersion': 1, 'kind': 'merge-quality-audit', 'status': 'complete', 'timeline': binding, 'frames': rows}))
    pair = validate_merge_sequence(folder, reference=vfr_source)
    report = video_from_sequence(folder / 'merged', tmp_path / 'result.nut', reference_file=vfr_source,
                                 ext='png', lossless=True, include_audio=True)
    mask = encode_sequence(pair.masks, tmp_path / 'result_mask.nut', FFMPEG, FFPROBE,
                           reference=vfr_source, lossless=True, merge_sequence=pair)
    assert report['sequenceVerification'] == mask['sequenceVerification'] == pair.verification
    assert report['sequenceVerification']['provenance'] == 'verified'
    assert report['audioPolicy'] == 'original-stream-copy' and report['verification']['audioPacketReadbackExact']
    assert mask['audioPolicy'] == 'none'
    for result in (report, mask):
        assert result['verification']['rgbReadbackExact']
        assert result['verification']['maxPtsErrorSeconds'] <= 0.000001
        assert [frame['segmentIndex'] for frame in result['frames']] == [0, 0, 1, 1]
        assert [frame['sourceFrameIndex'] for frame in result['frames']] == [0, 1, 2, 3]


def test_missing_frame_mapping_refuses_guessed_reference_fps(vfr_source, tmp_path):
    folder = tmp_path / 'frames'
    extract_frames(vfr_source, folder, FFMPEG, FFPROBE)
    image = folder / '00001.png'
    renamed = image.with_name('unknown.png')
    image.rename(renamed)
    with pytest.raises(ValueError, match='manifest'):
        resolve_sequence_timeline([renamed], vfr_source, FFPROBE)


def test_scene_frame_range_keeps_boundary_frame_despite_float_rounding(vfr_source, tmp_path):
    original = probe_timeline(vfr_source, FFPROBE)
    a, b = original['frames'][1:3]
    segment = {'start': 0.04000000000000001, 'end': 0.16,
        'sourceFrameRange': {'sourceSha256': original['source']['sha256'], 'startIndex': 1,
            'endIndexExclusive': 2, 'startPts': a['pts'], 'endPts': b['pts'], 'timeBase': a['timeBase']}}
    result = extract_frames(vfr_source, tmp_path / 'exact-boundary', FFMPEG, FFPROBE, segments=[segment])
    assert [row['sourceFrameIndex'] for row in result['frames']] == [1]
    segment['sourceFrameRange']['sourceSha256'] = '0' * 64
    with pytest.raises(ValueError, match='original source'):
        extract_frames(vfr_source, tmp_path / 'mismatch', FFMPEG, FFPROBE, segments=[segment])


def test_native_cut_preserves_source_and_previous_cut_on_failure(vfr_source, tmp_path):
    from mainscripts.VideoEd import cut_video
    before = vfr_source.read_bytes()
    cut_video(vfr_source, from_time='00:00:00.040', to_time='00:00:00.240', audio_track_id=0, bitrate=2)
    output = vfr_source.with_name('source_cut.nut')
    cut = output.read_bytes()
    observed = probe_timeline(output, FFPROBE)
    assert observed['frames'] and observed['audio'] and observed['video']['codec_name'] == 'h264'
    with pytest.raises(RuntimeError, match='FFmpeg'):
        cut_video(vfr_source, from_time='invalid', to_time='00:00:00.240', audio_track_id=0, bitrate=2)
    assert output.read_bytes() == cut and vfr_source.read_bytes() == before
    assert not list(tmp_path.glob('.cut-*'))


def test_scene_terminal_pts_cannot_be_shortened_to_trim_a_tail_frame(tmp_path):
    from core.media_timeline import verified_terminal_pts
    source = tmp_path / 'tail.mp4'
    command('-f', 'lavfi', '-i', 'color=c=red:s=32x24:r=5:d=0.4', '-c:v', 'libx264', source)
    timeline = probe_timeline(source, FFPROBE)
    begin, terminal = timeline['frames'][1], verified_terminal_pts(timeline)[0]
    tb = Fraction(*begin['timeBase'])
    bad_end = terminal - 1
    segment = {'start': float(begin['pts'] * tb), 'end': float(bad_end * tb), 'sourceFrameRange': {
        'sourceSha256': timeline['source']['sha256'], 'startIndex': 1, 'endIndexExclusive': 2,
        'startPts': begin['pts'], 'endPts': bad_end, 'timeBase': begin['timeBase']}}
    with pytest.raises(ValueError, match='PTS/seconds disagree'):
        extract_frames(source, tmp_path / 'bad-tail', FFMPEG, FFPROBE, segments=[segment])


def test_nonzero_source_origin_remains_in_export_contract(vfr_source, tmp_path):
    shifted = tmp_path / 'shifted.nut'
    command('-i', vfr_source, '-map', '0:v:0', '-map', '0:a:0', '-vf', 'setpts=PTS+0.25/TB',
            '-c:v', 'ffv1', '-pix_fmt', 'bgr0', '-c:a', 'copy', '-enc_time_base', '1:1000', '-fps_mode', 'passthrough', shifted)
    folder = tmp_path / 'shifted-frames'
    extracted = extract_frames(shifted, folder, FFMPEG, FFPROBE)
    report = encode_sequence(sorted(folder.glob('*.png')), tmp_path / 'shifted-master.nut', FFMPEG, FFPROBE,
                             reference=shifted, lossless=True, include_audio=True)
    assert Fraction(*report['sourceOrigin']) == Fraction(1, 4)
    assert report['verification']['rgbReadbackExact']
    assert report['verification']['audioPacketReadbackExact']
    assert report['frames'][0]['outputPts'] == 0
    assert report['frames'][0]['pts'] == extracted['frames'][0]['pts']


def test_rational_cfr_does_not_accumulate_concat_rounding_error(tmp_path):
    folder = tmp_path / 'cfr'
    folder.mkdir()
    for index in range(100):
        cv2.imwrite(str(folder / f'{index+1:05d}.png'), np.full((16, 16, 3), index, dtype=np.uint8))
    report = encode_sequence(sorted(folder.glob('*.png')), tmp_path / 'cfr-master.nut', FFMPEG, FFPROBE,
                             fps='30000/1001', lossless=True)
    assert len(report['frames']) == 100
    assert report['verification']['maxPtsErrorSeconds'] <= 0.000001
    assert report['verification']['rgbReadbackExact']


def test_wrong_reference_source_refuses_audio_mismatch(vfr_source, tmp_path):
    folder = tmp_path / 'frames'
    extract_frames(vfr_source, folder, FFMPEG, FFPROBE)
    wrong = tmp_path / 'wrong.nut'
    wrong.write_bytes(vfr_source.read_bytes() + b'different')
    with pytest.raises(ValueError, match='differs'):
        encode_sequence(sorted(folder.glob('*.png')), tmp_path / 'wrong-master.nut', FFMPEG, FFPROBE,
                        reference=wrong, lossless=True, include_audio=True)


def test_aac_priming_does_not_shift_video_master_timestamps(vfr_source, tmp_path):
    compressed = tmp_path / 'source.mp4'
    command('-i', vfr_source, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-fps_mode', 'passthrough', compressed)
    folder = tmp_path / 'aac-frames'
    extract_frames(compressed, folder, FFMPEG, FFPROBE)
    report = encode_sequence(sorted(folder.glob('*.png')), tmp_path / 'aac-master.nut', FFMPEG, FFPROBE,
                             reference=compressed, lossless=True, include_audio=True)
    assert report['frames'][0]['outputPts'] == 0
    assert report['verification']['audioPacketReadbackExact']
    assert report['audioPolicy'] == 'sample-accurate-pcm-at-video-origin'
    assert report['outputAudio'][0]['codec_name'] == 'pcm_f32le'


def test_tagged_sdr_matrix_is_recorded_and_hdr_requires_explicit_transform(tmp_path):
    source = tmp_path / 'sdr.mp4'
    command('-f', 'lavfi', '-i', 'testsrc2=size=32x24:rate=5', '-frames:v', '2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
            '-vf', 'setparams=colorspace=bt709:range=limited:color_primaries=bt709:color_trc=bt709',
            '-colorspace', 'bt709', '-color_range', 'tv', '-color_primaries', 'bt709', '-color_trc', 'bt709', source)
    folder = tmp_path / 'sdr-frames'
    manifest = extract_frames(source, folder, FFMPEG, FFPROBE)
    assert manifest['video']['color_space'] == 'bt709'
    assert manifest['colorContract']['sourceTagsComplete'] is True
    assert manifest['colorContract']['transferConvertedToSrgb'] is False
    master = tmp_path / 'sdr-master.nut'
    report = encode_sequence(sorted(folder.glob('*.png')), master, FFMPEG, FFPROBE, reference=source, lossless=True)
    assert rgb_frame_hashes(FFMPEG, source) == rgb_frame_hashes(FFMPEG, master)
    assert report['verification']['sourceColorAccuracyVerified'] is False
    standard = encode_sequence(sorted(folder.glob('*.png')), tmp_path / 'sdr-output.mp4', FFMPEG, FFPROBE, reference=source)
    assert standard['outputColorTags']['color_space'] == 'bt709'
    assert standard['outputColorTags']['color_transfer'] == 'bt709'
    assert standard['outputColorTags']['color_primaries'] == 'bt709'
    hdr = tmp_path / 'hdr.mp4'
    command('-i', source, '-c:v', 'libx264', '-vf', 'setparams=color_trc=smpte2084', '-color_trc', 'smpte2084', hdr)
    with pytest.raises(ValueError, match='HDR'):
        extract_frames(hdr, tmp_path / 'hdr-frames', FFMPEG, FFPROBE)


def test_video_and_contract_publication_roll_back_together(tmp_path, monkeypatch):
    target = tmp_path / 'master.nut'
    sidecar = Path(str(target) + '.media.json')
    target.write_bytes(b'old-video')
    sidecar.write_text('old-contract')
    staged = tmp_path / 'staging'
    staged.mkdir()
    output = staged / 'new.nut'
    output.write_bytes(b'new-video')
    replace = Path.replace
    def fail_contract_publish(self, destination):
        if self.name == 'new.nut.media.json' and Path(destination) == sidecar:
            raise OSError('injected sidecar publication failure')
        return replace(self, destination)
    monkeypatch.setattr(Path, 'replace', fail_contract_publish)
    with pytest.raises(OSError, match='sidecar'):
        publish_verified_export(output, target, {'schemaVersion': 1})
    assert target.read_bytes() == b'old-video'
    assert sidecar.read_text() == 'old-contract'
    assert output.read_bytes() == b'new-video'


def test_export_cannot_replace_source_video(vfr_source, tmp_path):
    folder = tmp_path / 'frames'
    extract_frames(vfr_source, folder, FFMPEG, FFPROBE)
    before = vfr_source.read_bytes()
    with pytest.raises(ValueError, match='cannot replace'):
        encode_sequence(sorted(folder.glob('*.png')), vfr_source, FFMPEG, FFPROBE, reference=vfr_source, lossless=True)
    assert vfr_source.read_bytes() == before


def test_delayed_audio_keeps_its_real_offset_from_video(vfr_source, tmp_path):
    source = tmp_path / 'delayed.nut'
    command('-copyts', '-i', vfr_source, '-map', '0:v:0', '-map', '0:a:0', '-c:v', 'copy',
            '-af', 'asetpts=PTS+0.1/TB', '-c:a', 'pcm_s16le', source)
    folder = tmp_path / 'delayed-frames'
    extract_frames(source, folder, FFMPEG, FFPROBE)
    report = encode_sequence(sorted(folder.glob('*.png')), tmp_path / 'delayed-master.nut', FFMPEG, FFPROBE,
                             reference=source, lossless=True, include_audio=True)
    assert report['verification']['audioDecodedTimingVerified']
    assert Fraction(*report['sourceAudioDecodedTiming'][0]['start']) == Fraction(1, 10)
    assert report['sourceAudioDecodedTiming'] == report['outputAudioDecodedTiming']
    assert report['finalDurationPolicy'] == 'source-decoded-frame-duration'


def test_abr_opening_frames_keep_source_picture_on_microsecond_clock(tmp_path, monkeypatch):
    # Metadata-only checks used to pass even when ABR displayed gray at the start.
    monkeypatch.delenv('DFL_NVENC', raising=False)
    command('-f', 'lavfi', '-i', 'testsrc2=s=640x360:r=24:d=1', '-threads', '2', tmp_path / '%04d.png')
    images = sorted(tmp_path.glob('*.png'))
    output = tmp_path / 'opening.mp4'
    report = encode_sequence(images, output, FFMPEG, FFPROBE, fps=24, bitrate=4)
    assert report['verification']['frameCount'] == 24
    decoded = subprocess.check_output([FFMPEG, '-v', 'error', '-i', output, '-frames:v', '3',
                                       '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-'], timeout=30)
    actual = np.frombuffer(decoded, dtype=np.uint8).reshape(3, 360, 640, 3)
    for frame, path in zip(actual, images[:3], strict=True):
        assert cv2.PSNR(frame, cv2.imread(str(path))) > 20


def test_single_frame_constant_fps_declares_correct_tail(tmp_path):
    folder = tmp_path / 'single'
    folder.mkdir()
    image = folder / '00001.png'
    cv2.imwrite(str(image), np.zeros((16, 16, 3), dtype=np.uint8))
    report = encode_sequence([image], tmp_path / 'single.nut', FFMPEG, FFPROBE, fps=30, lossless=True)
    assert Fraction(*report['declaredLastFrameDuration']) == Fraction(1, 30)
    assert report['finalDurationPolicy'] == 'explicit-constant-fps'


def test_retargeted_input_cannot_label_an_export_with_another_hash(tmp_path, monkeypatch):
    # Simulate link retargeting even on Windows hosts without symlink privileges.
    initial = tmp_path / 'original.png'
    image = tmp_path / 'input.png'
    assert cv2.imwrite(str(initial), np.zeros((16, 16, 3), dtype=np.uint8))
    assert cv2.imwrite(str(image), np.full((16, 16, 3), 128, dtype=np.uint8))
    target = tmp_path / 'stable.mp4'
    target.write_bytes(b'previous-result')
    resolve = Path.resolve
    def resolve_at_start(path, *args, **kwargs):
        if path == image:
            monkeypatch.setattr(Path, 'resolve', resolve)
            return initial
        return resolve(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'resolve', resolve_at_start)
    with pytest.raises(RuntimeError, match='Input images changed'):
        encode_sequence([image], target, FFMPEG, FFPROBE, fps=30)
    assert target.read_bytes() == b'previous-result'


def test_source_changed_during_export_is_not_published(vfr_source, tmp_path, monkeypatch):
    import core.media_timeline as media
    folder = tmp_path / 'changing-frames'
    extract_frames(vfr_source, folder, FFMPEG, FFPROBE)
    target = tmp_path / 'stable.mp4'
    target.write_bytes(b'previous-result')
    probe = media.probe_timeline
    def change_after_output_decode(source, ffprobe):
        result = probe(source, ffprobe)
        if Path(source).name == 'result.mp4':
            vfr_source.write_bytes(vfr_source.read_bytes() + b'changed')
        return result
    monkeypatch.setattr(media, 'probe_timeline', change_after_output_decode)
    with pytest.raises(RuntimeError, match='Source video changed'):
        encode_sequence(sorted(folder.glob('*.png')), target, FFMPEG, FFPROBE, reference=vfr_source)
    assert target.read_bytes() == b'previous-result'


@pytest.fixture()
def denoise_frames(tmp_path):
    inputs = tmp_path / 'noisy-inputs'
    inputs.mkdir()
    rng = np.random.default_rng(19)
    for index in range(3):
        assert cv2.imwrite(str(inputs / f'{index+1:05d}.png'),
                           rng.integers(0, 256, (64, 64, 3), dtype=np.uint8))
    source = tmp_path / 'noisy.nut'
    command('-framerate', '25', '-i', inputs / '%05d.png', '-c:v', 'ffv1',
            '-pix_fmt', 'bgr0', source)
    folder = tmp_path / 'denoised-frames'
    extract_frames(source, folder, FFMPEG, FFPROBE)
    return source, folder


def test_denoise_updates_hashes_keeps_original_provenance_and_merge_timing(denoise_frames, tmp_path):
    from mainscripts.VideoEd import denoise_image_sequence
    from core.media_timeline import file_sha256
    from merger.temporal_geometry import bind_timeline

    source, folder = denoise_frames
    manifest_path = folder / 'frames.timeline.json'
    original = json.loads(manifest_path.read_text())
    images = sorted(folder.glob('*.png'))
    before_hashes = {image.name: file_sha256(image) for image in images}
    receipt = denoise_image_sequence(folder, factor=7)
    updated = json.loads(manifest_path.read_text())
    timings, audit = bind_timeline(images)
    assert audit['status'] == 'bound'
    assert updated['source'] == original['source']
    assert file_sha256(source) == original['source']['sha256']
    assert [row['pts'] for row in timings] == [row['pts'] for row in original['frames']]
    assert [row['sourceFrameIndex'] for row in timings] == [0, 1, 2]
    assert all(row['originalImageSha256'] == before_hashes[row['file']]
               and row['imageSha256'] == file_sha256(folder / row['file']) for row in updated['frames'])
    history = updated['processingHistory'][-1]
    assert history['sourcePtsPreserved'] and history['parameters']['lumaSpatial'] == 7
    assert all(row['inputImageSha256'] == before_hashes[row['file']]
               and row['outputImageSha256'] != row['inputImageSha256'] for row in history['frames'])
    assert len(receipt['entries']) == 4 and receipt['state'] == 'committed'
    for entry in receipt['entries']:
        assert file_sha256(Path(receipt['archive_path']) / entry['backup']) == entry['source_sha256']
    report = encode_sequence(images, tmp_path / 'denoised-master.nut', FFMPEG, FFPROBE,
                             reference=source, lossless=True)
    assert report['verification']['rgbReadbackExact'] and len(report['frames']) == 3
    denoise_image_sequence(folder, factor=3)
    repeated = json.loads(manifest_path.read_text())
    assert len(repeated['processingHistory']) == 2
    assert all(row['originalImageSha256'] == before_hashes[row['file']] for row in repeated['frames'])
    assert bind_timeline(images)[1]['status'] == 'bound'


def test_denoise_rolls_back_images_and_manifest_on_publication_failure(denoise_frames, monkeypatch):
    from mainscripts.VideoEd import denoise_image_sequence
    from core import faceset_transaction as transaction

    _, folder = denoise_frames
    originals = {path.name: path.read_bytes() for path in folder.iterdir()}
    publish = transaction._exclusive_publish
    failed = False
    def fail_manifest_once(source, target):
        nonlocal failed
        if Path(target).name == 'frames.timeline.json' and not failed:
            failed = True
            raise OSError('injected denoise manifest publication failure')
        return publish(source, target)
    monkeypatch.setattr(transaction, '_exclusive_publish', fail_manifest_once)
    with pytest.raises(OSError, match='manifest publication failure'):
        denoise_image_sequence(folder, factor=7)
    assert failed
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == originals
    receipts = list(folder.parent.glob(folder.name + '_history/faceset-*/receipt.json'))
    assert len(receipts) == 1 and json.loads(receipts[0].read_text())['state'] == 'rolled_back'


def test_denoise_refuses_already_stale_frame_manifest(denoise_frames):
    from mainscripts.VideoEd import denoise_image_sequence

    _, folder = denoise_frames
    first = sorted(folder.glob('*.png'))[0]
    assert cv2.imwrite(str(first), np.zeros((64, 64, 3), np.uint8))
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    with pytest.raises(ValueError, match='differs from its timing manifest'):
        denoise_image_sequence(folder, factor=7)
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before
    assert not (folder.parent / (folder.name + '_history')).exists()


def test_denoise_preflights_receipt_capacity_before_processing(tmp_path, monkeypatch):
    from core import faceset_transaction as tx
    from mainscripts.VideoEd import denoise_image_sequence
    folder = tmp_path / 'frames'
    folder.mkdir()
    for i in range(2):
        (folder / f'{i:05d}.png').write_bytes(b'never read')
    monkeypatch.setattr(tx, '_MAX_ENTRIES', 1)
    with pytest.raises(tx.TransactionConflict, match='capacity'):
        denoise_image_sequence(folder, factor=7)
    assert not (tmp_path / 'frames_history').exists()


@pytest.mark.skipif(os.environ.get('DFL_TEST_LONG_DENOISE') != '1', reason='opt-in disk-heavy 5400-frame validation')
def test_denoise_5400_frames_and_restore(tmp_path, monkeypatch):
    from core.faceset_transaction import recover_transaction, sha256
    from mainscripts.VideoEd import denoise_image_sequence
    from core.merge_sequence import bind_timeline

    monkeypatch.setenv('DFL_FFMPEG', str(FFMPEG))
    monkeypatch.setenv('DFL_NVDEC', '0')
    source = tmp_path / 'synthetic.nut'
    folder = tmp_path / 'frames'
    command('-f', 'lavfi', '-i', 'testsrc2=size=32x32:rate=30:duration=180',
            '-c:v', 'ffv1', source)
    extract_frames(source, folder, FFMPEG, FFPROBE)
    images = sorted(folder.glob('*.png'))
    assert len(images) == 5400
    before = {p.name: sha256(p) for p in folder.iterdir()}
    receipt = denoise_image_sequence(folder, factor=7)
    assert receipt['state'] == 'committed' and len(receipt['entries']) == 5401
    assert 'frames' not in receipt['details'] and receipt['details']['frameCount'] == 5400
    assert any(e['source_sha256'] != e['target_sha256'] for e in receipt['entries'][:-1])
    assert bind_timeline(images)[1]['status'] == 'bound'
    assert recover_transaction(receipt['receipt_path'], dry_run=True)['conflicts'] == []
    assert recover_transaction(receipt['receipt_path'])['state'] == 'rolled_back'
    assert {p.name: sha256(p) for p in folder.iterdir()} == before
    assert bind_timeline(images)[1]['status'] == 'bound'
    assert Path(receipt['receipt_path']).is_file()
