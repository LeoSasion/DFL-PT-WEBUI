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


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows priority classes')
@pytest.mark.parametrize('initial, expected', [('NORMAL', 'BELOW_NORMAL'), ('IDLE', 'IDLE')])
def test_delivery_process_priority_and_inheritance(tmp_path, initial, expected):
    # Exercise the production entry point in a private child. Replace only
    # the writer so we can inspect its own class and a real child's class.
    script = """
import json, psutil, runpy, subprocess, sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from core import video_delivery
def inspect(*args, **kwargs):
    inherited = subprocess.check_output([sys.executable, '-I', '-B', '-c',
        'import psutil; print(psutil.Process().nice().name)'], text=True).strip()
    print(json.dumps([psutil.Process().nice().name, inherited]))
video_delivery.deliver = inspect
sys.argv = [str(root / 'main.py'), 'videoed', 'deliver', '--workspace', str(Path.cwd()), '--mode', 'standard']
runpy.run_path(sys.argv[0], run_name='__main__')
"""
    result = subprocess.run([sys.executable, '-I', '-B', '-X', 'utf8', '-c', script, DFL],
                            cwd=tmp_path, capture_output=True, encoding='utf-8', check=True, timeout=30,
                            creationflags=getattr(subprocess, initial + '_PRIORITY_CLASS'))
    assert json.loads(result.stdout.splitlines()[0]) == [expected + '_PRIORITY_CLASS'] * 2


def test_space_drops_after_staging_before_copy(tmp_path, monkeypatch):
    stage = tmp_path / 'stage'
    stage.mkdir()
    members = delivery._members('quality')
    for name in members:
        (tmp_path / name).write_bytes(b'old')
        (stage / name).write_bytes(b'new')
    old = delivery._inventory(tmp_path, members)
    new = delivery._inventory(stage, members)
    free = 5 * 1024 ** 3 + 3 * len(members) - 1
    usage = shutil.disk_usage(tmp_path)._replace(free=free)
    monkeypatch.setattr(delivery.shutil, 'disk_usage', lambda root: usage)
    with pytest.raises(OSError, match='Insufficient space'):
        delivery._commit(tmp_path, stage, 'quality', uuid.uuid4().hex, old, new)
    assert delivery._inventory(tmp_path, members) == old
    assert delivery._inventory(stage, members) == new
    assert not (tmp_path / delivery.PENDING).exists()
    assert not (stage / 'previous').exists()


def test_workspace_video_never_guesses_between_references(tmp_path):
    from mainscripts.VideoEd import _wildcard_video
    (tmp_path / 'data_dst.abc').write_bytes(b'other')
    with pytest.raises(FileNotFoundError):
        delivery.workspace_video(tmp_path, 'data_dst')
    reference = tmp_path / 'data_dst.NUT'
    reference.write_bytes(b'reference')
    assert _wildcard_video(tmp_path / 'data_dst.*') == reference
    (tmp_path / 'data_dst.mp4').write_bytes(b'additional')
    with pytest.raises(ValueError, match='Multiple'):
        _wildcard_video(tmp_path / 'data_dst.*')
    with pytest.raises(ValueError, match='Multiple'):
        delivery.deliver(tmp_path, 'quality', FFMPEG, FFPROBE)
    assert not list(tmp_path.glob('result*'))


def test_material_intent_blocks_native_delivery_and_same_side_batch(tmp_path):
    from core.faceset_transaction import _mutation_guard, TransactionConflict
    runtime = tmp_path / '.webui'
    runtime.mkdir()
    (runtime / 'material-intent-dst.json').write_bytes(b'{}')
    (tmp_path / 'data_dst.mp4').write_bytes(b'reference')
    with pytest.raises(ValueError, match='Pending'):
        delivery.deliver(tmp_path, 'standard', FFMPEG, FFPROBE)
    for side in ('src', 'dst'):
        (tmp_path / ('data_' + side)).mkdir()
    with _mutation_guard((tmp_path / 'data_src').resolve()):
        pass
    with pytest.raises(TransactionConflict, match='material'), _mutation_guard((tmp_path / 'data_dst').resolve()):
        pytest.fail('pending side should remain occupied')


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


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows share-delete semantics')
@pytest.mark.parametrize('recovery', [False, True])
def test_delivery_temporary_windows_reader(tmp_path, monkeypatch, recovery):
    job = staged(tmp_path, 'standard')
    root, stage, mode, token, old, new = job
    if recovery:
        interrupt_at(monkeypatch, job, 2, crash=True)
    target = root / 'result.mp4'
    replace = os.replace
    failures = []
    # Keep a genuine non-share-delete handle until Windows actually refuses
    # the first replacement. Only the reader goes away, the error propagates.
    with target.open('rb') as reader:
        def guarded_replace(source, destination):
            try:
                replace(source, destination)
            except PermissionError as error:
                if destination == target and not reader.closed:
                    failures.append(error.winerror)
                    reader.close()
                raise

        monkeypatch.setattr(os, 'replace', guarded_replace)
        if recovery:
            assert delivery.recover_delivery(root) is True
        else:
            delivery._commit(*job)
    assert len(failures) == 1 and failures[0] in (5, 32, 33)
    assert delivery._inventory(root, new) == (old if recovery else new)
    assert delivery._inventory(root / ('.video-export-backup-' + token), new) == old
    assert not (root / delivery.PENDING).exists()


@pytest.mark.parametrize('conflict', ['persistent', 'destination', 'stage', 'other-error'])
def test_delivery_retry_rechecks_files_and_keeps_a_rollback_path(tmp_path, monkeypatch, conflict):
    job = staged(tmp_path, 'standard')
    root, stage, mode, token, old, new = job
    target = root / 'result_mask.mp4'
    source = stage / target.name
    replace = os.replace
    attempts, waits = [], []

    def locked(origin, destination):
        if origin == source:
            attempts.append(origin)
            error = PermissionError('reader still open')
            error.winerror = 19 if conflict == 'other-error' else 32
            raise error
        replace(origin, destination)

    def changed_while_waiting(seconds):
        waits.append(seconds)
        if conflict in ('destination', 'stage'):
            (target if conflict == 'destination' else source).write_bytes(b'changed elsewhere')

    monkeypatch.setattr(os, 'replace', locked)
    monkeypatch.setattr(delivery.time, 'sleep', changed_while_waiting)
    with pytest.raises(ValueError if conflict in ('destination', 'stage') else PermissionError):
        delivery._commit(*job)
    assert len(attempts) == (6 if conflict == 'persistent' else 1)
    assert waits == {'persistent': [.01, .02, .04, .08, .16], 'other-error': []}.get(conflict, [.01])
    assert delivery._inventory(root / ('.video-export-backup-' + token), new) == old
    if conflict == 'destination':
        assert target.read_bytes() == b'changed elsewhere'
        assert (root / delivery.PENDING).exists()
        with pytest.raises(ValueError, match='externally'):
            delivery.recover_delivery(root)
    else:
        assert delivery._inventory(root, new) == old
        assert not (root / delivery.PENDING).exists()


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


def isolated_encoder(tmp_path, main=DFL / 'main.py'):
    # Always import the copied modules. The source tree's paths.mjs resolves
    # the active project on import, even for a standalone command.
    webui = tmp_path / 'webui'
    for name in ('shared', 'server'):
        shutil.copytree(ROOT / 'webui' / name, webui / name)
    paths = dict(repositoryRoot=str(tmp_path), dflMain=str(main), workspaceRoot=str(tmp_path),
                 webuiRoot=str(webui), runtimeRoot=str(tmp_path / '.webui'),
                 python=sys.executable, ffmpeg=str(FFMPEG), ffprobe=str(FFPROBE))
    config = webui / 'server/paths.mjs'
    config.rename(config.with_name('fixture-paths.mjs'))
    config.write_text("export * from './fixture-paths.mjs';\nexport const PATHS = " + json.dumps(paths), encoding='utf-8')
    return webui / 'server/encode-mp4.mjs'


@pytest.mark.skipif(not FFMPEG.is_file() or not FFPROBE.is_file() or not NODE.is_file(), reason='project runtimes required')
@pytest.mark.parametrize('directory', ['data_dst/aligned', 'custom-dst'])
def test_node_refuses_aligned_change_after_encoding_before_replacement(tmp_path, merged, directory):
    # Inject a concurrent edit at the last check, after real FFmpeg encoding,
    # frame verification and staging of all previous output bytes.
    main = tmp_path / 'fixture_main.py'
    main.write_text(f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(DFL)!r})
from core import video_delivery
verify = video_delivery._verify_web_source
def change():
    import os
    face = Path({directory!r}) / 'face.jpg'
    before = face.stat()
    face.write_bytes(b'modified')
    os.utime(face, ns=(before.st_atime_ns, before.st_mtime_ns))
    verify()
video_delivery._verify_web_source = change
video_delivery.deliver(Path.cwd(), 'standard', {str(FFMPEG)!r}, {str(FFPROBE)!r})
""", encoding='utf-8')
    runner = isolated_encoder(tmp_path, main)
    face = tmp_path / directory / 'face.jpg'
    face.parent.mkdir()
    face.write_bytes(b'original')
    os.utime(face, (1700000000, 1700000000))
    # Use the actual WebUI commitment and origin format in the isolated tree.
    subprocess.run([NODE, '--input-type=module', '-e', f"""
import {{ projectStamp, recordOrigin, saveState }} from './webui/server/lineage.mjs';
import {{ captureMergeSource }} from './webui/server/merge-source.mjs';
const {{source}} = await captureMergeSource({directory!r});
await saveState("merge-source.json",{{jobId:"test-merge",sha256:source.sha256}});
await recordOrigin({{commandId:"merge.me",inputStamp:{{...await projectStamp(),merged:null}},id:"test-merge",
  state:"succeeded",mergeSource:source,parameters:{{dstFaceset:{directory!r}}}}});
"""], cwd=tmp_path, check=True, timeout=20)
    old = {name: b'previous ' + name.encode() for name in delivery._members('standard')}
    for name, data in old.items():
        (tmp_path / name).write_bytes(data)
    result = subprocess.run([NODE, runner, 'standard'], capture_output=True, timeout=60)
    assert result.returncode != 0
    assert b'Video source verification failed before publication' in result.stderr, result.stderr
    assert face.read_bytes() == b'modified'
    assert face.stat().st_mtime_ns == 1700000000000000000
    assert {name: (tmp_path / name).read_bytes() for name in old} == old
    assert not (tmp_path / delivery.PENDING).exists()
    assert not list(tmp_path.glob('.video-export-backup-*'))


@pytest.mark.skipif(not FFMPEG.is_file() or not FFPROBE.is_file() or not NODE.is_file(), reason='project runtimes required')
@pytest.mark.parametrize('mode', list(delivery.MODES))
def test_node_to_python_grouped_vfr_export_and_full_decode(tmp_path, merged, mode):
    runner = isolated_encoder(tmp_path)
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
    (tmp_path / 'release').mkdir()
    for name in ('version.mjs', 'version.json'):
        shutil.copyfile(ROOT / 'release' / name, tmp_path / 'release' / name)
    validator = tmp_path / 'verify-pair.mjs'
    validator.write_text("""
import { checkDelivery } from './webui/server/delivery-center.mjs';
for (const ext of process.argv.slice(2)) {
  const report = await checkDelivery(ext);
  if (!report.batchVerified || report.mask.audio) throw Error('Incomplete native pair binding');
}
""", encoding='utf-8')
    subprocess.run([NODE, validator, *delivery.MODES[mode]], check=True, timeout=60)
    assert group['mode'] == mode and group['videos'] == list(videos)
    assert group['referenceSha256'] == file_sha256(tmp_path / 'data_dst.nut')
    assert group['schemaVersion'] == 2 and group['sequenceSha256'] == merged.verification['sequenceSha256']
    backup = tmp_path / ('.video-export-backup-' + group['id'])
    assert {name: (backup / name).read_bytes() for name in old} == old
    for name, report in reports.items():
        path = tmp_path / name
        proof = report['verification']
        mask = name.startswith('result_mask.')
        assert report['delivery'] == group
        assert report['deliveryMember'] == {'name': name, 'role': 'mask' if mask else 'video',
                                             'sha256': proof['outputSha256']}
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
def test_standard_pair_bounds_each_codec_pool_and_preserves_nvenc_fallback(tmp_path, merged, monkeypatch):
    from core import media_timeline
    commands = []
    original = media_timeline.run

    def record(args):
        commands.append(args.copy())
        if 'h264_nvenc' in args:
            raise RuntimeError('simulated unavailable hardware')
        return original(args)

    monkeypatch.setattr(media_timeline, 'run', record)
    monkeypatch.setattr(media_timeline.os, 'cpu_count', lambda: 24)
    monkeypatch.setenv('DFL_NVENC', '1')
    delivery.deliver(tmp_path, 'standard', FFMPEG, FFPROBE, bitrate=23)
    hardware, = [cmd for cmd in commands if 'h264_nvenc' in cmd]
    assert '-threads:v' not in hardware[hardware.index('h264_nvenc'):]
    assert '-x264-params' not in hardware
    assert hardware[hardware.index('-b:v') + 1] == '23M'
    software = [cmd for cmd in commands if 'libx264' in cmd]
    assert len(software) == 2
    for cmd in software:
        assert cmd[cmd.index('-filter_threads') + 1] == '4'
        assert cmd[cmd.index('-x264-params') + 1].startswith('fps=')
        assert cmd.index('-threads:v') < cmd.index('-i')
        assert [cmd[i + 1] for i, word in enumerate(cmd) if word == '-threads:v'] == [
            '4', '6' if '-crf' in cmd else '12']
        if '-crf' in cmd:
            assert cmd[cmd.index('-crf') + 1] == '0' and '-c:a' not in cmd
        else:
            assert cmd[cmd.index('-b:v') + 1] == '23M' and 'aac' in cmd
    decoded = [cmd for cmd in commands if '-show_frames' in cmd]
    assert len(decoded) == 2 and all(cmd[cmd.index('-threads') + 1] == '6' for cmd in decoded)
    monkeypatch.setattr(media_timeline.os, 'cpu_count', lambda: 2)
    assert media_timeline._h264_threads(False) == media_timeline._h264_threads(True) == (2, 2)


@pytest.mark.skipif(not FFMPEG.is_file() or not FFPROBE.is_file(), reason='project FFmpeg required')
def test_group_binds_reference_hash_to_manifest_before_encoding(tmp_path, merged, monkeypatch):
    reference = tmp_path / 'data_dst.nut'
    assert merged.source_video_sha256 == file_sha256(reference)
    reference.write_bytes(b'wrong source audio')
    monkeypatch.setattr(delivery, 'encode_sequence', lambda *a, **kw: pytest.fail('started with wrong reference'))
    with pytest.raises(ValueError, match='differs from the frame manifest'):
        delivery.deliver(tmp_path, 'standard', FFMPEG, FFPROBE)
    assert not list(tmp_path.glob('result*'))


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


def test_failed_pair_joins_sibling_before_removing_stage(tmp_path, merged, monkeypatch):
    from threading import Event
    mask_started, video_failed, mask_finished = Event(), Event(), Event()
    monkeypatch.setattr(delivery.os, 'cpu_count', lambda: 8)
    monkeypatch.delenv('DFL_SERIAL_DELIVERY', raising=False)
    job = staged(tmp_path, 'standard')

    def encode(images, target, *args, **kwargs):
        if target.name == 'result.mp4':
            assert mask_started.wait(5)
            video_failed.set()
            raise RuntimeError('video leg failed')
        mask_started.set()
        assert video_failed.wait(5)
        target.write_bytes(b'unpublished')
        mask_finished.set()
        raise RuntimeError('mask leg ended')

    monkeypatch.setattr(delivery, 'encode_sequence', encode)
    with pytest.raises(RuntimeError, match='video leg failed'):
        delivery.deliver(tmp_path, 'standard', FFMPEG, FFPROBE)
    assert mask_finished.is_set()
    assert delivery._inventory(tmp_path, job[-1]) == job[-2]
    assert not (tmp_path / delivery.PENDING).exists()
    assert not list(tmp_path.glob('.video-delivery-*/result_mask.mp4'))
