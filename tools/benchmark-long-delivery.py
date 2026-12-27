"""Time real, verified standard deliveries in private synthetic projects only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
FFMPEG = ROOT / '_internal/ffmpeg/ffmpeg.exe'
PROBE = FFMPEG.with_name('ffprobe.exe')
BACKEND = ROOT / '_internal/DeepFaceLab'
SIZES = {'1080p': '1920x1080', '4k': '3840x2160'}
FPS = 24


def sha(file):
    with file.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run(*arguments):
    subprocess.run([FFMPEG, '-v', 'error', '-xerror', '-nostdin', '-n', '-filter_threads', '4',
                    *arguments], check=True, timeout=3600)


def prepare(folder, resolution, seconds):
    # Each fixture is made in a new private directory. No workspace discovery.
    folder.mkdir()
    dimensions = SIZES[resolution]
    count = FPS * seconds
    video = folder / 'data_dst.mp4'
    frames = folder / 'data_dst'
    merged, masks = frames / 'merged', frames / 'merged_mask'
    merged.mkdir(parents=True)
    masks.mkdir()
    print(resolution, 'generating', count, 'frames with stereo audio', flush=True)
    run('-f', 'lavfi', '-i', f'testsrc2=s={dimensions}:r={FPS}:d={seconds}', '-f', 'lavfi',
        '-i', f'anoisesrc=color=pink:sample_rate=48000:amplitude=0.06:seed=1659:d={seconds}',
        '-c:v', 'libx264', '-threads', '8', '-crf', '19', '-preset', 'veryfast', '-pix_fmt', 'yuv420p',
        '-ac', '2', '-c:a', 'aac', '-b:a', '192k', video)
    print(resolution, 'decoding and generating full-resolution image sequences', flush=True)
    run('-threads', '4', '-i', video,
        '-map', '0:v:0', '-fps_mode', 'passthrough', '-q:v', '3', '-threads', '3', frames / '%06d.jpg',
        '-map', '0:v:0', '-fps_mode', 'passthrough', '-vf', 'hue=h=19,format=rgb24',
        '-compression_level', '1', '-threads', '6', merged / '%06d.png')
    run('-f', 'lavfi', '-i', f'testsrc2=s=320x180:r={FPS}:d={seconds}',
        '-vf', f'format=gray,scale={dimensions.replace("x",":")}:flags=neighbor', '-pix_fmt', 'gray',
        '-threads', '4', '-compression_level', '1', masks / '%06d.png')
    sys.path.insert(0, str(BACKEND))
    from core.media_timeline import probe_timeline
    from core.merge_sequence import bind_timeline, MANIFEST_NAME, AUDIT_NAME, validate_merge_sequence
    timeline = probe_timeline(video, PROBE)
    assert len(timeline['frames']) == count and len(timeline['audio']) == 1
    assert timeline['audio'][0]['channels'] == 2
    originals = sorted(frames.glob('*.jpg'))
    for original, frame in zip(originals, timeline['frames'], strict=True):
        frame.update(file=original.name, imageSha256=sha(original), segmentIndex=0)
    timeline.update(kind='extracted-frames', imageCodecLossless=False)
    (frames / MANIFEST_NAME).write_text(json.dumps(timeline), encoding='utf-8')
    timings, binding = bind_timeline(originals, require_all=True)
    rows = []
    for original, timing in zip(originals, timings, strict=True):
        png = original.stem + '.png'
        rows.append(dict(file=original.name, timing=timing, sourceSha256=timing['imageSha256'],
                         outputSha256=sha(merged / png), outputMaskSha256=sha(masks / png)))
    audit = dict(schemaVersion=1, kind='merge-quality-audit', status='complete', fixture='synthetic',
                 frames=rows, timeline=binding)
    (merged / AUDIT_NAME).write_text(json.dumps(audit), encoding='utf-8')
    seq = validate_merge_sequence(frames, reference=video, require_audit=True, parallel_hash=True)
    proof = dict(size=dimensions, fps=FPS, seconds=seconds, frames=count, reference=sha(video),
                 sequence=seq.verification['sequenceSha256'], audioChannels=2, sampleRate=48000)
    (folder / 'fixture.json').write_text(json.dumps(proof), encoding='utf-8')
    print(resolution, 'ready', proof, flush=True)
    return proof


def verify(trial, proof):
    """Independent container, duration, frame, audio and decoded picture checks."""
    import numpy as np
    batch, output = None, {}
    for name in ('result.mp4', 'result_mask.mp4'):
        path = trial / name
        mask = name == 'result_mask.mp4'
        receipt = json.loads(path.with_suffix('.mp4.media.json').read_bytes())
        meta = receipt['verification']
        assert receipt['encoder'] == 'libx264'
        assert receipt['timingSource'] == 'frame-manifest'
        assert receipt['delivery']['sequenceSha256'] == proof['sequence']
        assert receipt['delivery']['referenceSha256'] == proof['reference']
        assert receipt['sequenceVerification']['provenance'] == 'verified'
        assert receipt['deliveryMember']['role'] == ('mask' if mask else 'video')
        assert receipt['deliveryMember']['sha256'] == sha(path) == meta['outputSha256']
        assert not batch or batch == receipt['delivery']['id']
        batch = receipt['delivery']['id']
        assert meta['frameCount'] == proof['frames'] == len(receipt['frames'])
        assert max(meta['maxPtsErrorSeconds'], meta['terminalPtsErrorSeconds']) <= meta['ptsToleranceSeconds']
        streams = json.loads(subprocess.check_output(
            [PROBE, '-v', 'error', '-show_streams', '-of', 'json', path], timeout=60))['streams']
        video, = [v for v in streams if v['codec_type'] == 'video']
        assert f"{video['width']}x{video['height']}" == proof['size']
        assert int(video['nb_frames']) == proof['frames'] and video['codec_name'] == 'h264'
        assert abs(float(video['duration']) - proof['seconds']) < 1 / FPS
        audio = [a for a in streams if a['codec_type'] == 'audio']
        assert len(audio) == (0 if mask else 1)
        def decode(*args):
            return subprocess.check_output([FFMPEG, '-nostdin', '-v', 'error', '-xerror',
                                            '-threads', '4', *args, 'pipe:1'], timeout=300)
        if audio:
            a = audio[0]
            assert a['codec_name'] == 'aac' and a['channels'] == 2 and int(a['sample_rate']) == 48000
            assert abs(float(a['duration']) - proof['seconds']) < 1 / FPS
            pcm = decode('-i', path, '-map', '0:a:0', '-f', 's16le')
            signal = np.frombuffer(pcm, dtype='<i2').reshape(-1, 2)
            assert abs(len(signal) - proof['seconds']*48000) <= 2048
            for chunk in np.array_split(signal, proof['seconds']):
                assert (chunk.std(axis=0) > 1).all()
            output['audio'] = dict(codec=a['codec_name'], channels=a['channels'], rate=int(a['sample_rate']),
                                   duration=float(a['duration']), decodedSamples=len(signal),
                                   pcmSha256=hashlib.sha256(pcm).hexdigest())
        psnr = []
        for t in (0, proof['seconds']//2, proof['seconds']-1):
            reference = trial/'data_dst'/('merged_mask' if mask else 'merged')/f'{1+t*FPS:06d}.png'
            def rgb(*src):
                raw = decode(*src, '-frames:v', '1', '-pix_fmt', 'rgb24', '-f', 'rawvideo')
                assert len(raw) == video['width']*video['height']*3
                return np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
            diff = rgb('-ss', str(t), '-i', path) - rgb('-i', reference)
            psnr.append(round(float(10*np.log10(255**2 / max(float(np.mean(diff**2)), 1e-9))), 3))
        output[name] = dict(rgbSamplesPassed=min(psnr) > 20, bytes=path.stat().st_size, duration=float(video['duration']),
                            frameCount=meta['frameCount'], maxPtsError=meta['maxPtsErrorSeconds'],
                            terminalError=meta['terminalPtsErrorSeconds'], rgbSamplePsnrDb=psnr,
                            sha256=meta['outputSha256'])
    assert not (trial / '.video-delivery-pending.json').exists()
    return output


def trial_run(sample, backend, log, *, cli=False):
    from benchmark_resources import measure
    proof = json.loads((sample / 'fixture.json').read_bytes())
    with tempfile.TemporaryDirectory(dir=sample.parent, prefix='private-export-') as scratch:
        trial = Path(scratch)
        shutil.copyfile(sample / 'data_dst.mp4', trial / 'data_dst.mp4')
        shutil.copytree(sample / 'data_dst', trial / 'data_dst', copy_function=os.link)
        script = """import sys,time,json
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from core.video_delivery import deliver
workspace=Path.cwd()
assert workspace.name.startswith('private-export-')
start=time.perf_counter()
receipt=deliver(workspace, 'standard', sys.argv[2], sys.argv[3])
duration=time.perf_counter()-start
(workspace/'elapsed.json').write_text(json.dumps(dict(seconds=duration, id=receipt['id'])))
"""
        cmd = [sys.executable, '-I', '-B', '-u', '-c', script, backend, FFMPEG, PROBE]
        env = {k:v for k,v in os.environ.items() if k.upper() not in
               ('DFL_NVENC', 'DFL_SERIAL_DELIVERY', 'DFL_ENCODE_SOURCE', 'DFL_BENCH_PHASE')}
        if cli:
            # The WebUI launches main.py, which applies process scheduling
            # before delivery. A direct library call skips that step.
            env.update(DFL_FFMPEG=str(FFMPEG), DFL_FFPROBE=str(PROBE))
            cmd = [sys.executable, '-E', '-s', '-B', '-u', '-X', 'utf8', backend/'main.py',
                   'videoed', 'deliver', '--workspace', trial, '--mode', 'standard']
        with log.open('xb') as stream:
            started = time.perf_counter()
            usage = measure(cmd, trial, env, stream)
            elapsed = time.perf_counter() - started
        if not cli:
            elapsed = json.loads((trial/'elapsed.json').read_bytes())['seconds']
        output = verify(trial, proof)
        return dict(fixture=proof, entry='cli' if cli else 'library',
                    seconds=round(elapsed, 3), fps=round(proof['frames']/elapsed, 3),
                    usage=usage, verification=output)


def browser_test(sample, outdir):
    """Use the same inputs to exercise the actual wizard, job, encoder and player."""
    fixture = sample.resolve(strict=True)
    assert fixture.parent.parent == Path(tempfile.gettempdir()).resolve()
    assert fixture.name in SIZES and fixture.parent.name.startswith('dfl-delivery-samples-')
    result = (outdir / (fixture.name + '-browser.json')).resolve()
    env = {k: v for k, v in os.environ.items() if k.upper() not in
           ('DFL_NVENC', 'DFL_SERIAL_DELIVERY', 'DFL_ENCODE_SOURCE', 'DFL_BENCH_PHASE')}
    env.update(DFLSN_TEST_PYTHON=sys.executable, DFL_LONG_FIXTURE=str(fixture), DFL_LONG_RESULT=str(result))
    with result.with_suffix('.log').open('xb') as log:
        subprocess.run([ROOT / '_internal/node/bin/node.exe', 'webui/tests/run-isolated.mjs',
                        '--long-delivery', '--build', '--no-guide'], cwd=ROOT, env=env, check=True,
                       stdout=log, stderr=subprocess.STDOUT, timeout=5400)
    record = json.loads(result.read_bytes())
    print('Browser', fixture.name, record['seconds'], record['browser'], flush=True)
    return record


def retention_fixture(folder, proof):
    """Encode once. Each trial gets independent files with the same four digests."""
    from core.video_delivery import deliver
    deliver(folder, 'standard', str(FFMPEG), str(PROBE))
    verification = verify(folder, proof)
    names = ('result.mp4', 'result_mask.mp4')
    if not all(verification[name]['rgbSamplesPassed'] for name in names):
        raise ValueError('Failed reference picture check')
    hashes = {name + suffix: sha(folder / (name + suffix)) for name in names for suffix in ('', '.media.json')}
    record = dict(proof=proof, verification=verification, sha=hashes)
    (folder / 'retention-proof.json').write_text(json.dumps(record), encoding='utf-8')
    return record


def remux_retention(source, folder, repeats):
    """Stress unreceipted MP4 pairs without inventing native export evidence."""
    folder.mkdir()
    base = json.loads((source/'retention-proof.json').read_bytes())['proof']
    proof = dict(size=base['size'], seconds=base['seconds']*repeats, frames=base['frames']*repeats,
                 fps=base['fps'], repeats=repeats, nativeReceipts=False)
    hashes, streams = {}, {}
    for name in ('result.mp4', 'result_mask.mp4'):
        file = folder/name
        # Pin each boundary to the video duration, excluding AAC priming samples.
        playlist = source/(name + '.segments.ffconcat')
        with playlist.open('x', encoding='ascii') as stream:
            stream.write(f"file {name}\nduration {base['seconds']}\n" * repeats)
        # Decode and re-time audio to avoid duplicate AAC timestamps at joins.
        audio_args = ['-map', '0:a:0', '-af', f"asetpts=N/SR/TB,atrim=end={proof['seconds']}",
                      '-c:a', 'aac', '-b:a', '192k'] if name=='result.mp4' else []
        run('-f', 'concat', '-safe', '1', '-i', playlist, '-map', '0:v:0', '-c:v', 'copy', *audio_args, file)
        metadata = json.loads(subprocess.check_output([PROBE, '-v', 'error', '-show_entries',
            'stream=codec_type,codec_name,width,height,duration,channels,sample_rate,nb_frames',
            '-of', 'json', file], timeout=60))['streams']
        video, = [s for s in metadata if s['codec_type']=='video']
        assert int(video['nb_frames']) == proof['frames']
        assert f"{video['width']}x{video['height']}" == proof['size']
        assert all(abs(float(s['duration'])-proof['seconds']) < 0.1 for s in metadata), metadata
        audio = [s for s in metadata if s['codec_type']=='audio']
        if name == 'result.mp4':
            track, = audio
            assert track['channels']==2 and int(track['sample_rate'])==48000
            run('-i', file, '-map', '0:a:0', '-f', 'null', '-')
        else:
            assert not audio
        hashes[name] = sha(file)
        streams[name] = metadata
    (folder/'retention-proof.json').write_text(json.dumps(dict(proof=proof, streams=streams, sha=hashes)), encoding='utf8')


def compare_retention(samples, baseline, outdir, rounds, sizes):
    """Only the server changes. Use the same verified production client for both."""
    node = ROOT / '_internal/node/bin/node.exe'
    subprocess.run([node, 'tools/dist-provenance.mjs', 'check'], cwd=ROOT, check=True)
    outdir.mkdir(exist_ok=False)
    for size in sizes:
        shutil.copyfile(samples/size/'retention-proof.json', outdir/(size+'.json'))
    for index in range(1, rounds+1):
        for size in sizes:
            for version in (('old', 'new') if index % 2 else ('new', 'old')):
                name = f'{size}-{index}-{version}'
                result = outdir / (name+'.json')
                env = dict(os.environ, DFLSN_TEST_PYTHON=sys.executable, DFL_LONG_FIXTURE=str(samples/size),
                           DFL_LONG_RESULT=str(result), DFL_RECOVERY_BASELINE=str(baseline),
                           DFL_RECOVERY_BEFORE=str(int(version == 'old')))
                with (outdir/(name+'.log')).open('xb') as log:
                    subprocess.run([node, 'webui/tests/run-isolated.mjs', '--long-retention', '--no-guide'],
                                   cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=5400)
                row = json.loads(result.read_bytes())
                assert row['size'] == size and row['before'] == (version == 'old')
                print(name, row['metrics'], flush=True)


def compare(samples, baseline, outdir, rounds, sizes, *, cli=False):
    manifest = json.loads((baseline/'snapshot.json').read_bytes())
    for name, expected in manifest.items():
        if name.startswith('_internal/DeepFaceLab/') and sha(baseline/name) != expected:
            raise RuntimeError('Modified baseline ' + name)
    outdir.mkdir(exist_ok=False)
    audio = {}
    for i in range(rounds):
        for size in sizes:
            for before in ([True, False] if i%2 == 0 else [False, True]):
                name = f'{size}-{"old" if before else "new"}-{i+1}'
                source = baseline / '_internal/DeepFaceLab' if before else BACKEND
                print('Starting', name, time.strftime('%H:%M:%S'), flush=True)
                result = trial_run(samples/size, source, outdir/(name+'.log'), cli=cli)
                result['before'] = before
                digest = result['verification']['audio']['pcmSha256']
                assert audio.setdefault(size, digest) == digest, 'decoded audio changed between runs'
                (outdir/(name+'.json')).write_text(json.dumps(result, indent=2), encoding='utf-8')
                checks = [result['verification'][member] for member in ('result.mp4', 'result_mask.mp4')]
                print(name, result['seconds'], 's', result['usage'], [m['rgbSamplePsnrDb'] for m in checks], flush=True)
                if not before and not all(m['rgbSamplesPassed'] for m in checks):
                    raise ValueError('Decoded picture check failed: ' + name)
    return audio


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--retention', action='store_true', help='Compare WebUI retention using one native export per size')
    parser.add_argument('--remux-loops', type=int, default=0,
                        help='Also test an older MP4 pair without sidecars by remuxing the native clips N times')
    parser.add_argument('--browser', action='store_true', help='Follow paired native tests with actual WebUI exports')
    parser.add_argument('--cli', action='store_true', help='Time the complete videoed deliver command including scheduling and startup')
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--sizes', nargs='+', choices=SIZES, default=list(SIZES))
    parser.add_argument('--seconds', type=int, default=180)
    args = parser.parse_args()
    if (args.seconds < 3 or args.rounds < 1 or Path(args.baseline).name != args.baseline
            or args.baseline in ('', '.', '..')):
        parser.error('Select a local snapshot and positive rounds with at least three seconds.')
    if args.remux_loops and (not args.retention or args.remux_loops < 2):
        parser.error('--remux-loops requires --retention and at least two repetitions')
    if args.retention and (args.browser or args.cli):
        parser.error('--retention already runs the browser and times only retention')
    scratch = ROOT/'.validation'
    baseline = scratch / args.baseline
    if not (baseline/'snapshot.json').is_file():
        parser.error('Missing baseline. Use benchmark-recovery.py --capture before editing.')
    with tempfile.TemporaryDirectory(prefix='dfl-delivery-samples-') as tmp:
        samples = Path(tmp).resolve()
        for size in args.sizes:
            proof = prepare(samples/size, size, args.seconds)
            if args.retention:
                retention_fixture(samples/size, proof)
        output = scratch/time.strftime('long-%Y%m%d-%H%M%S')
        if args.retention:
            print('Output', output.name, 'retention', flush=True)
            compare_retention(samples, baseline, output, args.rounds, args.sizes)
            if args.remux_loops:
                with tempfile.TemporaryDirectory(prefix='dfl-delivery-samples-') as extra:
                    extended = Path(extra).resolve()
                    for size in args.sizes:
                        remux_retention(samples/size, extended/size, args.remux_loops)
                    compare_retention(extended, baseline, output/'remux', args.rounds, args.sizes)
            sys.exit(0)
        print('Output', output.name, 'cli' if args.cli else 'library', flush=True)
        audio = compare(samples, baseline, output, args.rounds, args.sizes, cli=args.cli)
        if args.browser:
            for size in args.sizes:
                report = browser_test(samples/size, output)
                if report['verification']['audio']['pcmSha256'] != audio[size]:
                    raise ValueError('Browser and command-line decoded audio differ: ' + size)
