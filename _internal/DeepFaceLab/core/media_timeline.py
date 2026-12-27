"""Independent FFmpeg media contract: rational source timing and RGB round trips.

No source-video colour accuracy is inferred from successful decoding. The
working representation is FFmpeg-decoded RGB8, not a claim of calibrated sRGB.
"""
import argparse
from bisect import bisect_left
from contextlib import nullcontext
import hashlib
import json
import os
import re
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

if __package__:
    from .merge_sequence import MANIFEST_NAME, bind_timeline, check_order, frame_inventory, frame_key, read_timeline, validate_encode_inputs
else:  # This module is also the standalone extraction CLI.
    from merge_sequence import MANIFEST_NAME, bind_timeline, check_order, frame_inventory, frame_key, read_timeline, validate_encode_inputs
COLOR_FIELDS = ('pix_fmt', 'color_range', 'color_space', 'color_transfer', 'color_primaries', 'chroma_location')


def file_sha256(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run(args):
    result = subprocess.run([str(item) for item in args], capture_output=True, timeout=3600)
    if result.returncode:
        raise RuntimeError('FFmpeg media operation failed: ' + result.stderr.decode('utf-8', 'replace')[-4000:])
    return result.stdout


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def probe_timeline(source, ffprobe):
    # The first audio packet determines whether lossless stream copy is safe.
    # Collect it with the stream headers, keeping the separate video-only
    # decode below (decoding every audio track here would scale with duration).
    data = json.loads(run([ffprobe, '-v', 'error', '-show_streams', '-show_packets',
                           '-read_intervals', '%+#128', '-show_entries', 'stream:packet=stream_index,pts',
                           '-of', 'json', source]))
    video = next((stream for stream in data['streams'] if stream['codec_type'] == 'video'), None)
    if video is None:
        raise ValueError('Source contains no video stream')
    tb = Fraction(video['time_base'])
    if tb <= 0:
        raise ValueError('Source has no valid video time base')
    # ffprobe otherwise decodes H.264 in one thread. Keep a small frame pool
    # even when reading back both outputs of a high-resolution delivery.
    threads = ['-threads', str(min(6, os.cpu_count() or 1))] if video.get('codec_name') == 'h264' else []
    decoded = json.loads(run([ffprobe, '-v', 'error', *threads, '-select_streams', 'v:0', '-show_frames', '-show_entries',
                              'frame=pts,best_effort_timestamp,duration,width,height,pix_fmt,color_range,color_space,color_transfer,color_primaries',
                              '-of', 'json=compact=1', source])).get('frames', [])
    frames, previous = [], None
    for index, frame in enumerate(decoded):
        if frame.get('color_transfer') in ('smpte2084', 'arib-std-b67') or frame.get('color_primaries') == 'bt2020':
            raise ValueError('HDR/wide-gamut frame colours require an explicit transform; RGB8 extraction is blocked')
        if 'pts' not in frame:
            raise ValueError('Decoded source frame lacks an original integer PTS; guessed timestamps are not accepted')
        pts = int(frame['pts'])
        if previous is not None and pts <= previous:
            raise ValueError('Decoded source PTS must increase strictly')
        previous = pts
        frames.append({'sourceFrameIndex': index, 'pts': pts, 'timeBase': [tb.numerator, tb.denominator],
                       'durationPts': int(frame['duration']) if int(frame.get('duration', 0)) > 0 else None,
                       'width': frame.get('width'), 'height': frame.get('height'),
                       'color': {field: frame.get(field, video.get(field, 'unknown')) for field in COLOR_FIELDS}})
    if not frames:
        raise ValueError('Source contains no decoded frames')
    known = all(video.get(key) not in (None, 'unknown', 'unspecified') for key in ('color_space', 'color_transfer', 'color_primaries', 'color_range'))
    hdr = video.get('color_transfer') in ('smpte2084', 'arib-std-b67') or video.get('color_primaries') == 'bt2020'
    if hdr:
        raise ValueError('HDR/wide-gamut sources require an explicit implemented colour transform; RGB8 extraction is blocked')
    first_audio_pts = {}
    audio_indices = {s['index'] for s in data['streams'] if s['codec_type'] == 'audio'}
    for packet in data.get('packets', []):
        if packet['stream_index'] in audio_indices:
            first_audio_pts.setdefault(packet['stream_index'], packet.get('pts'))
    for index in sorted(audio_indices - first_audio_pts.keys()):
        # An earlier track may fill an entire audio-only packet window before
        # a delayed track starts. Ask only for that missing stream's first packet.
        packets = json.loads(run([ffprobe, '-v', 'error', '-select_streams', str(index), '-show_packets',
                                  '-read_intervals', '%+#1', '-show_entries', 'packet=stream_index,pts',
                                  '-of', 'json', source])).get('packets', [])
        if packets and packets[0]['stream_index'] == index:
            first_audio_pts[index] = packets[0].get('pts')
    return {'schemaVersion': 1, 'product': 'DFL-PT-WEBUI', 'kind': 'decoded-video-timeline',
            'source': {'name': Path(source).name, 'bytes': Path(source).stat().st_size, 'sha256': file_sha256(source)},
            'video': {key: video.get(key) for key in ('index', 'codec_name', 'time_base', 'start_pts', 'duration_ts', 'width', 'height', 'sample_aspect_ratio', *COLOR_FIELDS)},
            'colorContract': {'workingFormat': 'rgb24', 'conversion': 'ffmpeg-swscale-source-tags-to-rgb8',
                              'sourceTagsComplete': known, 'sourceColorAccuracyVerified': False,
                              'transferConvertedToSrgb': False, 'unknownTagsPolicy': 'recorded-ffmpeg-defaults-not-color-accuracy'},
            'audio': [{**{key: stream.get(key) for key in ('index', 'codec_name', 'sample_fmt', 'sample_rate', 'channels', 'channel_layout', 'time_base', 'start_pts', 'duration_ts', 'tags')},
                       'firstPacketPts': first_audio_pts.get(stream['index'])}
                      for stream in data['streams'] if stream['codec_type'] == 'audio'], 'sourceFrameCount': len(frames), 'frames': frames}


def verified_terminal_pts(timeline):
    """Use an observed final-frame or stream duration; never guess a tail."""
    last = timeline['frames'][-1]
    duration = last.get('durationPts')
    if isinstance(duration, int) and not isinstance(duration, bool) and duration > 0:
        return last['pts'] + duration, 'last-frame-duration'
    video = timeline['video']
    if video.get('duration_ts') is not None and video.get('start_pts') is not None:
        end = int(video['start_pts']) + int(video['duration_ts'])
        if end > last['pts']:
            return end, 'stream-integer-duration'
    raise ValueError('Terminal source frame has no proven integer duration; guessed tail timing is refused')


def _selection_batches(timeline, segments):
    """Decode ordered non-overlapping cuts together, bounded for Windows command lines."""
    frames = timeline['frames']
    tb = Fraction(*frames[0]['timeBase'])
    first_time = frames[0]['pts'] * tb
    batch = []
    for index, segment in enumerate(segments or [None]):
        begin, finish = 0, len(frames)
        prefix = f's{index + 1:03d}_' if segment else ''
        if segment:
            start, end = first_time + Fraction(str(segment['start'])), first_time + Fraction(str(segment['end']))
            frame_range = segment.get('sourceFrameRange')
            if frame_range:
                begin, finish = frame_range['startIndex'], frame_range['endIndexExclusive']
                if (frame_range['sourceSha256'] != timeline['source']['sha256']
                    or isinstance(begin, bool) or isinstance(finish, bool) or not isinstance(begin, int) or not isinstance(finish, int)
                    or not 0 <= begin < finish <= len(timeline['frames'])):
                    raise ValueError('Scene segment does not match the original source frame range')
                end_pts = timeline['frames'][finish]['pts'] if finish < len(timeline['frames']) else verified_terminal_pts(timeline)[0]
                if (frame_range['timeBase'] != frames[begin]['timeBase'] or frame_range['startPts'] != frames[begin]['pts']
                    or frame_range['endPts'] != end_pts
                    or abs(float((frame_range['startPts'] * tb) - start)) > 1e-9
                    or abs(float((frame_range['endPts'] * tb) - end)) > 1e-9):
                    raise ValueError('Scene segment PTS/seconds disagree; edited boundaries require manual frame selection')
            else:
                # probe_timeline guarantees strictly increasing integer PTS on one time base.
                begin = bisect_left(frames, start / tb, key=lambda frame: frame['pts'])
                finish = bisect_left(frames, end / tb, key=lambda frame: frame['pts'])
            if begin >= finish:
                raise ValueError('Selected segment contains no original frames')
        if batch and (begin < batch[-1][1] or len(batch) == 64):
            yield batch
            batch = []
        batch.append((begin, finish, index, prefix))
    if batch:
        yield batch


def extract_frames(source, output, ffmpeg, ffprobe, extension='png', fps=0, segments=None):
    """Drop-only sampling keeps real source PTS and never invents duplicate frames."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # Hardware requests never mix partially decoded CUDA frames with the
    # software retry. Preserve the same source-time validation in both paths.
    if os.environ.get("DFL_NVDEC") == "1" and not any(output.iterdir()):
        with tempfile.TemporaryDirectory(dir=output, prefix='.nvdec-') as stage:
            try:
                timeline = _extract_frames(source, Path(stage), ffmpeg, ffprobe, extension, fps, segments, True)
            except RuntimeError as error:
                print(f'[NVDEC] retrying software decode: {error}', flush=True)
            else:
                for path in Path(stage).iterdir():
                    if (output / path.name).exists():
                        raise FileExistsError(path.name)
                    path.rename(output / path.name)
                return timeline
    return _extract_frames(source, output, ffmpeg, ffprobe, extension, fps, segments, False)


def _extract_frames(source, output, ffmpeg, ffprobe, extension, fps, segments, hardware):
    if extension not in ('png', 'jpg') or float(fps) < 0 or float(fps) > 240:
        raise ValueError('Unsupported extraction format or FPS')
    timeline = probe_timeline(source, ffprobe)
    if hardware:
        codec = timeline['video'].get('codec_name')
        if (codec not in ('h264', 'hevc', 'av1', 'vp9') or
                any(f['color']['pix_fmt'] != 'yuv420p' for f in timeline['frames'])):
            raise RuntimeError('unsupported NVDEC source codec or pixel format')
        timeline['decoder'] = codec + '_cuvid'
    source_frames = {frame['pts']: frame for frame in timeline['frames']}
    selected_frames = []
    for batch in _selection_batches(timeline, segments):
        filters = []
        if segments:
            # Integer frame indices keep cuts exact. Stop decoding after the last cut.
            filters.append(f'trim=end_frame={batch[-1][1]}')
            filters.append('select=' + '+'.join(f'between(n\\,{a}\\,{b-1})' for a, b, _, _ in batch))
        if float(fps):
            # n here counts frames *after* cutting. Restart sampling on each
            # segment's first frame, exactly as independent FFmpeg runs do.
            resets = []
            offset = 0
            for a, b, _, _ in batch:
                resets.append(f'eq(n\\,{offset})')
                offset += b - a
            filters.append(f"select=if({'+'.join(resets)}\\,1\\,gte(t-prev_selected_t\\,{1 / float(fps):.12f}))")
        if hardware:
            filters.append('format=yuv420p')
        filters.extend(('showinfo=checksum=0', 'format=rgb24'))
        grouped = len(batch) > 1
        if grouped:
            prefixes = tuple(cut[3] for cut in batch)
            if any(p.name.lower().startswith(prefixes) for p in output.glob('*.' + extension)):
                raise FileExistsError('Selected segments already contain extracted images')
        prefix = '' if grouped else batch[0][3]
        stage = tempfile.TemporaryDirectory(dir=output, prefix='.frame-batch-') if grouped else nullcontext(output)
        with stage as folder, tempfile.TemporaryFile() as log:
            args = [str(ffmpeg), '-hide_banner', '-nostdin', '-copyts',
                    *(['-c:v', timeline['decoder']] if hardware else []), '-i', str(source), '-map', '0:v:0', '-an',
                    '-vf', ','.join(filters), '-fps_mode', 'passthrough', '-start_number', '1',
                    *(['-q:v', '2'] if extension == 'jpg' else []), str(Path(folder) / (prefix + '%05d.' + extension))]
            result = subprocess.run(args, stdout=subprocess.DEVNULL, stderr=log, timeout=3600)
            log.seek(0)
            pts = []
            errors = []
            for line in log:
                text = line.decode('utf-8', 'replace')
                match = re.search(r'\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:', text)
                if match:
                    pts.append(int(match.group(1)))
                errors.append(text)
                errors = errors[-8:]
            if result.returncode:
                raise RuntimeError('Extraction failed: ' + ''.join(errors))
            images = sorted(Path(folder).glob(prefix + '*.' + extension), key=frame_key)
            if len(images) != len(pts):
                raise RuntimeError('Extracted images and original PTS observations differ')
            segment = number = 0
            for image, timestamp in zip(images, pts):
                frame = source_frames.get(timestamp)
                if not frame:
                    raise RuntimeError('Extraction changed source PTS without a declared mapping')
                position = frame['sourceFrameIndex']
                if position >= batch[segment][1]:
                    segment += 1
                    number = 0
                if segment >= len(batch) or not batch[segment][0] <= position < batch[segment][1]:
                    raise RuntimeError('Extracted frame outside selected source range')
                begin, _, index, label = batch[segment]
                if number == 0 and position != begin:
                    raise RuntimeError('Extraction missed the first frame of a segment')
                number += 1
                if grouped:
                    target = output / f'{label}{number:05d}.{extension}'
                    # Never replace an existing image, even on a concurrent change.
                    if os.name == 'nt':
                        image.rename(target)
                    else:
                        os.link(image, target)
                    image = target
                selected_frames.append({**frame, 'file': image.name, 'imageSha256': file_sha256(image), 'segmentIndex': index})
            if not number or segment != len(batch) - 1:
                raise RuntimeError('Extraction omitted a selected segment')
    if not selected_frames:
        raise ValueError('No frames selected')
    if file_sha256(source) != timeline['source']['sha256']:
        raise RuntimeError('Source video changed during extraction; provenance cannot be published')
    timeline.update({'kind': 'extracted-frames', 'frames': selected_frames,
                     'sampling': {'requestedFps': fps, 'policy': 'original-all-frames' if not fps else 'drop-only-source-pts',
                                  'segments': segments or []}, 'imageCodecLossless': extension == 'png'})
    write_json(output / MANIFEST_NAME, timeline)
    return timeline


def verify_frame_set(directory, source, ffprobe, side):
    """Validate archived or copied frames against a fresh decode before installation."""
    paths = frame_inventory(directory)
    marker = Path(directory) / MANIFEST_NAME
    if not paths or marker.is_symlink() or not marker.is_file():
        raise ValueError('Missing frames or timeline')
    payload = json.loads(marker.read_bytes())
    reference = probe_timeline(source, ffprobe)
    if (payload.get('schemaVersion') != 1 or payload.get('kind') != 'extracted-frames'
            or payload['source']['sha256'] != reference['source']['sha256']
            or payload['sourceFrameCount'] != reference['sourceFrameCount']
            or len(payload['frames']) != len(paths)):
        raise ValueError('Timeline source or frame count changed')
    for image, row in zip(paths, payload['frames'], strict=True):
        index = row['sourceFrameIndex']
        if type(index) is not int or not 0 <= index < len(reference['frames']):
            raise ValueError('Invalid source index')
        frame = reference['frames'][index]
        if row['file'] != image.name or any(row.get(key) != frame[key] for key in ('pts', 'timeBase', 'durationPts')):
            raise ValueError('Timeline frame differs from source: ' + image.name)
        if side == 'src' and file_sha256(image) != row['imageSha256']:
            raise ValueError('Image differs from timeline: ' + image.name)
    if side == 'dst':
        bind_timeline(paths, require_all=True)
    return payload


def resolve_sequence_timeline(images, reference, ffprobe, *, reference_cache=None):
    check_order(images)
    candidates = [images[0].parent / MANIFEST_NAME, images[0].parent.parent / MANIFEST_NAME]
    for manifest in candidates:
        if manifest.exists() or manifest.is_symlink():
            if manifest == candidates[0] and images[0].parent.name.lower() in ('merged', 'merged_mask'):
                raise ValueError('A merge output must use the original DST timing manifest')
            payload, rows, _ = read_timeline(manifest, images)
            if reference and payload.get('source', {}).get('sha256') != file_sha256(reference):
                raise ValueError('Reference video differs from the frame manifest; refusing mismatched source audio')
            return payload, rows, 'frame-manifest'
    if reference:
        # A legacy delivery without a manifest otherwise decodes the same
        # reference once per output. The cache belongs to one locked delivery.
        key = Path(reference)
        if reference_cache is not None and key in reference_cache:
            payload = reference_cache[key]
            if file_sha256(reference) != payload['source']['sha256']:
                raise ValueError('Reference video changed between outputs')
        else:
            payload = probe_timeline(reference, ffprobe)
            if reference_cache is not None:
                reference_cache[key] = payload
        if len(images) != len(payload['frames']):
            raise ValueError('Reference frame count differs from images; re-extract with a timing manifest')
        if not all(image.stem.isdigit() and int(image.stem) == index for index, image in enumerate(images, 1)):
            raise ValueError('Reference timing requires an uninterrupted original numbered sequence')
        return payload, payload['frames'], 'decoded-reference-pts'
    return None, None, 'explicit-constant-fps'


def rgb_frame_hashes(ffmpeg, source, concat=False):
    args = [ffmpeg, '-v', 'error', '-nostdin']
    if concat:
        args += ['-f', 'concat', '-safe', '0']
    return _frame_digests(run(args + ['-i', source, *_RGB_PROOF]))


_RGB_PROOF = ('-map', '0:v:0', '-an', '-fps_mode', 'passthrough', '-pix_fmt', 'rgb24',
              '-f', 'framehash', '-hash', 'sha256', '-')


def _frame_digests(stdout):
    return [line.split(',')[-1].strip() for line in stdout.decode('utf-8').splitlines() if line and not line.startswith('#')]


def _audio_proof(ffmpeg, source, hash_file, origin=None, duration=None, codecs=None):
    """Read once with two independent outputs: stream hashes and decoded frame timing."""
    args = [ffmpeg, '-v', 'error', '-nostdin', '-copyts', '-i', source]
    audio = ['-map', '0:a?', '-vn']
    trim = [] if origin is None else ['-af', f'atrim=start={float(origin):.12f},asetpts=PTS-{float(origin):.12f}/TB']
    limit = [] if duration is None else ['-t', f'{float(duration):.12f}']
    args += audio
    if codecs:
        args += trim
        for index, codec in enumerate(codecs):
            args += [f'-c:a:{index}', codec]
    else:
        args += ['-c:a', 'copy']
    args += limit + ['-f', 'streamhash', '-hash', 'sha256', hash_file]
    args += audio + trim + limit
    args += ['-c:a', 'pcm_s16le', '-f', 'framehash', '-']
    bases, streams = {}, {}
    for line in run(args).decode('utf-8').splitlines():
        match = re.match(r'#tb (\d+): (\d+/\d+)', line)
        if match:
            bases[int(match[1])] = Fraction(match[2])
        elif line and not line.startswith('#'):
            index, _, pts, samples, *_ = [part.strip() for part in line.split(',')]
            index, pts, samples = int(index), int(pts), int(samples)
            stream = streams.setdefault(index, {'start': pts * bases[index], 'end': (pts + samples) * bases[index], 'samples': 0})
            stream['end'] = max(stream['end'], (pts + samples) * bases[index])
            stream['samples'] += samples
    hashes = [line.split(',')[-1].strip() for line in hash_file.read_text(encoding='utf-8').splitlines()
              if line and not line.startswith('#')]
    return hashes, [{'start': [stream['start'].numerator, stream['start'].denominator],
             'end': [stream['end'].numerator, stream['end'].denominator],
             'sampleCount': stream['samples'], 'sampleTimeBase': [bases[index].numerator, bases[index].denominator]}
            for index, stream in sorted(streams.items())]


def publish_verified_export(output, target, record):
    """Publish the video and its contract together, retaining previous results."""
    import uuid
    output, target = Path(output), Path(target)
    sidecar = Path(str(target) + '.media.json')
    staged_sidecar = output.with_name(output.name + '.media.json')
    write_json(staged_sidecar, record)
    for path in (target, sidecar):
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError('Export destination must be a regular file, not a link or directory')
    backup = target.parent / ('.video-export-backup-' + uuid.uuid4().hex)
    moved, published = [], []
    try:
        if target.exists() or sidecar.exists():
            backup.mkdir()
        for original in (target, sidecar):
            if original.exists():
                saved = backup / original.name
                original.replace(saved)
                moved.append((original, saved))
        for source, destination in ((output, target), (staged_sidecar, sidecar)):
            source.replace(destination)
            published.append((source, destination))
    except Exception:
        for source, destination in reversed(published):
            destination.replace(source)
        for original, saved in reversed(moved):
            saved.replace(original)
        raise


def _h264_threads(lossless):
    # Auto-sized decoder, filter and x264 pools multiply across the pair.
    # CRF 0 (including every mask) needs fewer in-flight frames than ABR.
    cpus = os.cpu_count() or 1
    return min(4, cpus), min(6 if lossless else 12, cpus)


def encode_sequence(images, target, ffmpeg, ffprobe, reference=None, fps=None, bitrate=16, lossless=False, include_audio=False,
                    *, merge_sequence=None, _reference_cache=None):
    """A grouped publisher may provide a snapshot and must recheck it before group commit."""
    images = [Path(image) for image in images]
    if not images:
        raise ValueError('No input images')
    destination = Path(target).resolve()
    resolved = {image: image.resolve() for image in images}
    if destination in resolved.values() or (reference and destination == Path(reference).resolve()):
        raise ValueError('An export cannot replace its source video or input images')
    sequence = validate_encode_inputs(images, merge_sequence)
    if sequence and any(path.resolve() == destination for path in sequence.hashes if path not in resolved):
        raise ValueError('An export cannot replace a member of its merge sequence')
    payload, frames, timing_source = resolve_sequence_timeline(images, reference, ffprobe, reference_cache=_reference_cache)
    # Hash the paths passed to ffconcat. The final check follows the caller's
    # original paths again, so retargeting a link cannot mislabel the export.
    input_hashes = sequence.hashes if sequence else {image: file_sha256(path) for image, path in resolved.items()}
    if not sequence and timing_source == 'frame-manifest' and (images[0].parent / MANIFEST_NAME).is_file():
        if any(frame['file'] != image.name or frame.get('imageSha256') != input_hashes[image] for image, frame in zip(images, frames)):
            raise ValueError('Source image differs from its timing manifest')
    if frames is None and (fps is None or Fraction(str(fps)) <= 0):
        raise ValueError('An explicit positive constant FPS is required without source timing')
    times = ([Fraction(frame['pts']) * Fraction(*frame['timeBase']) for frame in frames] if frames
             else [Fraction(index, 1) / Fraction(str(fps)) for index in range(len(images))])
    if any(right <= left for left, right in zip(times, times[1:])):
        raise ValueError('Sequence source times overlap or run backwards; select a continuous ordered sequence')
    origin = times[0]
    relative_times = [time - origin for time in times]
    if frames and frames[-1].get('durationPts'):
        last_duration = Fraction(frames[-1]['durationPts']) * Fraction(*frames[-1]['timeBase'])
        final_duration_policy = 'source-decoded-frame-duration'
    elif frames is None:
        last_duration = 1 / Fraction(str(fps))
        final_duration_policy = 'explicit-constant-fps'
    else:
        last_duration = times[-1] - times[-2] if len(times) > 1 else Fraction(1, 25)
        final_duration_policy = 'inferred-last-interval' if len(times) > 1 else 'inferred-single-frame-25fps'
    avi_rgb = Path(target).suffix.lower() == '.avi' and lossless
    master = (Path(target).suffix.lower() == '.nut' and lossless) or avi_rgb
    encoder_time_base = '1:1000000'
    if avi_rgb:
        # AVI can represent gaps as empty slots but always gives the last
        # decoded frame one slot. Never round VFR timestamps onto a CFR grid.
        if final_duration_policy == 'inferred-last-interval':
            last_duration = min(b - a for a, b in zip(times, times[1:]))
            final_duration_policy = 'inferred-avi-shortest-interval'
        if any(time % last_duration for time in relative_times):
            raise ValueError('AVI cannot preserve these variable frame timestamps and final duration; use NUT or MP4')
        encoder_time_base = f'{last_duration.numerator}:{last_duration.denominator}'
    with tempfile.TemporaryDirectory(prefix='.video-encode-', dir=Path(target).parent) as temporary:
        concat = Path(temporary) / 'sequence.ffconcat'
        lines = ['ffconcat version 1.0']
        microseconds = [round(time * 1000000) for time in relative_times]
        terminal_us = round((relative_times[-1] + last_duration) * 1000000)
        final_us = terminal_us - microseconds[-1]
        for index, image in enumerate(images):
            # ffconcat durations use microseconds; all cumulative PTS are rounded
            # once and their measured error is reported after muxing.
            escaped = resolved[image].as_posix().replace("'", "'\\''")
            lines.extend([f"file '{escaped}'", 'option framerate 1000000'])
            duration_us = microseconds[index + 1] - microseconds[index] if index + 1 < len(times) else final_us
            if duration_us <= 0:
                raise ValueError('Source intervals are below the supported microsecond export precision')
            lines.append(f'duration {duration_us / 1000000:.6f}')
        concat.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        output = Path(temporary) / ('result' + Path(target).suffix)
        args = [ffmpeg, '-v', 'error', '-nostdin', '-copyts']
        if not master:
            input_threads, encoder_threads = _h264_threads(lossless)
            args += ['-filter_threads', str(input_threads), '-threads:v', str(input_threads)]
        args += ['-f', 'concat', '-safe', '0', '-i', concat]
        has_audio = bool(include_audio and reference and payload and payload.get('audio'))
        complete_source = bool(frames and len(frames) == payload.get('sourceFrameCount') and frames[0]['sourceFrameIndex'] == 0)
        audio_copy = bool(master and not avi_rgb and complete_source and origin == 0 and payload.get('audio') and
                          all(audio.get('firstPacketPts') is not None and audio['firstPacketPts'] >= 0 for audio in payload['audio']))
        audio_codecs = []
        if has_audio:
            # Audio is trimmed at the original video origin, never normalized by
            # a guessed average FPS. Source PTS are retained in the sidecar.
            args += ['-i', reference]
        args += ['-map', '0:v:0']
        if has_audio:
            args += ['-map', '1:a?']
        args += ['-fps_mode', 'passthrough', '-enc_time_base', encoder_time_base]
        if master:
            args += ['-c:v', 'ffv1', '-level', '3', '-slicecrc', '1', '-pix_fmt', 'bgr0', '-color_range', 'pc', '-colorspace', 'rgb']
            output_filter = 'format=bgr0'
            output_parameters = ['range=full', 'colorspace=gbr']
        else:
            source_matrix = payload.get('video', {}).get('color_space') if payload else None
            matrix = source_matrix if source_matrix in ('bt709', 'bt470bg', 'smpte170m', 'smpte240m', 'fcc') else 'bt709'
            scale_matrix = 'bt601' if matrix in ('bt470bg', 'smpte170m') else matrix
            output_filter = f'scale=in_range=full:out_range=limited:out_color_matrix={scale_matrix},format=yuv420p'
            output_parameters = ['range=limited', f'colorspace={matrix}']
            # ffconcat's 1 MHz input clock is for precise VFR PTS. If x264 uses it
            # as a frame rate, ABR can spend the opening frames on flat gray.
            # Give only x264 a nominal rate. Leave passthrough and PTS untouched.
            rate = (len(images) / (relative_times[-1] + last_duration)).limit_denominator(1000000)
            args += ['-c:v', 'libx264', '-threads:v', str(encoder_threads),
                     '-x264-params', f'fps={rate.numerator}/{rate.denominator}',
                     '-pix_fmt', 'yuv420p', '-color_range', 'tv', '-colorspace', matrix,
                     *(['-crf', '0'] if lossless else ['-b:v', f'{bitrate}M'])]
            if Path(target).suffix.lower() in ('.mp4', '.mov'):
                # ffconcat sets the next image's PTS but the last image has no
                # successor. A 1 MHz image demuxer otherwise leaves a 1 us tail.
                # Keep packet order equal to display order for VFR durations.
                duration = f"setts=duration='if(eq(N,{len(images) - 1}),{final_us},NEXT_PTS-PTS)'"
                args += ['-video_track_timescale', '1000000', '-bf', '0', '-bsf:v', duration]
        if payload:
            for field, option in (('color_transfer', '-color_trc'), ('color_primaries', '-color_primaries')):
                value = payload.get('video', {}).get(field)
                if value and value not in ('unknown', 'unspecified'):
                    args += [option, value]
                    output_parameters.append(f'{"color_trc" if field == "color_transfer" else field}={value}')
        args += ['-vf', output_filter + ',setparams=' + ':'.join(output_parameters)]
        if has_audio:
            if audio_copy:
                args += ['-c:a', 'copy']
            else:
                args += ['-af', f'atrim=start={float(origin):.12f},asetpts=PTS-{float(origin):.12f}/TB']
                if master:
                    # A cut inside an audio packet cannot be copied accurately.
                    # Preserve decoded sample precision in PCM instead of moving
                    # the video timeline to accommodate a negative audio packet.
                    pcm = {'u8': 'pcm_u8', 's16': 'pcm_s16le', 's32': 'pcm_s32le', 's64': 'pcm_s64le', 'flt': 'pcm_f32le', 'dbl': 'pcm_f64le'}
                    for index, audio in enumerate(payload['audio']):
                        sample_format = str(audio.get('sample_fmt', '')).rstrip('p')
                        if sample_format not in pcm:
                            raise ValueError('Unsupported decoded audio precision for a trimmed RGB master')
                        audio_codecs.append(pcm[sample_format])
                        args += [f'-c:a:{index}', pcm[sample_format]]
                else:
                    args += ['-c:a', 'aac', '-b:a', '192k', '-ar', '48000']
        if has_audio and not complete_source:
            args += ['-t', f'{float(relative_times[-1] + last_duration):.12f}']
        args += ['-y', output]
        # Hash the actual decoded source in a separate, unfiltered RGB output.
        # Read the published codec back independently as before. This removes
        # a second read and decode of the full PNG sequence for each master.
        if master:
            args.extend(_RGB_PROOF)
        encoder = 'ffv1' if master else 'libx264'
        if not master and not lossless and os.environ.get("DFL_NVENC") == "1":
            hardware = args.copy()
            index = hardware.index('libx264')
            hardware[index:hardware.index('-pix_fmt', index)] = ['h264_nvenc', '-preset', 'p5', '-tune', 'hq']
            try:
                source_proof = run(hardware)
                encoder = 'h264_nvenc'
            except RuntimeError as error:
                print(f'[NVENC] retrying libx264: {error}', flush=True)
                source_proof = run(args)
        else:
            source_proof = run(args)
        observed = probe_timeline(output, ffprobe)
        # FFmpeg may exit successfully and omit an audio stream when a cut
        # contains no samples from it. Fail before publishing either file.
        expected_audio = len(payload['audio']) if has_audio else 0
        if len(observed['audio']) != expected_audio or any(
                track['firstPacketPts'] is None for track in observed['audio']):
            raise RuntimeError('Export audio track count or first packet differs from the request. '
                               'Check that the selected video range contains audio from every track. '
                               'Output was not published.')
        if len(observed['frames']) != len(images):
            raise RuntimeError('Export frame count changed; output was not published')
        errors = [abs(Fraction(frame['pts']) * Fraction(*frame['timeBase']) - expected)
                  for frame, expected in zip(observed['frames'], relative_times)]
        tolerance = Fraction(0) if avi_rgb else max(Fraction(1, 1000000), Fraction(observed['video']['time_base']))
        if max(errors) > tolerance:
            raise RuntimeError('Export PTS differ from recorded timeline beyond container precision')
        tail_error = None
        if avi_rgb or Path(target).suffix.lower() in ('.mp4', '.mov'):
            terminal_pts, _ = verified_terminal_pts(observed)
            timebase = Fraction(observed['video']['time_base'])
            end = terminal_pts * timebase
            tail_error = abs(end - relative_times[-1] - last_duration)
            if tail_error > tolerance:
                raise RuntimeError('Export final frame duration differs from recorded timeline')
            video = observed['video']
            if video.get('duration_ts') is not None and abs(
                    (int(video.get('start_pts') or 0) + int(video['duration_ts'])) * timebase - end) > tolerance:
                raise RuntimeError('Video stream duration does not match the final decoded frame')
        rgb_verified = False
        audio_verified = False
        audio_timing_verified = False
        source_audio_timing, output_audio_timing = [], []
        if master:
            source_rgb = _frame_digests(source_proof)
            rgb_verified = len(source_rgb) == len(images) and source_rgb == rgb_frame_hashes(ffmpeg, output)
            if not rgb_verified:
                raise RuntimeError('RGB master readback differs from decoded input images; output was not published')
            if has_audio:
                source_hashes, source_audio_timing = _audio_proof(
                    ffmpeg, reference, Path(temporary) / 'reference.streamhash', origin,
                    None if complete_source else relative_times[-1] + last_duration, audio_codecs)
                output_hashes, output_audio_timing = _audio_proof(ffmpeg, output, Path(temporary) / 'output.streamhash')
                audio_verified = source_hashes == output_hashes and len(source_hashes) == len(payload['audio'])
                if not audio_verified:
                    raise RuntimeError('Master audio packet readback differs from the declared source trim; output was not published')
                audio_timing_verified = len(source_audio_timing) == len(output_audio_timing) == len(payload['audio'])
                for expected, actual in zip(source_audio_timing, output_audio_timing):
                    precision = max(Fraction(*expected['sampleTimeBase']), Fraction(*actual['sampleTimeBase']))
                    audio_timing_verified &= expected['sampleCount'] == actual['sampleCount']
                    audio_timing_verified &= all(abs(Fraction(*expected[key]) - Fraction(*actual[key])) <= precision for key in ('start', 'end'))
                if not audio_timing_verified:
                    raise RuntimeError('Master decoded audio timestamps/sample count differ from the declared source trim; output was not published')
        if sequence and merge_sequence is None:
            if validate_encode_inputs(images).verification != sequence.verification:
                raise RuntimeError('Merge sequence changed during export; output provenance cannot be published')
        elif any(file_sha256(image) != input_hashes[image] for image in images):
            if merge_sequence is not None:
                # A sibling encoder may finish before this leg. Report the
                # same group conflict whether detected here or at commit.
                raise ValueError('Merge sequence mismatch during video delivery')
            raise RuntimeError('Input images changed during export; output provenance cannot be published')
        if reference and payload and file_sha256(reference) != payload['source']['sha256']:
            if merge_sequence is not None:
                raise ValueError('Reference video changed between outputs')
            raise RuntimeError('Source video changed during export; output provenance cannot be published')
        record = {'schemaVersion': 1, 'product': 'DFL-PT-WEBUI', 'kind': 'video-export', 'encoder': encoder,
                  'mode': 'ffv1-rgb-avi' if avi_rgb else 'ffv1-rgb-master' if master else 'h264-codec-lossless-yuv420p' if lossless else 'standard-h264',
                  'timingSource': timing_source, 'sourceOrigin': [origin.numerator, origin.denominator],
                  'finalDurationPolicy': final_duration_policy, 'declaredLastFrameDuration': [last_duration.numerator, last_duration.denominator],
                  'frames': [{**(frame if frames else {}), 'inputFile': image.name, 'inputImageSha256': input_hashes[image], 'outputPts': decoded['pts'], 'outputTimeBase': decoded['timeBase']}
                             for image, frame, decoded in zip(images, frames or [{}] * len(images), observed['frames'])],
                  'verification': {'frameCount': len(images), 'maxPtsErrorSeconds': float(max(errors)), 'ptsToleranceSeconds': float(tolerance),
                                   'terminalPtsErrorSeconds': float(tail_error) if tail_error is not None else None,
                                   'outputSha256': file_sha256(output),
                                   'rgbReadbackExact': rgb_verified, 'rgbDomain': 'decoded-input-image-rgb24',
                                   'audioPacketReadbackExact': audio_verified,
                                   'audioDecodedTimingVerified': audio_timing_verified,
                                   'sourceColorAccuracyVerified': False},
                  'sourceColorContract': payload.get('colorContract') if payload else None,
                  'outputColorTags': {field: observed['video'].get(field) for field in COLOR_FIELDS},
                  'audioPolicy': 'original-stream-copy' if audio_copy and has_audio else 'sample-accurate-pcm-at-video-origin' if master and has_audio else 'aac-reencode-trimmed-at-video-origin' if has_audio else 'none',
                  'audioHashDomain': 'source-coded-packets' if audio_copy else 'decoded-samples-in-recorded-pcm-format' if master and has_audio else None,
                  'sourceAudioDecodedTiming': source_audio_timing, 'outputAudioDecodedTiming': output_audio_timing,
                  'sourceAudio': payload.get('audio', []) if payload else [], 'outputAudio': observed['audio']}
        if sequence:
            record['sequenceVerification'] = sequence.verification
        publish_verified_export(output, target, record)
        return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--ffmpeg', required=True)
    parser.add_argument('--ffprobe', required=True)
    parser.add_argument('--fps', type=float, default=0)
    parser.add_argument('--segments-json')
    parser.add_argument('--verify-frames', choices=('src', 'dst'))
    arguments = parser.parse_args()
    if arguments.verify_frames:
        result = verify_frame_set(arguments.output, arguments.source, arguments.ffprobe, arguments.verify_frames)
    else:
        result = extract_frames(arguments.source, arguments.output, arguments.ffmpeg, arguments.ffprobe,
                                fps=arguments.fps, segments=json.loads(arguments.segments_json) if arguments.segments_json else None)
    print(json.dumps({'schemaVersion': result['schemaVersion'], 'frameCount': len(result['frames']), 'manifest': MANIFEST_NAME}))
