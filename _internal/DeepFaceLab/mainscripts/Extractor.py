from collections import deque
from contextlib import contextmanager
import tempfile
import uuid
import hashlib
import math
import multiprocessing
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from numpy import linalg as npla

import facelib
from core import imagelib
from core import mathlib
from facelib import FaceType, LandmarksProcessor
from core.interact import interact as io
from core.joblib import Subprocessor
from core.leras import nn
from core import pathex, media_safety
from core.cv2ex import *
from DFLIMG import *

DEBUG = False


def _available_cpus():
    # cpu_count() includes CPUs unavailable to a restricted Windows job.
    count = multiprocessing.cpu_count()
    try:
        import psutil
        count = min(count, len(psutil.Process().cpu_affinity()))
    except (ImportError, AttributeError, OSError):
        pass
    except psutil.Error:
        pass
    return max(1, count)


def _extract_batch_size(vram_gb):
    # Keep the scalar path on small cards. 1 also forces the original path
    # for exact comparisons on devices with batch-dependent CUDA kernels.
    default = 4 if vram_gb >= 12 else 2 if vram_gb >= 8 else 1
    configured = os.getenv('DFL_EXTRACT_BATCH_SIZE', '').strip().lower()
    if configured in ('', 'auto'):
        return default
    if configured not in ('1', '2', '3', '4'):
        io.log_info('DFL_EXTRACT_BATCH_SIZE 仅支持 auto 或 1–4，已使用单帧推理。')
        return 1
    return min(default, int(configured))


class ExtractSubprocessor(Subprocessor):
    class Data(object):
        def __init__(self, filepath=None, rects=None, landmarks=None, landmarks_accurate=True, manual=False, force_output_path=None, final_output_files=None):
            self.filepath = filepath
            self.rects = rects or []
            self.rects_rotation = 0
            self.landmarks_accurate = landmarks_accurate
            self.manual = manual
            self.landmarks = landmarks or []
            self.force_output_path = force_output_path
            self.final_output_files = final_output_files or []
            self.faces_detected = 0
            self.landmark_provenance = None
            self.native_landmarks98 = []
            self.restoration_provenance = None

    class Cli(Subprocessor.Cli):

        def _limit_cpu_threads(self):
            if not self.cpu_threads:
                return
            import torch
            if torch.get_num_threads() > self.cpu_threads:
                torch.set_num_threads(self.cpu_threads)
            if cv2.getNumThreads() > self.cpu_threads:
                cv2.setNumThreads(self.cpu_threads)

        # override
        def on_initialize(self, client_dict):
            self.type = client_dict['type']
            self.image_size = client_dict['image_size']
            self.jpeg_quality = client_dict['jpeg_quality']
            self.face_type = client_dict['face_type']
            self.max_faces_from_image = client_dict['max_faces_from_image']
            self.device_idx = client_dict['device_idx']
            self.cpu_only = client_dict['device_type'] == 'CPU'
            self.cpu_threads = client_dict.get('cpu_threads') if self.cpu_only else None
            self.final_output_path = client_dict['final_output_path']
            self.output_debug_path = client_dict['output_debug_path']
            self.detector = client_dict.get('detector', 's3fd')
            self.landmark_model = client_dict.get('landmark_model', 'fan')
            self.source_map = client_dict.get('source_map', {})

            stdin_fd = client_dict['stdin_fd']
            if stdin_fd is not None and DEBUG:
                sys.stdin = os.fdopen(stdin_fd)

            if self.cpu_only:
                device_config = nn.DeviceConfig.CPU()
                place_model_on_cpu = True
            else:
                device_config = nn.DeviceConfig.GPUIndexes([self.device_idx])
                place_model_on_cpu = device_config.devices[0].total_mem_gb < 4

            if self.type == 'all' or 'rects' in self.type or 'landmarks' in self.type:
                nn.initialize(device_config)
            # Each spawned process otherwise starts a full Torch pool.
            self._limit_cpu_threads()

            self.log_info(f"正在运行于 {client_dict['device_name']}")

            if self.type == 'all' or 'rects' in self.type or 'landmarks' in self.type:
                from facelib.DetectorCandidates import CANDIDATE_IDS, CandidateDetector
                if self.detector in CANDIDATE_IDS:
                    self.rects_extractor = CandidateDetector(self.detector,
                        device='cpu' if place_model_on_cpu else str(nn.device))
                elif self.detector in ('s3fd', 'manual'):
                    self.rects_extractor = facelib.S3FDExtractor(place_model_on_cpu=place_model_on_cpu)
                else:
                    raise ValueError(f"Unsupported face detector: {self.detector}")

            self.tufa_extractor = None
            self.fan_identity = None
            if self.landmark_model == 'tufa' and (self.type == 'all' or self.type == 'final'):
                from facelib.LandmarkCandidates import TufaExtractor
                self.tufa_extractor = TufaExtractor(device='cpu' if place_model_on_cpu else str(nn.device))
                self._limit_cpu_threads()
            if self.type == 'all' or 'landmarks' in self.type:
                if self.tufa_extractor is not None and self.face_type < FaceType.HEAD:
                    self.landmarks_extractor = self.tufa_extractor
                else:
                    # Interactive edits and HEAD retain the existing FAN geometry.
                    self.landmarks_extractor = facelib.FANExtractor(landmarks_3D=self.face_type >= FaceType.HEAD,
                                                                    place_model_on_cpu=place_model_on_cpu)
                    self.fan_identity = self.landmarks_extractor.identity

            self.cached_image = (None, None)
            self.batch_enabled = (self.tufa_extractor is not None and not place_model_on_cpu
                                  and self.tufa_extractor.predictor.device.type == 'cuda')

        def _read_frame(self, filepath):
            cached_filepath, image = self.cached_image
            if cached_filepath != filepath:
                digest = None
                if self.type in ('all', 'final'):
                    # The source digest must refer to the bytes we decoded,
                    # including when the same frame is requested again.
                    def read_frame(path):
                        nonlocal digest
                        encoded = path.read_bytes()
                        digest = hashlib.sha256(encoded).hexdigest()
                        return encoded
                    image = cv2_imread(filepath, loader_func=read_frame)
                else:
                    image = cv2_imread(filepath)
                if image is None:
                    self.log_err(f'无法打开 {filepath}，原因：cv2_imread() 读取失败。')
                    return None, None
                image = imagelib.normalize_channels(image, 3)
                # Validated restored inputs retain the original frame canvas.
                # Cropping an odd edge would invalidate their immutable source
                # mapping and change the coordinates used during publication.
                if filepath.name not in self.source_map:
                    image = imagelib.cut_odd_image(image)
                self.cached_image = (filepath, image)
                self.frame_digest = digest
            return image, self.frame_digest

        def _infer_upright(self, images):
            rects = self.rects_extractor.extract_batch(images)
            if len(rects) != len(images):
                raise ValueError('Missing detector results')
            if self.max_faces_from_image and self.max_faces_from_image > 0:
                rects = [row[:self.max_faces_from_image] for row in rects]
            results = [(row, [], []) for row in rects]
            # Bound the face count independently of the number of frames.
            faces = [(i, box) for i, row in enumerate(rects) for box in row]
            for at in range(0, len(faces), len(images)):
                chunk = faces[at:at + len(images)]
                pairs = self.tufa_extractor.extract_and_audit_batch([(images[i], box) for i, box in chunk])
                if len(pairs) != len(chunk):
                    raise ValueError('Missing TUFA results')
                for (i, _), (points, audit) in zip(chunk, pairs):
                    results[i][1].append(points)
                    results[i][2].append(audit)
            return results

        def _process_batch(self, items):
            if not self.batch_enabled:
                return [self.process_data(item) for item in items]
            frames = [self._read_frame(item.filepath) for item in items]
            images = [frame[0] for frame in frames]
            predictions = [None] * len(items)
            # Mixed sizes change YOLO padding. Finish any scalar fallbacks from
            # the same decoded bytes, including unreadable frames and rotation.
            if all(img is not None and img.shape == images[0].shape and min(img.shape[:2]) >= 128
                   for img in images):
                import torch
                try:
                    predictions = self._infer_upright(images)
                except torch.cuda.OutOfMemoryError:
                    self.batch_enabled = False
                    self.log_info('显存不足，后续切脸使用单帧推理。')
                if not self.batch_enabled:
                    torch.cuda.empty_cache()
            # No outputs have been written before the retry boundary.
            return [self._process_frame(item, *frame, prediction)
                    for item, frame, prediction in zip(items, frames, predictions)]

        # override
        def process_data(self, data):
            if isinstance(data, list):
                return self._process_batch(data)
            if 'landmarks' in self.type and len(data.rects) == 0:
                return data
            return self._process_frame(data, *self._read_frame(data.filepath))

        def _process_frame(self, data, image, digest, prediction=None):
            if image is None:
                return data
            filepath = data.filepath

            h, w, c = image.shape

            upright = prediction is not None and bool(prediction[0])
            if upright:
                data.rects_rotation = 0
                data.rects, data.landmarks, data.native_landmarks98 = prediction
            elif 'rects' in self.type or self.type == 'all':
                data = ExtractSubprocessor.Cli.rects_stage(
                    data=data,
                    image=image,
                    max_faces_from_image=self.max_faces_from_image,
                    rects_extractor=self.rects_extractor,
                    skip_upright=prediction is not None,
                )
                # Some detectors change the Torch pool on their first predict.
                if getattr(self, 'cpu_threads', None):
                    self._limit_cpu_threads()

            if not upright and ('landmarks' in self.type or self.type == 'all'):
                data = ExtractSubprocessor.Cli.landmarks_stage(
                    data=data,
                    image=image,
                    landmarks_extractor=self.landmarks_extractor,
                    rects_extractor=self.rects_extractor,
                )

            if self.type == 'final' or self.type == 'all':
                alignment_model = 'fan3d' if self.face_type >= FaceType.HEAD else 'fan68' if data.manual or self.landmark_model == 'fan' else 'tufa68'
                if alignment_model != 'tufa68' and self.fan_identity is None:
                    # The separate manual final stage has no network of its own.
                    from facelib.LandmarkCandidates import fan_identity
                    self.fan_identity = fan_identity(self.face_type >= FaceType.HEAD)
                data.landmark_provenance = {
                    'schemaVersion': 1, 'alignmentModel': alignment_model,
                    'asset': self.tufa_extractor.identity if alignment_model == 'tufa68' else self.fan_identity,
                    'policy': 'dfl-native-68-v1', 'legacy68': {'definition': 'IBUG68', 'count': 68, 'dimensions': 2},
                    'manual': data.manual, 'depthAvailable': False,
                    'headPolicy': 'existing FAN3D heatmap model; 68 XY output; unchanged DFL HEAD alignment' if self.face_type >= FaceType.HEAD else None,
                    'processedSourceSha256': digest, 'processedCanvasWH': [w, h],
                }
                data.restoration_provenance = self.source_map.get(filepath.name)
                if self.tufa_extractor is not None and not upright:
                    data.native_landmarks98 = self.tufa_extractor.audit(image, data.rects)
                data = ExtractSubprocessor.Cli.final_stage(
                    data=data,
                    image=image,
                    face_type=self.face_type,
                    image_size=self.image_size,
                    jpeg_quality=self.jpeg_quality,
                    output_debug_path=self.output_debug_path,
                    final_output_path=self.final_output_path,
                )
            return data

        @staticmethod
        def rects_stage(data, image, max_faces_from_image, rects_extractor, *, skip_upright=False):
            h, w, c = image.shape
            if min(h, w) < 128:
                data.rects = []
            else:
                for rot in ((90, 270, 180) if skip_upright else (0, 90, 270, 180)):
                    if rot == 0:
                        rotated_image = image
                    elif rot == 90:
                        rotated_image = image.swapaxes(0, 1)[:, ::-1, :]
                    elif rot == 180:
                        rotated_image = image[::-1, ::-1, :]
                    elif rot == 270:
                        rotated_image = image.swapaxes(0, 1)[::-1, :, :]
                    rects = data.rects = rects_extractor.extract(rotated_image, is_bgr=True)
                    if len(rects) != 0:
                        data.rects_rotation = rot
                        break
                if max_faces_from_image is not None and max_faces_from_image > 0 and len(data.rects) > 0:
                    data.rects = data.rects[0:max_faces_from_image]
            return data

        @staticmethod
        def landmarks_stage(data, image, landmarks_extractor, rects_extractor):
            h, w, ch = image.shape

            if data.rects_rotation == 0:
                rotated_image = image
            elif data.rects_rotation == 90:
                rotated_image = image.swapaxes(0, 1)[:, ::-1, :]
            elif data.rects_rotation == 180:
                rotated_image = image[::-1, ::-1, :]
            elif data.rects_rotation == 270:
                rotated_image = image.swapaxes(0, 1)[::-1, :, :]

            data.landmarks = landmarks_extractor.extract(rotated_image, data.rects, rects_extractor if (data.landmarks_accurate) else None, is_bgr=True)
            if data.rects_rotation != 0:
                for i, (rect, lmrks) in enumerate(zip(data.rects, data.landmarks)):
                    new_rect, new_lmrks = rect, lmrks
                    (l, t, r, b) = rect
                    if data.rects_rotation == 90:
                        new_rect = (t, h - l, b, h - r)
                        if lmrks is not None:
                            new_lmrks = lmrks[:, ::-1].copy()
                            new_lmrks[:, 1] = h - new_lmrks[:, 1]
                    elif data.rects_rotation == 180:
                        if lmrks is not None:
                            new_rect = (w - l, h - t, w - r, h - b)
                            new_lmrks = lmrks.copy()
                            new_lmrks[:, 0] = w - new_lmrks[:, 0]
                            new_lmrks[:, 1] = h - new_lmrks[:, 1]
                    elif data.rects_rotation == 270:
                        new_rect = (w - b, l, w - t, r)
                        if lmrks is not None:
                            new_lmrks = lmrks[:, ::-1].copy()
                            new_lmrks[:, 0] = w - new_lmrks[:, 0]
                    data.rects[i], data.landmarks[i] = new_rect, new_lmrks

            return data

        @staticmethod
        def final_stage(data, image, face_type, image_size, jpeg_quality, output_debug_path=None, final_output_path=None):
            data.final_output_files = []
            filepath = data.filepath
            rects = data.rects
            landmarks = data.landmarks

            if output_debug_path is not None:
                debug_image = image.copy()

            face_idx = 0
            for source_face_idx, (rect, image_landmarks) in enumerate(zip(rects, landmarks)):
                if image_landmarks is None:
                    continue

                rect = np.array(rect)

                if face_type == FaceType.MARK_ONLY:
                    image_to_face_mat = None
                    face_image = image
                    face_image_landmarks = image_landmarks
                else:
                    image_to_face_mat = LandmarksProcessor.get_transform_mat(image_landmarks, image_size, face_type)
                    face_image = cv2.warpAffine(image, image_to_face_mat, (image_size, image_size), cv2.INTER_LANCZOS4)
                    face_image_landmarks = LandmarksProcessor.transform_points(image_landmarks, image_to_face_mat)

                    landmarks_bbox = LandmarksProcessor.transform_points([(0, 0), (0, image_size - 1), (image_size - 1, image_size - 1), (image_size - 1, 0)], image_to_face_mat, True)

                    rect_area = mathlib.polygon_area(np.array(rect[[0, 2, 2, 0]]).astype(np.float32), np.array(rect[[1, 1, 3, 3]]).astype(np.float32))
                    landmarks_area = mathlib.polygon_area(landmarks_bbox[:, 0].astype(np.float32), landmarks_bbox[:, 1].astype(np.float32))

                    if not data.manual and face_type <= FaceType.FULL_NO_ALIGN and landmarks_area > 4 * rect_area:
                        continue

                    if output_debug_path is not None:
                        LandmarksProcessor.draw_rect_landmarks(debug_image, rect, image_landmarks, face_type, image_size, transparent_mask=True)

                output_path = final_output_path
                if data.force_output_path is not None:
                    output_path = data.force_output_path

                output_filepath = output_path / f"{filepath.stem}_{face_idx}.jpg"
                cv2_imwrite(output_filepath, face_image, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])

                dflimg = DFLJPG.load(output_filepath)
                dflimg.set_face_type(FaceType.toString(face_type))
                dflimg.set_landmarks(face_image_landmarks.tolist())
                restoration = getattr(data, 'restoration_provenance', None)
                dflimg.set_source_filename(restoration['sourceFilename'] if restoration else filepath.name)
                dflimg.set_source_rect(rect)
                dflimg.set_source_landmarks(image_landmarks.tolist())
                dflimg.set_image_to_face_mat(image_to_face_mat)
                provenance = getattr(data, 'landmark_provenance', None)
                if provenance is not None:
                    dflimg.get_dict()['landmark_provenance'] = provenance
                if restoration is not None:
                    dflimg.get_dict()['restoration_provenance'] = restoration
                audits = getattr(data, 'native_landmarks98', [])
                audit = None
                if audits:
                    audit = dict(audits[source_face_idx])
                    points = np.asarray(audit['points_original'], dtype=np.float64)
                    if points.shape != (98, 2) or not np.isfinite(points).all():
                        raise ValueError('Native TUFA98 audit must retain finite WFLW98 points')
                    matrix = np.eye(3)[:2] if image_to_face_mat is None else image_to_face_mat
                    audit.update({'points_aligned': LandmarksProcessor.transform_points(points, matrix).tolist(),
                                  'aligned_canvas_wh': [face_image.shape[1], face_image.shape[0]],
                                  'source_to_aligned_affine': np.asarray(matrix).tolist(),
                                  'usage': 'native98 audit only; does not replace legacy68 or create depth/masks'})
                    dflimg.get_dict()['native_landmarks98'] = audit
                dflimg.save()
                if audit is not None:
                    from facelib.LandmarkCandidates import local_module, sha256
                    local_module('vision_assets').atomic_json(Path(str(output_filepath) + '.landmarks.json'), {
                        'schemaVersion': 1, 'aligned_filename': output_filepath.name,
                        'aligned_sha256': sha256(output_filepath), 'source_filename': dflimg.get_source_filename(),
                        'landmark_provenance': provenance, 'native_landmarks98': audit,
                        'restoration_provenance': restoration,
                    })

                data.final_output_files.append(output_filepath)
                face_idx += 1

            data.faces_detected = face_idx

            if output_debug_path is not None:
                output_debug_filepath = output_debug_path / (filepath.stem + '.jpg')
                cv2_imwrite(output_debug_filepath, debug_image, [int(cv2.IMWRITE_JPEG_QUALITY), 50])

            return data

        # overridable
        def get_data_name(self, data):
            if isinstance(data, list):
                return str(data[0].filepath)
            return data.filepath

    @staticmethod
    def get_devices_for_config(type, device_config):
        devices = device_config.devices
        cpu_only = len(devices) == 0

        if 'rects' in type or 'landmarks' in type or 'all' in type:
            if not cpu_only:
                if type == 'landmarks-manual':
                    devices = [devices.get_best_device()]

                result = []
                for device in devices:
                    result.append((device.index, 'GPU', device.name, device.total_mem_gb))
                return result
            else:
                if type == 'landmarks-manual':
                    return [(0, 'CPU', 'CPU', 0)]
                return [(i, 'CPU', f'CPU{i}', 0) for i in range(max(1, min(8, multiprocessing.cpu_count() // 2)))]

        if type == 'final':
            cpu_count = min(8, multiprocessing.cpu_count())
            return [(i, 'CPU', f'CPU{i}', 0) for i in (range(cpu_count) if not DEBUG else [0])]

        return [(0, 'CPU', 'CPU', 0)]

    # override
    def __init__(
        self,
        input_data,
        type,
        image_size,
        jpeg_quality,
        face_type,
        output_debug_path,
        max_faces_from_image=None,
        manual_window_size=1368,
        final_output_path=None,
        device_config=None,
        detector='s3fd',
        landmark_model='fan',
        source_map=None,
    ):
        if type == 'landmarks-manual':
            for x in input_data:
                x.manual = True

        self.input_data = deque(input_data)
        self.result = []
        self.type = type
        self.image_size = image_size
        self.jpeg_quality = jpeg_quality
        self.face_type = face_type
        self.max_faces_from_image = max_faces_from_image
        self.manual_window_size = manual_window_size
        self.final_output_path = final_output_path
        self.output_debug_path = output_debug_path
        self.device_config = device_config
        self.detector = detector
        self.landmark_model = landmark_model
        self.source_map = source_map or {}

        if self.device_config is None:
            self.device_config = nn.DeviceConfig.BestGPU()

        self.devices = ExtractSubprocessor.get_devices_for_config(self.type, self.device_config)
        self.cpu_threads = None
        if self.devices and self.devices[0][1] == 'CPU':
            budget = _available_cpus()
            self.devices = self.devices[:max(1, min(len(self.input_data), budget))]
            self.cpu_threads = max(1, budget // len(self.devices))

        super().__init__('Extractor', ExtractSubprocessor.Cli, 999999 if type == 'landmarks-manual' or DEBUG else 120)

    # override
    def on_clients_initialized(self):
        if self.type == 'landmarks-manual':
            self.wnd_name = 'Manual pass'
            io.named_window(self.wnd_name)
            io.capture_mouse(self.wnd_name)
            io.capture_keys(self.wnd_name)

            self.cache_original_image = (None, None)
            self.cache_image = (None, None)
            self.cache_text_lines_img = (None, None)
            self.hide_help = False
            self.landmarks_accurate = True
            self.force_landmarks = False

            self.landmarks = None
            self.x = 0
            self.y = 0
            self.rect_size = 100
            self.rect_locked = False
            self.extract_needed = True

            self.image = None
            self.image_filepath = None

        io.progress_bar(None, len(self.input_data))

    # override
    def on_clients_finalized(self):
        if self.type == 'landmarks-manual':
            io.destroy_all_windows()
        io.progress_bar_close()

    # override
    def process_info_generator(self):
        stdin_fd = sys.stdin.fileno()
        base_dict = {
            'type': self.type,
            'image_size': self.image_size,
            'jpeg_quality': self.jpeg_quality,
            'face_type': self.face_type,
            'max_faces_from_image': self.max_faces_from_image,
            'final_output_path': self.final_output_path,
            'output_debug_path': self.output_debug_path,
            'stdin_fd': stdin_fd,
            'detector': self.detector,
            'landmark_model': self.landmark_model,
            'source_map': self.source_map,
            'cpu_threads': self.cpu_threads,
        }

        for (device_idx, device_type, device_name, device_total_vram_gb) in self.devices:
            client_dict = base_dict.copy()
            client_dict['device_idx'] = device_idx
            client_dict['device_name'] = device_name
            client_dict['device_type'] = device_type
            host = {}
            if (self.type == 'all' and device_type == 'GPU' and (self.detector or '').startswith('yolo')
                    and self.landmark_model == 'tufa' and self.face_type < FaceType.HEAD):
                host['batch_size'] = _extract_batch_size(device_total_vram_gb)
            yield client_dict['device_name'], host, client_dict

    # override
    def get_data(self, host_dict):
        if self.type == 'landmarks-manual':
            need_remark_face = False
            while len(self.input_data) > 0:
                data = self.input_data[0]
                filepath, data_rects, data_landmarks = data.filepath, data.rects, data.landmarks
                is_frame_done = False

                if self.image_filepath != filepath:
                    self.image_filepath = filepath

                    if self.cache_original_image[0] == filepath:
                        self.original_image = self.cache_original_image[1]
                    else:
                        self.original_image = imagelib.normalize_channels(cv2_imread(filepath), 3)
                        self.cache_original_image = (filepath, self.original_image)

                    (h, w, c) = self.original_image.shape
                    self.view_scale = 1.0 if self.manual_window_size == 0 else self.manual_window_size / (h * (16.0 / 9.0))

                    if self.cache_image[0] == (h, w, c) + (self.view_scale, filepath):
                        self.image = self.cache_image[1]
                    else:
                        self.image = cv2.resize(self.original_image, (int(w * self.view_scale), int(h * self.view_scale)), interpolation=cv2.INTER_LINEAR)
                        self.cache_image = ((h, w, c) + (self.view_scale, filepath), self.image)

                    (h, w, c) = self.image.shape
                    sh = (0, 0, w, min(100, h))
                    if self.cache_text_lines_img[0] == sh:
                        self.text_lines_img = self.cache_text_lines_img[1]
                    else:
                        self.text_lines_img = (imagelib.get_draw_text_lines(
                            self.image,
                            sh,
                            [
                                '[L Mouse click] - lock/unlock selection. [Mouse wheel] - change rect',
                                '[R Mouse Click] - manual face rectangle',
                                '[Enter] / [Space] - confirm / skip frame',
                                '[,] [.]- prev frame, next frame. [Q] - skip remaining frames',
                                '[a] - accuracy on/off (more fps)',
                                '[h] - hide this help',
                            ],
                            (1, 1, 1),
                        ) * 255).astype(np.uint8)
                        self.cache_text_lines_img = (sh, self.text_lines_img)

                if need_remark_face:
                    need_remark_face = False
                    if len(data_rects) != 0:
                        self.rect = data_rects.pop()
                        self.landmarks = data_landmarks.pop()
                        data_rects.clear()
                        data_landmarks.clear()

                        self.rect_locked = True
                        self.rect_size = (self.rect[2] - self.rect[0]) / 2
                        self.x = (self.rect[0] + self.rect[2]) / 2
                        self.y = (self.rect[1] + self.rect[3]) / 2
                        self.redraw()

                if len(data_rects) == 0:
                    (h, w, c) = self.image.shape
                    while True:
                        io.process_messages(0.0001)

                        if not self.force_landmarks:
                            new_x = self.x
                            new_y = self.y

                        new_rect_size = self.rect_size

                        mouse_events = io.get_mouse_events(self.wnd_name)
                        for ev in mouse_events:
                            (x, y, ev, flags) = ev
                            if ev == io.EVENT_MOUSEWHEEL and not self.rect_locked:
                                mod = 1 if flags > 0 else -1
                                diff = 1 if new_rect_size <= 40 else np.clip(new_rect_size / 10, 1, 10)
                                new_rect_size = max(5, new_rect_size + diff * mod)
                            elif ev == io.EVENT_LBUTTONDOWN:
                                if self.force_landmarks:
                                    self.x = new_x
                                    self.y = new_y
                                    self.force_landmarks = False
                                    self.rect_locked = True
                                    self.redraw()
                                else:
                                    self.rect_locked = not self.rect_locked
                                    self.extract_needed = True
                            elif ev == io.EVENT_RBUTTONDOWN:
                                self.force_landmarks = not self.force_landmarks
                                if self.force_landmarks:
                                    self.rect_locked = False
                            elif not self.rect_locked:
                                new_x = np.clip(x, 0, w - 1) / self.view_scale
                                new_y = np.clip(y, 0, h - 1) / self.view_scale

                        key_events = io.get_key_events(self.wnd_name)
                        key, chr_key, ctrl_pressed, alt_pressed, shift_pressed = key_events[-1] if len(key_events) > 0 else (0, 0, False, False, False)

                        if key == ord('\r') or key == ord('\n'):
                            is_frame_done = True
                            data_rects.append(self.rect)
                            data_landmarks.append(self.landmarks)
                            break
                        elif key == ord(' '):
                            is_frame_done = True
                            break
                        elif key == ord(',') and len(self.result) > 0:
                            if self.rect_locked:
                                self.rect_locked = False
                                data_rects.append(self.rect)
                                data_landmarks.append(self.landmarks)

                            self.input_data.appendleft(self.result.pop())
                            io.progress_bar_inc(-1)
                            need_remark_face = True
                            break
                        elif key == ord('.'):
                            if self.rect_locked:
                                self.rect_locked = False
                                data_rects.append(self.rect)
                                data_landmarks.append(self.landmarks)

                            need_remark_face = True
                            is_frame_done = True
                            break
                        elif key == ord('q'):
                            if self.rect_locked:
                                self.rect_locked = False
                                data_rects.append(self.rect)
                                data_landmarks.append(self.landmarks)

                            while len(self.input_data) > 0:
                                self.result.append(self.input_data.popleft())
                                io.progress_bar_inc(1)

                            break
                        elif key == ord('h'):
                            self.hide_help = not self.hide_help
                            break
                        elif key == ord('a'):
                            self.landmarks_accurate = not self.landmarks_accurate
                            break

                        if self.force_landmarks:
                            pt2 = np.float32([new_x, new_y])
                            pt1 = np.float32([self.x, self.y])

                            pt_vec_len = npla.norm(pt2 - pt1)
                            pt_vec = pt2 - pt1
                            if pt_vec_len != 0:
                                pt_vec /= pt_vec_len

                            self.rect_size = pt_vec_len
                            self.rect = (
                                int(self.x - self.rect_size),
                                int(self.y - self.rect_size),
                                int(self.x + self.rect_size),
                                int(self.y + self.rect_size),
                            )

                            if pt_vec_len > 0:
                                lmrks = np.concatenate((np.zeros((17, 2), np.float32), LandmarksProcessor.landmarks_2D), axis=0)
                                lmrks -= lmrks[30:31, :]
                                mat = cv2.getRotationMatrix2D((0, 0), -np.arctan2(pt_vec[1], pt_vec[0]) * 180 / math.pi, pt_vec_len)
                                mat[:, 2] += (self.x, self.y)
                                self.landmarks = LandmarksProcessor.transform_points(lmrks, mat)

                            self.redraw()

                        elif self.x != new_x or self.y != new_y or self.rect_size != new_rect_size or self.extract_needed:
                            self.x = new_x
                            self.y = new_y
                            self.rect_size = new_rect_size
                            self.rect = (
                                int(self.x - self.rect_size),
                                int(self.y - self.rect_size),
                                int(self.x + self.rect_size),
                                int(self.y + self.rect_size),
                            )

                            return ExtractSubprocessor.Data(filepath, rects=[self.rect], landmarks_accurate=self.landmarks_accurate)
                else:
                    is_frame_done = True

                if is_frame_done:
                    self.result.append(data)
                    self.input_data.popleft()
                    io.progress_bar_inc(1)
                    self.extract_needed = True
                    self.rect_locked = False
        else:
            if len(self.input_data) > 0:
                count = min(len(self.input_data), host_dict.get('batch_size', 1))
                if count > 1:
                    return [self.input_data.popleft() for _ in range(count)]
                return self.input_data.popleft()

        return None

    # override
    def on_data_return(self, host_dict, data):
        if isinstance(data, list):
            self.input_data.extendleft(reversed(data))
        else:
            self.input_data.appendleft(data)

    # override
    def on_result(self, host_dict, data, result):
        if self.type == 'landmarks-manual':
            filepath, landmarks = result.filepath, result.landmarks
            if len(landmarks) != 0 and landmarks[0] is not None:
                self.landmarks = landmarks[0]
            self.redraw()
        elif isinstance(result, list):
            self.result.extend(result)
            io.progress_bar_inc(len(result))
        else:
            io.progress_bar_inc(1)
            if result is not None:
                self.result.append(result)

    # override
    def get_result(self):
        if self.landmark_model == 'tufa' and self.type in ('all', 'final') and self.input_data:
            raise RuntimeError('TUFA extraction did not complete; see worker error. No fallback was performed')
        return self.result

    def redraw(self):
        (h, w, c) = self.image.shape

        if not self.hide_help:
            image = cv2.addWeighted(self.image, 1.0, self.text_lines_img, 1.0, 0)
        else:
            image = self.image.copy()

        view_rect = (np.array(self.rect) * self.view_scale).astype(np.int32).tolist()
        view_landmarks = (np.array(self.landmarks) * self.view_scale).astype(np.int32).tolist()

        if self.rect_size <= 40:
            p1 = (self.x - self.rect_size, self.y - self.rect_size)
            p2 = (self.x + self.rect_size, self.y - self.rect_size)
            p3 = (self.x - self.rect_size, self.y + self.rect_size)

            wh = h if h < w else w
            np1 = (w / 2 - wh / 4, h / 2 - wh / 4)
            np2 = (w / 2 + wh / 4, h / 2 - wh / 4)
            np3 = (w / 2 - wh / 4, h / 2 + wh / 4)

            mat = cv2.getAffineTransform(np.float32([p1, p2, p3]) * self.view_scale, np.float32([np1, np2, np3]))
            image = cv2.warpAffine(image, mat, (w, h))
            view_landmarks = LandmarksProcessor.transform_points(view_landmarks, mat)

        landmarks_color = (255, 255, 0) if self.rect_locked else (0, 255, 0)
        LandmarksProcessor.draw_rect_landmarks(image, view_rect, view_landmarks, self.face_type, self.image_size, landmarks_color=landmarks_color)
        self.extract_needed = False

        io.show_image(self.wnd_name, image)


class DeletedFilesSearcherSubprocessor(Subprocessor):
    def __init__(self, input_paths, debug_files):
        self.input_paths = list(input_paths)
        self.deleted_filenames = set([Path(x).name.split('_')[0] for x in debug_files])
        self.result = []

        super().__init__('DeletedFilesSearcher', DeletedFilesSearcherSubprocessor.Cli)

    # override
    def on_clients_initialized(self):
        io.progress_bar(None, len(self.input_paths))

    # override
    def on_clients_finalized(self):
        io.progress_bar_close()

    # override
    def process_info_generator(self):
        base_dict = {'deleted_filenames': list(self.deleted_filenames)}
        for device_idx in range(min(8, multiprocessing.cpu_count())):
            client_dict = base_dict.copy()
            device_name = f'CPU #{device_idx}'
            client_dict['device_name'] = device_name
            yield device_name, {}, client_dict

    # override
    def get_data(self, host_dict):
        if len(self.input_paths) > 0:
            return self.input_paths.pop(0)
        return None

    # override
    def on_data_return(self, host_dict, data):
        self.input_paths.insert(0, data)

    # override
    def on_result(self, host_dict, data, result):
        if result is not None:
            self.result.append(result)
        io.progress_bar_inc(1)

    # override
    def get_result(self):
        return self.result

    class Cli(Subprocessor.Cli):
        def on_initialize(self, client_dict):
            self.deleted_filenames = set(client_dict.get('deleted_filenames', []))
            self.log_info(f"正在运行于 {client_dict.get('device_name', 'CPU')}")

        def process_data(self, filename):
            if Path(filename).name.split('_')[0] not in self.deleted_filenames:
                return filename
            return None


@contextmanager
def _extraction_outputs(output_path, debug_path, previous, previous_debug, *, replace_all):
    # Keep first-time extraction incremental. On re-extraction a failed or
    # empty detection must leave the old aligned files completely intact.
    if not previous and not previous_debug:
        yield output_path, debug_path
        return
    with tempfile.TemporaryDirectory(dir=output_path.parent, prefix='.extract-') as temp:
        aligned = Path(temp) / 'aligned'
        aligned.mkdir()
        debug = Path(temp) / 'debug'
        if debug_path is not None:
            debug.mkdir()
        yield aligned, debug
        if not any(aligned.glob('*.jpg')):
            io.log_info('没有提取到新的人脸，已保留旧文件。')
            return
        from core.faceset_transaction import recover_transaction
        group_id = uuid.uuid4().hex
        committed = []
        try:
            for folder, staged, originals in ((output_path, aligned, previous), (debug_path, debug, previous_debug)):
                if folder is not None:
                    outputs = {folder / path.name: path for path in staged.iterdir()}
                    receipt = media_safety.publish(folder, 'extract_overwrite', originals, outputs,
                                                   remove_missing=replace_all, group_id=group_id)
                    if receipt:
                        committed.append(receipt['receipt_path'])
        except BaseException:
            for path in reversed(committed):
                recover_transaction(path, withdraw_added=True)
            raise


def main(
    detector=None,
    input_path=None,
    output_path=None,
    output_debug=None,
    manual_fix=False,
    manual_output_debug_fix=False,
    manual_window_size=1368,
    face_type=None,
    max_faces_from_image=None,
    image_size=None,
    jpeg_quality=None,
    cpu_only=False,
    force_gpu_idxs=None,
    landmark_model='fan',
    source_map=None,
):

    if not input_path.exists():
        io.log_err('未找到输入目录，请确认路径存在。')
        return

    from facelib.DetectorCandidates import CANDIDATE_IDS, validate_candidate_assets
    if detector is not None and detector not in ('s3fd', 'manual', *CANDIDATE_IDS):
        raise ValueError(f"Unsupported face detector: {detector}")
    if detector in CANDIDATE_IDS and not manual_output_debug_fix:
        validate_candidate_assets(detector)

    from facelib.LandmarkCandidates import validate_landmark_assets, load_source_map
    validate_landmark_assets(landmark_model, face_type)
    if landmark_model == 'tufa' and (detector == 'manual' or detector is None or manual_fix or manual_output_debug_fix):
        # Interactive extraction may use FAN even when TUFA98 auditing is selected.
        validate_landmark_assets('fan', face_type)
    mapping_requested = source_map is not None
    source_map = load_source_map(source_map, input_path)
    if mapping_requested and any(Path(filename).name not in source_map for filename in pathex.get_image_paths(input_path)):
        raise ValueError('Every restored input image must be registered in source-map')

    output_path = media_safety.ordinary_directory(output_path)
    if not output_path.exists():
        output_path.mkdir(parents=True, exist_ok=True)

    if face_type is not None:
        face_type = FaceType.fromString(face_type)

    if face_type is None:
        if manual_output_debug_fix:
            files = pathex.get_image_paths(output_path)
            if len(files) != 0:
                dflimg = DFLIMG.load(Path(files[0]))
                if dflimg is not None and dflimg.has_data():
                    face_type = FaceType.fromString(dflimg.get_face_type())

    input_image_paths = pathex.get_image_unique_filestem_paths(input_path, verbose_print_func=io.log_info)
    output_images_paths = pathex.get_image_paths(output_path)
    output_debug_path = output_path.parent / (output_path.name + '_debug')

    continue_extraction = False
    if not manual_output_debug_fix and len(output_images_paths) > 0:
        if len(output_images_paths) > 128:
            continue_extraction = io.input_bool('是否继续提取？', True, help_message='可以从上次进度继续，但你必须再次指定与上次相同的选项。')

        if len(output_images_paths) > 128 and continue_extraction:
            try:
                input_image_paths = input_image_paths[[Path(x).stem for x in input_image_paths].index(Path(output_images_paths[-128]).stem.split('_')[0]):]
            except Exception:
                io.log_err('获取上次进度索引失败，无法继续提取。')
                return

    if output_debug is None:
        output_debug = io.input_bool(f'是否将调试图片写入 {output_debug_path.name}？', False)

    if input_path.resolve() == output_path.resolve() or (
            output_debug and input_path.resolve() == output_debug_path.resolve()):
        raise ValueError('提取结果或调试目录不能与输入目录相同。')
    for directory in (output_path, output_debug_path if output_debug else None):
        if directory is not None and directory.absolute() != directory.resolve():
            raise ValueError('提取结果或调试目录不能是链接。')
    previous = media_safety.snapshot([*output_images_paths, *output_path.glob('*.jpg.landmarks.json')])
    previous_debug = media_safety.snapshot(pathex.get_image_paths(output_debug_path)) if output_debug else {}
    replace_all = not (continue_extraction or manual_output_debug_fix)
    if previous or previous_debug:
        io.log_info(f'已有提取文件 {len(previous)} 个，目录 {output_path}')
        if previous_debug:
            io.log_info(f'已有调试图片 {len(previous_debug)} 张，目录 {output_debug_path}')
        question = ('归档并清除上述旧文件，重新提取？' if replace_all else
                    '归档并覆盖本次提取涉及的同名文件？')
        if not media_safety.confirm('extract_overwrite', question):
            return False

    device_config = nn.DeviceConfig.GPUIndexes(force_gpu_idxs or nn.ask_choose_device_idxs(choose_only_one=detector == 'manual', suggest_all_gpu=True)) if not cpu_only else nn.DeviceConfig.CPU()

    if face_type is None:
        face_type = io.input_str('人脸类型（face_type）', 'wf', ['f', 'wf', 'head'], help_message="f=full_face / wf=whole_face / head。whole_face 覆盖更完整的面部区域（含额头）；head 覆盖整个头部，但 src/dst faceset 需要 XSeg 支持。").lower()
        face_type = {'f': FaceType.FULL, 'wf': FaceType.WHOLE_FACE, 'head': FaceType.HEAD}[face_type]

    if max_faces_from_image is None:
        max_faces_from_image = io.input_int('每张图最多提取人脸数', 0, help_message='如果你在提取 SRC 时遇到单帧多人脸，建议将最大人脸数设为 3 以加速提取。0 表示不限制。')

    if image_size is None:
        image_size = io.input_int('输出图像尺寸', 512 if face_type < FaceType.HEAD else 768, valid_range=[256, 2048], help_message='输出人脸图像尺寸。请按源图可用细节选择分辨率；增强模型另用独立副本复核。')

    if jpeg_quality is None:
        jpeg_quality = io.input_int('JPEG 质量', 90, valid_range=[1, 100], help_message='JPEG 质量。质量越高，输出文件越大。')

    if detector is None:
        io.log_info('请选择检测器类型。')
        io.log_info('[0] S3FD')
        io.log_info('[1] 手动（manual）')
        detector = {0: 's3fd', 1: 'manual'}[io.input_int('', 0, [0, 1])]

    if manual_output_debug_fix:
        if not output_debug_path.exists():
            io.log_err(f'未找到 {output_debug_path}。请在“写入调试图片”开启的情况下重新提取。')
            return
        else:
            detector = 'manual'
            io.log_info('正在重新提取：仅处理在 _debug 目录中被删除的帧。')

            input_image_paths = DeletedFilesSearcherSubprocessor(input_image_paths, pathex.get_image_paths(output_debug_path)).run()
            input_image_paths = sorted(input_image_paths)
            io.log_info('找到 %d 张图片。' % (len(input_image_paths)))

    if output_debug:
        output_debug_path.mkdir(parents=True, exist_ok=True)

    with _extraction_outputs(output_path, output_debug_path if output_debug else None,
                             previous, previous_debug, replace_all=replace_all) as (aligned, debug):
        _run_extraction(input_image_paths, detector, image_size, jpeg_quality, face_type,
                        debug if output_debug else None, aligned, manual_window_size, device_config,
                        landmark_model, source_map, max_faces_from_image, manual_fix)


def _run_extraction(input_image_paths, detector, image_size, jpeg_quality, face_type,
                    output_debug_path, output_path, manual_window_size, device_config,
                    landmark_model, source_map, max_faces_from_image, manual_fix):
    images_found = len(input_image_paths)
    faces_detected = 0
    if images_found != 0:
        if detector == 'manual':
            io.log_info('正在执行手动提取...')
            data = ExtractSubprocessor([ExtractSubprocessor.Data(Path(filename)) for filename in input_image_paths], 'landmarks-manual', image_size, jpeg_quality, face_type, output_debug_path, manual_window_size=manual_window_size, device_config=device_config, landmark_model=landmark_model, source_map=source_map).run()

            io.log_info('正在执行第 3 次处理...')
            data = ExtractSubprocessor(data, 'final', image_size, jpeg_quality, face_type, output_debug_path, final_output_path=output_path, device_config=device_config, landmark_model=landmark_model, source_map=source_map).run()

        else:
            io.log_info('正在提取人脸...')
            data = ExtractSubprocessor([ExtractSubprocessor.Data(Path(filename)) for filename in input_image_paths], 'all', image_size, jpeg_quality, face_type, output_debug_path, max_faces_from_image=max_faces_from_image, final_output_path=output_path, device_config=device_config, detector=detector, landmark_model=landmark_model, source_map=source_map).run()

        faces_detected += sum([d.faces_detected for d in data])

        if manual_fix:
            if all(np.array([d.faces_detected > 0 for d in data]) == True):
                io.log_info('所有图片均已检测到人脸，无需手动修复。')
            else:
                fix_data = [ExtractSubprocessor.Data(d.filepath) for d in data if d.faces_detected == 0]
                io.log_info('正在对 %d 张图片执行手动修复...' % (len(fix_data)))
                fix_data = ExtractSubprocessor(fix_data, 'landmarks-manual', image_size, jpeg_quality, face_type, output_debug_path, manual_window_size=manual_window_size, device_config=device_config, landmark_model=landmark_model, source_map=source_map).run()
                fix_data = ExtractSubprocessor(fix_data, 'final', image_size, jpeg_quality, face_type, output_debug_path, final_output_path=output_path, device_config=device_config, landmark_model=landmark_model, source_map=source_map).run()
                faces_detected += sum([d.faces_detected for d in fix_data])

    io.log_info('-------------------------')
    io.log_info('找到图片数：          %d' % (images_found))
    io.log_info('检测到人脸数：        %d' % (faces_detected))
    io.log_info('-------------------------')
