import hashlib
import multiprocessing
import os
from pathlib import Path
import traceback
import uuid

import cv2
import numpy as np
from core import media_safety, pathex
from core.faceset_transaction import TransactionConflict, guard_media_output, preflight_replacements
from core.interact import interact as io
from core.joblib import Subprocessor
from DFLIMG import DFLIMG, DFLJPG
from facelib import FaceType, LandmarksProcessor


def _encode_image(path, pixels, metadata):
    ok, data = cv2.imencode('.jpg', pixels, [int(cv2.IMWRITE_JPEG_QUALITY), 100])
    if not ok:
        raise ValueError(f'无法编码 {path.name}')
    result = DFLJPG.load(path, loader_func=lambda _: data.tobytes())
    result.set_dict(metadata)
    return result


class FacesetResizerSubprocessor(Subprocessor):

    #override
    def __init__(self, image_paths, output_dirpath, image_size, face_type=None):
        self.image_paths = image_paths
        self.input_count = len(image_paths)
        self.output_dirpath = output_dirpath
        self.image_size = image_size
        self.face_type = face_type
        self.result = []

        super().__init__('FacesetResizer', FacesetResizerSubprocessor.Cli, 600)

    #override
    def on_clients_initialized(self):
        io.progress_bar (None, len (self.image_paths))

    #override
    def on_clients_finalized(self):
        io.progress_bar_close()

    #override
    def process_info_generator(self):
        base_dict = {'output_dirpath':self.output_dirpath, 'image_size':self.image_size, 'face_type':self.face_type}

        for device_idx in range(min(8, multiprocessing.cpu_count(), max(1, self.input_count))):
            client_dict = base_dict.copy()
            device_name = f'CPU #{device_idx}'
            client_dict['device_name'] = device_name
            yield device_name, {}, client_dict

    #override
    def get_data(self, host_dict):
        if len (self.image_paths) > 0:
            return self.image_paths.pop(0)

    #override
    def on_data_return (self, host_dict, data):
        self.image_paths.insert(0, data)

    #override
    def on_result (self, host_dict, data, result):
        io.progress_bar_inc(1)
        if result[0] == 1:
            self.result.append(result[1:])

    #override
    def get_result(self):
        return self.result

    class Cli(Subprocessor.Cli):

        #override
        def on_initialize(self, client_dict):
            self.output_dirpath = client_dict['output_dirpath']
            self.image_size = client_dict['image_size']
            self.face_type = client_dict['face_type']
            self.log_info (f"运行设备：{ client_dict['device_name'] }")

        #override
        def process_data(self, request):
            filepath, digest = request
            try:
                data = filepath.read_bytes()
                if hashlib.sha256(data).hexdigest() != digest:
                    raise TransactionConflict('缩放前原图已变化')
                dflimg = DFLIMG.load(filepath, loader_func=lambda _: data)
                if dflimg is None or not dflimg.has_data():
                    self.log_err (f"{filepath.name} 不是 DFL 图片文件")
                else:
                    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
                    h,w = img.shape[:2]
                    if h != w:
                        raise Exception(f'宽高不相等（w != h）：{filepath}')

                    image_size = self.image_size
                    face_type = self.face_type
                    output_filepath = self.output_dirpath / filepath.name

                    if face_type is not None:
                        lmrks = dflimg.get_landmarks()
                        mat = LandmarksProcessor.get_transform_mat(lmrks, image_size, face_type)

                        img = cv2.warpAffine(img, mat, (image_size, image_size), flags=cv2.INTER_LANCZOS4 )
                        img = np.clip(img, 0, 255).astype(np.uint8)

                        dflimg = _encode_image(output_filepath, img, dflimg.get_dict())

                        xseg_mask = dflimg.get_xseg_mask()
                        if xseg_mask is not None:
                            xseg_res = 256

                            xseg_lmrks = lmrks.copy()
                            xseg_lmrks *= (xseg_res / w)
                            xseg_mat = LandmarksProcessor.get_transform_mat(xseg_lmrks, xseg_res, face_type)

                            xseg_mask = cv2.warpAffine(xseg_mask, xseg_mat, (xseg_res, xseg_res), flags=cv2.INTER_LANCZOS4 )
                            xseg_mask[xseg_mask < 0.5] = 0
                            xseg_mask[xseg_mask >= 0.5] = 1

                            dflimg.set_xseg_mask(xseg_mask)

                        seg_ie_polys = dflimg.get_seg_ie_polys()

                        for poly in seg_ie_polys.get_polys():
                            poly_pts = poly.get_pts()
                            poly_pts = LandmarksProcessor.transform_points(poly_pts, mat)
                            poly.set_points(poly_pts)

                        dflimg.set_seg_ie_polys(seg_ie_polys)

                        lmrks = LandmarksProcessor.transform_points(lmrks, mat)
                        dflimg.set_landmarks(lmrks)

                        image_to_face_mat = dflimg.get_image_to_face_mat()
                        if image_to_face_mat is not None:
                            image_to_face_mat = LandmarksProcessor.get_transform_mat ( dflimg.get_source_landmarks(), image_size, face_type )
                            dflimg.set_image_to_face_mat(image_to_face_mat)
                        dflimg.set_face_type( FaceType.toString(face_type) )

                    else:
                        dfl_dict = dflimg.get_dict()

                        scale = w / image_size

                        img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_LANCZOS4)

                        dflimg = _encode_image(output_filepath, img, dfl_dict)

                        lmrks = dflimg.get_landmarks()
                        lmrks /= scale
                        dflimg.set_landmarks(lmrks)

                        seg_ie_polys = dflimg.get_seg_ie_polys()
                        seg_ie_polys.mult_points( 1.0 / scale)
                        dflimg.set_seg_ie_polys(seg_ie_polys)

                        image_to_face_mat = dflimg.get_image_to_face_mat()

                        if image_to_face_mat is not None:
                            face_type = FaceType.fromString ( dflimg.get_face_type() )
                            image_to_face_mat = LandmarksProcessor.get_transform_mat ( dflimg.get_source_landmarks(), image_size, face_type )
                            dflimg.set_image_to_face_mat(image_to_face_mat)

                    payload = dflimg.dump()
                    check = DFLJPG.load(output_filepath, loader_func=lambda _: payload)
                    if check is None or not check.has_data() or check.get_shape()[:2] != (image_size, image_size):
                        raise ValueError('缩放结果校验失败')
                    media_safety.ordinary_directory(self.output_dirpath)
                    with output_filepath.open('xb') as stream:
                        stream.write(payload)
                        stream.flush()
                        identity = os.fstat(stream.fileno())
                    return (1, filepath, output_filepath, hashlib.sha256(payload).hexdigest(), identity)
            except Exception:
                self.log_err (f"处理文件时发生异常：{filepath}。错误：{traceback.format_exc()}")

            return (0, filepath, None)

def _validate_batch(folder, originals, outputs, output_hashes, identities):
    media_safety.ordinary_directory(folder)
    for path, expected in identities.items():
        if not os.path.samestat(expected, path.stat(follow_symlinks=False)):
            raise TransactionConflict(f'缩放批次的文件身份已变化 {path}')
    if (media_safety.snapshot(pathex.get_image_paths(folder)) != originals or
            media_safety.snapshot(outputs.values()) != {outputs[p]: digest for p, digest in output_hashes.items()}):
        raise TransactionConflict('缩放批次的原图或副本已变化，请重新核对')


def process_folder(dirpath):
    dirpath = media_safety.ordinary_directory(dirpath)

    image_size = io.input_int(f"新的图片尺寸", 512, valid_range=[128,2048])

    face_type = io.input_str ("更改人脸类型", 'same', ['h','mf','f','wf','head','same']).lower()
    if face_type == 'same':
        face_type = None
    else:
        face_type = {'h'  : FaceType.HALF,
                     'mf' : FaceType.MID_FULL,
                     'f'  : FaceType.FULL,
                     'wf' : FaceType.WHOLE_FACE,
                     'head' : FaceType.HEAD}[face_type]


    with guard_media_output(dirpath):
        paths = pathex.get_image_paths(dirpath, return_Path_class=True)
        if not paths:
            raise ValueError('未找到可缩放的人脸图片')
        preflight_replacements(dirpath, [path.name for path in paths])
        identities = {path: path.stat(follow_symlinks=False) for path in [dirpath, *paths]}
        originals = media_safety.snapshot(paths)
        root = media_safety.ordinary_directory(dirpath.with_name(dirpath.name + '_resized'))
        root.mkdir(exist_ok=True)
        group = uuid.uuid4().hex
        batch = root / ('resize-' + group)
        batch.mkdir()
        identities[batch] = batch.stat()
        print(f'缩放 {len(paths)} 张至 {image_size} px，独立批次 {batch}', flush=True)
        result = FacesetResizerSubprocessor(list(originals.items()), batch, image_size, face_type).run()
        outputs = {source: target for source, target, _, _ in result}
        if outputs != {path: batch / path.name for path in paths}:
            raise RuntimeError(f'缩放未全部完成，原件保留。部分副本位于 {batch}')
        output_hashes = {source: digest for source, _, digest, _ in result}
        identities.update({target: info for _, target, _, info in result})
        _validate_batch(dirpath, originals, outputs, output_hashes, identities)

    # Release the side while waiting for a person to inspect the copies.
    print(f'替换范围 {dirpath}，共 {len(paths)} 张。替换前归档原件，副本始终保留。', flush=True)
    if not media_safety.confirm('resize_replace', '用本批缩放副本替换原图？', optional=True):
        return
    # The transaction reacquires the side lock and checks both sets of bytes.
    _validate_batch(dirpath, originals, outputs, output_hashes, identities)
    return media_safety.publish(dirpath, 'resize_replace', originals, outputs, group_id=group,
                                replacement_hashes=output_hashes, source_stats=identities)
