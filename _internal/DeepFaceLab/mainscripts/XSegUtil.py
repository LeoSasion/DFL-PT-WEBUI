import hashlib
import shutil
from uuid import uuid4
import tempfile
from pathlib import Path

import numpy as np

from core import pathex, media_safety
from core.faceset_transaction import preflight_replacements, TransactionConflict
from core.file_hash import file_sha256
from core.safe_pickle import load_file as load_data_pickle_file, validate_session_mapping
from core.cv2ex import *
from core.interact import interact as io
from DFLIMG import *
from facelib import LandmarksProcessor, FaceType


def apply_xseg(input_path, model_path, *, cancel_check=None):
    input_path = media_safety.ordinary_directory(input_path)
    if not input_path.is_dir() or not model_path.is_dir():
        raise ValueError('请确认 XSeg 输入及模型目录存在。')

    paths = pathex.get_image_paths(input_path, return_Path_class=True)
    preflight_replacements(input_path, [path.name for path in paths])
    originals = {}
    masked = input_bytes = 0
    for path in paths:
        if cancel_check and cancel_check():
            raise InterruptedError('XSeg cancelled')
        if path.resolve() != path or not path.is_file():
            raise TransactionConflict(f'只支持普通文件，无法操作 {path}')
        data = path.read_bytes()
        image = DFLIMG.load(path, loader_func=lambda _: data)
        if image is None or not image.has_data():
            io.log_info(f'{path} 不是 DFLIMG')
            continue
        originals[path] = hashlib.sha256(data).hexdigest()
        masked += int(image.has_xseg_mask())
        input_bytes += len(data)
    free = shutil.disk_usage(input_path.parent).free
    io.log_info(f'XSeg 目录 {input_path}，有效图片 {len(originals)} 张，已有遮罩 {masked} 张，'
                f'跳过 {len(paths) - len(originals)} 张。原图共 {input_bytes:,} 字节，'
                f'暂存盘可用空间 {free:,} 字节。')
    if not originals:
        raise ValueError('没有可应用 XSeg 的有效 DFL 人脸图片，未写入任何原件。')
    with tempfile.TemporaryDirectory(dir=input_path.parent, prefix='.xseg-apply-') as temp:
        outputs, hashes = _stage_masks(input_path, model_path, originals, Path(temp), cancel_check)
        if cancel_check and cancel_check():
            raise InterruptedError('XSeg cancelled')
        if paths != pathex.get_image_paths(input_path, return_Path_class=True):
            raise TransactionConflict('XSeg 输入文件列表已变化，请刷新后重试。')
        return media_safety.publish(input_path, 'xseg_apply', originals, outputs,
                                    cancel_check=cancel_check, replacement_hashes=hashes)


def _load_xseg(input_path, model_path):
    # Mask removal and label export only edit metadata. Keep Torch and the
    # network out of their startup path and load them only for inference.
    from core.leras import nn
    from facelib import XSegNet

    face_type = None
    model_dat = model_path / 'XSeg_data.dat'
    if model_dat.exists():
        dat = validate_session_mapping(load_data_pickle_file(model_dat, profile='session'))
        dat_options = dat.get('options', None)
        if dat_options is not None:
            face_type = dat_options.get('face_type', None)



    if face_type is None:
        face_type = io.input_str (
            "XSeg 模型人脸类型",
            'same',
            ['h','mf','f','wf','head','same'],
            help_message="指定已训练 XSeg 模型的人脸类型。例如：XSeg 模型按 WF 训练，但 faceset 是 HEAD，你可以指定 WF，让 XSeg 仅应用在 HEAD 的 WF 区域。默认 'same' 表示与 faceset 相同。",
        ).lower()
        if face_type == 'same':
            face_type = None

    if face_type is not None:
        face_type = {'h'  : FaceType.HALF,
                     'mf' : FaceType.MID_FULL,
                     'f'  : FaceType.FULL,
                     'wf' : FaceType.WHOLE_FACE,
                     'head' : FaceType.HEAD}[face_type]

    io.log_info(f'正在将已训练的 XSeg 模型应用到目录 {input_path.name}/ ...')

    device_config = nn.DeviceConfig.ask_choose_device(choose_only_one=True)
    nn.initialize(device_config)



    xseg = XSegNet(name='XSeg',
                    load_weights=True,
                    weights_file_root=model_path,
                    data_format=nn.data_format,
                    raise_on_no_model_files=True)
    return xseg, face_type, xseg.get_resolution()


def _stage_masks(input_path, model_path, originals, temp, cancel_check):
    outputs, hashes = {}, {}
    xseg, face_type, xseg_res = _load_xseg(input_path, model_path)
    for filepath in io.progress_bar_generator(list(originals), "处理中"):
        if cancel_check and cancel_check():
            raise InterruptedError('XSeg cancelled')
        if filepath.resolve() != filepath or not filepath.is_file():
            raise TransactionConflict(f'XSeg 输入图片已变化：{filepath.name}')
        dflimg = DFLIMG.load(filepath)
        if dflimg is None or hashlib.sha256(dflimg.data).hexdigest() != originals[filepath]:
            raise TransactionConflict(f'XSeg 输入图片已变化：{filepath.name}')

        # DFLJPG already read these bytes for the aligned metadata.
        img = cv2.imdecode(np.frombuffer(dflimg.data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f'无法解码 XSeg 输入图片：{filepath.name}')
        img = img.astype(np.float32) / 255.0
        h,w,c = img.shape

        img_face_type = FaceType.fromString( dflimg.get_face_type() )
        if face_type is not None and img_face_type != face_type:
            # Both transforms operate in the existing aligned crop, not in
            # the unrelated source-frame coordinate system.
            lmrks = dflimg.get_landmarks()

            fmat = LandmarksProcessor.get_transform_mat(lmrks, w, face_type)
            imat = LandmarksProcessor.get_transform_mat(lmrks, w, img_face_type)

            g_p = LandmarksProcessor.transform_points (np.float32([(0,0),(w,0),(0,w) ]), fmat, True)
            g_p2 = LandmarksProcessor.transform_points (g_p, imat)

            mat = cv2.getAffineTransform( g_p2, np.float32([(0,0),(w,0),(0,w) ]) )

            img = cv2.warpAffine(img, mat, (w, w), cv2.INTER_LANCZOS4)
            img = cv2.resize(img, (xseg_res, xseg_res), interpolation=cv2.INTER_LANCZOS4)
        else:
            if w != xseg_res:
                img = cv2.resize( img, (xseg_res,xseg_res), interpolation=cv2.INTER_LANCZOS4 )

        if len(img.shape) == 2:
            img = img[...,None]

        mask = xseg.extract(img)
        if mask.shape not in ((xseg_res, xseg_res), (xseg_res, xseg_res, 1)) or not np.isfinite(mask).all():
            raise ValueError(f'XSeg 输出遮罩无效：{filepath.name}')

        if face_type is not None and img_face_type != face_type:
            mask = cv2.resize(mask, (w, w), interpolation=cv2.INTER_LANCZOS4)
            mask = cv2.warpAffine( mask, mat, (w,w), np.zeros( (h,w,c), dtype=np.float32), cv2.WARP_INVERSE_MAP | cv2.INTER_LANCZOS4)
            mask = cv2.resize(mask, (xseg_res, xseg_res), interpolation=cv2.INTER_LANCZOS4)
        mask[mask < 0.5]=0
        mask[mask >= 0.5]=1
        dflimg.set_xseg_mask(mask)
        staged = temp / filepath.name
        dflimg.filename = str(staged)
        dflimg.save(verify=True)
        outputs[filepath] = staged
        hashes[filepath] = file_sha256(staged)
    return outputs, hashes



def fetch_xseg(input_path):
    input_path = media_safety.ordinary_directory(input_path)
    if not input_path.exists():
        raise ValueError(f'{input_path} 未找到。请确认路径存在。')

    output_path = input_path.parent / (input_path.name + '_xseg')
    if output_path.resolve() != output_path.absolute():
        raise ValueError('提取标注的输出目录不能是链接。')
    images = pathex.get_image_paths(input_path, return_Path_class=True)
    io.log_info(f'正在查找包含 XSeg 多边形标注的人脸，目标目录 {output_path} ...')
    with tempfile.TemporaryDirectory(dir=input_path.parent, prefix='.xseg-fetch-') as temp:
        outputs, originals = {}, {}
        for path in io.progress_bar_generator(images, "处理中"):
            image = DFLIMG.load(path)
            if image is None or not image.has_data() or not image.get_seg_ie_polys().has_polys():
                continue
            staged = Path(temp) / path.name
            staged.write_bytes(image.data)
            originals[path] = file_sha256(staged)
            outputs[output_path / path.name] = staged
        if not outputs:
            io.log_info('未找到标注文件，原件已保留。')
            return

        previous = media_safety.snapshot(path for path in outputs if path.exists())
        changed = {path: digest for path, digest in previous.items()
                   if digest != originals[input_path / path.name]}
        if changed:
            io.log_info(f'目标目录 {output_path}')
            if not media_safety.confirm('xseg_fetch_overwrite', f'归档并覆盖 {len(changed)} 个同名标注文件？'):
                return False
        output_path.mkdir(exist_ok=True)
        group_id = uuid4().hex
        media_safety.publish(output_path, 'xseg_fetch_overwrite', changed,
                             {path: staged for path, staged in outputs.items()
                              if path not in previous or path in changed}, group_id=group_id)

    io.log_info(f'标注副本共 {len(outputs)} 个。原件目录 {input_path}')
    if media_safety.confirm('xseg_fetch_delete', f'归档并删除已复制的 {len(outputs)} 张原图？', optional=True):
        copies = media_safety.snapshot(outputs)
        if any(copies[output_path / path.name] != digest for path, digest in originals.items()):
            raise ValueError('标注副本已改变，保留全部原件。')
        media_safety.remove_originals('xseg_fetch_delete', originals, group_id=group_id)


def _remove(input_path, *, labels):
    input_path = media_safety.ordinary_directory(input_path)
    if not input_path.is_dir():
        raise ValueError(f'{input_path} 未找到。请确认路径存在。')

    operation = 'xseg_remove_labels' if labels else 'xseg_remove_mask'
    target = '手绘多边形标注' if labels else '已应用遮罩'
    io.log_info(f'正在处理目录：{input_path}')
    originals = media_safety.snapshot(pathex.get_image_paths(input_path))
    if not originals:
        io.log_info('没有可处理的图片。')
        return
    if not media_safety.confirm(operation, f'归档原件并移除本目录的 XSeg {target}？'):
        return False

    with tempfile.TemporaryDirectory(dir=input_path.parent, prefix='.xseg-remove-') as temp:
        outputs = {}
        for path in io.progress_bar_generator(list(originals), "处理中"):
            image = DFLIMG.load(path)
            if image is None or not image.has_data():
                continue
            if labels and image.has_seg_ie_polys():
                image.set_seg_ie_polys(None)
            elif not labels and image.has_xseg_mask():
                image.set_xseg_mask(None)
            else:
                continue
            staged = Path(temp) / path.name
            staged.write_bytes(image.dump())
            outputs[path] = staged
        media_safety.publish(input_path, operation, originals, outputs)
    io.log_info(f'已处理文件数：{len(outputs)}')


def remove_xseg(input_path):
    return _remove(input_path, labels=False)


def remove_xseg_labels(input_path):
    return _remove(input_path, labels=True)
