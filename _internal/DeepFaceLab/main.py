if __name__ == "__main__":
    # Linux: multiprocessing spawn 兼容性修复
    import multiprocessing
    multiprocessing.set_start_method("spawn")

    import os
    import sys
    import argparse

    from core import osex
    from pathlib import Path

    if sys.version_info[0] < 3 or (sys.version_info[0] == 3 and sys.version_info[1] < 12):
        raise Exception("本程序至少需要 Python 3.12 版本。")

    class fixPathAction(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            setattr(namespace, self.dest, os.path.abspath(os.path.expanduser(values)))

    def initialize_neural_runtime(*, inference=False, cpu_only=False):
        from core.torch_runtime_switch import assert_runtime_available
        assert_runtime_available(Path(__file__).resolve().parents[2])
        from core.leras import nn
        # These short-lived inference commands already load Torch. Their
        # workers use spawn and inherit the completed device inventory.
        nn.initialize_main_env(cpu_only=cpu_only, in_process=inference)

    exit_code = 0

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()

    # ========== Qt
    qt_parser = subparsers.add_parser("qt", help="Qt 工具").add_subparsers()

    def process_qt_selftest(arguments):
        from core.qtex.qt_selftest import selftest

        print(selftest())

    p = qt_parser.add_parser("selftest", help="打印 Qt 绑定与版本信息")
    p.set_defaults(func=process_qt_selftest)

    def process_extract(arguments):
        initialize_neural_runtime(inference=True, cpu_only=arguments.cpu_only)
        osex.set_process_lowest_prio()
        from mainscripts import Extractor
        return Extractor.main( detector         = arguments.detector,
                        input_path              = Path(arguments.input_dir),
                        output_path             = Path(arguments.output_dir),
                        output_debug            = arguments.output_debug,
                        manual_fix              = arguments.manual_fix,
                        manual_output_debug_fix = arguments.manual_output_debug_fix,
                        manual_window_size      = arguments.manual_window_size,
                        face_type               = arguments.face_type,
                        max_faces_from_image    = arguments.max_faces_from_image,
                        image_size              = arguments.image_size,
                        jpeg_quality            = arguments.jpeg_quality,
                        cpu_only                = arguments.cpu_only,
                        force_gpu_idxs          = [ int(x) for x in arguments.force_gpu_idxs.split(',') ] if arguments.force_gpu_idxs is not None else None,
                        landmark_model          = arguments.landmark_model,
                        source_map              = arguments.source_map,
                      )

    p = subparsers.add_parser( "extract", help="从图片/帧中提取人脸")
    p.add_argument('--detector', dest="detector", choices=['s3fd', 'manual', 'yolo11m-face', 'yolo12l-face', 'yolo26s-face'], default=None, help="检测器类型；YOLO 候选需预先准备校验模型与可选依赖，不自动下载")
    p.add_argument('--landmark-model', choices=['fan', 'tufa'], default='fan', help="原生关键点：tufa 使用原生68点对齐并另存原生98点审核；HEAD保持真实FAN3D；不自动下载")
    p.add_argument('--source-map', action=fixPathAction, default=None, help="恢复副本来源JSON outputs[]；同尺寸PNG映射回原帧名并保存恢复来源")
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir", help="输入目录：包含待处理文件的目录")
    p.add_argument('--output-dir', required=True, action=fixPathAction, dest="output_dir", help="输出目录：提取结果会写入该目录")
    p.add_argument('--output-debug', action="store_true", dest="output_debug", default=None, help="将调试图片写入 <output-dir>_debug 目录")
    p.add_argument('--no-output-debug', action="store_false", dest="output_debug", default=None, help="不写入调试图片到 <output-dir>_debug 目录")
    p.add_argument('--face-type', dest="face_type", choices=['half_face', 'full_face', 'whole_face', 'head', 'mark_only'], default=None)
    p.add_argument('--max-faces-from-image', type=int, dest="max_faces_from_image", default=None, help="每张图片最多提取多少张人脸")
    p.add_argument('--image-size', type=int, dest="image_size", default=None, help="输出人脸图像尺寸")
    p.add_argument('--jpeg-quality', type=int, dest="jpeg_quality", default=None, help="JPEG 质量")
    p.add_argument('--manual-fix', action="store_true", dest="manual_fix", default=False, help="开启手动修复：仅对未识别到人脸的帧进行手动提取")
    p.add_argument('--manual-output-debug-fix', action="store_true", dest="manual_output_debug_fix", default=False, help="手动重提取：对 [output_dir]_debug 目录中被删除的帧进行重新提取")
    p.add_argument('--manual-window-size', type=int, dest="manual_window_size", default=1368, help="手动修复窗口大小。默认：1368")
    p.add_argument('--cpu-only', action="store_true", dest="cpu_only", default=False, help="仅使用 CPU 进行提取")
    p.add_argument('--force-gpu-idxs', dest="force_gpu_idxs", default=None, help="强制选择 GPU idx（逗号分隔）")

    p.set_defaults (func=process_extract)

    def process_sort(arguments):
        osex.set_process_lowest_prio()
        from mainscripts import Sorter
        receipt = Sorter.main(input_path=Path(arguments.input_dir), sort_by_method=arguments.sort_by_method,
                              dry_run=arguments.dry_run, target_count=arguments.target_count,
                              offset=arguments.offset, limit=arguments.limit)
        if receipt is not None:
            import json
            print(json.dumps(receipt, ensure_ascii=False))

    p = subparsers.add_parser( "sort", help="对目录中的人脸进行排序")
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir", help="输入目录：包含待排序人脸文件的目录")
    p.add_argument('--by', dest="sort_by_method", default=None, choices=("quality-coverage", "blur", "motion-blur", "face-yaw", "face-pitch", "face-source-rect-size", "hist", "hist-dissim", "brightness", "hue", "black", "origname", "oneface", "final", "final-fast", "final-by-blur", "final-by-size", "absdiff"), help="排序方式。'origname' 表示按原始文件名排序以恢复原始序列" )
    p.add_argument("--dry-run", action="store_true", help="预览排序计划，不改素材")
    p.add_argument("--target-count", type=int, default=None, help="最佳筛选保留数量；保留姿态覆盖并归档原件")
    p.add_argument("--offset", type=int, default=0, help="质量覆盖筛选的零基批次起点")
    p.add_argument("--limit", type=int, default=500, help="质量覆盖筛选本批最多500张；批次外保留原件")
    p.set_defaults (func=process_sort)

    def set_media_prompt_priority(background_priority):
        # On a saturated Windows host, lowering the priority before Python loads
        # the media tools can starve the terminal's confirmation prompt. Inherit
        # the caller's priority for these WebUI commands, never raise it.
        if sys.platform != 'win32' or os.environ.get('DFL_WEB_CONFIRM') != '1':
            background_priority()

    def process_util(arguments):
        # A receipt check or rollback needs only the filesystem transaction.
        if arguments.recover_receipt:
            from core.faceset_transaction import recover_transaction, recovery_summary
            import json
            result = recover_transaction(arguments.recover_receipt, dry_run=arguments.dry_run,
                                         withdraw_added=arguments.withdraw_added,
                                         expected_directory=arguments.input_dir,
                                         expected_receipt_sha256=arguments.receipt_sha256)
            print(json.dumps(recovery_summary(result) if arguments.recovery_summary else result,
                             ensure_ascii=False))
            return

        if arguments.pack_faceset or arguments.unpack_faceset:
            set_media_prompt_priority(osex.set_delivery_priority)
        else:
            osex.set_process_lowest_prio()
        from mainscripts import Util

        if arguments.add_landmarks_debug_images:
            Util.add_landmarks_debug_images (input_path=arguments.input_dir)

        if arguments.recover_original_aligned_filename:
            Util.recover_original_aligned_filename(input_path=arguments.input_dir, dry_run=arguments.dry_run)

        if arguments.save_faceset_metadata:
            Util.save_faceset_metadata_folder (input_path=arguments.input_dir)

        if arguments.restore_faceset_metadata:
            Util.restore_faceset_metadata_folder(input_path=arguments.input_dir, dry_run=arguments.dry_run)

        if arguments.pack_faceset:
            io.log_info ("正在打包 faceset...\r\n")
            from samplelib import PackedFaceset
            if PackedFaceset.pack(Path(arguments.input_dir), ext=arguments.archive_type) is False:
                return False

        if arguments.unpack_faceset:
            io.log_info ("正在解包 faceset...\r\n")
            from samplelib import PackedFaceset
            if PackedFaceset.unpack(Path(arguments.input_dir)) is False:
                return False

        if arguments.export_faceset_mask:
            io.log_info ("正在导出 faceset mask..\r\n")
            Util.export_faceset_mask( Path(arguments.input_dir) )

    p = subparsers.add_parser( "util", help="工具集")
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir", help="输入目录：包含待处理文件的目录")
    p.add_argument('--add-landmarks-debug-images', action="store_true", dest="add_landmarks_debug_images", default=False, help="为 aligned 人脸添加 landmarks 调试图")
    p.add_argument('--recover-original-aligned-filename', action="store_true", dest="recover_original_aligned_filename", default=False, help="恢复 aligned 文件的原始文件名")
    p.add_argument('--save-faceset-metadata', action="store_true", dest="save_faceset_metadata", default=False, help="保存 faceset 元数据到文件")
    p.add_argument('--restore-faceset-metadata', action="store_true", dest="restore_faceset_metadata", default=False, help="从文件恢复 faceset 元数据（文件名需与保存时一致）")
    p.add_argument('--pack-faceset', action="store_true", dest="pack_faceset", default=False, help="打包 faceset（PackedFaceset.pack）")
    p.add_argument('--archive-type', '--pack-type', '--pak-type', dest='archive_type', default='pak', choices=('pak', 'zip'))
    p.add_argument('--unpack-faceset', action="store_true", dest="unpack_faceset", default=False, help="解包 faceset（PackedFaceset.unpack）")
    p.add_argument('--export-faceset-mask', action="store_true", dest="export_faceset_mask", default=False, help="导出 faceset mask")

    p.add_argument("--dry-run", action="store_true", help="预览恢复计划，不改素材")
    p.add_argument("--recover-receipt", action=fixPathAction, default=None, help="按已归档批次回执恢复原件；拒绝覆盖后来编辑")
    p.add_argument("--withdraw-added", action="store_true", help="同时撤回本次新增且未修改的文件")
    p.add_argument("--recovery-summary", action="store_true", help="仅返回恢复摘要及冲突")
    p.add_argument("--receipt-sha256", help="仅在回执仍与预览一致时操作")
    p.set_defaults (func=process_util)

    def process_train(arguments):
        initialize_neural_runtime()
        osex.set_process_lowest_prio()
        if arguments.model_name == 'TAE':
            from argparse import Namespace
            import torch
            from tae.train import train_web
            from me_backend.web_bridge import validate_model_name
            if any(getattr(arguments, key, None) not in (None, False) for key in
                   ('allow_config_change', 'reset_optimizer', 'initialize_from', 'pretraining_data_dir',
                    'pretrained_model_dir', 'archi', 'use_rg', 'use_fp16', 'use_bf16', 'optimizer_on_cpu', 'pretrain')):
                raise ValueError('TAE uses its own JSON configuration and checkpoint; ME-only training flags are not supported')
            torch.set_num_threads(arguments.threads)
            name = validate_model_name(arguments.force_model_name or io.input_str('TAE 模型名称', 'TAE'))
            directory = Path(arguments.model_dir) / name
            if not arguments.resume and directory.exists():
                raise FileExistsError('TAE model directory exists. Use --resume or choose a new model name.')
            device = 'cpu' if arguments.cpu_only else ('cuda:' + arguments.force_gpu_idxs if arguments.force_gpu_idxs else 'cuda')
            train_web(Namespace(src=arguments.training_data_src_dir, dst=arguments.training_data_dst_dir,
                model=directory, name=name, config=arguments.config, config_json=arguments.config_json,
                resolution=arguments.resolution, batch_size=arguments.batch_size, device=device,
                vae_weights=arguments.vae_weights, seed=arguments.seed, steps=arguments.steps,
                max_minutes=arguments.max_minutes, target_iterations=arguments.target_iterations,
                save_every=arguments.save_every, preview_every=arguments.preview_every,
                backup_every=arguments.backup_every, backup_keep=arguments.backup_keep,
                resume=arguments.resume,
                reset_data_state=arguments.reset_data_state, debug_samples=arguments.debug or arguments.debug_samples))
            return
        if arguments.model_name == 'ME':
            from argparse import Namespace
            import torch
            torch.set_num_threads(arguments.threads)
            from me_backend.web_bridge import train_web, validate_model_name
            name = arguments.force_model_name
            if not name:
                name = io.input_str('ME 模型名称', 'ME')
            name = validate_model_name(name)
            directory = Path(arguments.model_dir) / name
            device = 'cpu' if arguments.cpu_only else 'cuda'
            if arguments.force_gpu_idxs:
                indexes = arguments.force_gpu_idxs.split(',')
                device = 'cuda:' + ','.join(str(int(index)) for index in indexes)
            train_web(Namespace(src=arguments.training_data_src_dir,
                dst=arguments.training_data_dst_dir, model=directory, name=name,
                resolution=arguments.resolution, batch_size=arguments.batch_size,
                config=arguments.config, config_json=arguments.config_json, steps=arguments.steps,
                save_every=arguments.save_every, preview_every=arguments.preview_every,
                resume=arguments.resume or (directory / 'me.pt').exists(),
                reset_data_state=arguments.reset_data_state, device=device, seed=arguments.seed,
                allow_config_change=arguments.allow_config_change, reset_optimizer=arguments.reset_optimizer,
                initialize_from=arguments.initialize_from or arguments.pretrained_model_dir,
                pretraining_data_dir=arguments.pretraining_data_dir, target_iterations=arguments.target_iterations,
                debug_samples=arguments.debug or arguments.debug_samples,
                archi=arguments.archi, use_rg=arguments.use_rg, use_fp16=arguments.use_fp16, use_bf16=arguments.use_bf16,
                optimizer_on_cpu=arguments.optimizer_on_cpu, pretrain=arguments.pretrain))
            return
        kwargs = {'model_class_name'         : arguments.model_name,
                  'saved_models_path'        : Path(arguments.model_dir),
                  'training_data_src_path'   : Path(arguments.training_data_src_dir),
                  'training_data_dst_path'   : Path(arguments.training_data_dst_dir),
                  'pretraining_data_path'    : Path(arguments.pretraining_data_dir) if arguments.pretraining_data_dir is not None else None,
                  'pretrained_model_path'    : Path(arguments.pretrained_model_dir) if arguments.pretrained_model_dir is not None else None,
                  'no_preview'               : arguments.no_preview,
                  'force_model_name'         : arguments.force_model_name,
                  'force_gpu_idxs'           : [ int(x) for x in arguments.force_gpu_idxs.split(',') ] if arguments.force_gpu_idxs is not None else None,
                  'cpu_only'                 : arguments.cpu_only,
                  'silent_start'             : arguments.silent_start,
                  'execute_programs'         : [],
                  'debug'                    : arguments.debug,
                  }
        from mainscripts import Trainer
        Trainer.main(**kwargs)

    p = subparsers.add_parser( "train", help="训练")
    p.add_argument('--training-data-src-dir', required=True, action=fixPathAction, dest="training_data_src_dir", help="SRC faceset（已提取并 aligned）的目录")
    p.add_argument('--training-data-dst-dir', required=True, action=fixPathAction, dest="training_data_dst_dir", help="DST faceset（已提取并 aligned）的目录")
    p.add_argument('--pretrained-model-dir', action=fixPathAction, dest="pretrained_model_dir", default=None, help="ME 原生预训练模型目录；仅导入网络，优化器与迭代从零开始")
    p.add_argument('--model-dir', required=True, action=fixPathAction, dest="model_dir", help="模型保存目录（model_dir）")
    p.add_argument('--model', required=True, dest="model_name",
                   choices=('ME', 'TAE', 'XSeg'), help="ME / TAE 人脸模型 / XSeg 辅助遮罩模型")
    p.add_argument('--vae-weights', default=None, action=fixPathAction, help="TAEQI2.1 基础权重文件（Encoder 始终冻结）")
    p.add_argument('--max-minutes', type=float, default=60, help="TAE 本次训练分钟上限；完整更新后保存停止")
    p.add_argument('--debug', action="store_true", dest="debug", default=False, help="调试样本")
    p.add_argument('--no-preview', action="store_true", dest="no_preview", default=False, help="禁用预览窗口")
    p.add_argument('--force-model-name', dest="force_model_name", default=None, help="强制选择 model/ 目录中的模型实例名")
    p.add_argument('--cpu-only', action="store_true", dest="cpu_only", default=False, help="仅使用 CPU 训练")
    p.add_argument('--force-gpu-idxs', dest="force_gpu_idxs", default=None, help="强制选择 GPU idx（逗号分隔）")
    p.add_argument('--silent-start', action="store_true", dest="silent_start", default=False, help="静默启动：自动选择最佳 GPU 与最近使用的模型")

    from me_backend.cli_options import training_options
    training_options(p)
    # TAE backs up each periodic save unless a separate interval was requested.
    p.set_defaults(backup_every=None)
    p.add_argument('--steps', type=int, default=0)
    p.add_argument('--threads', type=int, default=4)
    p.set_defaults (func=process_train)

    def process_exportdfm(arguments):
        initialize_neural_runtime()
        osex.set_process_lowest_prio()
        from me_backend.export import export_dfm
        from me_backend.web_bridge import validate_model_name
        root = Path(arguments.model_dir)
        checkpoint = 'tae.pt' if arguments.model_name == 'TAE' else 'me.pt'
        if arguments.force_model_name:
            directory = root / validate_model_name(arguments.force_model_name)
        elif (root / checkpoint).is_file():
            directory = root
        else:
            candidates = [p for p in root.iterdir() if p.is_dir() and (p / checkpoint).is_file()]
            if len(candidates) != 1:
                raise ValueError('Select an existing model explicitly')
            directory = candidates[0]
        indexes = arguments.force_gpu_idxs
        if indexes and (not indexes.isdecimal()):
            raise ValueError('DFM export uses one nonnegative GPU index')
        export_dfm(directory, arguments.output_file, family=arguments.model_name,
            mode=arguments.export_mode, calibration_dir=arguments.calibration_dir,
            calibration_samples=arguments.calibration_samples, weights=arguments.vae_weights,
            device='cpu' if arguments.cpu_only else 'cuda:' + (indexes or '0'), export_id=arguments.export_id)

    p = subparsers.add_parser( "exportdfm", help="导出正常 DFM 或 Blackwell TensorRT 极致量化 DFM")
    p.add_argument('--model-dir', required=True, action=fixPathAction, dest="model_dir", help="模型保存目录（model_dir）")
    p.add_argument('--model', required=True, dest="model_name", choices=('ME', 'TAE'), help="模型类型")
    p.add_argument('--force-model-name', default=None)
    p.add_argument('--output-file', default=None, action=fixPathAction)
    p.add_argument('--cpu-only', action='store_true')
    p.add_argument('--force-gpu-idxs', default=None)
    p.add_argument('--export-mode', choices=('normal', 'extreme'), default='normal', help="正常导出 / 极致量化")
    p.add_argument('--calibration-dir', default=None, action=fixPathAction, help="极致量化使用的 DST aligned 校准集")
    p.add_argument('--calibration-samples', default=64, type=int)
    p.add_argument('--vae-weights', default=None, action=fixPathAction)
    p.add_argument('--export-id', default=None, help="导出任务回执 ID")
    p.set_defaults (func=process_exportdfm)

    def process_merge(arguments):
        initialize_neural_runtime(inference=True, cpu_only=arguments.cpu_only)
        osex.set_process_lowest_prio()
        from mainscripts import Merger
        Merger.main ( model_class_name       = arguments.model_name,
                      saved_models_path      = Path(arguments.model_dir),
                      force_model_name       = arguments.force_model_name,
                      input_path             = Path(arguments.input_dir),
                      output_path            = Path(arguments.output_dir),
                      output_mask_path       = Path(arguments.output_mask_dir),
                      aligned_path           = Path(arguments.aligned_dir) if arguments.aligned_dir is not None else None,
                      force_gpu_idxs         = arguments.force_gpu_idxs,
                      cpu_only               = arguments.cpu_only,
                      xseg_models_path       = Path(arguments.xseg_dir) if arguments.xseg_dir else None,
                      preview_frame_start    = arguments.preview_frame_start,
                      preview_frame_count    = arguments.preview_frame_count)

    p = subparsers.add_parser( "merge", help="合成（Merger）")
    p.add_argument('--preview-frame-start', type=int, default=1, help="独立小样的起始帧（从 1 开始）")
    p.add_argument('--preview-frame-count', type=int, default=None, help="仅处理独立小样，数量 1–20；输出必须位于本项目 .webui/merge-previews")
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir", help="输入目录：包含待合成的帧/图片")
    p.add_argument('--output-dir', required=True, action=fixPathAction, dest="output_dir", help="输出目录：合成结果会写入该目录")
    p.add_argument('--output-mask-dir', required=True, action=fixPathAction, dest="output_mask_dir", help="输出 mask 目录：mask 文件会写入该目录")
    p.add_argument('--aligned-dir', action=fixPathAction, dest="aligned_dir", default=None, help="aligned 目录：用于读取提取的人脸对齐信息")
    p.add_argument('--model-dir', required=True, action=fixPathAction, dest="model_dir", help="模型目录（model_dir）")
    p.add_argument('--model', required=True, dest="model_name",
                   choices=('ME', 'TAE'), help="模型类型")
    p.add_argument('--xseg-dir', default=None, action=fixPathAction)
    p.add_argument('--force-model-name', dest="force_model_name", default=None, help="强制选择 model/ 目录中的模型实例名")
    p.add_argument('--cpu-only', action="store_true", dest="cpu_only", default=False, help="仅使用 CPU 进行合成")
    p.add_argument('--force-gpu-idxs', dest="force_gpu_idxs", default=None, help="强制选择 GPU idx（逗号分隔）")
    p.set_defaults(func=process_merge)

    videoed_parser = subparsers.add_parser( "videoed", help="视频处理").add_subparsers()

    def process_videoed_extract_video(arguments):
        osex.set_process_lowest_prio()
        from mainscripts import VideoEd
        VideoEd.extract_video (arguments.input_file,
                               arguments.output_dir,
                               arguments.output_ext,
                               arguments.fps)
    p = videoed_parser.add_parser( "extract-video", help="从视频中提取图片帧")
    p.add_argument('--input-file', required=True, action=fixPathAction, dest="input_file", help="输入文件。可用 .*-扩展名表示匹配并选择第一个文件")
    p.add_argument('--output-dir', required=True, action=fixPathAction, dest="output_dir", help="输出目录：提取的图片会写入该目录")
    p.add_argument('--output-ext', dest="output_ext", default=None, help="输出图片格式（扩展名）")
    p.add_argument('--fps', type=int, dest="fps", default=None, help="每秒提取多少帧。0 表示全帧率")
    p.set_defaults(func=process_videoed_extract_video)

    def process_videoed_cut_video(arguments):
        osex.set_process_lowest_prio()
        from mainscripts import VideoEd
        VideoEd.cut_video (arguments.input_file,
                           arguments.from_time,
                           arguments.to_time,
                           arguments.audio_track_id,
                           arguments.bitrate)
    p = videoed_parser.add_parser( "cut-video", help="裁剪视频")
    p.add_argument('--input-file', required=True, action=fixPathAction, dest="input_file", help="输入文件。可用 .*-扩展名表示匹配并选择第一个文件")
    p.add_argument('--from-time', dest="from_time", default=None, help="起始时间，例如 00:00:00.000")
    p.add_argument('--to-time', dest="to_time", default=None, help="结束时间，例如 00:00:00.000")
    p.add_argument('--audio-track-id', type=int, dest="audio_track_id", default=None, help="指定音轨 ID")
    p.add_argument('--bitrate', type=int, dest="bitrate", default=None, help="输出码率（单位：Mbps）")
    p.set_defaults(func=process_videoed_cut_video)

    def process_videoed_denoise_image_sequence(arguments):
        osex.set_process_lowest_prio()
        from mainscripts import VideoEd
        VideoEd.denoise_image_sequence (arguments.input_dir, factor=arguments.factor)
    p = videoed_parser.add_parser( "denoise-image-sequence", help="对图片序列降噪并保留锐利边缘（可减少预测脸的像素抖动）")
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir", help="输入目录：待处理图片序列")
    p.add_argument('--factor', type=int, dest="factor", default=None, help="降噪强度（1-20）")
    p.set_defaults(func=process_videoed_denoise_image_sequence)

    def process_videoed_video_from_sequence(arguments):
        osex.set_process_lowest_prio()
        from core.video_delivery import guard_single_output
        with guard_single_output(arguments.output_file):
            from mainscripts import VideoEd
            VideoEd.video_from_sequence(input_dir=arguments.input_dir,
                                        output_file=arguments.output_file,
                                        reference_file=arguments.reference_file,
                                        ext=arguments.ext, fps=arguments.fps, bitrate=arguments.bitrate,
                                        include_audio=arguments.include_audio, lossless=arguments.lossless)

    p = videoed_parser.add_parser( "video-from-sequence", help="由图片序列生成视频")
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir", help="输入目录：图片序列所在目录")
    p.add_argument('--output-file', required=True, action=fixPathAction, dest="output_file", help="输出视频文件路径")
    p.add_argument('--reference-file', action=fixPathAction, dest="reference_file", help="参考视频：恢复帧 PTS/时序，并可拷贝其音频。可用 .*-扩展名表示匹配并选择第一个文件")
    p.add_argument('--ext', dest="ext", default='png', help="输入图片格式（扩展名）")
    p.add_argument('--fps', type=int, dest="fps", default=None, help="无参考时的输出 FPS；有 reference-file 时保留其帧 PTS")
    p.add_argument('--bitrate', type=int, dest="bitrate", default=None, help="输出码率（单位：Mbps）")
    p.add_argument('--include-audio', action="store_true", dest="include_audio", default=False, help="按参考视频时间轴包含原音频")
    p.add_argument('--lossless', action="store_true", dest="lossless", default=False, help=".nut 生成 RGB 无损母版。AVI 使用 FFV1 RGB 和 PCM，通常更占空间。MP4 为 CRF 0，仅在 YUV 编码域无损")

    p.set_defaults(func=process_videoed_video_from_sequence)

    def process_videoed_deliver(arguments):
        osex.set_delivery_priority()
        from core.video_delivery import deliver
        deliver(arguments.workspace, arguments.mode, osex.get_ffmpeg_path(), osex.get_ffprobe_path(),
                bitrate=arguments.bitrate)

    p = videoed_parser.add_parser("deliver", help="成组校验并发布视频、遮罩及媒体回执")
    p.add_argument('--workspace', required=True, action=fixPathAction)
    p.add_argument('--mode', required=True, choices=('standard', 'lossless', 'avi', 'mov-lossless', 'master', 'quality'),
                   help="avi 使用 FFV1 RGB 和 PCM，通常比 H.264 更占空间，不支持目标码率。时序无法准确表达时请选 master 或 standard。")
    p.add_argument('--bitrate', type=int, help="播放版码率（单位 Mbps，范围 1–200）")
    p.set_defaults(func=process_videoed_deliver)

    def process_videoed_recover(arguments):
        from core.video_delivery import recover_delivery
        print("已恢复导出前的文件。" if recover_delivery(arguments.workspace) else "没有待恢复的导出。")

    p = videoed_parser.add_parser("recover-delivery", help="从中断的成组导出恢复上一批文件")
    p.add_argument('--workspace', required=True, action=fixPathAction)
    p.set_defaults(func=process_videoed_recover)

    facesettool_parser = subparsers.add_parser( "facesettool", help="Faceset 工具").add_subparsers()

    def process_faceset_enhancer(arguments):
        initialize_neural_runtime()
        osex.set_process_lowest_prio()
        from mainscripts import FacesetEnhancer
        FacesetEnhancer.process_folder ( Path(arguments.input_dir),
                                         cpu_only=arguments.cpu_only,
                                         force_gpu_idxs=arguments.force_gpu_idxs,
                                         model_id=arguments.enhancement_model, offset=arguments.offset, limit=arguments.limit
                                       )

    p = facesettool_parser.add_parser ("enhance", help="增强 DFL faceset 细节")
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir", help="输入目录：aligned faces 所在目录")
    p.add_argument('--cpu-only', action="store_true", dest="cpu_only", default=False, help="仅使用 CPU 处理")
    p.add_argument('--force-gpu-idxs', dest="force_gpu_idxs", default=None, help="强制选择 GPU idx（逗号分隔）")

    p.add_argument("--enhancement-model", choices=("mambairv2", "realesrgan-x4plus"), default="mambairv2")
    p.add_argument("--offset", type=int, default=0, help="选中批次的零基起点")
    p.add_argument("--limit", type=int, default=500, help="本批最多500张；完整副本保留未选择人脸")
    p.set_defaults(func=process_faceset_enhancer)


    p = facesettool_parser.add_parser ("resize", help="重采样/调整 DFL faceset")
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir", help="输入目录：aligned faces 所在目录")

    def process_faceset_resizer(arguments):
        osex.set_process_lowest_prio()
        from mainscripts import FacesetResizer
        FacesetResizer.process_folder ( Path(arguments.input_dir) )
    p.set_defaults(func=process_faceset_resizer)

    def process_dev_test(arguments):
        osex.set_process_lowest_prio()
        from mainscripts import dev_misc
        dev_misc.dev_gen_mask_files( arguments.input_dir )

    p = subparsers.add_parser( "dev_test", help="开发/调试工具")
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir", help="输入目录")
    p.set_defaults (func=process_dev_test)

    # ========== XSeg
    xseg_parser = subparsers.add_parser( "xseg", help="XSeg 工具").add_subparsers()

    p = xseg_parser.add_parser( "editor", help="XSeg 编辑器")

    def process_xsegeditor(arguments):
        osex.set_process_lowest_prio()
        global exit_code
        try:
            from XSegEditor import XSegEditor
        except Exception as e:
            io.log_err(
                "XSeg 编辑器需要项目固定的 PySide6 Qt 绑定。\n"
                "提示：可先运行 `python main.py qt selftest` 诊断，然后使用项目安装器修复 Python 3.12 的 PySide6 依赖。\n"
                f"导入错误：{type(e).__name__}: {e}"
            )
            exit_code = 1
            return
        exit_code = XSegEditor.start (Path(arguments.input_dir))

    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir")

    p.set_defaults (func=process_xsegeditor)

    p = xseg_parser.add_parser( "apply", help="将训练好的 XSeg 模型应用到已提取的人脸")

    def process_xsegapply(arguments):
        initialize_neural_runtime(inference=True)
        osex.set_process_lowest_prio()
        from mainscripts import XSegUtil
        try:
            XSegUtil.apply_xseg(Path(arguments.input_dir), Path(arguments.model_dir))
        except (KeyboardInterrupt, InterruptedError):
            print('[DFL_CANCELLED]', flush=True)
            return False
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir")
    p.add_argument('--model-dir', required=True, action=fixPathAction, dest="model_dir")
    p.set_defaults (func=process_xsegapply)

    p = xseg_parser.add_parser("train", help="训练 XSeg 模型（仅 PyTorch）")

    def process_xsegtrain(arguments):
        initialize_neural_runtime()
        osex.set_process_lowest_prio()
        from mainscripts import Trainer

        kwargs = {
            'model_class_name': 'XSeg',
            'saved_models_path': Path(arguments.model_dir),
            'training_data_src_path': Path(arguments.training_data_src_dir),
            'training_data_dst_path': Path(arguments.training_data_dst_dir),
            'pretraining_data_path': Path(arguments.pretraining_data_dir) if arguments.pretraining_data_dir is not None else None,
            'pretrained_model_path': None,
            'no_preview': arguments.no_preview,
            'force_model_name': arguments.force_model_name,
            'force_gpu_idxs': [int(x) for x in arguments.force_gpu_idxs.split(',')] if arguments.force_gpu_idxs is not None else None,
            'cpu_only': arguments.cpu_only,
            'silent_start': arguments.silent_start,
            'execute_programs': [],
            'debug': arguments.debug,
        }
        Trainer.main(**kwargs)

    p.add_argument(
        '--training-data-src-dir',
        required=True,
        action=fixPathAction,
        dest='training_data_src_dir',
        help='SRC faceset（已提取并 aligned）的目录',
    )
    p.add_argument(
        '--training-data-dst-dir',
        required=True,
        action=fixPathAction,
        dest='training_data_dst_dir',
        help='DST faceset（已提取并 aligned）的目录',
    )
    p.add_argument(
        '--pretraining-data-dir',
        action=fixPathAction,
        dest='pretraining_data_dir',
        default=None,
        help='可选：用于 pretrain 的目录',
    )
    p.add_argument(
        '--model-dir',
        required=True,
        action=fixPathAction,
        dest='model_dir',
        help='模型保存目录（model_dir）',
    )
    p.add_argument('--debug', action='store_true', dest='debug', default=False, help='调试样本')
    p.add_argument('--no-preview', action='store_true', dest='no_preview', default=False, help='禁用预览窗口')
    p.add_argument('--force-model-name', dest='force_model_name', default=None, help='强制选择 model/ 目录中的模型实例名')
    p.add_argument('--cpu-only', action='store_true', dest='cpu_only', default=False, help='仅使用 CPU 训练')
    p.add_argument('--force-gpu-idxs', dest='force_gpu_idxs', default=None, help='强制选择 GPU idx（逗号分隔）')
    p.add_argument('--silent-start', action='store_true', dest='silent_start', default=False, help='静默启动：自动选择最佳 GPU 与最近使用的模型')
    p.set_defaults(func=process_xsegtrain)


    p = xseg_parser.add_parser( "remove", help="移除已应用的 XSeg mask")
    def process_xsegremove(arguments):
        set_media_prompt_priority(osex.set_process_lowest_prio)
        from mainscripts import XSegUtil
        return XSegUtil.remove_xseg(Path(arguments.input_dir))
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir")
    p.set_defaults (func=process_xsegremove)


    p = xseg_parser.add_parser( "remove_labels", help="移除 XSeg 标签")
    def process_xsegremovelabels(arguments):
        set_media_prompt_priority(osex.set_process_lowest_prio)
        from mainscripts import XSegUtil
        return XSegUtil.remove_xseg_labels(Path(arguments.input_dir))
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir")
    p.set_defaults (func=process_xsegremovelabels)


    p = xseg_parser.add_parser( "fetch", help="将包含 XSeg 多边形标注的人脸复制到 <input_dir>_xseg 目录")

    def process_xsegfetch(arguments):
        set_media_prompt_priority(osex.set_process_lowest_prio)
        from mainscripts import XSegUtil
        return XSegUtil.fetch_xseg(Path(arguments.input_dir))
    p.add_argument('--input-dir', required=True, action=fixPathAction, dest="input_dir")
    p.set_defaults (func=process_xsegfetch)

    def bad_args(arguments):
        parser.print_help()
        exit(0)
    parser.set_defaults(func=bad_args)

    arguments = parser.parse_args()
    # Noninteractive file transactions must work without GUI/vision imports.
    if (not getattr(arguments, 'recover_receipt', None)
            and arguments.func not in (process_videoed_deliver, process_videoed_recover)):
        from core.interact import interact as io
    if arguments.func(arguments) is False:
        exit_code = 2

    if exit_code == 0 and not getattr(arguments, 'recovery_summary', False):
        print ("完成。")

    exit(exit_code)
