"""DFL version-1 PAK and ZIP facesets, shared by the CLI and data tools."""

import hashlib
import pickle
import struct
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from core import pathex, media_safety
from core.file_hash import file_sha256
from core.interact import interact as io
from core.safe_pickle import loads as load_data_pickle, validate_faceset_configs, PROFILES
from samplelib import Sample

packed_faceset_filename = "faceset.pak"
packed_faceset_filename_zip = "faceset.zip"
packed_faceset_filename_config = "config.pak"
PACK_EXTENSION = "pak"
MAX_CONFIG_BYTES = 128 * 1024 * 1024


def _member(sample):
    parts = ([str(sample.person_name)] if sample.person_name is not None else []) + [str(sample.filename)]
    if any(not item or item in (".", "..") or "/" in item or "\\" in item or ":" in item for item in parts):
        raise ValueError("Unsafe packed faceset member name")
    return "/".join(parts)


def _target(directory, sample):
    candidate = directory.joinpath(*PurePosixPath(_member(sample)).parts)
    if directory.resolve() not in candidate.resolve().parents:
        raise ValueError("Packed faceset member escaped the output directory")
    return candidate


class PackedFaceset:
    VERSION = 1

    @staticmethod
    def pack(samples_path, ext="pak", pak_name=None, delete_original=None):
        from samplelib import SampleLoader
        directory = media_safety.ordinary_directory(samples_path)
        if ext is None:
            ext = io.input_str("Faceset archive type", "pak", ["pak", "zip"])
        ext = ext.lstrip(".").lower()
        if ext not in ("pak", "zip"):
            raise ValueError("Faceset archive type must be pak or zip")
        base = pak_name or "faceset"
        if not base or Path(base).name != base or any(char in base for char in '<>:"/\\|?*'):
            raise ValueError("Invalid faceset archive name")
        destination = directory / f"{base}.{ext}"
        previous = media_safety.snapshot([destination] if destination.exists() else [])
        if previous:
            io.log_info(f'已有文件 {destination}')
            if not media_safety.confirm('pack_overwrite', '归档并覆盖现有人脸包？'):
                return False
        subdirectories = pathex.get_all_dir_names(directory)
        as_person = bool(subdirectories) and io.input_bool(
            f"Found {len(subdirectories)} subdirectories. Pack as a person faceset?", True)
        image_paths = []
        if as_person:
            for name in subdirectories:
                image_paths.extend(pathex.get_image_paths(directory / name))
        else:
            image_paths = pathex.get_image_paths(directory)
        # For small packs the worker startup costs more than reading the
        # headers. Larger packs benefit from parallel metadata validation.
        samples = SampleLoader.load_face_samples(image_paths, in_process=len(image_paths) <= 128)
        if not samples or len(samples) != len(image_paths):
            raise ValueError("Faceset packing requires readable DFL images with metadata")
        configs, members = [], set()
        for sample in samples:
            source = Path(sample.filename)
            sample.filename = source.name
            if as_person:
                sample.person_name = source.parent.name
            member = _member(sample)
            if member in members:
                raise ValueError("Duplicate faceset archive member")
            members.add(member)
            configs.append(sample.get_config())
        metadata = pickle.dumps(configs, protocol=4)
        if len(metadata) > MAX_CONFIG_BYTES:
            raise ValueError("Faceset metadata exceeds the supported limit")
        originals = {}

        def read_image(sample):
            path = _target(directory, sample)
            data = path.read_bytes()
            originals[path] = hashlib.sha256(data).hexdigest()
            return data

        with tempfile.TemporaryDirectory(dir=directory.parent, prefix='.pack-') as temp:
            pending = Path(temp) / destination.name
            if ext == "pak":
                with pending.open("wb") as stream:
                    stream.write(struct.pack("<QQ", PackedFaceset.VERSION, len(metadata)))
                    stream.write(metadata)
                    table_start = stream.tell()
                    stream.write(bytes(8 * (len(samples) + 1)))
                    data_start = stream.tell()
                    offsets = []
                    for sample in io.progress_bar_generator(samples, "Packing"):
                        offsets.append(stream.tell() - data_start)
                        stream.write(read_image(sample))
                    offsets.append(stream.tell() - data_start)
                    stream.seek(table_start)
                    for offset in offsets:
                        stream.write(struct.pack("<Q", offset))
            else:
                with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                    archive.writestr(packed_faceset_filename_config, metadata)
                    for sample in io.progress_bar_generator(samples, "Packing"):
                        archive.writestr(_member(sample), read_image(sample))
                    archive.comment = hashlib.md5(str(archive.namelist()).encode()).digest()
            expected = file_sha256(pending)
            media_safety.publish(directory, 'pack_overwrite', previous, {destination: pending})
        if delete_original is None or delete_original is True:
            io.log_info(f'已打包 {destination}，原件目录 {directory}')
            if media_safety.confirm('pack_delete', f'归档并删除已打包的 {len(originals)} 张原图？', optional=True):
                if media_safety.snapshot([destination])[destination] != expected:
                    raise ValueError('人脸包已改变，保留全部原件。')
                media_safety.remove_originals('pack_delete', originals)
        return destination

    @staticmethod
    def unpack(samples_path, pak_name=None):
        directory = media_safety.ordinary_directory(samples_path)
        base = pak_name or 'faceset'
        if Path(base).name != base or any(char in base for char in '<>:"/\\|?*'):
            raise ValueError("Invalid faceset archive name")
        archives = [directory / f'{base}.{ext}' for ext in ('pak', 'zip')]
        archives = [path for path in archives if path.exists()]
        if not archives:
            raise FileNotFoundError(f"No packed faceset found in {directory}")
        if len(archives) != 1:
            raise ValueError('同时存在 PAK 和 ZIP，请先将两个包分开放置。')
        original = media_safety.snapshot(archives)
        samples = PackedFaceset.load(directory, archive_path=archives[0])
        if not samples:
            raise ValueError('人脸包为空，已保留原包。')
        io.log_info(f'人脸包 {archives[0]}，共 {len(samples)} 张，目标目录 {directory}')
        if not media_safety.confirm('unpack_archive', '解出图片，核对成功后归档原包并从当前目录移出？'):
            return False

        # Stage the full set before publishing. Never borrow a temporary name
        # beside an existing image, or overwrite a file created during unpack.
        expected, outputs = {}, {}
        with tempfile.TemporaryDirectory(dir=directory.parent, prefix='.unpack-') as temp:
            for sample in io.progress_bar_generator(samples, "Unpacking"):
                target = _target(directory, sample)
                if target in expected or target.suffix.lower() not in pathex.image_extensions:
                    raise ValueError(f'人脸包包含重复或不支持的图片名称：{target}')
                payload = sample.read_raw_file()
                if not payload:
                    raise ValueError(f'人脸包中图片为空：{target}')
                expected[target] = hashlib.sha256(payload).hexdigest()
                if target.exists():
                    if media_safety.snapshot([target])[target] != expected[target]:
                        raise FileExistsError(f"Refusing to overwrite a different image: {target}")
                    continue
                staged = Path(temp) / str(len(expected))
                staged.write_bytes(payload)
                outputs.setdefault(target.parent, {})[target] = staged
            if media_safety.snapshot(archives) != original:
                raise ValueError('解包过程中人脸包已改变，已停止解包。')
            for folder, files in outputs.items():
                media_safety.ordinary_directory(folder)
                folder.mkdir(exist_ok=True)
                media_safety.publish(folder, 'unpack_archive', {}, files)
        if media_safety.snapshot(expected) != expected:
            raise ValueError('解包后的图片已改变，已保留原包。')
        media_safety.remove_originals('unpack_archive', original)
        return True

    @staticmethod
    def path_contains(samples_path):
        directory = Path(samples_path)
        return any((directory / name).is_file() for name in (packed_faceset_filename, packed_faceset_filename_zip))

    @staticmethod
    def load(samples_path, pak_name=None, archive_path=None, *, allow_large=False):
        if type(allow_large) is not bool:
            raise ValueError('allow_large must be a boolean')
        profile = 'faceset-large' if allow_large else 'faceset'
        metadata_limit = PROFILES[profile].bytes if allow_large else MAX_CONFIG_BYTES
        directory = Path(samples_path)
        base = pak_name or "faceset"
        if Path(base).name != base or any(char in base for char in '<>:"/\\|?*'):
            raise ValueError("Invalid faceset archive name")
        if archive_path is not None:
            path = Path(archive_path).resolve()
            if path.parent != directory.resolve() or path.suffix.lower() not in (".pak", ".zip"):
                raise ValueError("Explicit faceset archive must be a PAK/ZIP file inside the faceset directory")
            if not path.is_file():
                raise FileNotFoundError(f"Packed faceset archive not found: {path}")
        else:
            path = directory / f"{base}.pak"
            if not path.exists():
                path = directory / f"{base}.zip"
                if not path.exists():
                    return None
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as archive:
                info = archive.getinfo(packed_faceset_filename_config)
                if info.file_size > metadata_limit:
                    raise ValueError("Faceset metadata is too large")
                configs = validate_faceset_configs(load_data_pickle(archive.read(packed_faceset_filename_config), profile=profile))
                samples = [Sample(**config) for config in configs]
                members = set()
                available_members = set(archive.namelist())
                for sample in samples:
                    member = _member(sample)
                    if member in members or member not in available_members:
                        raise ValueError("Duplicate or missing ZIP faceset image")
                    members.add(member)
                    sample.set_filename_offset_size(str(path), -1, -1)
                return samples
        with path.open("rb") as stream:
            header = stream.read(16)
            if len(header) != 16:
                raise ValueError("Truncated faceset header")
            version, metadata_size = struct.unpack("<QQ", header)
            if version != PackedFaceset.VERSION or metadata_size > metadata_limit:
                raise ValueError("Unsupported faceset version or metadata size")
            metadata = stream.read(metadata_size)
            if len(metadata) != metadata_size:
                raise ValueError("Truncated faceset metadata")
            configs = validate_faceset_configs(load_data_pickle(metadata, profile=profile))
            samples = [Sample(**config) for config in configs]
            table = stream.read(8 * (len(samples) + 1))
            if len(table) != 8 * (len(samples) + 1):
                raise ValueError("Truncated faceset offset table")
            offsets = list(struct.unpack(f"<{len(samples) + 1}Q", table))
            data_start = stream.tell()
        data_size = path.stat().st_size - data_start
        if offsets[-1] == path.stat().st_size:
            # Original DFL writes an absolute EOF for the final offset.
            offsets[-1] = data_size
        if offsets[0] != 0 or offsets[-1] != data_size or any(a > b for a, b in zip(offsets, offsets[1:])):
            raise ValueError("Invalid faceset image offsets")
        members = set()
        for index, sample in enumerate(samples):
            member = _member(sample)
            if member in members:
                raise ValueError("Duplicate faceset image")
            members.add(member)
            sample.set_filename_offset_size(str(path), data_start + offsets[index], offsets[index + 1] - offsets[index])
        return samples
