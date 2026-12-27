"""Project-local anonymous face grouping; never modifies aligned files.

SFace embeddings use the reference five-point alignment and PyTorch RGB inference.
Complete linkage prevents a chain of weak matches from joining different roles.
Co-occurring faces remain separate. All groups are review candidates.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
from itertools import islice
from pathlib import Path
import stat
from threading import Lock

import cv2
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

MODEL_NAME = "face_recognition_sface_2021dec.onnx"
MODEL_SHA256 = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"
MAX_ITEMS = 2000
MIN_CUDA_FREE = 1536 * 1024**2
REFERENCE_POINTS = np.float32([
    [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
    [41.5493, 92.3655], [70.7299, 92.2041],
])


def cluster_embeddings(embeddings, source_frames, threshold=0.5):
    vectors = np.asarray(embeddings, dtype=np.float32)
    if not len(vectors):
        return []
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("Invalid face descriptors")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms < 1e-8) or len(source_frames) != len(vectors):
        raise ValueError("Invalid face descriptors or frame references")
    if not np.isfinite(threshold) or not 0.3 <= threshold <= 0.85:
        raise ValueError("Role threshold must be between 0.30 and 0.85")
    if len(vectors) == 1:
        return [[0]]
    vectors = vectors / norms
    distances = vectors.dot(vectors.T)
    np.subtract(1.0, distances, out=distances)
    np.clip(distances, 0.0, 2.0, out=distances)
    # Different detections in one source frame cannot silently become one role.
    seen_frames = {}
    for index, frame in enumerate(source_frames):
        if frame:
            seen_frames.setdefault(frame, []).append(index)
    for same_frame in seen_frames.values():
        if len(same_frame) > 1:
            distances[np.ix_(same_frame, same_frame)] = 2.0
    # Only the strict upper triangle is used. Release the full FP32 matrix
    # before SciPy makes its FP64 linkage work arrays.
    condensed = squareform(distances, checks=False)
    del distances
    labels = fcluster(linkage(condensed, method="complete"),
                      t=1.0 - threshold, criterion="distance")
    groups = {}
    for index, label in enumerate(labels):
        groups.setdefault(int(label), []).append(index)
    return sorted(groups.values(), key=lambda group: (-len(group), group[0]))


def aligned_face_input(image, landmarks):
    from core.mathlib import umeyama
    points = np.asarray(landmarks, dtype=np.float32)
    if points.shape != (68, 2) or not np.isfinite(points).all():
        raise ValueError("Missing finite 68-point aligned landmarks")
    five = np.float32([points[36:42].mean(axis=0), points[42:48].mean(axis=0),
                      points[30], points[48], points[54]])
    if np.linalg.norm(five[0] - five[1]) < 2:
        raise ValueError("Degenerate face landmarks")
    transform = umeyama(five, REFERENCE_POINTS, True)[:2]
    if not np.isfinite(transform).all():
        raise ValueError("Invalid face transform")
    return cv2.warpAffine(image, transform, (112, 112), flags=cv2.INTER_LINEAR)


class _CudaUnavailable(Exception):
    """Only failures in the optional accelerator path may retry on CPU."""


def _can_accelerate(torch, window, size):
    if size < 128 or not window or window.get("allowCuda") is not True:
        return False
    try:
        return torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= MIN_CUDA_FREE
    except (RuntimeError, AssertionError, OSError):
        return False


def group_directory(directory, model_path, load_dfl, report, threshold=0.5, limit=MAX_ITEMS, *,
                    window=None, reuse_bytes=False):
    directory, model_path = Path(directory), Path(model_path)
    if not np.isfinite(threshold) or not 0.3 <= threshold <= 0.85:
        raise ValueError("角色相似阈值需要在 0.30–0.85 之间")
    limit = min(max(int(limit), 1), MAX_ITEMS)
    if window is None:
        paths = sorted(p for p in directory.iterdir()
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        total = len(paths)
        paths = paths[:limit]
    else:
        # Follow the server's exact snapshot order (including case and punctuation).
        names, total = window["names"], window["total"]
        if not 0 < len(names) <= limit or any(
                Path(name).name != name or any(c in name for c in "/\\:")
                or Path(name).suffix.lower() not in (".jpg", ".jpeg", ".png") for name in names):
            raise ValueError("人物分析范围无效")
        paths = [directory / name for name in names]
    result = dict(method="sface-2021dec-complete-linkage", threshold=threshold,
                  total=total, analyzedCount=0, invalid=[], groups=[],
                  invalidCount=0, groupCount=0,
                  truncated=total > limit, maxItems=MAX_ITEMS)
    if not paths:
        return result
    if not model_path.is_file():
        raise ValueError("角色分组模型缺失，请点击“准备视觉依赖”后重试")
    with model_path.open("rb") as model:
        if hashlib.file_digest(model, "sha256").hexdigest() != MODEL_SHA256:
            raise ValueError("角色分组模型校验失败，请重新准备视觉依赖")
    cv2.setNumThreads(2)
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if _can_accelerate(torch, window, len(paths)):
        try:
            return _analyze(paths, model_path, load_dfl, report, threshold, reuse_bytes, result.copy(), "cuda")
        except _CudaUnavailable:
            # Never mix descriptors from different backends in one window.
            report("role-features", 0, len(paths), "GPU 暂不可用，改用 CPU 重新分析本批")
    return _analyze(paths, model_path, load_dfl, report, threshold, reuse_bytes, result, "cpu")


def _prepared_faces(paths, load_dfl, reuse_bytes, batch_size):
    # load_dfl_image redirects process-wide stdout to protect CLI JSON. Keep
    # those sections disjoint while overlapping file I/O, decode and alignment.
    metadata_lock = Lock()

    def prepare(image_path):
        digest = None
        try:
            if not stat.S_ISREG(image_path.lstat().st_mode):
                return None, dict(name=image_path.name, reason="不是普通本地图片"), None
            raw = image_path.read_bytes()
            digest = hashlib.sha256(raw).digest()
            with metadata_lock:
                dfl = load_dfl(image_path, data=raw) if reuse_bytes else load_dfl(image_path)
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("图片无法解码")
            face = aligned_face_input(image, dfl.get_landmarks())
            rect = dfl.get_source_rect()
            valid_rect = rect is not None and np.asarray(rect).shape == (4,) and np.isfinite(rect).all()
            source = dfl.get_source_filename()
            if source is not None and not isinstance(source, str):
                raise ValueError("源帧名称无效")
            return digest, dict(name=image_path.name, sourceFilename=source,
                                sourceRect=[float(v) for v in rect] if valid_rect else None), face
        except FileNotFoundError:
            return digest, dict(name=image_path.name, reason="不是普通本地图片"), None
        except Exception as error:
            return digest, dict(name=image_path.name, reason=str(error)), None

    if not reuse_bytes or len(paths) <= batch_size:
        yield from map(prepare, paths)
        return
    # Keep at most one batch ahead. Only crops and metadata survive a task.
    remaining = iter(paths)
    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="role-crop") as pool:
        queue = deque(pool.submit(prepare, path) for path in islice(remaining, batch_size))
        while queue:
            prepared = queue.popleft().result()
            following = next(remaining, None)
            if following is not None:
                queue.append(pool.submit(prepare, following))
            yield prepared


def _analyze(paths, model_path, load_dfl, report, threshold, reuse_bytes, result, device):
    from vision_identity import SFaceTorch
    import torch
    result["invalid"] = []
    result["device"] = device
    net = SFaceTorch(model_path, device="cpu")
    gpu = device == "cuda"
    if gpu:
        # This short-lived worker only serves this operation. Keep FP32 on all cards.
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            net.to(device)
        except (RuntimeError, OSError, AssertionError) as error:
            raise _CudaUnavailable from error
    records, vectors = [], []
    pending = []
    batch_size = 32 if gpu else 8
    rgb = np.empty((batch_size, 112, 112, 3), dtype=np.uint8)
    window_digest = hashlib.sha256()

    @torch.inference_mode()
    def flush():
        if not pending:
            return
        try:
            inputs = torch.from_numpy(rgb[:len(pending)]).permute(0, 3, 1, 2)
            descriptors = net(inputs.to(device, torch.float32)).cpu().numpy()
        except (RuntimeError, OSError, AssertionError) as error:
            if gpu:
                raise _CudaUnavailable from error
            raise
        if gpu and not np.isfinite(descriptors).all():
            raise _CudaUnavailable
        for record, vector in zip(pending, descriptors, strict=True):
            norm = np.linalg.norm(vector)
            if not np.isfinite(vector).all() or not np.isfinite(norm) or norm < 1e-8:
                result["invalid"].append(dict(name=record["name"], reason="人脸特征不可用"))
                continue
            records.append(record)
            vectors.append(vector / norm)
        pending.clear()

    # Join the producers before a CUDA retry, even when inference raises.
    with closing(_prepared_faces(paths, load_dfl, reuse_bytes, batch_size)) as crops:
        for index, (digest, record, face) in enumerate(crops):
            if digest is not None:
                window_digest.update(digest)
            if face is None:
                result["invalid"].append(record)
            else:
                cv2.cvtColor(face, cv2.COLOR_BGR2RGB, dst=rgb[len(pending)])
                pending.append(record)
            if len(pending) == batch_size or index + 1 == len(paths):
                flush()
            if index % 10 == 0 or index + 1 == len(paths):
                report("role-features", index + 1, len(paths), record["name"])
    report("role-clusters", 0, 1, "按人脸特征整理角色候选")
    groups = cluster_embeddings(vectors, [item["sourceFilename"] for item in records], threshold)
    for indexes in groups:
        features = np.asarray([vectors[index] for index in indexes])
        similarities = features.dot(features.T)
        representative = int(np.argmax(similarities.mean(axis=1)))
        members = []
        for position, index in enumerate(indexes):
            members.append(dict(records[index], representative=position == representative,
                                score=round(float(similarities[position, representative]), 4)))
        names = "\n".join(item["name"] for item in members)
        result["groups"].append(dict(
            id="role-" + hashlib.sha256(names.encode("utf-8")).hexdigest()[:12],
            memberCount=len(members), representative=members[representative]["name"],
            minimumScore=round(float(similarities.min()), 4), members=members,
        ))
    result["analyzedCount"] = len(records)
    result["invalidCount"] = len(result["invalid"])
    result["groupCount"] = len(groups)
    result["windowDigest"] = window_digest.hexdigest()
    if gpu:
        result["peakCudaBytes"] = torch.cuda.max_memory_allocated()
    report("role-clusters", 1, 1, "角色候选已生成，请复核")
    return result
