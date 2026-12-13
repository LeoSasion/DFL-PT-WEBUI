"""Session-local aligned faces. The sampler never depends on cache placement."""
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def _stamp(path):
    stat = Path(path).stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _limit(variable, ceiling):
    value = os.getenv(variable, '').strip()
    return max(0, min(ceiling, int(value) << 20)) if value.isdecimal() else max(0, ceiling)


def _budget(config, free, total):
    reserve = (4 << 30) + config.batch_size * config.resolution ** 2 * 2048
    return _limit('DFL_TAE_GPU_MIB', min(total // 4, free // 3, free - reserve))


def _fits(count, config, free, total):
    return count * config.resolution ** 2 * 20 <= _budget(config, free, total)


def _host_capacity():
    try:
        import psutil
        available = psutil.virtual_memory().available
        return _limit('DFL_TAE_HOST_MIB', min(8 << 30, available // 5, available - (4 << 30)))
    except (ImportError, OSError):
        return 0


def allocate(references, config, device):
    if (not references or device is None or torch.device(device).type != "cuda"
            or os.getenv("DFL_TAE_GPU_CACHE", "auto").strip().lower() in ("0", "false", "off")
            or (config.ct_mode == 'rct' and os.getenv('DFL_TAE_GPU_RCT') != '1')
            or config.training_mask_mode == "expanded_feather"
            or (config.ct_mode == 'lct' and os.getenv('DFL_TAE_GPU_LCT') != '1')):
        return None
    size = config.resolution
    budget = _budget(config, *torch.cuda.mem_get_info(device))
    compact = os.getenv('DFL_TAE_COMPACT', 'auto')
    packed = compact == '1' or (compact == 'auto' and len(references)*size*size*20 > budget)
    if packed:
        # Bicubic downsampling produces fractional pixels. Do not reserve a
        # byte cache just to miss every row on a higher-resolution faceset.
        from me_backend.data import decode_aligned
        image = decode_aligned(references[0]).image
        packed = image is not None and image.dtype == np.uint8 and image.shape[:2] == (size, size)
    count = min(len(references), budget // (size*size*(11 if packed else 20)))
    if count <= 0:
        return None
    try:
        masks = torch.empty((count, 2 if packed else 5, size, size), device=device, dtype=torch.float32)
        images = torch.empty((count, 3, size, size), device=device, dtype=torch.uint8) if packed else None
        return ResidentFaces(masks, references, images, config.ct_mode)
    except torch.cuda.OutOfMemoryError:
        return None


class ResidentFaces:
    def __init__(self, storage, references, images=None, ct_mode='none'):
        self.storage, self.images = storage, images
        self.ct_mode = ct_mode
        self.count = len(storage)
        self.host = None
        self.uncached = set()
        self.levels = np.arange(256, dtype=np.float32) / np.float32(255)
        self.lookup = torch.from_numpy(self.levels).to(storage.device) if images is not None else None
        if self.count < len(references):
            size = storage.shape[-1]
            rows = min(len(references)-self.count, _host_capacity() // (size*size*20))
            if rows:
                try:
                    self.host = torch.empty((rows, 5, size, size), dtype=torch.float32, device='cpu')
                except (MemoryError, RuntimeError):
                    pass  # optional second tier, remaining rows stream from disk
        packed = references[0].packed_sample
        self.archive = Path(packed._filename_offset_size[0]) if packed is not None else None
        self.paths = [self.archive] if self.archive else [Path(r.path) for r in references]
        self.stamps = [_stamp(path) for path in self.paths]

    def check(self, indexes):
        for index in ((0,) if self.archive else set(indexes)):
            if _stamp(self.paths[index]) != self.stamps[index]:
                raise ValueError("TAE cached faceset changed during training; reopen the dataset")

    @staticmethod
    def _write(row, aligned):
        for plane, value in zip(row.split((3, 1, 1)), aligned, strict=True):
            plane.copy_(torch.from_numpy(value).permute(2, 0, 1))

    def put(self, index, aligned):
        if index >= self.count:
            if self.host is not None and index-self.count < len(self.host):
                self._write(self.host[index-self.count], aligned)
        elif self.images is None:
            self._write(self.storage[index], aligned)
        else:
            # Resizing may yield pixels that cannot round-trip through a byte.
            raw = np.rint(aligned[0] * 255).astype(np.uint8)
            if not np.array_equal(self.levels[raw], aligned[0]):
                self.uncached.add(index)
                return
            self.images[index].copy_(torch.from_numpy(raw).permute(2, 0, 1))
            for plane, value in zip(self.storage[index], aligned[1:], strict=True):
                plane.copy_(torch.from_numpy(value[..., 0]))

    def stage(self, indexes, reader):
        """CPU worker builds only missing rows. Check file stamps again on consumption."""
        missing = [(pos, idx) for pos, idx in enumerate(indexes)
                   if idx >= self.count or idx in self.uncached]
        if not missing:
            return None
        shape = (len(missing), 5, *self.storage.shape[-2:])
        try:
            rows = torch.empty(shape, dtype=torch.float32, device='cpu', pin_memory=self.storage.is_cuda)
        except RuntimeError:
            rows = torch.empty(shape, dtype=torch.float32, device='cpu')
        for row, (_, index) in zip(rows, missing):
            offset = index-self.count
            if self.host is not None and 0 <= offset < len(self.host):
                row.copy_(self.host[offset])
            else:
                self._write(row, reader(index))
        return [pos for pos, _ in missing], rows

    def gather(self, indexes, staged):
        self.check(indexes)
        device = self.storage.device
        ids = torch.tensor([i if i < self.count and i not in self.uncached else 0
                            for i in indexes], device=device)
        batch = self.storage.index_select(0, ids)
        if self.images is not None:
            bgr = self.lookup[self.images.index_select(0, ids).int()]
            batch = torch.cat((bgr, batch), dim=1)
        if staged is not None:
            positions, rows = staged
            batch.index_copy_(0, torch.tensor(positions, device=device), rows.to(device, non_blocking=True))
        return batch

    def batch(self, indexes, plan, reference=None):
        params, staged, colors = plan
        batch = self.gather(indexes, staged)
        device = batch.device
        if colors is not None:
            transfer = _reinhard_color if self.ct_mode == 'rct' else _linear_color
            batch[:, :3] = transfer(batch[:, :3], reference.gather(*colors)[:, :3])
        flips = [p['flip'] for p, _ in params]
        warped = None
        if params[0][0]['mapx'] is not None:
            # OpenCV INTER_LINEAR uses a 32-entry fractional interpolation table.
            # Keep the original RNG maps and zero border. Only the encoder input warps.
            grid = np.stack([np.stack((p['mapx'], p['mapy']), axis=-1) for p, _ in params])
            coords = torch.from_numpy(grid).to(device)
            grid = (coords.mul_(32).round_().div_(32).add_(.5).mul_(2 / batch.shape[-1]).sub_(1))
            warped = F.grid_sample(batch[:, :3], grid, align_corners=False)
        if any(flips):
            select = torch.tensor(flips, device=device, dtype=torch.bool).view(-1, 1, 1, 1)
            batch = torch.where(select, batch.flip(-1), batch)
            if warped is not None:
                warped = torch.where(select, warped.flip(-1), warped)
        image, mask, priority = (part.contiguous() for part in batch.split((3, 1, 1), dim=1))
        half = [flag for _, flag in params]
        if warped is None:
            warped = image
        if any(half):
            small = F.avg_pool2d(warped, 2)
            restored = F.interpolate(small, size=image.shape[-2:], mode='bicubic', align_corners=False)
            choose = torch.tensor(half, device=device, dtype=torch.bool).view(-1, 1, 1, 1)
            warped = torch.where(choose, restored, warped)
        return warped.clamp_(0, 1) if warped is not image else image, image, mask, priority


def _reinhard_color(image, reference):
    """Keep the original OpenCV LAB conversion and use bounded FP64 device reductions."""
    import cv2
    def lab(x):
        bgr = x.permute(0, 2, 3, 1).contiguous().cpu().numpy()
        values = np.stack([cv2.cvtColor(row, cv2.COLOR_BGR2LAB) for row in bgr])
        return torch.from_numpy(values).to(image.device, torch.float64)
    result = torch.empty_like(image)
    chunk = max(1, (2 << 20) // (image.shape[-1] * image.shape[-2]))
    for start in range(0, len(image), chunk):
        sl = slice(start, start + chunk)
        source = lab(image[sl])
        std, mean = torch.std_mean(source, (1, 2), correction=0, keepdim=True)
        target_std, target_mean = torch.std_mean(lab(reference[sl]), (1, 2), correction=0, keepdim=True)
        source.sub_(mean).mul_(target_std / std.clamp_min(1e-6)).add_(target_mean)
        source[..., 0].clamp_(0, 100)
        source[..., 1:].clamp_(-127, 127)
        bgr = np.stack([cv2.cvtColor(row, cv2.COLOR_LAB2BGR) for row in source.float().cpu().numpy()])
        result[sl].copy_(torch.from_numpy(bgr).permute(0, 3, 1, 2))
    return result.clamp_(0, 1)


def _linear_color(image, reference):
    """Batched PCA transfer. Keep the tiny eigensystems in double precision."""
    def statistics(x):
        mean = x.mean(2).mean(2).unsqueeze(-1)
        centered = x.flatten(2) - mean
        cov = centered @ centered.transpose(1, 2) / centered.shape[-1]
        values, basis = torch.linalg.eigh(cov.double() + 1e-5 * torch.eye(3, device=x.device))
        root = (basis * values.sqrt().unsqueeze(1)) @ basis.transpose(1, 2)
        return mean, centered, root
    _, centered, source = statistics(image)
    mean, _, target = statistics(reference)
    out = (target @ torch.linalg.inv(source)) @ centered.double() + mean
    return out.reshape_as(image).float().clamp_(0, 1)
