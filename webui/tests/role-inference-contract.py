"""Compare the pinned SFace paths using synthetic RGB crops only."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
from vision_identity import SFaceTorch
from role_grouping import _can_accelerate, cluster_embeddings


@torch.inference_mode()
def compare():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    samples = torch.randint(256, (17, 112, 112, 3), generator=torch.Generator().manual_seed(2701))
    # Repeated crops and uneven tail batches.
    inputs = torch.cat([samples, samples, samples[-1:]]).permute(0, 3, 1, 2).float()
    frames = [str(i) for i in range(len(inputs))]
    model = SFaceTorch(device="cpu")

    def descriptors(device, batch):
        model.to(device)
        features = torch.cat([model(images.to(device)).cpu() for images in inputs.split(batch)])
        assert torch.isfinite(features).all()
        return F.normalize(features)

    def original_prelu(x, slope):
        return torch.where(x >= 0, x, x * slope[:, None, None])

    with patch.object(F, 'prelu', original_prelu):
        reference = descriptors("cpu", 8)
    current = descriptors("cpu", 8)
    torch.testing.assert_close(reference, current, atol=1e-6, rtol=1e-6)
    report = dict(samples=len(frames), cpuMaxError=(current-reference).abs().max().item())
    if _can_accelerate(torch, {"allowCuda": True}, 2000):
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        accelerated = descriptors("cuda", 32)
        report['cudaMaxError'] = (accelerated-reference).abs().max().item()
        torch.testing.assert_close(reference, accelerated, atol=1e-5, rtol=1e-5)
        # Equal descriptors can have different tie ordering without changing the partition.
        def partition(vectors):
            rows = cluster_embeddings(vectors.numpy(), frames, threshold=0.5)
            return sorted(sorted(row) for row in rows)
        assert partition(reference) == partition(accelerated)
        report['groups'] = len(partition(reference))
    print(json.dumps(report))


if __name__ == '__main__':
    compare()
