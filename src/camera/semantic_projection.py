"""Project existing FoundationGeo taps without changing the depth network."""

import torch
import torch.nn.functional as F


class PatchProjection:
    """One fixed coordinate system for every view of a map."""

    def __init__(self, layers, width, device, mode="multi"):
        if mode not in ("single", "multi", "pca"):
            raise ValueError(f"Unknown projection {mode}")
        self.mode = mode
        self.indices = tuple(layers.index(i) for i in (4, 11, 17, 23))
        self.basis = torch.randn(width, 64, generator=torch.Generator().manual_seed(42)).to(device)
        self.center = None

    def __call__(self, taps):
        with torch.autocast("cuda", enabled=False):
            if self.mode == "single":
                x = taps[self.indices[2]][0].float()
            else:
                # Keep layer 18 dominant. Earlier taps carry local contrast,
                # and the last tap has substantial common-mode activation.
                x = sum(
                    w * F.normalize(taps[i][0].float(), dim=-1)
                    for i, w in zip(self.indices, (0.15, 0.36, 0.80, 0.23))
                )
            if self.mode == "pca":
                # The first real eager frame precedes CUDA capture. Never fit on
                # graph warmup images or rotate the basis during a replay.
                if self.center is None:
                    self.center = x.mean(dim=1, keepdim=True)
                    samples = (x - self.center).squeeze(0)
                    _, vectors = torch.linalg.eigh(samples.T @ samples)
                    self.basis = vectors[:, -64:].contiguous()
                x = x - self.center
            return F.normalize(x @ self.basis, dim=-1).half()
