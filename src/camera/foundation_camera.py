"""FoundationGeo v1.1 adapter for metric axial depth and optional region features."""

import torch
import torch.nn.functional as F
from foundationgeo.model.v1 import FoundationGeo
from huggingface_hub import hf_hub_download

from stream import FEATURE_SHAPE, FOUNDATION_TOKENS, FOUNDATION_WEIGHTS, HEIGHT, WIDTH


class FoundationCamera:
    def __init__(self, semantics):
        path = hf_hub_download(
            "mxliu-hku/FoundationGeo-1.1", "FoundationGeo.pt", revision=FOUNDATION_WEIGHTS
        )
        self.model = FoundationGeo.from_pretrained(path).eval().cuda()
        self.features = None
        self.semantics = semantics
        if semantics:
            self.layer = self.model.intermediate_layers.index(17)
            self.projection = torch.randn(
                self.model.backbone.embed_dim,
                FEATURE_SHAPE[-1],
                generator=torch.Generator().manual_seed(42),
            ).cuda()
            self.model.head.register_forward_pre_hook(self._capture)

    def _capture(self, module, inputs):
        # The head receives normalized spatial tokens and a separate CLS token
        # for each tapped layer. Reuse the same pass as the geometry decoder.
        patches = inputs[0][self.layer][0]
        with torch.autocast("cuda", enabled=False):
            projected = patches[0].float() @ self.projection
            self.features = F.normalize(projected, dim=-1).reshape(FEATURE_SHAPE).half()

    @torch.inference_mode()
    def infer(self, image, camera=None):
        # Upstream accepts a horizontal field of view in degrees. The mapper
        # retains the original calibrated K when one was supplied by ROS.
        fov = None
        if camera is not None:
            fov = torch.rad2deg(2 * torch.atan((WIDTH / 2) / camera[:, 0, 0]))
        self.features = None
        output = self.model.infer(
            image.to(device="cuda", dtype=torch.float32).div_(255).unsqueeze(0),
            fov_x=fov, num_tokens=FOUNDATION_TOKENS, use_fp16=True, apply_mask=False,
        )
        # 'depth' is relative. Only 'depth_metric' is registered axial Z in metres.
        depth = output["depth_metric"].float()
        valid = output["mask"] & torch.isfinite(depth) & (depth > 0)
        normalized = output["intrinsics"]
        k = normalized * normalized.new_tensor([WIDTH, HEIGHT, 1]).view(1, 3, 1)
        result = dict(depth=torch.where(valid, depth, 0.0).unsqueeze(1), intrinsics=k)
        if self.semantics:
            if self.features is None:
                raise RuntimeError("FoundationGeo did not emit patch features")
            result["features"] = self.features
        return result
