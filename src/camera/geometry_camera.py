"""RGB to metric axial depth, camera intrinsics and optional region features."""

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from stream import DEPTH_BACKENDS, FEATURE_SHAPE, FOUNDATIONGEO, HEIGHT, WIDTH


class GeometryCamera:
    def __init__(self, backend, semantics, *, decoder="auto"):
        from foundationgeo.model.v1 import FoundationGeo

        if backend not in DEPTH_BACKENDS:
            raise ValueError(f"Unknown depth backend {backend}")
        self.spec = FOUNDATIONGEO
        path = hf_hub_download("mxliu-hku/FoundationGeo-1.1", "FoundationGeo.pt", revision=self.spec.revision)
        self.model = FoundationGeo.from_pretrained(path).eval().cuda()
        backbone = self.model.backbone
        if semantics:
            self.layer = self.model.intermediate_layers.index(17)
            self.model.head.register_forward_pre_hook(self._foundation_features)
        if backend == "foundationgeo-trt":
            from trt_foundation import enable_foundation_trt

            enable_foundation_trt(self.model, self.spec)
        self.graph = None
        self.decoder = "reference"
        self.features = None
        self.semantics = semantics
        if semantics:
            self.projection = torch.randn(
                backbone.embed_dim, FEATURE_SHAPE[-1], generator=torch.Generator().manual_seed(42)
            ).cuda()

        if backend == "foundationgeo-trt" and decoder != "reference":
            self._install_decoder(decoder)

    def _install_decoder(self, decoder):
        if decoder not in ("auto", "trt", "cuda"):
            raise ValueError(f"Unknown FoundationGeo decoder {decoder}")
        if decoder != "cuda":
            from trt_decoder import install_decoder

            try:
                install_decoder(self)
            except (OSError, RuntimeError) as error:
                if decoder != "auto" or isinstance(error, torch.cuda.OutOfMemoryError):
                    raise
                print(f"TensorRT decoder unavailable ({error}). Using fused CUDA decoder.", flush=True)
            else:
                self.decoder = "trt"
                return
        from fused_decoder import install_decoder

        install_decoder(self)
        self.decoder = "cuda"

    def _foundation_features(self, module, inputs):
        # The head already receives normalized patch tokens separately from CLS.
        self._project(inputs[0][self.layer][0][0])

    def _project(self, patches):
        with torch.autocast("cuda", enabled=False):
            projected = patches.float() @ self.projection
            self.features = F.normalize(projected, dim=-1).reshape(FEATURE_SHAPE).half()

    @torch.inference_mode()
    def infer(self, image, camera=None):
        if self.decoder != "reference":
            from foundation_graph import FoundationGraph

            if self.graph is None:
                self.graph = FoundationGraph(self, image, camera)
            return self.graph(image, camera)

        # Upstream accepts a horizontal field of view in degrees. The mapper
        # retains the original calibrated K when one was supplied by ROS.
        fov = None
        if camera is not None:
            fov = torch.rad2deg(2 * torch.atan((WIDTH / 2) / camera[:, 0, 0]))
        self.features = None
        output = self.model.infer(
            image.to(device="cuda", dtype=torch.float32).div_(255).unsqueeze(0),
            fov_x=fov, num_tokens=self.spec.tokens, use_fp16=True, apply_mask=False,
        )
        depth = output["depth_metric"].float()  # The "depth" output is relative.
        valid = output["mask"] & torch.isfinite(depth) & (depth > 0)
        normalized = output["intrinsics"]
        k = normalized * normalized.new_tensor([WIDTH, HEIGHT, 1]).view(1, 3, 1)
        result = dict(depth=torch.where(valid, depth, 0.0).unsqueeze(1), intrinsics=k)
        if self.semantics:
            if self.features is None:
                raise RuntimeError(f"{self.spec.name} did not emit patch features")
            result["features"] = self.features
        return result
