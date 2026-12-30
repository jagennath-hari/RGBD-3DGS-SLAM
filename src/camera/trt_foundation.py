"""Batch-one DINOv3 blocks. Keep the FoundationGeo head and feature taps intact."""

import fcntl
import hashlib
import inspect
import os
import subprocess
import tempfile
from pathlib import Path
from types import MethodType

import torch
from torch import nn

from stream import FEATURE_SHAPE
from trt_encoder import TensorRTBlocks, build_plan


class FoundationBlocks(nn.Module):
    def __init__(self, backbone, layers):
        super().__init__()
        self.layers = layers
        self.blocks = backbone.blocks
        h, w = FEATURE_SHAPE[:2]
        sin, cos = backbone.rope_embed(H=h, W=w)
        self.register_buffer("sin", sin.float())
        self.register_buffer("cos", cos.float())
        for block in self.blocks:
            block.attn.half()
            block.mlp.half()

    def forward(self, tokens):
        outputs = []
        for i, block in enumerate(self.blocks):
            # FP32 normalization, residual stream and LayerScale. Upstream attention
            # preserves the unrotated class and register tokens before the patches.
            y = block.attn(block.norm1(tokens).half(), rope=(self.sin, self.cos))
            tokens = tokens + block.ls1(y.float())
            tokens = tokens + block.ls2(block.mlp(block.norm2(tokens).half()).float())
            if i in self.layers:
                outputs.append(tokens)
        return tuple(outputs)


def intermediate(self, x, n):
    tokens, grid = self.prepare_tokens_with_masks(x)
    if tuple(grid) != FEATURE_SHAPE[:2] or tuple(n) != self.trt_layers:
        raise ValueError("FoundationGeo TensorRT requires the calibrated resolution and layer taps")
    return self.trt_blocks(tokens.float().contiguous())


@torch.no_grad()
def enable_foundation_trt(model, spec):
    import tensorrt_libs  # noqa: F401
    import tensorrt_bindings as trt

    backbone = model.backbone
    layers = tuple(model.intermediate_layers)
    h, w = FEATURE_SHAPE[:2]
    shape = (1, h * w + 1 + backbone.n_storage_tokens, backbone.embed_dim)
    device = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader"], text=True
    ).strip()
    identity = (spec, layers, shape, device, trt.__version__, torch.__version__)
    source = inspect.getsource(FoundationBlocks) + inspect.getsource(build_plan)
    key = hashlib.sha256((source + repr(identity)).encode()).hexdigest()[:24]
    cache = Path(os.environ.get("XDG_CACHE_HOME", "/cache")) / "tensorrt"
    cache.mkdir(exist_ok=True, parents=True)
    path = cache / f"foundationgeo-{key}.plan"
    logger = trt.Logger(trt.Logger.WARNING)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            print("Building FoundationGeo TensorRT DINOv3 engine on this GPU", flush=True)
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                directory = Path(tmp)
                blocks = FoundationBlocks(backbone, layers).eval()
                torch.onnx.export(
                    blocks,
                    torch.zeros(shape, device="cuda"),
                    str(directory / "blocks.onnx"),
                    input_names=["tokens"],
                    output_names=[f"tap_{i}" for i in layers],
                    opset_version=17,
                )
                blocks.cpu()
                del blocks
                torch.cuda.empty_cache()
                build_plan(trt, logger, directory, tuned=True)
                (directory / "blocks.plan").replace(path)
    print(f"Loading FoundationGeo TensorRT engine {path.name}", flush=True)
    backbone.blocks = nn.ModuleList()
    torch.cuda.empty_cache()
    backbone.trt_layers = layers
    backbone.trt_blocks = TensorRTBlocks(trt, logger, shape, path, layers)
    backbone._get_intermediate_layers_not_chunked = MethodType(intermediate, backbone)
