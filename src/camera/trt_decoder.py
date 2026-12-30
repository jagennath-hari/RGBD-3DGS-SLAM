"""Static, batch-one FoundationGeo v1.1 decoder. Geometry and feature hooks stay outside TRT."""

import copy
import fcntl
import hashlib
import inspect
import os
import subprocess
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from trt_encoder import build_plan


class Decoder(nn.Module):
    """Export the four feature projections and three upsampling stages without checkpointing."""

    def __init__(self, head):
        super().__init__()
        from foundationgeo.model.v1 import normalized_view_plane_uv

        self.projects = copy.deepcopy(head.projects).half()
        self.upsample = copy.deepcopy(head.upsample_blocks).half()
        # The view plane depends only on the pinned resolution. Preserve the
        # FP16 grids used for the intermediate stages and the FP32 final grid.
        for i, (h, w) in enumerate(((35, 46), (70, 92), (140, 184), (561, 748))):
            uv = normalized_view_plane_uv(
                width=w,
                height=h,
                aspect_ratio=748 / 561,
                dtype=torch.float16 if i < 3 else torch.float32,
                device="cuda",
            )
            self.register_buffer(f"uv{i}", uv.permute(2, 0, 1)[None].contiguous().half())
        # Fuse the common 3x3 convolution and pack the four pointwise output
        # projections as one block-diagonal 1x1 convolution.
        blocks = head.output_block
        if len(blocks) != 4 or any(len(b) != 3 or not isinstance(b[1], nn.ReLU) for b in blocks):
            raise ValueError("Unexpected FoundationGeo output head")
        self.register_buffer("spatial", torch.cat([b[0].weight for b in blocks]).half())
        self.register_buffer("bias", torch.cat([b[0].bias for b in blocks]).half())
        weights = torch.block_diag(*(b[2].weight[:, :, 0, 0] for b in blocks))
        self.register_buffer("pointwise", weights[:, :, None, None].half())
        self.register_buffer("offset", torch.cat([b[2].bias for b in blocks]).half())

    def forward(self, *taps):
        projected = [
            layer(x.transpose(1, 2).reshape(1, 1024, 35, 46))
            for layer, x in zip(self.projects, taps)
        ]
        x = torch.stack(projected).float().sum(0).half()
        for i, stage in enumerate(self.upsample):
            x = stage(torch.cat((x, getattr(self, f"uv{i}")), dim=1))
        x = F.interpolate(x, (561, 748), mode="bilinear", align_corners=False)
        x = F.pad(torch.cat((x, self.uv3), dim=1), (1, 1, 1, 1), mode="replicate")
        x = F.relu(F.conv2d(x, self.spatial, self.bias))
        return F.conv2d(x, self.pointwise, self.offset)


def compile_decoder(head, directory, trt, logger):
    module = Decoder(head).eval()
    taps = tuple(torch.zeros((1, 1610, 1024), device="cuda", dtype=torch.float16) for _ in range(4))
    torch.onnx.export(
        module,
        taps,
        str(directory / "blocks.onnx"),
        opset_version=17,
        input_names=[f"tap{i}" for i in range(4)],
        output_names=["outputs"],
    )
    del module, taps
    torch.cuda.empty_cache()
    build_plan(trt, logger, directory, tuned=True)


def _engine_path(camera, trt):
    device = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader"], text=True
    ).strip()
    stamp = (camera.spec, device, trt.__version__, torch.__version__)
    source = "".join(inspect.getsource(obj) for obj in (Decoder, compile_decoder, build_plan))
    key = hashlib.sha256((source + repr(stamp)).encode()).hexdigest()[:24]
    return (
        Path(os.environ.get("XDG_CACHE_HOME", "/cache"))
        / "tensorrt"
        / f"foundationgeo-decoder-{key}.plan"
    )


class _Runtime:
    def __init__(self, trt, logger, path):
        self.logger = logger
        self.runtime = trt.Runtime(logger)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Could not load {path}, remove it to recompile")
        self.names = ("tap0", "tap1", "tap2", "tap3", "outputs")
        for name in self.names:
            shape = (1, 7, 561, 748) if name == "outputs" else (1, 1610, 1024)
            dtype = self.engine.get_tensor_dtype(name)
            if dtype != trt.float16 or tuple(self.engine.get_tensor_shape(name)) != shape:
                raise ValueError(f"Unexpected FoundationGeo decoder binding {name}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Cannot create TensorRT decoder context")

    def __call__(self, taps, image):
        if tuple(image.shape) != (1, 3, 561, 748) or len(taps) != 4:
            raise ValueError("Expected the pinned batch-one 640x480 FoundationGeo input")
        inputs = [x.half().contiguous() for x, _ in taps]
        if any(tuple(t.shape) != (1, 1610, 1024) or not t.is_cuda for t in inputs):
            raise ValueError("Unexpected FoundationGeo decoder patch grid")
        result = inputs[0].new_empty((1, 7, 561, 748))
        for name, tensor in zip(self.names, [*inputs, result]):
            if not self.context.set_tensor_address(name, tensor.data_ptr()):
                raise RuntimeError(f"Could not bind FoundationGeo decoder {name}")
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("FoundationGeo TensorRT decoder execution failed")
        return result.split((3, 1, 1, 2), dim=1)


@torch.no_grad()
def install_decoder(camera):
    """Install after the encoder. The original module retains its semantic pre-hook."""
    import tensorrt_libs  # noqa: F401
    import tensorrt_bindings as trt

    head = camera.model.head
    if isinstance(head.forward, _Runtime):
        return
    if len(head.projects) != 4 or len(head.upsample_blocks) != 3:
        raise ValueError("Unexpected FoundationGeo decoder stages")
    if any(
        len(block) != 3
        or block[0].padding_mode != "replicate"
        or block[2].kernel_size != (1, 1)
        or block[2].out_channels != width
        for block, width in zip(head.output_block, (3, 1, 1, 2), strict=True)
    ):
        raise ValueError("Unexpected FoundationGeo decoder output layout")
    path = _engine_path(camera, trt)
    path.parent.mkdir(exist_ok=True, parents=True)
    # TensorRT uses one process-wide logger. Reuse the encoder's reference.
    logger = camera.model.backbone.trt_blocks.logger
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            print("Building FoundationGeo TensorRT decoder on this GPU", flush=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                compile_decoder(head, Path(tmp), trt, logger)
                (Path(tmp) / "blocks.plan").replace(path)
    runtime = _Runtime(trt, logger, path)
    print(
        f"Loaded {path.name} with {runtime.engine.device_memory_size_v2 / 2**20:.1f} MiB context",
        flush=True,
    )
    head.forward = runtime
    # Keep the existing module object and its hooks. Only the TensorRT engine
    # needs the decoder weights on the GPU after the context is ready.
    head.cpu()
    torch.cuda.empty_cache()
