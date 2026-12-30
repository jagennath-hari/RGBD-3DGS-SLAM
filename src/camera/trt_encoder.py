"""Optional TensorRT execution of the pinned UniDepthV2 ViT-L/14 blocks."""

import fcntl
import hashlib
import inspect
import os
import subprocess
import tempfile
from pathlib import Path

import torch
from stream import HEIGHT, WEIGHTS, WIDTH
from torch import nn

GROUPS = ("projection", "attention", "softmax", "mlp", "gelu", "norm", "residual")
PRESETS = {
    "fp32": (),
    "linear": ("projection", "mlp"),
    "mixed": ("projection", "mlp", "attention"),
    "balanced": ("projection", "mlp", "attention", "softmax", "gelu"),
    "half": GROUPS,
}


# Toggle one boundary at a time. Reuse trt-linear for the attention-off case.
TOGGLES = {}
for group in GROUPS:
    mixed = PRESETS["mixed"]
    if group in mixed:
        TOGGLES[f"without-{group}"] = tuple(g for g in mixed if g != group)
    else:
        TOGGLES[f"with-{group}"] = (*mixed, group)
PROFILES = {**PRESETS, **TOGGLES, "tuned": TOGGLES["with-gelu"]}


class MixedBlocks(nn.Module):
    """Expose independent precision boundaries in the frozen DINOv2 blocks."""

    def __init__(self, encoder, groups):
        super().__init__()
        self.blocks = encoder.blocks
        self.depths = encoder.depths
        self.dtype = {g: torch.float16 if g in groups else torch.float32 for g in GROUPS}
        for block in self.blocks:
            block.attn.to(self.dtype["projection"])
            block.mlp.to(self.dtype["mlp"])
            for norm in (block.norm1, block.norm2):
                norm.to(self.dtype["norm"])
            for scale in (block.ls1, block.ls2):
                scale.to(self.dtype["residual"])

    def forward(self, x):
        outputs = []
        batch, length, width = x.shape
        d = self.dtype
        x = x.to(d["residual"])
        for i, block in enumerate(self.blocks, 1):
            attn = block.attn
            normalized = block.norm1(x.to(d["norm"]))
            qkv = attn.qkv(normalized.to(d["projection"])).to(d["attention"])
            q, k, v = (
                qkv.reshape(batch, length, 3, attn.num_heads, -1).permute(2, 0, 3, 1, 4).unbind()
            )
            logits = (q * attn.scale) @ k.transpose(-1, -2)
            weights = logits.to(d["softmax"]).softmax(dim=-1)
            context = (weights.to(d["attention"]) @ v).transpose(1, 2).reshape(batch, length, width)
            x = x + block.ls1(attn.proj(context.to(d["projection"])).to(d["residual"]))
            normalized = block.norm2(x.to(d["norm"]))
            hidden = block.mlp.fc1(normalized.to(d["mlp"]))
            activated = block.mlp.act(hidden.to(d["gelu"]))
            x = x + block.ls2(block.mlp.fc2(activated.to(d["mlp"])).to(d["residual"]))
            if i in self.depths:
                outputs.append(x.float())
        return tuple(outputs)


def compile_engine(trt, logger, encoder, shape, directory, profile):
    print("Building mixed-precision TensorRT ViT engine on this GPU", flush=True)
    onnx = directory / "blocks.onnx"
    # TensorRT compilation uses static shapes, batch one and explicit casts.
    blocks = MixedBlocks(encoder, PROFILES[profile]).eval().cuda()
    torch.onnx.export(
        blocks,
        torch.zeros(shape, device="cuda"),
        str(onnx),
        input_names=["tokens"],
        output_names=[f"tap_{i}" for i in encoder.depths],
        opset_version=17,
    )
    blocks.cpu()
    torch.cuda.empty_cache()
    build_plan(trt, logger, directory, profile == "tuned")


def build_plan(trt, logger, directory, tuned):
    onnx = directory / "blocks.onnx"
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx)):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    config.builder_optimization_level = 2
    if tuned:
        config.builder_optimization_level = 5
        config.max_aux_streams = 0
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        config.set_flag(trt.BuilderFlag.SPARSE_WEIGHTS)
        sources = sum(1 << int(source) for source in trt.TacticSource.__members__.values())
        if not config.set_tactic_sources(sources):
            raise RuntimeError("TensorRT rejected the requested tactic sources")
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT failed to compile the encoder")
    (directory / "blocks.plan").write_bytes(plan)


class TappedEncoder(nn.Module):
    """Preserve upstream token preparation and normalization around the four taps."""

    def __init__(self, encoder, blocks):
        super().__init__()
        self.encoder = encoder
        self.blocks = blocks
        encoder.blocks = nn.ModuleList()

    def forward(self, image):
        tokens = self.encoder.prepare_tokens_with_masks(image).contiguous()
        outputs = self.blocks(tokens)
        if self.encoder.use_norm:
            outputs = [self.encoder.norm(x) for x in outputs]
        h, w = (n // self.encoder.patch_size for n in image.shape[-2:])
        return [x[:, 1:].reshape(1, h, w, -1) for x in outputs], [x[:, :1] for x in outputs]


def install_blocks(model, blocks):
    from unidepth.models.unidepthv2.unidepthv2 import last_stack

    encoder = model.pixel_encoder
    if (
        list(encoder.depths) != [6, 12, 18, 24]
        or len(encoder.blocks) != 24
        or encoder.num_register_tokens
        or model.stacking_fn is not last_stack
    ):
        raise ValueError("Expected the pinned UniDepthV2 ViT-L/14 configuration")
    model.pixel_encoder = TappedEncoder(encoder, blocks)
    model.slices_encoder_range = [(i, i + 1) for i in range(len(encoder.depths))]


class TensorRTBlocks(nn.Module):
    def __init__(self, trt, logger, shape, path, depths):
        super().__init__()
        self.logger = logger
        self.runtime = trt.Runtime(logger)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Unable to load {path}. Remove this local plan to rebuild.")
        inspector = self.engine.create_engine_inspector()
        layers = [
            inspector.get_layer_information(i, trt.LayerInformationFormat.ONELINE)
            for i in range(self.engine.num_layers)
        ]
        mha = sum("mha" in layer.lower() for layer in layers)
        print(
            f"TensorRT reports {mha} MHA layers in {len(layers)} layers, "
            f"{self.engine.device_memory_size_v2 / 2**20:.1f} MiB context memory",
            flush=True,
        )
        self.shape = shape
        self.names = ["tokens", *(f"tap_{i}" for i in depths)]
        for name in self.names:
            if (
                tuple(self.engine.get_tensor_shape(name)) != shape
                or self.engine.get_tensor_dtype(name) != trt.float32
            ):
                raise ValueError(f"Invalid TensorRT binding {name}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Cannot allocate TensorRT context")

    def forward(self, tokens):
        if tuple(tokens.shape) != self.shape or tokens.dtype != torch.float32 or not tokens.is_cuda:
            raise ValueError(f"Expected float32 CUDA tokens shaped {self.shape}")
        outputs = [torch.empty_like(tokens) for _ in self.names[1:]]
        for name, tensor in zip(self.names, [tokens, *outputs]):
            if not self.context.set_tensor_address(name, tensor.data_ptr()):
                raise RuntimeError(f"Failed to bind {name}")
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return outputs


def enable_tensorrt(model, profile):
    import tensorrt_bindings as trt
    import tensorrt_libs  # noqa: F401
    from unidepth.models.unidepthv2.unidepthv2 import get_paddings, get_resize_factor

    # Reuse matching plans across probes and deployed profiles.
    profile = {"without-attention": "linear", "attention": "without-mlp"}.get(profile, profile)
    depth_autocast = {"tuned-base": "with-gelu", "tuned": "tuned", "mixed-depth": "mixed"}
    if profile in depth_autocast:
        autocast_module(model.pixel_decoder.depth_layer)
        profile = depth_autocast[profile]
    encoder = model.pixel_encoder
    bounds = model.shape_constraints
    _, padded = get_paddings((HEIGHT, WIDTH), bounds["ratio_bounds"])
    _, (h, w) = get_resize_factor(padded, (bounds["pixels_min"], bounds["pixels_max"]))
    shape = (1, (h // encoder.patch_size) * (w // encoder.patch_size) + 1, encoder.embed_dim)
    gpu = torch.cuda.get_device_properties(0)
    # The launcher exposes exactly one GPU. Even identically named boards
    # can have different TensorRT tactic choices and compatibility checks.
    device = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader"], text=True
    ).strip()
    identity = (
        device,
        profile,
        PROFILES[profile],
        WEIGHTS,
        os.environ["UNIDEPTH_REVISION"],
        trt.__version__,
        torch.__version__,
        gpu.name,
        gpu.major,
        gpu.minor,
        gpu.multi_processor_count,
        shape,
    )
    key = hashlib.sha256(
        (inspect.getsource(MixedBlocks) + inspect.getsource(compile_engine) + inspect.getsource(build_plan)).encode()
        + repr(identity).encode()
    ).hexdigest()[:24]
    cache = Path(os.environ.get("XDG_CACHE_HOME", "/cache")) / "tensorrt"
    cache.mkdir(exist_ok=True)
    path = cache / f"vitl14-{profile}-{key}.plan"
    logger = trt.Logger(trt.Logger.WARNING)
    with (cache / f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                compile_engine(trt, logger, encoder, shape, Path(tmp), profile)
                (Path(tmp) / "blocks.plan").replace(path)
    print(f"Loading TensorRT {trt.__version__} engine {path.name}", flush=True)
    install_blocks(model, TensorRTBlocks(trt, logger, shape, path, encoder.depths))


def autocast_module(module):
    """Confine PyTorch autocast to a single module and restore FP32 on exit."""
    original = module.forward

    def forward(*args, **kwargs):
        with torch.autocast("cuda", dtype=torch.float16):
            result = original(*args, **kwargs)
        if isinstance(result, tuple):
            return tuple(x.float() for x in result)
        return result.float()

    module.forward = forward


def probe(model, group):
    """Screen one group at a time before paying the TensorRT compilation cost."""
    modules = {
        "camera": model.pixel_decoder.camera_layer,
        "depth": model.pixel_decoder.depth_layer,
        "patch": model.pixel_encoder.patch_embed,
    }
    if group in modules:
        autocast_module(modules[group])
    else:
        groups = (group,) if group in GROUPS else PROFILES[group]
        install_blocks(model, MixedBlocks(model.pixel_encoder, groups))
