"""Build the shared TensorRT plan and run FoundationGeo encoder taps."""

import torch
from torch import nn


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
