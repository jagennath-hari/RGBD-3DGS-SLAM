"""Inference-only CUDA path for the pinned FoundationGeo v1.1 camera.

Compile the two pointwise kernels before any graph capture. Convolutions and
FP32 group normalization retain PyTorch's kernels and autocast policy.
"""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


_SOURCE = rb"""
__device__ __forceinline__ float read_half(unsigned short bits) {
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}
__device__ __forceinline__ unsigned short write_half(float value) {
    unsigned short bits;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return bits;
}

// Each thread writes one padded NCHW element. Fuse bilinear upsampling with
// FP16 conversion and the two view-plane channels. Keep interpolation in FP32.
extern "C" __global__ void prepare(
    const unsigned short* __restrict__ low, const float* __restrict__ uv,
    unsigned short* __restrict__ result)
{
    constexpr int H=561, W=748, C=64, h=280, w=368;
    const int col=blockIdx.x * blockDim.x + threadIdx.x;
    const int row=blockIdx.y, k=blockIdx.z;
    if (col>=W+2) return;
    const int x=min(max(col-1,0),W-1), y=min(max(row-1,0),H-1);
    float value;
    if (k<C) {
        const float px=fmaxf(0.f, ((float)w/W)*(x+0.5f)-0.5f);
        const float py=fmaxf(0.f, ((float)h/H)*(y+0.5f)-0.5f);
        const int x0=(int)px, x1=min(x0+1,w-1);
        const int y0=(int)py, y1=min(y0+1,h-1);
        const float a=px-x0, b=py-y0;
        const auto src=low+k*h*w;
        const float top=(1-a)*read_half(src[y0*w+x0])+a*read_half(src[y0*w+x1]);
        const float bottom=(1-a)*read_half(src[y1*w+x0])+a*read_half(src[y1*w+x1]);
        value=(1-b)*top+b*bottom;
    } else {
        value=uv[((k-C)*H+y)*W+x];
    }
    result[(k*(H+2)+row)*(W+2)+col]=write_half(value);
}

// Fuse ReLU, replicated border and FP16 conversion after group normalization.
extern "C" __global__ void activate(const float* __restrict__ src,
                                    unsigned short* __restrict__ dst, int h, int w) {
    const int col=blockIdx.x*blockDim.x+threadIdx.x;
    const int row=blockIdx.y, k=blockIdx.z;
    if (col >= w+2) return;
    const int x=min(max(col-1,0),w-1), y=min(max(row-1,0),h-1);
    const float v=src[(k*h+y)*w+x];
    dst[(k*(h+2)+row)*(w+2)+col]=write_half(v<=0.f ? 0.f : v);
}
"""


def _check(code, operation):
    if code:
        raise RuntimeError(f"FoundationGeo {operation} failed with status {code}")


def _compile(device):
    # The runtime image includes NVRTC with Torch, and has no C++ toolchain.
    from nvidia.cuda_nvrtc import lib

    nvrtc = ct.CDLL(str(Path(lib.__file__).with_name("libnvrtc.so.12")))
    program = ct.c_void_p()
    _check(
        nvrtc.nvrtcCreateProgram(ct.byref(program), _SOURCE, b"decoder.cu", 0, None, None), "create"
    )
    try:
        arch = b"--gpu-architecture=compute_%d%d" % torch.cuda.get_device_capability(device)
        if nvrtc.nvrtcCompileProgram(program, 1, (ct.c_char_p * 1)(arch)):
            size = ct.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(program, ct.byref(size))
            log = ct.create_string_buffer(size.value)
            nvrtc.nvrtcGetProgramLog(program, log)
            raise RuntimeError(log.value.decode(errors="replace"))
        size = ct.c_size_t()
        _check(nvrtc.nvrtcGetPTXSize(program, ct.byref(size)), "get PTX size")
        ptx = ct.create_string_buffer(size.value)
        _check(nvrtc.nvrtcGetPTX(program, ptx), "get PTX")
        return ptx
    finally:
        nvrtc.nvrtcDestroyProgram(ct.byref(program))


@lru_cache(maxsize=None)
def _kernels(device):
    # One CUDA module per Torch device. Keep it alive for graph replays.
    driver, module = ct.CDLL("libcuda.so.1"), ct.c_void_p()
    with torch.cuda.device(device):
        _check(driver.cuModuleLoadData(ct.byref(module), _compile(device)), "load")
    prepare, activate = ct.c_void_p(), ct.c_void_p()
    for name, func in ((b"prepare", prepare), (b"activate", activate)):
        _check(driver.cuModuleGetFunction(ct.byref(func), module, name), "resolve")
    return driver, prepare, activate


def _launch(x, uv=None):
    if not x.is_cuda or not x.is_contiguous() or x.ndim != 4 or x.shape[0] != 1:
        raise ValueError("Expected one contiguous NCHW CUDA tensor")
    driver, prepare, activate = _kernels(x.device)
    _, c, h, w = x.shape
    if uv is not None:
        if (
            (c, h, w) != (64, 280, 368)
            or x.dtype != torch.float16
            or uv.shape != (1, 2, 561, 748)
            or uv.dtype != torch.float32
            or uv.device != x.device
            or not uv.is_contiguous()
        ):
            raise ValueError("Unexpected FoundationGeo upsampling inputs")
        output = x.new_empty((1, 66, 563, 750))
        args = [ct.c_void_p(t.data_ptr()) for t in (x, uv, output)]
        kernel = prepare
    else:
        if x.dtype != torch.float32:
            raise ValueError("Expected FP32 residual normalization")
        output = x.new_empty((1, c, h + 2, w + 2), dtype=torch.float16)
        args = [ct.c_void_p(t.data_ptr()) for t in (x, output)] + [ct.c_int(h), ct.c_int(w)]
        kernel = activate
    _, c, height, width = output.shape
    pointers = (ct.c_void_p * len(args))(*(ct.addressof(a) for a in args))
    with torch.cuda.device(x.device):
        stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        _check(
            driver.cuLaunchKernel(
                kernel, (width + 255) // 256, height, c, 256, 1, 1, 0, stream, pointers, None
            ),
            "launch",
        )
    return output


def _validate_conv(conv):
    if not (
        isinstance(conv, nn.Conv2d)
        and conv.padding_mode == "replicate"
        and conv.padding == (1, 1)
        and conv.kernel_size == (3, 3)
        and conv.groups == 1
        and conv.stride == conv.dilation == (1, 1)
    ):
        raise ValueError("Expected a replicate-padded 3x3 convolution")


class _Decoder:
    def __init__(self, head):
        from foundationgeo.model.v1 import normalized_view_plane_uv

        if (
            head.training
            or len(head.output_block) != 4
            or len(head.projects) != 4
            or len(head.upsample_blocks) != 3
        ):
            raise ValueError("Expected the evaluation head of FoundationGeo v1.1")
        device = next(head.parameters()).device
        _kernels(device)
        self.projects = head.projects
        self.stages = []
        for stage in head.upsample_blocks:
            upsample, *residuals = stage
            for block in residuals:
                layers = block.layers
                if (
                    len(layers) != 6
                    or not isinstance(block.skip_connection, nn.Identity)
                    or not all(isinstance(layers[i], nn.ReLU) for i in (1, 4))
                ):
                    raise ValueError("Unexpected residual block")
                for i in (2, 5):
                    _validate_conv(layers[i])
            self.stages.append((upsample, [b.layers for b in residuals]))
        self.uv = (
            normalized_view_plane_uv(
                width=748, height=561, aspect_ratio=748 / 561, dtype=torch.float32, device=device
            )
            .permute(2, 0, 1)[None]
            .contiguous()
        )
        self.coordinates = normalized_view_plane_uv
        self.pairs = []
        for idx in (0, 2):
            a, b = head.output_block[idx], head.output_block[idx + 1]
            for branch in (a, b):
                _validate_conv(branch[0])
                if (
                    len(branch) != 3
                    or branch[0].weight.shape[:2] != (32, 66)
                    or not isinstance(branch[1], nn.ReLU)
                    or branch[2].kernel_size != (1, 1)
                ):
                    raise ValueError("Unexpected decoder output branch")
            weight = torch.cat([a[0].weight, b[0].weight]).half()
            bias = torch.cat([a[0].bias, b[0].bias]).half()
            self.pairs.append((weight, bias, (a[2], b[2])))

    def __call__(self, hidden_states, image):
        if image.shape[-2:] != (561, 748) or image.shape[0] != 1 or len(hidden_states) != 4:
            raise ValueError(
                "Fused FoundationGeo requires a single 561x748 image and four feature taps"
            )
        parts = [
            project(tap.transpose(1, 2).unflatten(2, (35, 46)).contiguous())
            for project, (tap, _) in zip(self.projects, hidden_states)
        ]
        x = torch.stack(parts, dim=1).sum(dim=1)
        for upsample, residuals in self.stages:
            h, w = x.shape[-2:]
            uv = self.coordinates(
                width=w, height=h, aspect_ratio=748 / 561, dtype=x.dtype, device=x.device
            )
            x = upsample(torch.cat([x, uv.permute(2, 0, 1)[None]], dim=1))
            for layers in residuals:
                skip = x
                for i in (0, 3):
                    conv = layers[i + 2]
                    x = F.conv2d(_launch(layers[i](x)), conv.weight, conv.bias)
                x = x + skip
        padded = _launch(x, self.uv)
        outputs = []
        for weight, bias, tails in self.pairs:
            pair = F.conv2d(padded, weight, bias).relu_()
            outputs.extend(
                F.conv2d(part, tail.weight, tail.bias)
                for part, tail in zip(pair.chunk(2, 1), tails)
            )
            del pair
        return outputs


@torch.no_grad()
def install_decoder(camera):
    """Preserve the original head module so its feature pre-hook still fires."""
    camera.model.head.forward = _Decoder(camera.model.head)
