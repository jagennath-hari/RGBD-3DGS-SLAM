# TensorRT tuning for UniDepthV2

The [predictor image](../docker/Dockerfile) pins TensorRT **10.13.3.9** for CUDA 12.
The [encoder](../docker/splatslam/trt_encoder.py) uses the Python API. Its engine
covers the 24 transformer blocks. PyTorch handles patch embedding, camera
estimation and the depth decoder. An engine-only timing omits that work and
the cost of sharing the GPU with tracking and mapping.

## Reproduce on the target GPU

Run these commands from the repository root after [Docker setup](../docker/README.md#online-splatslam).
The check compiles a local plan on its first use. The benchmark compares one
candidate against the regular PyTorch and FP32 controls. The final command
runs all RGB frames through tracking and mapping.

```bash
./scripts/start-splatslam.sh --check --depth-backend trt-tuned-graph
./scripts/start-splatslam.sh --benchmark-depth --depth-backend trt-tuned-graph --frames 128 --stride 20
./scripts/start-splatslam.sh --depth-backend trt-tuned-graph
```

Use `trt-tuned-base` for the level 2 control and `trt-tuned` for level 5
with eager decoding. All three select FP16 attention projections, attention
products, MLP projections and GELU. Softmax, normalization, residual addition
and camera estimation keep FP32 tensor boundaries. The depth head uses
PyTorch autocast. The FP32 camera still comes from the current RGB frame.

The [CUDA graph](../docker/splatslam/cuda_graph.py) specializes the pinned
UniDepthV2 ViT-L/14 decoder for one 640×480 frame. It keeps the position
encoding and image-size factors on the GPU and copies new RGB bytes into a
fixed buffer each time. It computes only axial depth and the camera matrix.
It omits the confidence branch and the three-channel point cloud. The pinned
decoder passes only the final depth scale to its last convolutions, so the
graph skips the unused earlier scale projections. Each startup checks a new
input pattern against the full decoder before streaming any predictions.
The code fails on unsupported padding, scale or model shapes.

The repository uses [the UniDepth fork](https://github.com/jagennath-hari/UniDepth/tree/ca501ce2c621132d62090e6b1e4805b2d79593f4).
[UniK3D](https://github.com/jagennath-hari/UniK3D/blob/8e0e78bb7ef5dcc4682b26b40a00a91711d9f4e1/unik3d/models/unik3d.py#L368-L395)
returns rays and depth. Using it in this tracker would require a camera
adapter, new plans and a separate validation of the predicted geometry.

## Verify attention fusion

NVIDIA's [current attention guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/transformers-fused-attention.html)
describes several releases. The direct `IAttention` API arrived in
[10.14.1](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/getting-started/release-notes-10/10.14.1.html).
The guide dates its FP16 fused attention example with explicit FP32
accumulation to 11.3. Neither feature can be assumed on this pin.

For 10.13.3, export the [primitive attention pattern](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-with-transformers.html).
Scale Q before the first matrix product, apply softmax over keys, then
multiply by V. TensorRT can fuse this graph. Verify the compiled plan with
detailed profiling metadata and the engine inspector. Look for fused MHA
operations across all 24 blocks. If the inspector is inconclusive, check
the CUDA kernel trace for separate score, softmax and value kernels.
FP32 softmax alone says nothing about the accumulation precision of the
two matrix products.

## Which settings can help?

The following [TensorRT 10.x command-line options](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/reference/command-line-programs.html)
describe separate experiments. They are not launcher flags.

| Option | Application to this pipeline |
| --- | --- |
| `--builderOptimizationLevel=5` | Compare with the original level 2 at fixed precision. [Level 5](https://github.com/NVIDIA/TensorRT/blob/release/10.13/include/NvInfer.h#L9567-L9588) benchmarks generated kernels against precompiled implementations. Measure cold build time separately. |
| `--maxAuxStreams=0` | Test when VRAM matters. [Parallel streams](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/optimization.html) can prevent activation buffer reuse. Check latency too. |
| `--useCudaGraph` | [Capture](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/optimization.html) a warmed-up, fixed-shape context with stable buffer addresses. Count persistent buffers in VRAM and include any input copy in timing. Gains depend on CPU launch overhead. |
| `--useSpinWait` | Useful for timing jitter. Busy-waiting costs host CPU and power, especially on laptops. It does not shrink the GPU model. |
| `--useRuntime=full` | The Python code already uses the full runtime. Lean and dispatch runtimes serve version-compatible deployment. |
| `--precisionConstraints=obey` | This controls weakly typed layer constraints. The [strongly typed network](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/precision-control.html) derives tensor types from the graph and explicit casts. |
| `--allowGPUFallback` | Applies to layers unsupported by a selected DLA accelerator. The RTX pipeline already runs on the GPU. |
| `--tacticSources` | [TensorRT 10.13](https://github.com/NVIDIA/TensorRT/blob/release/10.13/include/NvInferRuntime.h#L2742-L2765) deprecates `CUBLAS`, `CUBLAS_LT` and `CUDNN`. `JIT_CONVOLUTIONS` and `EDGE_MASK_CONVOLUTIONS` are enabled by default and target convolutions outside this engine. |
| `--sparsity=enable` | Only eligible weights can use sparse tactics. All 96 encoder projection and MLP matrices fail the check below. |

## Check the checkpoint before enabling sparsity

[Structured sparsity](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/io-formats-sparsity.html)
requires at least two zeros in every group of four weights along the reduction
axis. The first input-channel quartet of every tested matrix contained **four
nonzero values** in both FP32 and FP16. That single counterexample per
matrix rules out eligibility. Forcing sparsity would modify the checkpoint.

Reproduce on CPU with the pinned model loaded by `predict.load_model()`
before any precision conversion.

```python
import torch
from predict import load_model

encoder = load_model().pixel_encoder
layers = [layer for block in encoder.blocks
          for layer in (block.attn.qkv, block.attn.proj, block.mlp.fc1, block.mlp.fc2)]
assert len(layers) == 96
for dtype in (torch.float32, torch.float16):
    assert all(torch.count_nonzero(layer.weight[0, :4].to(dtype)) == 4 for layer in layers)
```

## When a plugin warrants the work

Consider an [IPluginV3 CUDA implementation](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/extending-custom-layers.html)
if profiling shows substantial time or temporary memory in an unfused
operation. For attention, a useful candidate would tile the computation and
avoid writing the full score matrix to device memory. Compare against the
best native plan, including plugin workspace and graph capture compatibility.
Check the [depth and camera differences](unidepth-precision.md) and the full
tracked trajectory before judging whether a kernel improves SLAM.

## Standalone predictor results

The [benchmark](../docker/splatslam/benchmark.py) checks decoded RGB hashes and
timestamps against the FP32 run. These tests used two RTX A6000 cards and the
Freiburg 3 office sequence, starting at RGB row zero. Each backend ran in its
own process without the mapper. Compare timings and memory within one card.

- Median and p95 measure per-frame prediction, including preprocessing and
  copying depth and camera estimates to the CPU. Timing excludes file decoding,
  startup, engine builds, graph capture and the first three frames.
- MiB is the maximum device-wide memory usage sampled after each prediction.
  It includes other users of the GPU and can miss short-lived peaks.
- Depth Δ is the mean absolute relative difference from FP32 across pixels,
  expressed as a percentage. The tables give the average and maximum of those
  frame means across all frames, including warm-up. They measure agreement
  with FP32. Ground-truth depth and camera poses were unavailable to the model.

The engine inspector reported **24 MHA layers out of 169 layers** and
**31.5 MiB** of execution context memory for the tested TensorRT variants.
The `_gemm_mha_v2` entries indicate native fusion across the 24 blocks.
The original `trt-mixed-depth` already showed 24 MHA entries. A custom
attention plugin would have to outperform an already fused implementation.

### GPU 0 · 128 frames at stride 20

Runs A and B used the same inputs and the same tuned plan. Run A tested
CUDA graph capture with the full decoder. Run B tested the final
[SLAM graph](../docker/splatslam/cuda_graph.py), which skips unused
confidence, point-cloud and intermediate depth outputs. Only the final
graph is exposed as `trt-tuned-graph`.

| Run | Predictor | Median ms | p95 ms | MiB | Mean depth Δ % | Worst frame Δ % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | `fp32` | 139.87 | 141.29 | 2454 | 0 | 0 |
| A | `pytorch` | 48.70 | 49.06 | 3256 | 0.02936 | 0.25371 |
| A | `trt-tuned` | 40.65 | 41.26 | 2008 | 0.04938 | 0.53252 |
| A | Full decoder in CUDA graph | 39.36 | 39.97 | 2028 | 0.04938 | 0.53252 |
| B | `fp32` | 139.79 | 141.09 | 2454 | 0 | 0 |
| B | `trt-tuned-graph` | 33.92 | 34.38 | 1974 | 0.04938 | 0.53252 |

Graph capture alone cut median latency by 3.2% and added 20 MiB in run A.
Skipping unused outputs in run B saved another 5.44 ms and 54 MiB versus
the full graph. Relative to run A's PyTorch autocast baseline, the final
predictor used **30.3% less median time and 39.4% less sampled VRAM**.
Its largest deviation from FP32 in either focal length was 0.16822%.
The largest principal point shift in either coordinate was 0.0598 pixels.

### GPU 1 · 64 frames at stride 40

`trt-tuned-base` adds FP16 GELU to `trt-mixed-depth` and retains builder
level 2. `trt-tuned` uses the same precision groups with level 5, zero
auxiliary streams, detailed profiling metadata, all five tactic sources
listed above and sparse tactics enabled. All these options were changed
together. The final graph uses that same tuned engine.

| Predictor | Median ms | p95 ms | MiB | Mean depth Δ % | Worst frame Δ % |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fp32` | 145.45 | 152.25 | 2879 | 0 | 0 |
| `trt-mixed-depth` | 42.12 | 44.50 | 2435 | 0.05256 | 0.57400 |
| `trt-tuned-base` | 42.30 | 43.84 | 2435 | 0.04958 | 0.11065 |
| `trt-tuned` | 42.69 | 45.13 | 2433 | 0.04958 | 0.11065 |
| `trt-tuned-graph` | 36.30 | 38.58 | 2399 | 0.04958 | 0.11065 |

The level 5 settings alone showed no speedup over the level 2 control in
this sample. The final graph saved **13.8% median time and 36 MiB** versus
`trt-mixed-depth`. The 64-frame sample skipped row 140, the worst frame
for the tuned predictor in the larger comparison.

A separate GPU 1 parity check compared the final graph directly with eager
`trt-tuned` over 128 frames at stride 20. Both depth and intrinsics matched
exactly on all 128 inputs. That verifies the decoder simplification for the
sample. The online replay also tests the downstream effect on tracking.

## Full RGB-only replay

The comparison uses all 2,585 RGB timestamps in order. Each run estimates
poses from 3D Gaussian rasterization with RGB and predicted metric depth.
Tracking uses 12 updates per frame after initialization. Mapping uses four
updates per frame plus 60 initialization updates. There is no supplied
calibration, sensor depth or ground-truth pose.

Audit the output first. Then compare to a replay made with
`--depth-backend pytorch`, keeping the same tracker, model revisions and budgets.

```bash
python3 tests/verify-splatslam-replay.py output/splatslam/fr3-online-RUN_ID \
    data/rgbd_dataset_freiburg3_long_office_household/rgb.txt
python3 tests/compare-splatslam-replays.py output/splatslam/fr3-online-REFERENCE_ID \
    output/splatslam/fr3-online-RUN_ID --lag 30
```

The reference is the [original audited PyTorch replay](splatslam.md#freiburg-3-office-results).
Both tuned runs used their own device-specific plans and ran concurrently
on separate RTX A6000 cards. GPU 1 also drove the desktop. Device-wide VRAM
therefore includes different background usage. Compare each card to its own
PyTorch run. Loop timing excludes the final map evaluation. One pair of
runs cannot isolate the effects of precision, map size and machine load.

| Replay | Loop seconds | Sampled MiB | Final Gaussians | Median inference ms |
| --- | ---: | ---: | ---: | ---: |
| PyTorch, GPU 0 | 403.97 | 3813 | 11,766 | 62.72 |
| PyTorch repeat, GPU 1 | 417.90 | 4309 | 16,550 | 65.02 |
| Previous `trt-mixed-depth`, GPU 0 | 373.61 | 2567 | 13,295 | 52.77 |
| Tuned graph, GPU 0 | 386.73 | 2551 | 16,293 | 43.42 |
| Tuned graph, GPU 1 | 393.22 | 2977 | 14,457 | 44.22 |

Both tuned replays passed the audit with 2,584 tracked poses after
initialization and 10,400 RGB-D updates each. They pruned 81,927 and
75,851 Gaussians, respectively. The loop took **4.3% and 5.9% less time**
than PyTorch on the corresponding cards and sampled device usage fell
**33.1% and 30.9%**. Overlapped inference explains part of the gap between
the isolated prediction speedup and the smaller end-to-end improvement.
The earlier mixed-depth run still had the lowest loop time in this set.

### Motion agreement

For each 30-frame window, compare the relative transformations
`inverse(T[i]) @ T[i+30]` between the reference and the candidate.
The table reports differences over all 2,555 windows. The final columns
compare final camera poses directly in the shared first-frame coordinates.

| Replay | Median translation mm | p95 mm | Median angle ° | p95 ° | Final position Δ m | Final angle Δ ° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch repeat | 68.4 | 243.0 | 2.36 | 12.87 | 1.76 | 44.7 |
| Previous `trt-mixed-depth` | 69.6 | 200.0 | 2.73 | 9.64 | 4.27 | 94.4 |
| Tuned graph, GPU 0 | 57.1 | 205.3 | 2.01 | 10.33 | 0.63 | 35.1 |
| Tuned graph, GPU 1 | 59.1 | 214.6 | 2.09 | 9.93 | 2.33 | 44.5 |

![Global position difference and local translation differences compared with the original PyTorch replay](tensorrt-motion.png)

The lower chart uses a 31-window rolling median for readability. The
table uses unsmoothed values. The tuned graph is the SplatSLAM default
because it reduced both predictor latency and memory while showing
local motion differences comparable to a PyTorch repeat on this sequence.
Long-term variability remains substantial. One tuned run ended farther
from the reference than the PyTorch repeat. No ground truth was used, so
these comparisons cannot establish absolute tracking accuracy. Test again
on the target laptop before drawing conclusions about RTX 4070 performance.
