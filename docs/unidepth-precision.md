# UniDepthV2 precision and online replay

See [TensorRT tuning and full replays](tensorrt-tuning.md) for the later
CUDA graph profile. This page records the original sweep. On the tested RTX A6000,
`trt-mixed-depth` was the fastest predictor in the 128-frame comparison.
It traded a larger depth difference from FP32 for lower memory use and
latency. Its full replay also diverged substantially from the original
PyTorch trajectory. Keep it experimental. The camera head still estimates intrinsics from RGB. The tracker
still fits poses by rendering Gaussians, with RGB and predicted metric
depth supervising tracking and mapping.

All differences below measure agreement with another prediction. We did
not load calibration, sensor depth or ground-truth poses. These experiments
cannot determine which prediction is closer to the physical scene.

## Reproduce the comparison

Initialize the [Docker checkout](../docker/README.md#online-splatslam).
The commands below use the same Freiburg 3 office RGB sequence.

```bash
# Isolate one group at a time in PyTorch.
./scripts/start-splatslam.sh --probe-depth --frames 64 --stride 40

# Repeat in TensorRT, changing one group from the mixed encoder.
./scripts/start-splatslam.sh --probe-trt --frames 64 --stride 40

# Compare all deployable profiles with two PyTorch controls.
./scripts/start-splatslam.sh --benchmark-depth --frames 128 --stride 20

# Compare just one candidate with both controls.
./scripts/start-splatslam.sh --benchmark-depth --depth-backend trt-mixed-depth --frames 128 --stride 20
```

The probes and benchmark start only the predictor image. Each backend runs
in a fresh process. The benchmark verifies timestamps and hashes of decoded
RGB bytes, checks the camera and rejects any invalid depth pixels. It
temporarily stores FP32 predictions in the cache for comparison, about
1.2 MiB per frame. Omitting `--frames` and `--stride` processes every RGB row.
Allow several GB of disk space for the engines, especially for `--probe-trt`.
Results go to `output/splatslam/depth-comparison-*/metrics.json`.

## What changes precision

The pinned [UniDepthV2 inference method](https://github.com/lpiccinelli-eth/UniDepth/blob/ca501ce2c621132d62090e6b1e4805b2d79593f4/unidepth/models/unidepthv2/unidepthv2.py#L239-L247)
enables CUDA FP16 autocast. The `fp32` control calls the same function
body under inference mode with autocast and TF32 disabled. All experimental
profiles start from this control.

[Unidepth-Tensorrt](https://github.com/alicaank/Unidepth-Tensorrt) provided a
reference for the ONNX and TensorRT workflow. Its export takes a camera input.
Our [encoder adapter](../src/camera/trt_encoder.py) exports the 24
DINOv2 blocks with explicit casts and uses a
[strongly typed TensorRT network](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/architecture/capabilities.html).
Tensor types describe the operation boundaries. Kernels may use higher
precision internally. The four outputs at blocks 6, 12, 18 and 24 return
to PyTorch in FP32 on the same CUDA stream. The static export supports
batch one and the pinned ViT-L/14 model's preprocessing for 640×480 RGB.

| Backend | FP16 operations |
| --- | --- |
| `trt-fp32` | None. Controls for the rewritten attention path and TensorRT compilation. |
| `trt-linear` | Query, key, value and output projections plus the two MLP linear layers |
| `trt-attention` | Attention projections and products. The MLP stays in FP32. |
| `trt-mixed` | Same as linear plus scaled attention dot products and probability × value products |
| `trt-balanced` | Same as mixed plus softmax and GELU |
| `trt-half` | All seven encoder block groups, including LayerNorm, LayerScale and residual additions |
| `trt-mixed-depth` | Same engine as mixed plus PyTorch autocast inside the depth head |

Patch embedding, final token normalization, camera estimation, ray
construction, depth exponentiation and postprocessing remain in FP32 for
these TensorRT profiles. The depth head returns FP32 tensors before
exponentiation. No plan or model weights are distributed in Git.

## Predictor results

NVIDIA RTX A6000, driver 620.73.04, PyTorch 2.4.1+cu121, TensorRT 10.13.3.9.
The 128 frames start at RGB row zero and cover the sequence at stride 20.
Timing includes preprocessing, inference and copying predictions to the CPU.
It excludes file decoding, model loading, engine builds and three warm-up
frames. The numerical comparisons include every selected frame. Memory is
the maximum device-wide usage sampled after each prediction, including CUDA
and TensorRT allocations. This can miss short-lived peaks. The plans were
compiled before timing. No laptop GPU was measured.

| Backend | Median ms | p95 ms | MiB | Mean depth Δ % | Worst frame Δ % | Max focal Δ % | Max center Δ px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fp32 | 139.87 | 141.12 | 2454 | 0 | 0 | 0 | 0 |
| pytorch | 48.74 | 49.21 | 3256 | 0.02936 | 0.25371 | 0.36442 | 0.2168 |
| trt-fp32 | 127.41 | 128.48 | 2704 | 0.00004 | 0.00023 | 0.00045 | 0.0001 |
| trt-linear | 88.28 | 88.91 | 2122 | 0.04074 | 0.16406 | 0.23146 | 0.0879 |
| trt-mixed | 55.25 | 55.91 | 1802 | 0.04556 | 0.55675 | 0.16970 | 0.1978 |
| trt-half | 57.49 | 58.31 | 1866 | 0.05246 | 0.49894 | 0.22925 | 0.1021 |
| trt-mixed-depth | 40.83 | 41.34 | 2010 | 0.05095 | 0.57400 | 0.16970 | 0.1978 |

Depth Δ is the frame mean of `abs(depth - fp32) / fp32` across all pixels,
expressed as a percentage. The worst frame is the maximum of those means.
Camera columns show the largest relative deviation of either focal length
and the largest absolute shift in either principal point coordinate.

The mixed-depth row used a separate paired run. Its PyTorch control measured
48.99 ms and 3,256 MiB with identical numerical differences to the table.
The candidate reduced median latency by 16.7% and sampled memory by 38.3%
in that pair. The mixed encoder alone saved more memory, with higher latency.
The linear profile showed less worst-frame depth drift than mixed on these frames.

Two additional profiles were rechecked on the second A6000 with plans
compiled on that exact card. These runs use the same 128 frames. The
second card also drives a display, so compare its device memory with the
paired PyTorch control below.

| Backend | Median ms | p95 ms | MiB | Mean depth Δ % | Worst frame Δ % | Max focal Δ % | Max center Δ px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pytorch (attention control) | 51.06 | 54.60 | 3731 | 0.02936 | 0.25371 | 0.36442 | 0.2168 |
| trt-attention | 87.20 | 91.28 | 2705 | 0.03576 | 0.44926 | 0.15937 | 0.0670 |
| pytorch (balanced control) | 52.47 | 58.14 | 3715 | 0.02936 | 0.25371 | 0.36442 | 0.2168 |
| trt-balanced | 57.06 | 59.81 | 2231 | 0.05026 | 0.56742 | 0.18864 | 0.2238 |

The attention-only profile had a worst-frame depth difference of 0.08149%
on the 64-frame sweep. Doubling the sample caught a 0.44926% difference
at RGB row 140, which stride 40 skipped. A small sample can miss outliers.

## Operation group tests

The PyTorch probe changes one group across all 24 blocks with every other
group in FP32. The patch, camera and depth probes enable autocast locally
in the original model. The rewritten PyTorch FP32 blocks alone had a mean
depth difference of 0.00012% and a worst-frame difference of 0.00029%.
These 64 frames use stride 40 on a second RTX A6000.

| Group changed | Mean depth Δ % | Worst frame Δ % | Max focal Δ % | Max center Δ px |
| --- | ---: | ---: | ---: | ---: |
| Attention projections | 0.01112 | 0.05298 | 0.05141 | 0.0124 |
| Attention products | 0.01164 | 0.04286 | 0.07139 | 0.0380 |
| Softmax | 0.00815 | 0.05247 | 0.09686 | 0.0199 |
| MLP linear layers | 0.01512 | 0.22004 | 0.38863 | 0.1078 |
| GELU | 0.00434 | 0.03356 | 0.06766 | 0.0354 |
| LayerNorm | 0.01820 | 0.52442 | 0.17670 | 0.1972 |
| LayerScale and residuals | 0.02200 | 0.50788 | 0.39885 | 0.2004 |
| Patch embedding | 0.00836 | 0.25456 | 0.36677 | 0.1125 |
| Camera head | 0.00698 | 0.02195 | 0.02349 | 0.1636 |
| Depth head | 0.02180 | 0.03176 | 0 | 0 |

The TensorRT probe starts with `trt-mixed` and changes one group for each
engine. It uses the same 64 frames. All columns still use the original FP32
predictor as the reference. The decoder stays in FP32 for the entire probe.
In this initial sweep, the mixed and attention-products-to-FP32 rows reused
plans from another A6000. TensorRT issued a compatibility warning on those
two rows. Treat their timings as preliminary. The launcher now keys plans
by GPU UUID and driver version to prevent reuse across cards.

| Change to mixed encoder | Median ms | Mean depth Δ % | Worst frame Δ % | Max focal Δ % | Max center Δ px |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 56.81 | 0.04743 | 0.55675 | 0.16970 | 0.1978 |
| Projections to FP32 | 74.46 | 0.04449 | 0.61241 | 0.38794 | 0.1908 |
| Attention products to FP32 | 93.48 | 0.04328 | 0.15738 | 0.23146 | 0.0419 |
| MLP linear layers to FP32 | 91.89 | 0.03116 | 0.08149 | 0.15937 | 0.0479 |
| Softmax to FP16 | 58.70 | 0.04950 | 0.25523 | 0.37146 | 0.1088 |
| GELU to FP16 | 56.98 | 0.04767 | 0.12613 | 0.16822 | 0.0572 |
| LayerNorm to FP16 | 56.73 | 0.04874 | 0.54095 | 0.18562 | 0.1554 |
| LayerScale and residuals to FP16 | 58.81 | 0.04922 | 0.26838 | 0.23220 | 0.1404 |

Precision changes interact. For example, switching just GELU to FP16
reduced the worst-frame difference while slightly increasing the mean.
Switching both GELU and softmax to FP16 in `trt-balanced` did not give
the same worst-frame benefit in the initial test. The PyTorch sweep alone would have missed
how much the compiled encoder changed the outputs. Treat these results
as measurements of groups across the whole backbone. They cannot identify
a particular block as the source of a difference.

## Online replay

```bash
./scripts/start-splatslam.sh --depth-backend pytorch
./scripts/start-splatslam.sh --depth-backend trt-mixed-depth
./scripts/start-splatslam.sh --depth-backend trt-attention
```

Each run prints a unique `fr3-online-*` directory. Substitute the actual
paths below. Audit each run separately, then compare their poses.

```bash
python3 evaluation/audit.py output/splatslam/fr3-online-RUN_ID \
    data/rgbd_dataset_freiburg3_long_office_household/rgb.txt
```

See the [archived replay comparison command](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/blob/bd7cfac8f989f6e19767733575d5d7046e9533a9/docs/unidepth-precision.md).

The comparison checks timestamps, model revisions and optimization settings.
Each trajectory starts at identity. It measures the distance between estimated
camera centers and the relative rotation angle at each timestamp without
fitting a scale or rigid transform. An audit confirms frame coverage, finite
poses, pruning and map integrity. Only the pose comparison measures how much
the estimated paths differ.

Each replay consumed all 2,585 frames, tracked 2,584 poses after
initialization and performed 10,400 RGB-D updates. The reference is the
[original audited PyTorch run](splatslam.md#freiburg-3-office-results).
The PyTorch repeat ran on the second A6000, which also drove a display.
Both TensorRT replays used the first A6000. Different map sizes, machine
load and the display affect timings and device-wide memory.

| Replay | Loop seconds | Sampled MiB | Final Gaussians | Median position Δ | Final position Δ | Median angle Δ | Final angle Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch reference | 403.97 | 3813 | 11,766 | — | — | — | — |
| PyTorch repeat | 417.90 | 4309 | 16,550 | 0.46 m | 1.76 m | 32.4° | 44.7° |
| trt-mixed-depth | 373.61 | 2567 | 13,295 | 1.06 m | 4.27 m | 66.8° | 94.4° |
| trt-attention | 505.61 | 2807 | 14,780 | 0.30 m | 1.07 m | 31.5° | 40.5° |

![Position and rotation differences across all 2,585 timestamps](unidepth-replay.png)

The fast profile removed 78,293 Gaussians and completed the replay audit.
While testing, editing the running shell launcher caused an extra empty
mapper invocation after the completed map and metrics were saved. That
shell exited with an error. The repeat and attention-only launches exited
cleanly. The attention-only replay removed 77,456 Gaussians.

The attention-only trajectory was closer to the original PyTorch run in
this comparison, but replay variability is large even with the same
predictor and seed. The fast profile saved 1,246 MiB during the mapping
loop and finished sooner, yet its path differed by up to 5.36 m.
These observations motivated the follow-up comparison of local motion
and replay variability. They cannot establish absolute pose accuracy.
