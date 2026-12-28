# Differentiable RGB-D camera tracking

This page describes the default tracker. Benchmarks below predate removal
of exposure optimization. See the [current comparison](monogs-profile.md)
for two pose-only replays and the full-resolution tracking variant.

The [online replay](../docker/README.md#online-splatslam) estimates one
camera pose per RGB frame. UniDepthV2 predicts axial depth in metres and
intrinsics once per image. The first image initializes the map at the
identity pose. For each subsequent image the tracker starts with the
previous pose or a damped prediction from the two preceding poses.

## What one pose update does

1. Keep the map fixed. Transform Gaussian positions and orientations by
   the inverse of the proposed camera motion. Project with the predicted
   intrinsics and render RGB, axial depth and opacity at 320 × 240.
2. Compare rendered color to the current image and rendered depth to
   the current prediction.
   Valid depth pixels contribute in proportion to squared opacity. The
   depth penalty is 0.2 times absolute error clipped at 0.5 m.
3. Backpropagate through the render and take an Adam step on three
   translation parameters and three rotation parameters. The map stays
   frozen throughout this solve.

With the default `--tracking-steps 12` the tracker can make 12 corrections.
It also scores the last correction without backpropagation, for up to 13
renders per tracked image. It keeps the estimate with the lowest supported
loss, including the initial estimate. If weighted coverage falls below
2.5%, tracking stops refining that frame. Insufficient coverage at the
initial estimate aborts the run. The [mapper](splatslam.md#incremental-rgb-d-mapping)
then uses the accepted pose for updates and pruning. Changing the tracking
budget changes optimization work per image and leaves frame selection alone.

## CUDA implementation

The [Docker builder](../docker/mapper/Dockerfile) compiles the tracker
separately from gsplat 0.1.3. Projection still uses gsplat. The tracker
transforms the map because the pinned projection kernel does not return
a view-matrix gradient. The [CUDA backward pass](https://github.com/jagennath-hari/SplatSLAM/blob/c5e6973056b053d4574da8c4bb6ba3a094584ed3/gaussian_splatting_slam/cuda/tracking.cu) combines gradients from
both transformed positions and orientations into six camera derivatives.

The [projection adapter](https://github.com/jagennath-hari/SplatSLAM/blob/c5e6973056b053d4574da8c4bb6ba3a094584ed3/gaussian_splatting_slam/raster_tracking.py)
accounts for the depth derivative of perspective division. In the pinned
gsplat version, `project_pix_vjp` omits this term. A horizontal displacement
of `u` pixels from the principal point contributes `-u / (Z + 1e-6)` to
the derivative of horizontal pixel position with respect to axial depth.
The same applies vertically. The adapter also splits the packed off-diagonal
conic derivative equally between the two symmetric matrix entries.

The tracking compositor sorts by tile and depth, preserves initial depth
ties and loads splats cooperatively into shared memory for 16 × 16 pixel
tiles. Each pixel accumulates color, axial depth and transmittance together.
The depth channel carries the actual differentiable camera-axis coordinate.
Sorting is discrete. Normalizing RGB and depth by accumulated opacity
keeps them in image units and metres.

The backward pass includes the last accepted splat and uses the same
opacity cap as the forward pass. It computes derivatives for projected
centres, conics and axial depth, reducing contributions within each warp.
Map color and opacity stay fixed. The mapping renderer and its optimizer
are unchanged.

The [GPU checks](../tests/gpu/raster_checks.py) compare the compositor
and its derivatives with PyTorch, including empty tiles, the last intersection,
a tile containing 260 splats and the transmittance cutoff. The
[camera checks](../tests/gpu/mapping_checks.py) compare the pose transform
with autograd and the complete render with six central differences. A
black planar scene isolates depth-driven forward motion. Textured scenes
exercise RGB gradients and joint pose recovery.

## Controlled timing on one map

To isolate tracking, I saved the same 8,190-Gaussian map after RGB row 950
(zero-based) and the UniDepthV2 packet for row 951. The initial pose was the
saved pose. Each implementation received the same tensors and 12 updates
without mapping or concurrent inference on the test GPU. The benchmark
rotated the order of the three implementations and synchronized CUDA before
and after each call to `track`. It discarded four warmups per implementation
and timed 36 solves per version on RTX A6000 GPU 0.

| SplatSLAM version | Median time | First solve RGB-D loss |
| --- | ---: | ---: |
| [Previous tracker](https://github.com/jagennath-hari/SplatSLAM/tree/b03868d8acb43b49aaffeedd339735f70ff89bb9) | 62.63 ms | 0.07735 |
| [CUDA compositor and fewer host reads](https://github.com/jagennath-hari/SplatSLAM/tree/0cdf649eae17b9f3e089659e17bc814d9cacd404) | 49.78 ms | 0.07737 |
| [Plus fused pose transform and projection correction](https://github.com/jagennath-hari/SplatSLAM/tree/c5e6973056b053d4574da8c4bb6ba3a094584ed3) | 22.64 ms | 0.07656 |

All three started at a loss of 0.08375. The 2.77× speedup here applies
to this single map and frame. During online replay the map evolves and
the depth predictor shares the device.

## Reproducing the full replay

Use the [Docker prerequisites](../docker/README.md#online-splatslam).
For a matched comparison, the previous parent revision was
[6b8bb13](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/tree/6b8bb131240bd80836bc2900456ea6c1ee6d61ca).
Use separate checkouts with their recorded submodules. In each checkout
run the same commands and keep the output directory printed by the launcher.

```bash
git submodule update --init -- SplatSLAM UniDepth
./scripts/start-splatslam.sh --check
./scripts/start-splatslam.sh --gpu 0
```

From the current checkout, audit each run against the RGB index, then
compare the two directories. Set `BEFORE` and `AFTER` to the saved paths.

```bash
index=data/rgbd_dataset_freiburg3_long_office_household/rgb.txt
python3 evaluation/audit.py "$BEFORE" "$index"
python3 evaluation/audit.py "$AFTER" "$index"
```

The [archived comparison](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/blob/bd7cfac8f989f6e19767733575d5d7046e9533a9/tests/compare-splatslam-replays.py)
normally requires the same SplatSLAM commit. The `--allow-tracker-change` option
permits different commits and requires matching depth backends. It still
checks timestamps, UniDepth revision, weights, seed and optimization budgets.
For a laptop RTX 4070, build the TensorRT plan on that GPU and report the
GPU model, power mode, peak device memory and loop time alongside the audit.

## Full-sequence results

**The tracker is faster. Substantial trajectory drift and poor reconstruction
of earlier views remain.** Two replays per version used the same two RTX A6000
cards, seed 42, TensorRT `trt-tuned-graph` predictor, 12 pose updates and
four mapping updates per frame plus 60 initialization updates. Each pair ran
concurrently on separate cards. GPU 1 also drove the desktop. All four
runs passed the RGB-only audit with 2,585 frames, 2,584 tracked poses
and 10,400 mapping updates. Neither reference depth nor reference poses
were mounted during replay.

### Timing and memory

| Tracker | Tracking median / p95 ms | Depth median ms | Mapping median ms | Loop seconds | Frames/s | Sampled device MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous, GPU 0 | 74.85 / 188.31 | 43.42 | 41.48 | 386.73 | 6.68 | 2,551 |
| CUDA, GPU 0 | 30.54 / 92.61 | 41.79 | 42.21 | 291.68 | 8.86 | 2,545 |
| Previous, GPU 1 | 73.96 / 190.92 | 44.22 | 42.32 | 393.22 | 6.57 | 2,977 |
| CUDA, GPU 1 | 34.57 / 95.41 | 43.07 | 42.61 | 299.31 | 8.64 | 2,952 |

The two median tracking times fell **59.2% and 53.3%**. Prediction
overlaps tracking and mapping. Total loop time, including startup waits
and snapshots but excluding final evaluation, fell **24.6% and 23.9%**.
Device-wide memory includes other processes and is sampled at frame
boundaries. The small changes do not establish a memory saving. No laptop
RTX 4070 was available.

![Tracking time, prediction time and tracking loss on GPU 0](tracking-profile.png)

### Trajectory accuracy and stability

The [offline evaluator](../evaluation/trajectory.py) reads
the saved poses and the TUM reference trajectory only after replay.
Linear translation interpolation and quaternion SLERP matched 2,582
timestamps. Three fell outside the reference interval. None crossed a gap
over 100 ms. One rigid SE(3) alignment minimizes squared camera centre
errors, preserving predicted metric scale. The same rotation aligns the
camera axes. Absolute trajectory error (ATE) measures position and absolute
rotation error (ARE) measures the angle between orientations. Relative
pose error (RPE) compares motion between frames in each starting camera's
coordinates. The table reports root mean square errors.

| Tracker | ATE m | ARE ° | 1-frame RPE mm / ° | 30-frame RPE mm / ° |
| --- | ---: | ---: | ---: | ---: |
| Previous, GPU 0 | 1.778 | 58.41 | 10.23 / 0.427 | 131.66 / 5.363 |
| CUDA, GPU 0 | 1.321 | 34.31 | 12.71 / 0.413 | 108.04 / 4.266 |
| Previous, GPU 1 | 1.397 | 43.66 | 10.12 / 0.435 | 120.19 / 5.344 |
| CUDA, GPU 1 | 1.424 | 44.39 | 12.65 / 0.476 | 111.81 / 5.202 |

The 30-frame errors improved on both cards. **Single-frame translation
error increased on both**. Absolute errors improved substantially on GPU 0
and worsened slightly on GPU 1. The two new runs ended 0.34 m and 31.3°
apart in their common starting coordinates. The previous runs ended 1.99 m
and 56.6° apart. Two runs per version on one sequence cannot establish
reliability. The aligned errors below use a fit over the entire trajectory,
so even the first frame can have nonzero error.

![Position and rotation errors for the previous and CUDA trackers](tracking-accuracy.png)

### Rasterizer agreement and reconstruction

The [raster comparison](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/blob/bd7cfac8f989f6e19767733575d5d7046e9533a9/tests/compare-splatslam-raster.py) projects each
saved map at each of its recorded cameras. Both compositors receive identical
projected Gaussians. Across 10,340 views at 320 × 240 the maximum absolute
difference was zero for RGB, opacity and depth at pixels with at least 0.5
opacity in both images. No views were skipped. This checks the forward pass.
The gradient corrections can still change the poses and subsequent maps.

The [image evaluator](../evaluation/images.py) renders the
final saved map from each recorded pose and predicted intrinsics using the
same Splatfacto renderer at 640 × 480. Each image contributes equally.
These are reconstruction scores on mapped frames. They measure how much
of the sequence the final map retained. They do not test unseen views.

| Tracker | Mean PSNR dB ↑ | Mean SSIM ↑ | Mean LPIPS ↓ | Last image PSNR dB |
| --- | ---: | ---: | ---: | ---: |
| Previous, GPU 0 | 11.09 | 0.4942 | 0.7679 | 21.49 |
| CUDA, GPU 0 | 11.84 | 0.5029 | 0.7649 | 22.22 |
| Previous, GPU 1 | 10.77 | 0.4968 | 0.8102 | 19.56 |
| CUDA, GPU 1 | 10.55 | 0.4979 | 0.7814 | 20.28 |

SSIM and LPIPS improved on both cards. PSNR rose on GPU 0 and fell on
GPU 1. The last image overstates average quality by roughly 10 dB for
both CUDA runs. The CUDA runs pruned 78,397 and 70,341 Gaussians and
finished with 15,017 and 11,179. Both pose error and map changes can
degrade earlier views. These tests do not isolate their contributions.

To reproduce, build the current mapper with `./scripts/start-splatslam.sh --check`.
Run the following for each completed replay. The first command
mounts read-only inputs in the mapper image with networking disabled.
The last uses NumPy and SciPy on the host and reads the reference
trajectory only for scoring.

```bash
./scripts/evaluate-splatslam.sh images "$AFTER"
python3 -m evaluation.trajectory "$AFTER" \
    data/rgbd_dataset_freiburg3_long_office_household/groundtruth.txt
```
