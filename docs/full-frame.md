# Full-frame reconstruction on TUM RGB-D

[Replay gallery](gallery.md) · [RGB only](#rgb-only) · [Wheel comparison](#pioneer-with-and-without-wheel-odometry) · [Commands](#run-the-same-settings)

We processed all **33,725 RGB frames across 18 sequences** without wheel
odometry. We reran the four Pioneer drives with wheel fusion,
reusing identical RGB predictions for all 8,803 frames. All 22 trajectories
matched their RGB timestamp lists exactly. We counted one complete run
per setting and gave each sequence equal weight in the medians.
These are experimental settings. The [default demo](tum-comparison.md)
uses a different configuration.

## RGB only

FoundationGeo estimated depth, camera intrinsics and features from
timestamped RGB alone. We supplied no calibration or scale correction.
Only the offline evaluator read sensor depth and reference poses. It
matched 32,838 reference poses and 21,722 depth views across the 18
sequences. All 33,725 RGB views contributed to image quality scores.

| Sequence | Frames | ATE cm ↓ | ARE ° ↓ | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ | F1 % ↑ | Chamfer cm ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fr1-360` | 756 | 14.93 | 6.77 | 16.26 | 0.6343 | 0.5350 | 32.18 | 23.26 |
| `fr1-desk` | 613 | 17.17 | 2.24 | 18.66 | 0.7254 | 0.3049 | 54.81 | 15.59 |
| `fr1-desk2` | 640 | 21.92 | 4.07 | 17.84 | 0.6683 | 0.3870 | 50.73 | 14.98 |
| `fr1-plant` | 1,141 | 16.27 | 2.81 | 17.05 | 0.5661 | 0.4704 | 34.54 | 20.98 |
| `fr1-room` | 1,362 | 26.92 | 7.57 | 16.17 | 0.5884 | 0.5481 | 27.88 | 24.07 |
| `fr1-teddy` | 1,419 | 12.92 | 4.79 | 16.06 | 0.5451 | 0.5490 | 38.75 | 16.73 |
| `fr2-coke` | 2,521 | 116.27 | 59.50 | 14.79 | 0.6629 | 0.6105 | 17.28 | 61.78 |
| `fr2-desk` | 2,965 | 28.24 | 5.10 | 18.73 | 0.5833 | 0.4823 | 53.82 | 13.08 |
| `fr2-flowerbouquet` | 2,972 | 23.36 | 8.72 | 16.49 | 0.6454 | 0.5763 | 44.28 | 19.21 |
| `fr2-pioneer-360` | 1,225 | 80.36 | 9.68 | 19.25 | 0.7115 | 0.5640 | 63.37 | 17.36 |
| `fr2-pioneer-slam` | 2,921 | 94.24 | 17.63 | 16.76 | 0.6546 | 0.6922 | 41.68 | 25.57 |
| `fr2-pioneer-slam2` | 2,113 | 101.65 | 30.22 | 18.88 | 0.6967 | 0.6021 | 23.48 | 46.17 |
| `fr2-pioneer-slam3` | 2,544 | 89.29 | 17.10 | 16.02 | 0.6179 | 0.6560 | 22.32 | 37.56 |
| `fr2-xyz` | 3,669 | 2.83 | 0.89 | 15.85 | 0.7281 | 0.2641 | 72.47 | 7.45 |
| `fr3-large-cabinet` | 1,011 | 57.33 | 3.00 | 18.90 | 0.7798 | 0.4082 | 19.13 | 29.64 |
| `fr3-office` | 2,585 | 30.55 | 3.58 | 17.98 | 0.6740 | 0.3944 | 53.90 | 17.26 |
| `fr3-teddy` | 2,409 | 33.37 | 26.08 | 16.55 | 0.6682 | 0.5799 | 14.58 | 55.18 |
| `fr3-walking-xyz` | 859 | 11.06 | 5.75 | 14.17 | 0.4745 | 0.5153 | 55.14 | 20.10 |
| **Median** | — | 27.58 | 6.26 | 16.66 | 0.6587 | 0.5415 | 40.21 | 20.54 |

Final ATE ranged from 2.83 cm on FR2 XYZ to 116.27 cm on FR2 Coke.
On FR2 Coke the first attempt stopped after 158 frames. Only the
complete restart from frame zero contributes to the table.

- ATE and ARE are final trajectory RMSE after rigid SE(3) alignment with
  metric scale preserved. Only timestamp-matched poses contribute.
- PSNR, SSIM and LPIPS compare renders of the final map with every input
  view, including keyframes. They measure reconstruction of observed views.
- Surface F1 uses a 10 cm threshold. Chamfer L1 averages distances in both
  directions. See [metric definitions](splatslam-evaluation.md).

### Tracking, regions and replay speed

| Sequence | Frames | Online ATE cm ↓ | RPE cm ↓ | ID changes % ↓ | Assigned % ↑ | Replay FPS | Mapper MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fr1-360` | 756 | 14.97 | 1.53 | 4.90 | 70.10 | 3.49 | 300.08 |
| `fr1-desk` | 613 | 17.18 | 0.79 | 10.70 | 86.35 | 2.58 | 290.80 |
| `fr1-desk2` | 640 | 21.94 | 0.91 | 8.22 | 77.16 | 3.26 | 298.21 |
| `fr1-plant` | 1,141 | 16.29 | 0.75 | 4.21 | 80.14 | 2.99 | 259.43 |
| `fr1-room` | 1,362 | 26.94 | 0.73 | 3.98 | 81.13 | 2.83 | 299.42 |
| `fr1-teddy` | 1,419 | 12.96 | 1.86 | 7.19 | 78.30 | 3.01 | 302.84 |
| `fr2-coke` | 2,521 | 116.27 | 1.15 | 3.63 | 59.01 | 2.93 | 260.69 |
| `fr2-desk` | 2,965 | 28.23 | 0.28 | 3.85 | 80.69 | 2.93 | 260.60 |
| `fr2-flowerbouquet` | 2,972 | 23.38 | 0.74 | 5.87 | 69.87 | 2.76 | 248.66 |
| `fr2-pioneer-360` | 1,225 | 80.36 | 3.15 | 4.64 | 63.05 | 3.28 | 299.73 |
| `fr2-pioneer-slam` | 2,921 | 94.24 | 3.15 | 4.45 | 54.06 | 2.85 | 301.42 |
| `fr2-pioneer-slam2` | 2,113 | 101.64 | 4.04 | 3.20 | 63.44 | 3.04 | 303.12 |
| `fr2-pioneer-slam3` | 2,544 | 89.29 | 2.27 | 3.98 | 54.31 | 3.15 | 302.13 |
| `fr2-xyz` | 3,669 | 2.83 | 0.18 | 4.02 | 86.19 | 3.20 | 227.89 |
| `fr3-large-cabinet` | 1,011 | 57.38 | 1.72 | 4.31 | 68.18 | 3.09 | 277.66 |
| `fr3-office` | 2,585 | 30.55 | 0.43 | 6.09 | 79.60 | 2.99 | 292.32 |
| `fr3-teddy` | 2,409 | 33.38 | 0.66 | 2.70 | 57.00 | 2.89 | 301.70 |
| `fr3-walking-xyz` | 859 | 11.11 | 1.61 | 7.27 | 75.07 | 3.10 | 278.55 |
| **Median** | — | 27.59 | 1.03 | 4.38 | 72.59 | 3.00 | 295.26 |

Online ATE uses poses recorded before later keyframe adjustments. RPE is
the translation RMSE at a one-frame lag. ID changes are measured on
Gaussians assigned at consecutive region refreshes. Assigned is the
fraction of final Gaussians with a region. These are consistency and
coverage measures. No object labels were scored.

Replay FPS measures the mapper consuming cached predictions. Up to six
jobs shared two RTX A6000 GPUs. Replay speed excludes live depth inference
and offline scoring. Mapper MiB is peak PyTorch allocation for the mapper
process. It excludes other processes and allocations outside PyTorch.
Use dedicated hardware to measure end-to-end speed and total GPU memory.

## Pioneer with and without wheel odometry

[Compare the clips](gallery.md#pioneer) at the same frame numbers.
Each metric reads **RGB only → RGB with wheels**. Both runs used the
same images, depth predictions and estimated intrinsics. The median here
covers only the four Pioneer drives. Both settings scored 8,658 matched
poses, 5,564 depth views and 8,803 RGB views.

| Pioneer drive | Frames | ATE cm ↓ | ARE ° ↓ | F1 % ↑ | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 360 | 1,225 | 80.36 → 35.81 | 9.68 → 10.17 | 63.37 → 41.07 | 19.25 → 19.34 | 0.7115 → 0.7108 | 0.5640 → 0.5669 |
| slam | 2,921 | 94.24 → 87.29 | 17.63 → 17.28 | 41.68 → 25.99 | 16.76 → 17.73 | 0.6546 → 0.6640 | 0.6922 → 0.6755 |
| slam2 | 2,113 | 101.65 → 93.11 | 30.22 → 14.47 | 23.48 → 30.02 | 18.88 → 18.34 | 0.6967 → 0.6845 | 0.6021 → 0.6287 |
| slam3 | 2,544 | 89.29 → 75.44 | 17.10 → 17.34 | 22.32 → 33.52 | 16.02 → 16.29 | 0.6179 → 0.6189 | 0.6560 → 0.6545 |
| **Median** | — | 91.77 → 81.37 | 17.36 → 15.88 | 32.58 → 31.77 | 17.82 → 18.03 | 0.6757 → 0.6743 | 0.6290 → 0.6416 |

Wheel fusion reduced final ATE on all four drives in these runs. Surface
F1 rose on SLAM2 and SLAM3 and fell on 360 and SLAM. The largest ATE
improvement was on 360, which also had the largest drop in surface F1.
A better camera trajectory did not guarantee a more complete, accurate map.

Graph fusion uses the robot's `/pose` odometry and a camera offset of
10 cm forward and 4 cm right. It bypasses the adaptive visual PnP penalty.
Both paths retain the same Gaussian refinement budget. This compares
two complete motion policies. GPU runs can vary, especially when
tracking degrades.

| Pioneer drive | Fused | Wheels only | Rejected wheel motion | Missing wheel interval |
|---|---:|---:|---:|---:|
| 360 | 1223 | 0 | 0 | 1 |
| slam | 2916 | 3 | 0 | 1 |
| slam2 | 2107 | 3 | 0 | 2 |
| slam3 | 2536 | 5 | 0 | 2 |

Of 8,799 frame pairs, 8,782 used both inputs. Wheel motion alone
initialized 11 poses when the visual estimate was missing or inconsistent.
The last one or two intervals of each drive extended beyond the wheel
log, leaving six pairs to vision alone. Gaussian refinement follows
initialization when the map covers the image.
See [wheel inputs and fusion](inputs.md#pioneer-slam-reconstruction-baseline)
for a separate, calibrated Pioneer test.

## Run the same settings

We benchmarked [`d9af0d2`](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/commit/d9af0d241a115cd09ca859a5962125beee678e5d)
with SplatSLAM `9118927` and FoundationGeo `66cf258`.
We used 640 × 480 RGB, stride 1, FoundationGeo v1.1 with TensorRT and a
fixed set of intrinsics estimated from the first five images, ORB with XFeat
fallback, up to 60 pose updates, local bundle adjustment, exposure
correction, semantic regions and a cap of 60,000 Gaussians. Revisit
correction, the viewer and ROS publishing were off. The mapper used seed 42,
10 updates per keyframe and one per regular frame after initialization.

Use a checkout of the [measured revision](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/tree/d9af0d241a115cd09ca859a5962125beee678e5d)
or a later build with these [reconstruction options](reconstruction.md#pose-refinement-and-region-ids).
For the RGB-only run, substitute any [supported sequence](inputs.md#datasets). The normal launcher
runs FoundationGeo during replay. The benchmark cached its outputs so
each pair used exactly the same predictions.

```bash
SPLAT_EXPERIMENTS=viewcolor,landmarks,transmit,pnp-guard,region-tracks \
  ./run.sh --headless --no-ros --sequence fr2-pioneer-360
```

This runs without wheels even if a wheel file exists. To repeat the
same drive with wheels, download the [Pioneer 360 ROS bag](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_pioneer_360.bag)
and extract `/pose` with the [wheel converter](../scripts/bag_wheels.py).
Install `rosbags` in your Python environment first.

```bash
python3 scripts/bag_wheels.py rgbd_dataset_freiburg2_pioneer_360.bag wheels.txt
SPLAT_EXPERIMENTS=viewcolor,landmarks,transmit,pnp-guard,region-tracks \
  ./run.sh --headless --no-ros --sequence fr2-pioneer-360 \
  --wheels wheels.txt --wheel-fusion graph --wheel-offset 0.1,-0.04
```

Check `wheel_odometry` in each `evaluation/report.json` under
`output/validation/`. The wheel run also records `wheel_motion_sources`.
See [earlier replay results](tum-comparison.md) for the standard demo.
