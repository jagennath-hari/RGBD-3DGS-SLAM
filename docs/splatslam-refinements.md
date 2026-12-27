# Tracking and map refinement on Freiburg 3 office

**For trajectory accuracy, use stage 4.** Its 13.72 cm ATE was 47% lower
than the previous 25.91 cm joint-window baseline and 0.72 cm above the
constrained MonoGS result. ARE fell from 6.69° to 3.19°. Throughput held
near 4.2 FPS and PSNR rose by 1.06 dB. A 2.11 dB gap to MonoGS remains.

```bash
./scripts/start-splatslam.sh --profile splatslam-window --near-plane 0.2 \
    --stable-projection --adaptive-seeds --densify
```

See the [geometry results](geometry-fr3.md) for depth and surface scores
on these same maps.

All six options are opt-in. The measurements give three reasons to keep
them separate.

* Changing the near plane alone helped the desk turn, reducing relative
  rotation error from 16.64° to 4.12° over frames 921–1,036. Later drift
  pushed full-sequence ATE to 60.50 cm. The corrected pose derivative
  brought that down to 20.45 cm on the same cutoff.
* Adaptive seeds gave the highest throughput at 4.55 FPS. Adding splitting
  and cloning gave the lowest ATE and reduced desk-turn rotation error to
  1.86°, compared with 1.24° for MonoGS fixed.
* Raster overlap gave the lowest 30-frame relative pose errors among
  these SplatSLAM runs. Selective pruning without raster overlap gave
  the lowest single-frame errors. Stage 4 retained the best overall
  trajectory and final image quality.

## Full-sequence results

Stages 1–6 each add one option to the previous row. Stage 6 used the
initial pruning policy. Rows 4S and 5S add the revised policy directly
to stages 4 and 5 respectively. The saved baseline used
`--profile splatslam-window` with none of the six options. The target row
comes from the separate constrained MonoGS benchmark.

| Stage | ATE cm ↓ | ARE ° ↓ | 1-frame RPE mm / ° ↓ | 30-frame RPE mm / ° ↓ |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 25.91 | 6.69 | 7.91 / 0.406 | 56.08 / 2.914 |
| 1 · Near plane | 60.50 | 19.64 | 9.02 / 0.438 | 72.15 / 3.397 |
| 2 · + Pose gradient | 20.45 | 4.18 | 5.75 / 0.265 | 37.74 / 1.317 |
| 3 · + Adaptive seeds | 16.40 | 3.91 | 5.33 / 0.248 | 35.07 / 1.087 |
| 4 · + Split and clone | 13.72 | 3.19 | 5.27 / 0.255 | 35.05 / 1.293 |
| 5 · + Raster overlap | 14.88 | 3.98 | 5.12 / 0.245 | 31.43 / 0.962 |
| 6 · + Initial pruning | 14.63 | 3.70 | 5.24 / 0.247 | 35.69 / 1.186 |
| 4S · Stage 4 + selective pruning | 15.17 | 3.91 | 5.04 / 0.241 | 32.93 / 0.987 |
| 5S · Stage 5 + selective pruning | 16.78 | 3.68 | 5.15 / 0.252 | 32.65 / 1.109 |
| MonoGS fixed | 13.00 | 2.85 | 4.75 / 0.230 | 27.55 / 0.682 |

| Stage | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ | Loop FPS ↑ |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 16.54 | 0.5971 | 0.5927 | 4.16 |
| 1 · Near plane | 16.96 | 0.6064 | 0.5797 | 4.16 |
| 2 · + Pose gradient | 16.96 | 0.6070 | 0.5801 | 4.36 |
| 3 · + Adaptive seeds | 17.30 | 0.6104 | 0.5371 | 4.55 |
| 4 · + Split and clone | 17.60 | 0.6208 | 0.4946 | 4.20 |
| 5 · + Raster overlap | 17.41 | 0.6185 | 0.4998 | 4.35 |
| 6 · + Initial pruning | 15.90 | 0.5602 | 0.5774 | 4.43 |
| 4S · Stage 4 + selective pruning | 17.02 | 0.6070 | 0.5121 | 4.40 |
| 5S · Stage 5 + selective pruning | 16.99 | 0.6016 | 0.5150 | 4.26 |
| MonoGS fixed | 19.71 | 0.6839 | 0.4280 | 1.30 |

![Comparison of eight experiments, the baseline and fixed-pose MonoGS](splatslam-refinements.png)

### Timing and map size

| Stage | Run suffix | Keyframes | Final Gaussians | Median tracking ms | Loop seconds | Sampled peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | `qkc0mtgv` | 251 | 23,680 | 131.3 | 620.8 | 2,962 |
| 1 | `x00amgkt` | 243 | 32,140 | 135.4 | 621.6 | 2,537 |
| 2 | `76ue3wk9` | 254 | 24,618 | 122.3 | 593.2 | 2,952 |
| 3 | `3ofaht82` | 256 | 53,594 | 116.0 | 568.0 | 2,549 |
| 4 | `2spuklke` | 256 | 59,918 | 124.3 | 616.0 | 2,974 |
| 5 | `124nwyvl` | 253 | 60,000 | 120.4 | 594.8 | 2,553 |
| 6 | `1rdkwsvp` | 252 | 54,930 | 116.2 | 583.8 | 2,966 |
| 4S | `4rwt50w2` | 257 | 60,000 | 117.9 | 587.1 | 2,553 |
| 5S | `tohalrdh` | 250 | 60,000 | 121.4 | 606.8 | 3,066 |

| Stage | Clones | Split parents | Scheduled removals | Opacity changes | All removals |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 13,120 | 24,554 | 0 | 0 | 106,033 |
| 5 | 12,660 | 23,035 | 0 | 0 | 118,654 |
| 6 | 37,191 | 73,325 | 123,984 | 26,977 | 254,324 |
| 4S | 16,322 | 43,447 | 28,120 | 7,361 | 165,552 |
| 5S | 15,673 | 41,887 | 26,523 | 7,534 | 168,702 |

Each split retires one parent and creates two children. All removals
include retired parents, low-opacity deletions, free-space conflicts,
capacity evictions and scheduled deletions. Opacity changes count rows
affected across resets. The same Gaussian can be reset more than once.

## Protecting supported surfaces

The original schedule removed 123,984 Gaussians in maintenance passes
and lost 1.51 dB relative to stage 5. A large projected footprint can
also indicate a nearby surface. The revised policy uses agreement with
incoming depth frames to decide whether to keep these Gaussians.

* A point has support when it agrees with at least three live depth
  frames and agreements equal or outnumber free-space conflicts.
  Replaying a keyframe never adds evidence.
* During online maintenance, supported points survive the size, radius
  and 0.7 opacity tests unless opacity falls below 0.05. The existing
  age and observation requirements still apply. At most 2% of the map
  is removed per online pass, starting with the lowest opacities.
* The 0.4 opacity cap now applies only to unsupported points that have
  gone at least 150 optimizer steps without appearing in a mapping view.
  Initialization and per-frame pruning are unchanged.

With raster overlap enabled, selective pruning reduced scheduled
deletions from 123,984 to 26,523 and recovered 1.09 dB. ATE increased
from 14.63 to 16.78 cm. Both selective runs filled the 60,000-point map.
Stage 4 reached that limit at frame 896 and still admitted new points
throughout the sequence. Its total removals were lower than either
selective run. For this sequence the original per-frame checks were
sufficient alongside gradient-based splitting and cloning.

## Benchmark method

The target is the [MonoGS fixed replay](monogs-rebenchmark.md). It used
the same 2,585 Freiburg 3 office RGB images, identity initialization,
predicted metric depth, predicted intrinsics, fixed past poses and fixed
exposure. The systems use different inference and publication pipelines.
MonoGS used PyTorch with ROS 2. SplatSLAM used TensorRT with a bounded
prediction stream. Use the speed comparison for the full pipelines.

Every SplatSLAM trial used the joint window, 640 × 480 tracking, seed 42,
an 8 px insertion grid, 1,050 initialization steps, up to 100 pose updates
per incoming image, one mapping step per ordinary frame and ten joint
steps per subsequent keyframe. There was no frame skipping. UniDepthV2
ViT-L/14 estimated the camera from the first five RGB images. The
`trt-tuned-graph` engine supplied metric depth for both pose and map
optimization. No reference poses, sensor depths or supplied camera
calibration entered the replay. Camera motion was estimated by Gaussian
rasterization. Previous poses stayed fixed.

The offline scorer aligns camera centers by one proper rigid transform
without scale fitting. It interpolates the reference at 2,582 timestamps
and excludes three outside its range. Relative errors span original RGB
indices. All trajectory errors are RMSE. PSNR, SSIM and LPIPS are
per-view means at all 2,585 estimated poses on the final maps using the
same Splatfacto renderer. These are reconstruction scores on mapped
images. They do not measure generalization to new viewpoints.

All replays used one RTX A6000 each. Odd-numbered trials used GPU 0.
Even-numbered trials used GPU 1, which also drove a display. Runs 4S
and 5S used GPUs 0 and 1 respectively. Runs on separate GPUs overlapped.
Loop time includes waiting for input,
initialization, tracking, mapping and snapshots. Device memory samples
can include other processes and miss short peaks. These are individual
runs on one sequence. The experiment does not measure seed variation
or laptop RTX 4070 performance.

## What changed

1. **Tracking near plane.** Set gsplat's projection cutoff to 0.2 m during
   tracking. The training and evaluation renderers keep their original
   cutoffs. The existing default remains 0.01 m.
2. **Projection gradient.** gsplat 0.1.3 clamps X/Z and Y/Z in the
   covariance projection to 1.3 times the tangent of the corresponding
   half field of view. Its backward pass recomputes the unclamped slopes.
   A [pose-only CUDA derivative](https://github.com/jagennath-hari/SplatSLAM/blob/1563194fd6cce9df77308047ff520345913cbfc5/gaussian_splatting_slam/cuda/tracking.cu)
   uses the same bounds as the forward pass. Outside a bound, the slope
   derivative vanishes while the inverse-depth factor still contributes.
   It also differentiates rotation of the Gaussian covariance and the
   axial depth feature. The forward color and depth outputs are unchanged.
3. **Adaptive initialization.** Compute RMS distance to the three nearest
   other points in each incoming cloud with a CPU KD-tree. Multiply the
   mean squared distance by the smaller of 0.05 and 1% of the valid
   median predicted depth, then take the square root. Cap scale at the
   projected grid spacing to limit isolated outliers. Clouds with fewer
   than four points keep the grid estimate. The first frame uses the same
   rule as subsequent additions.
4. **Splitting and cloning.** The [density controller](https://github.com/jagennath-hari/SplatSLAM/blob/fcda01c467f9baba091f606c5f5579a503c9cd8d/gaussian_splatting_slam/refinement.py)
   combines signed gradients from the RGB and depth projection graphs
   before taking the screen-space norm. It considers points with at least
   two observations and average normalized gradient of at least 0.0002.
   It clones small points and replaces larger parents with two symmetric
   children along the longest axis, reducing scale by a factor of 1.6.
   The split boundary is 0.3 m during bootstrap and 0.01 m subsequently.
   Each pass limits net growth to 10% and respects the 60,000-point cap.
5. **Raster overlap.** Reproject the same live map into both views for
   each overlap test. A Gaussian counts if a contributing pixel retains
   over 50% transmittance after its contribution. This rule also drives
   window eviction. The translation threshold still uses predicted median
   depth. Free-space checks retain the original depth-consistency test.
6. **Scheduled pruning and opacity.** Inspect the map every 100 bootstrap
   steps, then at step 50 modulo 150. Preserve the accumulated maximum
   radius until the pruning decision. During bootstrap remove opacity
   below 0.005. Thereafter consider points at least 150 steps old with
   at least three observations in the interval. At initialization step
   500 cap opacity at 0.01. The initial schedule tested in stage 6 removed
   points below 0.7 opacity or above 0.1 m scale or 20 px radius, limited
   to 10% per pass. Every 2,001 steps it capped opacity at 0.4 on points
   absent from the current update. The revised schedule protects
   supported surfaces. Both clear only affected opacity moments.
   The existing per-frame conflict, low-opacity and
   capacity checks remain active. All map edits preserve surviving Adam
   rows, zero new moments and keep higher spherical harmonics frozen.

## Isolating the derivative

The [frozen-map test](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/blob/6cab061b6c8039a031b49362e76ce84346353473/tests/compare-monogs-raster.py) reused the 27
reference MonoGS cameras and identical incoming RGB-D derivatives.
A cosine of 1 means the two gradients point in the same direction.

| SplatSLAM tracking variant | Worst rotation cosine | Worst translation cosine | Gradient norm at 1,036 | Gradient norm at 1,280 |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.346 | −0.138 | 1,377.90 | 9.19 |
| 20 cm | −0.649 | −0.138 | 1.09 | 9.19 |
| 20 cm + corrected derivative | 0.985 | 0.979 | 0.51 | 0.53 |
| MonoGS reference | 1.000 | 1.000 | 0.53 | 0.41 |

Both 20 cm paths produced identical aggregate RGB and depth RMSE against
MonoGS (0.000495 RGB and 3.33 mm raw depth). Finite differences tested
all six local pose derivatives with a rotated anisotropic Gaussian inside
the field of view and beyond each slope bound. The corrected derivative
also retained agreement with the off-center principal point probe.

## Reproduce

Run from the parent repository with the [Docker prerequisites](../docker/README.md#online-splatslam).
These Bash commands reproduce stages 1–5 and both selective runs on one
GPU. The initial schedule in stage 6 used the older SplatSLAM revision
`949fb58` with all six flags. The current fork uses selective pruning
whenever `--scheduled-pruning` is enabled.

```bash
flags=(--profile splatslam-window --near-plane 0.2)
./scripts/start-splatslam.sh "${flags[@]}"
for option in --stable-projection --adaptive-seeds --densify; do
    flags+=("$option")
    ./scripts/start-splatslam.sh "${flags[@]}"
done
./scripts/start-splatslam.sh "${flags[@]}" --raster-overlap
./scripts/start-splatslam.sh "${flags[@]}" --scheduled-pruning
./scripts/start-splatslam.sh "${flags[@]}" --raster-overlap --scheduled-pruning
```

Set `run` to a completed directory under `output/splatslam`. The CPU
trajectory evaluation is the only step below that reads reference poses.

```bash
data=data/rgbd_dataset_freiburg3_long_office_household
python3 tests/verify-splatslam-replay.py "$run" "$data/rgb.txt"
python3 tests/evaluate-splatslam-trajectory.py "$run" "$data/groundtruth.txt"
./scripts/evaluate-splatslam.sh images "$run"
```

For the frozen-map diagnostic, use the [archived script](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/blob/6cab061b6c8039a031b49362e76ce84346353473/scripts/compare-monogs-raster.sh)
with a [completed MonoGS reference directory](monogs-rebenchmark.md#reproduce).
The `raster-clip.json` and `raster-stable.json` files isolate the two
backward implementations at the same cutoff.

SplatSLAM revisions were `997d207` for the baseline, `5fb39ad` for stage 1,
`1563194` for stage 2, `085fb1e` for stage 3 and `949fb58` for stages 4–6.
Revision `949fb58` only updated the fork README relative to stage 3.
The two selective trials used `fcda01c`.
During stage 1 the launcher file changed while it was running, producing
a shell error after the result directory had been written. The complete
2,585-frame audit, independent trajectory scoring and all-view map reload
succeeded. Subsequent launches exited normally.
