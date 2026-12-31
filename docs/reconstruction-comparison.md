# Comparing reconstruction settings across TUM

For the combined settings at stride 1, see the [full-frame benchmark](full-frame.md).
It reports RGB-only results separately from wheel fusion.

The comparison uses [RGBD-3DGS-SLAM 4949cc5](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/commit/4949cc532e5508ec97b7da8f4ce9e7d4329243c9)
and [SplatSLAM 9118927](https://github.com/jagennath-hari/SplatSLAM/commit/911892765edc1d6cfe8fcd258e5b03fddfbf122f).
Of 84 runs, 83 passed the frame audit and produced complete reports.
The [follow-up](#pose-and-region-stability) repeats the Pioneer tests
and evaluates two new options separately from the original ranking.
The [final comparison](#adaptive-pose-guard) tests the current guard
at three sampling rates.

**Keep the control as the default.** For further work on localization and
surface reconstruction, try Landmarks first. It combines persistent
reprojection constraints with transmittance-aware splitting. With dropped
frames, it reduced final trajectory error in 12 of 17 paired scenes and
increased surface F1 in 10. Only three scenes improved the region ID
change rate.

Pruned narrowly led the overall dropped-frame rank because of stronger
region consistency and image quality. Its median final trajectory error
increased by 3.41 cm and its rotation error increased in 16 of 17 scenes.
The ranking alone would hide this tradeoff.

When processing every frame, Landmarks improved both trajectory error and F1 on
FR1 360 and FR3 Walking XYZ. On FR2 Pioneer 360 it increased final ATE by
16.78 cm and cost 18.49 percentage points of F1. The full-frame walking
result was particularly sensitive to the policy. Landmarks reduced final
ATE from 71.92 to 27.51 cm, but PSNR fell from 14.16 to 13.83 dB.
Pruning improved PSNR in all three full-frame scenes but reduced F1 in all
three. Landmarks ranked first for localization and surface quality at
both rates, but had the lowest region rank at both rates.

Repeat these tests before attributing small differences to a specific
algorithm or treating any setting as a general improvement.

## Configurations

| Name | `SPLAT_EXPERIMENTS` | Difference from previous row |
|---|---|---|
| Control | Unset | Standard RGB-D preset |
| Landmarks | `viewcolor,landmarks,transmit` | Feature reprojection constraints, transmittance-aware densification and exposure-corrected display |
| Pruned | `viewcolor,landmarks,transmit,prune` | Contribution-based pruning |
| Joint | `viewcolor,jointdepth,transmit,prune` | Bounded local adjustment of landmark depth, including the same reprojection constraints |

We added Pruned after seeing the initial three-way results to separate the
effects of pruning and landmark depth. This is an exploratory comparison.
See [how the options work](reconstruction.md#surface-and-tracking-experiments).
Display correction leaves the saved map and evaluation unchanged.

To try Landmarks with the normal viewer, run

```bash
SPLAT_EXPERIMENTS=viewcolor,landmarks,transmit ./run.sh
```

## Protocol

- Two RTX A6000 GPUs, 640 × 480 RGB, FoundationGeo TensorRT with semantic
  features, ORB with XFeat fallback, a 60-step tracking budget, local bundle
  adjustment, exposure and a 60,000-Gaussian cap. No loop closure, wheel
  odometry, ROS transport or viewer. The earlier experiments with revisits
  use a different control.
- We cached predicted depth, features and intrinsics for 33,725 RGB frames
  from all 18 TUM sequences supported by the launcher. Every policy used
  identical packets per sequence. The same fixed intrinsics estimated from
  the first five consecutive RGB images apply at both rates. Directly setting
  `--stride 16` in the launcher selects frames before estimating intrinsics,
  so that command alone can produce a different calibration.
- The dropped-frame test uses every sixteenth packet from start to finish.
  We also replayed every frame on one sequence per Freiburg family. We
  included FR1 360 to investigate the loss of tracking in the control.
  We selected these diagnostics after seeing the stress test.
- Each setting ran once per sequence and rate. We checked timestamps,
  estimated intrinsics, frame counts and reference matches before comparing.
  The offline evaluator scored every selected RGB frame, including keyframes.
  Dataset poses and depth were restricted to scoring. Jobs shared the GPUs,
  so these runs do not establish throughput differences.

## How to read the results

We rank the four settings within each sequence and metric, with 1 best.
We average ranks within each objective, then weight the four objectives
and each complete sequence equally. Ranks summarize consistency and ignore
the size of a win or loss. The paired differences report the size of
changes in the original units.

- **Localization** uses online ATE, final ATE and final absolute rotation
  error, all RMSE. Alignment is rigid and preserves scale.
- **Surface** uses F1 at 10 cm and Chamfer L1.
- **Image** uses PSNR, SSIM and LPIPS on observed views.
- **Regions** uses the fraction of assigned Gaussians and the region ID
  change rate. These measure coverage and consistency. No semantic labels were used.

## Dropped frames

17 matched scenes and 2,069 RGB frames per setting.

| Mean rank | Localization | Surface | Image | Regions | Overall |
|---|---:|---:|---:|---:|---:|
| Control | 2.039 | 2.353 | 2.961 | 2.500 | 2.463 |
| Landmarks | 1.902 | 2.206 | 2.412 | 3.265 | 2.446 |
| Pruned | 2.784 | 2.618 | 2.333 | 1.971 | 2.426 |
| Joint | 3.275 | 2.824 | 2.294 | 2.265 | 2.664 |

Median change versus the control, with the number of improved scenes in
parentheses. Rates and F1 change in percentage points.

| Metric | Landmarks | Pruned | Joint |
|---|---:|---:|---:|
| Online ATE cm ↓ | -0.23 (11) | +3.38 (5) | +0.77 (4) |
| Final ATE cm ↓ | -0.21 (12) | +3.41 (5) | +0.78 (4) |
| Final ARE ° ↓ | +0.06 (8) | +1.54 (1) | +0.56 (3) |
| F1 ↑ | +0.72 (10) | -1.22 (7) | -1.25 (6) |
| Chamfer cm ↓ | -0.22 (10) | +1.02 (6) | +0.22 (7) |
| PSNR dB ↑ | +0.10 (13) | +0.09 (11) | +0.10 (11) |
| SSIM ↑ | +0.0053 (13) | +0.0064 (11) | +0.0057 (13) |
| LPIPS ↓ | -0.0007 (9) | -0.0032 (10) | -0.0035 (9) |
| ID changes ↓ | +0.94 (3) | -0.30 (10) | -0.26 (9) |
| Assigned ↑ | -1.05 (5) | +1.30 (13) | +1.02 (11) |

Each cell below gives **final ATE in cm / surface F1 in percent**.
Lower ATE and higher F1 are better.

| Sequence | RGB frames | Control | Landmarks | Pruned | Joint |
|---|---:|---:|---:|---:|---:|
| fr1-360 | 48 | — | 38.59 / 0.45 | 45.43 / 0.06 | 36.62 / 4.70 |
| fr1-desk | 39 | 16.92 / 74.72 | 16.72 / 74.16 | 17.46 / 77.41 | 17.69 / 76.59 |
| fr1-desk2 | 40 | 20.22 / 75.78 | 22.44 / 76.50 | 23.63 / 53.80 | 23.75 / 75.23 |
| fr1-plant | 72 | 16.04 / 39.17 | 16.03 / 41.60 | 15.78 / 41.87 | 16.14 / 41.37 |
| fr1-room | 86 | 33.68 / 35.84 | 43.92 / 34.27 | 38.80 / 32.94 | 40.33 / 14.79 |
| fr1-teddy | 89 | 16.08 / 42.70 | 15.87 / 45.58 | 15.88 / 49.24 | 16.51 / 51.66 |
| fr2-coke | 158 | 24.28 / 59.93 | 20.09 / 64.02 | 42.25 / 39.54 | 41.43 / 36.98 |
| fr2-desk | 186 | 22.12 / 69.37 | 23.35 / 62.07 | 23.04 / 68.15 | 23.00 / 68.12 |
| fr2-flowerbouquet | 186 | 14.70 / 78.64 | 14.57 / 78.81 | 18.87 / 79.49 | 24.97 / 62.04 |
| fr2-pioneer-360 | 77 | 50.33 / 28.58 | 49.58 / 33.96 | 60.94 / 8.83 | 50.10 / 30.19 |
| fr2-pioneer-slam | 183 | 107.91 / 42.41 | 98.48 / 30.91 | 88.50 / 30.79 | 96.95 / 24.65 |
| fr2-pioneer-slam2 | 133 | 159.63 / 9.80 | 133.73 / 10.57 | 186.90 / 8.39 | 165.13 / 6.86 |
| fr2-pioneer-slam3 | 159 | 75.38 / 33.01 | 68.21 / 22.01 | 81.89 / 33.91 | 73.92 / 31.43 |
| fr2-xyz | 230 | 2.96 / 79.26 | 3.05 / 74.95 | 3.04 / 79.84 | 3.15 / 82.49 |
| fr3-large-cabinet | 64 | 48.82 / 36.28 | 43.66 / 38.33 | 68.82 / 24.44 | 74.17 / 28.04 |
| fr3-office | 162 | 27.82 / 77.92 | 27.58 / 81.13 | 26.83 / 77.82 | 27.59 / 77.04 |
| fr3-teddy | 151 | 25.75 / 16.70 | 30.04 / 17.43 | 33.13 / 18.85 | 45.63 / 17.59 |
| fr3-walking-xyz | 54 | 12.29 / 62.73 | 11.05 / 62.11 | 8.38 / 50.33 | 12.54 / 60.90 |

The FR1 360 control lost map coverage after 40 of 48 frames. We retained
the failure and excluded the scene from the paired statistics. Completion
alone can hide poor tracking on this sequence.

## Every frame

3 matched scenes and 2,840 RGB frames per setting.

| Mean rank | Localization | Surface | Image | Regions | Overall |
|---|---:|---:|---:|---:|---:|
| Control | 2.111 | 2.333 | 2.889 | 2.500 | 2.458 |
| Landmarks | 1.667 | 2.000 | 2.556 | 3.333 | 2.389 |
| Pruned | 3.222 | 2.500 | 1.556 | 2.333 | 2.403 |
| Joint | 3.000 | 3.167 | 3.000 | 1.833 | 2.750 |

Median change versus the control, with the number of improved scenes in
parentheses. Rates and F1 change in percentage points.

| Metric | Landmarks | Pruned | Joint |
|---|---:|---:|---:|
| Online ATE cm ↓ | -0.74 (2) | +21.04 (1) | +16.25 (0) |
| Final ATE cm ↓ | -0.74 (2) | +21.06 (1) | +16.25 (0) |
| Final ARE ° ↓ | -1.91 (2) | +4.72 (1) | +15.40 (1) |
| F1 ↑ | +3.23 (2) | -1.22 (0) | -3.36 (1) |
| Chamfer cm ↓ | -3.06 (2) | -2.76 (2) | +3.94 (1) |
| PSNR dB ↑ | +0.22 (2) | +0.67 (3) | -0.01 (1) |
| SSIM ↑ | +0.0144 (3) | +0.0190 (3) | -0.0022 (1) |
| LPIPS ↓ | +0.0038 (1) | -0.0187 (2) | +0.0160 (1) |
| ID changes ↓ | -0.18 (2) | -0.73 (2) | -0.95 (2) |
| Assigned ↑ | -2.86 (0) | -0.34 (1) | +1.21 (2) |

Each cell below gives **final ATE in cm / surface F1 in percent**.
Lower ATE and higher F1 are better.

| Sequence | RGB frames | Control | Landmarks | Pruned | Joint |
|---|---:|---:|---:|---:|---:|
| fr1-360 | 756 | 17.56 / 27.97 | 16.82 / 31.20 | 38.61 / 27.86 | 35.57 / 24.60 |
| fr2-pioneer-360 | 1225 | 97.84 / 55.68 | 114.62 / 37.19 | 127.74 / 52.74 | 101.55 / 57.68 |
| fr3-walking-xyz | 859 | 71.92 / 26.44 | 27.51 / 63.78 | 70.85 / 25.21 | 88.18 / 15.15 |

## Pose and region stability

These results use the [earlier guard](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/tree/de8360d39bf2e260fb8051022c264a54ec5ec4e9)
that considered inlier support alone. The same `pnp-guard` option now
also accounts for the observation interval and motion.

We tested [two opt-in changes](reconstruction.md#pose-refinement-and-region-ids)
on top of Landmarks. The guard penalizes departures from well-supported
PnP estimates. Region tracking assigns persistent IDs after grouping.
Both use the same cached RGB predictions and settings as the original
RTX A6000 comparison, including 60 tracking steps and no wheel input.
Only offline evaluation reads reference poses and sensor depth.

### Full-frame Pioneer 360

Means of two runs per setting, 1,225 RGB frames each. The control and
Landmarks each include one original run and one repeat. The guard
applied a positive weight on 1,063 of 1,224 frame pairs in each run.

| Setting | Final ATE cm ↓ | ARE ° ↓ | F1 at 10 cm % ↑ | Chamfer cm ↓ | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ | ID changes % ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Control | 114.32 | 10.26 | 57.28 | 22.93 | 18.85 | 0.6969 | 0.5947 | 3.90 |
| Landmarks | 113.38 | 10.76 | 49.15 | 23.19 | 18.94 | 0.7077 | 0.5954 | 4.75 |
| Landmarks + guard | 70.17 | 8.35 | 52.64 | 17.84 | 19.55 | 0.7144 | 0.5650 | 4.63 |
| Landmarks + guard + region tracking | 75.64 | 8.18 | 60.86 | 18.35 | 19.53 | 0.7159 | 0.5602 | 4.14 |

The combined setting reduced average estimated path length from about
53.5 m with Landmarks to 26.0 m. The reference path measured 16.3 m.
Landmarks alone scored 37.19% and 61.11% F1 on repeat runs. The ID
assignment has no path back into geometry or pose optimization, so we
cannot attribute differences in those metrics to region tracking.

### Other full-frame checks

One complete run per setting. The Landmarks results come from the original
comparison. The combined setting improved ATE and PSNR on both scenes, but
lost 8.85 percentage points of F1 on the walking sequence.

| Sequence | Frames | Landmarks → combined ATE cm ↓ | F1 at 10 cm % ↑ | PSNR dB ↑ | ID changes % ↓ |
|---|---:|---:|---:|---:|---:|
| fr1-360 | 756 | 16.82 → 15.23 | 31.20 → 33.80 | 15.93 → 16.32 | 4.74 → 4.62 |
| fr3-walking-xyz | 859 | 27.51 → 9.82 | 63.78 → 54.93 | 13.83 → 14.54 | 6.49 → 6.82 |

### Every sixteenth frame

We compared the first complete Landmarks and combined runs on each of
18 sequences, 2,117 RGB frames per setting. The combined setting reduced
ATE on 8 scenes, improved F1 on 7 and reduced ID changes on 14. Median
changes were +0.35 cm ATE, −1.05 percentage points F1, −0.07 dB PSNR and
−0.93 percentage points ID changes.

To isolate renaming, we also scored the exact same Gaussian rows before and
after assigning display IDs within each combined replay. ID changes fell in
all 18 scenes by a median of 0.22 percentage points. The groups and the
number of assigned Gaussians stayed identical by construction. This
comparison isolates a smaller effect than comparing separate SLAM runs.

We repeated both settings on all four Pioneer sequences. Each cell gives
the two-run mean final ATE in cm / F1 at 10 cm in percent.

| Sequence | Frames per run | Landmarks | Combined |
|---|---:|---:|---:|
| fr2-pioneer-360 | 77 | 49.32 / 28.61 | 40.84 / 2.39 |
| fr2-pioneer-slam | 183 | 114.88 / 28.68 | 119.94 / 28.05 |
| fr2-pioneer-slam2 | 133 | 148.18 / 12.08 | 157.85 / 10.68 |
| fr2-pioneer-slam3 | 159 | 63.25 / 31.04 | 80.70 / 33.25 |

On Pioneer 360 the combined runs scored 3.28% and 1.50% F1 at 10 cm.
At 20 cm the two-run mean reached 64.88%, compared with 68.11% for
Landmarks. All four runs scored the same 53 matched depth views.
The looser threshold hides a severe loss of surface precision.

**Keep the defaults unchanged.** For steadier colors without changing
poses or grouping, try `SPLAT_EXPERIMENTS=region-tracks ./run.sh`.
Keep the pose guard experimental, particularly with dropped frames.
The follow-up added 34 complete replays covering 12,186 processed frames
including repeats. The small repeat counts leave uncertainty about
the size of the gains.

## Adaptive pose guard

The final experiment keeps the same Landmarks, transmittance splitting
and display ID settings. It [reduces the guard weight](reconstruction.md#pose-refinement-and-region-ids)
as translation, rotation or time between observations increases. At zero
weight, Gaussian refinement is free to move away from the PnP seed.

We reused the cached 640 × 480 FoundationGeo TensorRT predictions, estimated
intrinsics and feature grids. The mapper used RTX A6000 GPUs, ORB with XFeat
fallback, 60 tracking steps, local bundle adjustment and a 60,000-Gaussian
cap. No wheel input, loop closure or reference measurements entered SLAM.
The offline evaluator used rigid alignment and a 10 cm surface threshold.
Concurrent jobs shared the GPUs, so their FPS cannot establish a speedup.

**Keep the demo defaults.** The adaptive combination improved ATE and
F1 over the demo on the three full-rate checks. It did not consistently
beat the simpler Landmarks configuration on all metrics. On FR3 Walking
XYZ it improved ATE by 16.07 cm over Landmarks but lost 9.97 percentage
points of F1. For steadier colors alone, use `region-tracks`.

We audited 29 new replays and 7,196 frames including repeats. The
full-rate and stride-16 tests used a snapshot taken before retiring the
unused anchor seeding option. None selected it. FR1 Desk at stride 4
used the packaged mapper and the previous guard image for comparison.
The other baseline results come from the earlier tables. We ran Pioneer
twice per setting and the other sequences once.

| Sequence | Stride | Frames | Guarded pairs | Landmarks ATE cm / F1 % | Previous guard | Adaptive guard | Adaptive PSNR dB / SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|
| FR1 360 | 1 | 756 | 724 | 16.82 / 31.20 | 15.23 / 33.80 | 14.24 / 31.73 | 16.41 / 0.6366 |
| FR2 Pioneer 360 | 1 | 1,225 | 1,061 | 113.38 / 49.15 | 75.64 / 60.86 | 77.18 / 59.59 | 19.28 / 0.7134 |
| FR3 Walking XYZ | 1 | 859 | 852 | 27.51 / 63.78 | 9.82 / 54.93 | 11.44 / 53.81 | 14.21 / 0.4556 |
| FR1 Desk | 4 | 154 | 140 | 16.33 / 62.90 | 17.17 / 57.88 | 17.40 / 58.39 | 19.68 / 0.7344 |

At stride 16 the shortest gap across all 18 sequences was 523 ms. The
adaptive weight was zero on all 2,099 pairs in the primary runs. These
test the fallback. Differences from Landmarks in trajectory and geometry
reflect separate runs of the same tracking policy. On the same assigned
rows within each run, region matching reduced ID changes on all 18 maps
by a median of 0.20 percentage points.

| Stride 16 | Frames | Landmarks ATE cm / F1 % | Previous guard | Adaptive fallback |
|---|---:|---:|---:|---:|
| FR2 Pioneer 360 | 77 | 49.32 / 28.61 | 40.84 / 2.39 | 55.96 / 20.22 |
| FR2 Pioneer SLAM | 183 | 114.88 / 28.68 | 119.94 / 28.05 | 125.40 / 23.60 |
| FR2 Pioneer SLAM2 | 133 | 148.18 / 12.08 | 157.85 / 10.68 | 170.24 / 13.43 |
| FR2 Pioneer SLAM3 | 159 | 63.25 / 31.04 | 80.70 / 33.25 | 70.76 / 32.46 |

On the 1,224 full-rate Pioneer 360 frame pairs we also timed each CPU
weight calculation three times with identical matches. The adaptive check
reduced the weight on 504 pairs. The median paired increase was 26 µs,
excluding feature matching, PnP and Gaussian optimization.
