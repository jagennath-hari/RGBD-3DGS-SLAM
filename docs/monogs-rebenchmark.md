# MonoGS rerun on Freiburg 3 office

**Use the reference run for the [standard optimizer comparison](monogs-native.md).**
It includes exposure and local pose refinement. The constrained run below
was a control for the earlier fixed-pose SplatSLAM experiments.
It tracked every image with predicted depth, no exposure fitting and no
backend pose refinement. It achieved 13.00 cm ATE and 19.71 dB PSNR. The
saved SplatSLAM joint-window baseline had 25.91 cm ATE and 16.54 dB PSNR
with higher throughput. The [follow-up experiments](splatslam-refinements.md)
measure how the tracking near plane, CUDA pose gradients and map updates
affect that gap.

## Full-sequence measurements

Pose errors use the estimate at tracking time, including any earlier
map updates. One SE(3) alignment preserves scale. Offline interpolation
matched 2,582 timestamps and excluded three outside reference coverage.
All pose errors are RMSE. Relative errors use original frame indices.

| Run | ATE cm ↓ | ARE ° ↓ | 1-frame RPE mm / ° ↓ | 30-frame RPE mm / ° ↓ |
| --- | ---: | ---: | ---: | ---: |
| MonoGS reference | 13.23 | 2.32 | 4.78 / 0.233 | 28.74 / 0.648 |
| MonoGS fixed | 13.00 | 2.85 | 4.75 / 0.230 | 27.55 / 0.682 |
| SplatSLAM joint window | 25.91 | 6.69 | 7.91 / 0.406 | 56.08 / 2.914 |

The reference backend revised 249 of 250 keyframe poses. Scoring the
final poses instead gives 13.22 cm ATE and 2.32° ARE. The fixed run
retained every online pose exactly. Both MonoGS runs produced identical
float32 depth arrays at all 2,585 timestamps.

The common Splatfacto renderer evaluates each final map at its own final
estimated cameras on **all 2,585 mapped views**. Scores are per-image means.
They measure reconstruction on the input sequence.

| Run | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ | Loop FPS ↑ | Sampled peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| MonoGS reference | 17.12 | 0.6724 | 0.4341 | 1.39 | 6,340 |
| MonoGS fixed | 19.71 | 0.6839 | 0.4280 | 1.30 | 6,901 |
| SplatSLAM joint window | 16.54 | 0.5971 | 0.5927 | 4.16 | 2,962 |

| Run ID | GPU | Keyframes | Final Gaussians | Median tracking ms | Loop seconds | Full SLAM FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference `native-ypJWgsav` | 0 | 250 | 37,646 | 501.5 | 1,861.0 | 1.38 |
| Fixed `fixed-PkytUOAU` | 1 | 258 | 46,406 | 524.2 | 1,982.4 | 1.30 |
| Joint window `fr3-online-qkc0mtgv` | 1 | 251 | 23,680 | 131.3 | 620.8 | — |

![30-frame position and rotation error and live Gaussian counts across the full sequence](monogs-rebenchmark.png)

On the desk turn from RGB index 921 to 1,036, relative rotation error
was **1.53° reference, 1.24° fixed and 16.64° SplatSLAM**. Relative
translation errors were 5.31, 5.32 and 9.07 cm respectively. Both MonoGS
runs selected 15 keyframes in this interval and SplatSLAM selected 16.
The respective peak reported map sizes were 56,370, 59,220 and 17,608.
SplatSLAM's median depth support during the turn was 99.53%. High coverage
alone did not predict tracking accuracy.

### Other scoring protocols

[MonoGS's own evaluator](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/eval_utils.py#L112-L185)
renders every fifth frame before the final frame, skipping keyframes.
It masks zero-valued target channels for PSNR and uses AlexNet LPIPS.
Before any color refinement, the reference scored **17.19 / 0.6753 / 0.4317**
on 460 views, and fixed scored **19.74 / 0.6873 / 0.4261** on 445 views
(PSNR / SSIM / LPIPS). The selected indices differ between runs.

To compare with the [previous archive](monogs-comparison.md), the table
below uses its original 249 views for rendering and a new alignment on
248 common timestamps for final pose errors. The historical run used
2,515 inputs, a reference starting pose and an estimated 0.88 FPS from
telemetry with unverified timing boundaries.

| Run | ATE cm | ARE ° | PSNR dB | SSIM | LPIPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical MonoGS | 12.37 | 2.76 | 17.26 | 0.6754 | 0.4463 |
| MonoGS reference | 12.60 | 2.31 | 16.96 | 0.6697 | 0.4434 |
| MonoGS fixed | 12.37 | 2.90 | 19.69 | 0.6816 | 0.4389 |
| SplatSLAM joint window | 22.9 | 6.27 | 16.43 | 0.5963 | 0.6006 |

## Testing the rasterizers on identical inputs

[The diagnostic](../tests/compare-monogs-raster.py) passes each frozen
MonoGS map to both trackers at the same 27 poses with identical camera
intrinsics. It samples every 128th image and six difficult frames. Raw
RGB, accumulated axial depth and opacity are compared before optimization.
These errors measure **agreement between renderers**, independent of any
reference trajectory or sensor depth.

| Source map | SplatSLAM near plane | RGB RMSE (0–1) | Depth RMSE mm | Opacity RMSE |
| --- | ---: | ---: | ---: | ---: |
| Reference | 1 cm | 0.002286 | 14.63 | 0.000993 |
| Reference | 20 cm | 0.000495 | 3.33 | 0.000990 |
| Fixed | 1 cm | 0.000908 | 8.45 | 0.000870 |
| Fixed | 20 cm | 0.000538 | 2.90 | 0.000868 |

The backward test applies the same RGB-D residual derivatives to both
engines. It uses all color pixels with the MonoGS opacity weight and the
high-opacity depth mask to isolate derivatives from mask differences.
Median rotation and translation gradient cosines exceed 0.999 on both
maps. Rare outliers matter. At frame 1,036 on the reference map, the
six-component gradient norm was 0.53 for MonoGS and 1,378 for SplatSLAM.
With the 20 cm near plane SplatSLAM produced 1.09. At frame 1,280 its
norm remained 9.19 versus 0.41 for MonoGS even after the change.

On SplatSLAM's own **final** map, we also evaluated the actual tracking
loss at all 2,585 stored cameras using the same PyTorch depth predictions
for both thresholds. At 169 cameras the norm of the difference between
the two gradients exceeded 20% of the 20 cm gradient norm. At 126 cameras
the 1 cm norm exceeded twice the 20 cm norm. This comparison holds all
estimated poses fixed. The live map was different at each frame, so the
effect on online ATE remains unmeasured.

### A projection derivative worth keeping

For a Gaussian on the optical axis, moving along camera Z changes its
footprint while leaving its pixel center fixed. The probe uses Z = 2 m,
isotropic scale 0.02 m, opacity 0.5, and focal lengths 512 and 516 pixels.
We sampled red at pixel (cx, cy + 3) and compared a central difference
of ±2 mm against each backward pass.

| Principal point (px) | Finite difference | MonoGS CUDA | SplatSLAM CUDA |
| --- | ---: | ---: | ---: |
| 320, 240 | −0.04551 | −0.04551 | −0.04551 |
| 324, 252 | −0.04551 | −0.20756 | −0.04551 |

The [MonoGS pose derivative](https://github.com/rmurai0610/diff-gaussian-rasterization-w-pose/blob/43e21bff91cd24986ee3dd52fe0bb06952e50ec7/cuda_rasterizer/backward.cu#L465-L527)
includes the projected offset in the denominator term but omits the
matching principal-point term in the numerator derivative. SplatSLAM
subtracts the principal point in its Z correction. Keep that correction.
The one-Gaussian check establishes this specific mismatch only.

## How the CUDA paths differ

The [upstream submodule list](https://github.com/muskie82/MonoGS/blob/main/.gitmodules)
points to two separate projects. The benchmark uses the versions pinned
in this repository. Neither was added to SplatSLAM.

| Stage | [MonoGS rasterizer 43e21bf](https://github.com/rmurai0610/diff-gaussian-rasterization-w-pose/tree/43e21bff91cd24986ee3dd52fe0bb06952e50ec7) | [SplatSLAM tracker](https://github.com/jagennath-hari/SplatSLAM/blob/adeeb5054e9693553f41d1d123869261326bbf42/gaussian_splatting_slam/raster_tracking.py) |
| --- | --- | --- |
| Projection | Transforms centers and covariances with the camera. Rejects camera Z ≤ 0.2 m. | Moves detached centers and orientations by inverse camera motion, then projects with gsplat 0.1.3. Default Z threshold 0.01 m. |
| Footprint | Adds 0.3 px² to both covariance diagonals, inverts to a conic and bounds support by a three-sigma radius. | Same covariance floor and radius rule. Both use pixel centers at principal coordinate minus half a pixel. |
| Ordering | Duplicates entries across 16 × 16 tiles, radix sorts by tile and depth, then identifies tile ranges. | Builds intersections through gsplat, stable sorts keys and searches tile boundaries. Keeps initial exact depth ties together during the local solve. |
| Compositing | Front to back, alpha cap 0.99, skips below 1/255, stops before remaining transmittance falls below 0.0001. Outputs RGB, axial depth, opacity and per-splat touch counts. | Fused RGB and axial depth with cap 0.999, same contribution cutoff, stops at or below 0.0001. No touch counts. |
| Backward | Reconstructs transmittance in reverse, reduces across a tile and computes parameter gradients as well as a six-component pose gradient per Gaussian. | Reduces within warps and differentiates only the quantities required for pose. The clipped opacity branch has zero weight derivative. |
| Pose update | Sums translation then rotation gradients, updates world-to-camera on the left and clears the local increment. | Differentiates transformed centers and quaternions, converts rotation then translation into camera axes, and composes a local SE(3) update. |

Both paths accumulate axial depth as the sum of **incoming transmittance ×
alpha × camera Z**. Translation and rotation affect both the weight and
the Z value. Dividing by opacity would change the objective. The
[MonoGS autograd wrapper](https://github.com/rmurai0610/diff-gaussian-rasterization-w-pose/blob/43e21bff91cd24986ee3dd52fe0bb06952e50ec7/diff_gaussian_rasterization/__init__.py#L108-L168)
passes the RGB and depth derivatives into CUDA and ignores the output
opacity derivative. SplatSLAM detaches the opacity weight in its tracking
loss. Its [CUDA backward pass](https://github.com/jagennath-hari/SplatSLAM/blob/adeeb5054e9693553f41d1d123869261326bbf42/gaussian_splatting_slam/cuda/tracking.cu#L121-L193)
still differentiates compositing through the footprint.

### Where simple-knn enters

[The pinned kernel](https://gitlab.inria.fr/bkerbl/simple-knn/-/blob/44f764299fa305faf6ec5ebd99939e0508331503/simple_knn.cu)
sorts 3D points by Morton code, forms bounding boxes of 1,024 points
and uses nearby sorted entries for an initial distance bound. It visits
boxes that could improve the three closest squared distances, excludes
the query point and returns their mean in original input order. The
search operates on the **incoming point cloud** during Gaussian creation.
Tracking uses the resulting scales in projection and does no neighbor
search.

For neighbor distances `d1, d2, d3` in metres, the two physical scales
before the log parameterization are

* MonoGS uses `sqrt(max(1e-7, mean(d²)) × min(0.05, 0.01 × median_depth))`.
* Splatfacto initialization uses `mean(d)`. Later SplatSLAM additions use
  `grid_spacing × Z / fx`. The grid-based scale computed on the first
  frame is discarded when the model initializes from seed points.

On a controlled 4,800-point grid from the first predicted depth map,
the CUDA neighbor statistic agreed with an independent SciPy KD-tree
within 7.54 × 10⁻⁸ m². With the same coordinates, median initial scale
was **6.07 mm for MonoGS and 39.58 mm for Splatfacto** (approximately
1.37 and 8.90 pixels before covariance filtering). The physical scale
ratio is 6.52. The live MonoGS run sampled its own cloud, so this
comparison isolates the scale formula.

## What the benchmark measures

Both replays start at identity and process all 2,585 RGB images at 640 × 480.
The [benchmark adapter](../tests/benchmark-monogs.py) changes the TUM index
and records poses. The normal loader associates RGB with sensor depth and
reference timestamps, removes closely spaced frames and initializes from
the first reference pose. The adapter bypasses these steps. Only RGB and its
index are mounted from the dataset. Each replay gets an empty prediction
directory. Reference poses enter only the offline evaluator.

Both runs use [MonoGS a34c53b](https://github.com/jagennath-hari/MonoGS/tree/a34c53b46d3163d88012d666e831f23a624c5d24),
UniDepthV2 ViT-L/14 from `ca501ce` with weights `52b349b5`, and the
[office configuration](../config/tum.yaml). The
[TUM loader](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/dataset.py#L405-L481)
averages the first five predicted camera matrices and conditions every
depth prediction on that estimate. Both measured cameras have
`fx, fy, cx, cy = 512.0573, 516.3327, 323.8867, 251.5078` pixels.
The inherited YAML includes camera constants, but the measured values replace
them before tracking. The SplatSLAM baseline uses the same model with
TensorRT and estimated `511.8463, 516.1298, 323.8889, 251.5168`.

* **MonoGS reference** retains the normal camera optimizer, including
  exposure and backend updates to recent keyframe poses.
* **MonoGS fixed** tracks each new pose, freezes exposure at zero and sets
  the backend pose window to zero. Both runs disable post-run color refinement.
* **SplatSLAM** uses the saved [joint-window replay](monogs-optimization.md)
  at `997d207`. Its current-frame tracking and fixed past poses satisfy the
  same constraints as MonoGS fixed. It ran earlier on the same machine.

Frontend FPS covers the full loop including on-demand depth, initialization,
recording, ROS 2 publication, concurrent mapping and the final PLY write.
The full MonoGS wall time also includes startup, camera estimation and
backend shutdown. Neither includes image scoring. SplatSLAM uses its
recorded mapping loop with overlapping TensorRT inference and no ROS
publication. Absolute timings compare applications. They cannot isolate
a rasterizer speedup. GPU memory is sampled device-wide every 200 ms for
MonoGS. GPU 1 also drives a display. The two runs overlapped on separate
RTX A6000s. There is one observation per setting. Backend scheduling,
Open3D sampling and CUDA kernels can vary across runs even with the
frontend seeded at 42. Laptop RTX 4070 performance remains unverified.

## What differs in the code

### Tracking and keyframe selection

Both trackers use the previous camera as the starting estimate, up to
100 local pose updates with Adam, and a 0.9 RGB / 0.1 depth objective.
The [MonoGS objective](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/slam_utils.py#L56-L91)
and [SplatSLAM objective](https://github.com/jagennath-hari/SplatSLAM/blob/adeeb5054e9693553f41d1d123869261326bbf42/gaussian_splatting_slam/tracking_loss.py#L27-L45)
both weight textured RGB pixels by opacity and restrict the depth term to
opacity above 0.95. Their gradients include rendered depth. The
[MonoGS tracker](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/slam_frontend.py#L140-L239)
accepts the last update, then uses the preceding render for visibility and
median depth. The [SplatSLAM tracker](https://github.com/jagennath-hari/SplatSLAM/blob/adeeb5054e9693553f41d1d123869261326bbf42/gaussian_splatting_slam/raster_tracking.py#L250-L309)
scores the final update too, returns the best score and rejects proposals
below 2.5% valid depth coverage.

The overlap threshold of 0.9 has different inputs in the two systems.
[MonoGS CUDA](https://github.com/rmurai0610/diff-gaussian-rasterization-w-pose/blob/43e21bff91cd24986ee3dd52fe0bb06952e50ec7/cuda_rasterizer/forward.cu#L349-L372)
counts a Gaussian when at least one contributing pixel retains over 0.5
transmittance after compositing it. It scales translation by the median
rendered depth at high opacity. [SplatSLAM](https://github.com/jagennath-hari/SplatSLAM/blob/adeeb5054e9693553f41d1d123869261326bbf42/gaussian_splatting_slam/online.py#L193-L231)
tests each projected center against predicted depth within 15% plus 5 cm,
and uses the median valid predicted depth. Its map already includes
insertions and deletions from the incoming frame when it tests overlap.

We tested the two overlap definitions against each recorded preceding
keyframe on the **same final fixed map**. For 591 of 2,584 pairs, the
two methods fell on opposite sides of 0.9. Once the 0.05 and 0.08
translation gates were applied with rendered median depth held fixed,
88 decisions differed. Switching both visibility and median depth
changed 169 decisions. This diagnostic applies the mature-window rule
to every pair and excludes startup and queue timing. It measures
sensitivity of the rule, independently of the resulting trajectory.

### Map growth and pruning

The [SplatSLAM mapper](https://github.com/jagennath-hari/SplatSLAM/blob/adeeb5054e9693553f41d1d123869261326bbf42/gaussian_splatting_slam/online.py#L133-L191)
starts with 4,800 points. Every frame can add points on an 8-pixel grid
where opacity is below 0.5 or predicted depth is less than 80% of rendered
depth. New points start at 0.1 opacity. In the baseline, non-keyframes
contributed 81,007 of 89,861 subsequent additions. Of 70,981 removals,
6,197 were attributed to free-space contradictions and the rest to low
opacity. The map peaked at 24,392 points. Raising the 60,000 cap alone
would have no effect on this replay.

[MonoGS](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/gaussian_splatting/scene/gaussian_model.py#L133-L204)
samples the full valid RGB-D cloud at initialization and on new keyframes
at fractions 1/32 and 1/128 respectively. New points start at 0.5 opacity. It sizes additions using neighbor
distances and scene depth. Its [backend](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/slam_backend.py#L243-L316)
collects screen-space gradients. It periodically clones small splats and
splits larger ones with high gradients. The observation-count pruning
branch runs only in monocular mode. RGB-D uses opacity and size pruning.
One implementation detail matters before porting this logic. The
[densification code](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/gaussian_splatting/scene/gaussian_model.py#L655-L773)
clears the projected radius history during clone and split before testing
the screen-size cutoff. A direct port would inherit that ordering.

### Background work

The [threaded RGB-D backend](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/slam_backend.py#L367-L475)
uses ten initial map updates per incoming keyframe, then replays the
window while the queue is empty. The 150-step YAML value applies to the
single-thread path here. While a keyframe is pending, the
[frontend](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/slam_frontend.py#L492-L611)
continues tracking and can skip keyframe selection. It also constructs
visualization packets in headless mode. SplatSLAM runs a synchronous
schedule with ten joint updates per subsequent keyframe and one RGB-D
update per other frame. Copying the window size and loss weights still
leaves different map histories, update counts and opportunities to
revisit older views.

## Follow-up experiments

The [full-sequence results](splatslam-refinements.md) cover the three
experiments proposed after the reference replay.

1. Apply a 20 cm near plane in the tracking projection only, keeping
   all other settings unchanged. Compare full-sequence ATE, ARE, the worst
   30-frame rotation errors and reconstruction. Check for lost near-field
   support before making it a default.
2. Independently test smaller neighbor-based seeds, starting with the
   same point count. Measure coverage after initialization. MonoGS pairs
   small seeds with gradient-driven splitting and cloning.
3. Compare compositor visibility against center-based overlap while
   keeping the translation thresholds fixed. Record keyframe choices
   and gradient outliers around the turn. Keep the existing fixed-pose
   and fixed-exposure constraints in every experiment.

## Reproduce

Use the [Docker setup](../docker/README.md) with Freiburg 3 office in
`data/`, cached UniDepthV2 weights in `.cache/docker`, and a completed
SplatSLAM replay to populate its image and AlexNet cache. The offline
host evaluator requires NumPy and SciPy. Each run writes a unique
directory under `output/monogs/`. Set `run` to the printed directory for scoring.

```bash
./scripts/benchmark-monogs.sh 0 native
./scripts/benchmark-monogs.sh 0 fixed
./scripts/evaluate-monogs.sh "$run" 0
```

Supply the [archived keyframe manifest](monogs-profile.md#offline-evaluation)
as the optional third argument to the evaluator to also score the 249
historical views. Scoring uses the exact local MonoGS image recorded by
the launcher. The `scores/` directory contains trajectory and timing
metrics, native rendering results, common renderer results and the
visibility diagnostic. Each row of `visibility.csv` compares RGB index
1 onward against its preceding recorded keyframe.

Run the CUDA comparison separately. Set `baseline` to the SplatSLAM
joint-window directory. Omitting it skips the full SplatSLAM map check.

```bash
./scripts/compare-monogs-raster.sh "$run" 0 "$baseline"
```

The two runtimes exchange frozen arrays in a temporary directory.
The command saves the measured gradients and aggregate errors under
`scores/raster-*.json`. Both benchmark runs logged PyTorch CUDA IPC
warnings during backend teardown. Both exited successfully. The maps,
pose counts and image evaluations were verified after shutdown.
