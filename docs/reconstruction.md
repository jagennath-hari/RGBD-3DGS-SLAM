# Reconstruction experiments

See the [four-configuration comparison across 18 TUM sequences](reconstruction-comparison.md)
for the dropped-frame results and three full-frame checks.

The standard demo keeps its current mapper. To try an experiment on the same
FR1 Desk sequence, select the policies in the environment before launch.

```bash
./run.sh --headless
SPLAT_EXPERIMENTS=landmarks,transmit ./run.sh --headless
```

The launcher passes the selection only to the mapper. The RGB-D preset checks
the names before training and records them in `metrics.json` and the exported
`report.json`. Omit the variable for the control. Each run writes a separate
directory under `output/validation/`.

## Online experiments

| Selection | What changes |
| --- | --- |
| B · `coverage` | Reserve up to half of the remaining seed budget for low-opacity pixels and newly exposed foreground. Sample detail elsewhere, excluding pixels behind confident occluders. Reject occupied 1 cm cells. |
| C · `prune` | Accumulate per-Gaussian opacity times incoming transmittance over pixels. Combine it with depth agreement and opacity to rank removals. Scheduled pruning protects new rows for 30 updates and removes at most 10% per pass. Capacity eviction can still remove younger rows. |
| D · `surface` | Estimate depth normals from opposite slopes. Flatten reliable 3D ellipsoids along the normal and regularize tangent scales. Keep isotropic initialization at discontinuities. |
| F · `tiles` | Clip projected CUDA tile ranges to conservative bounds derived from the opacity cutoff and conic. Retain the original support for ill-conditioned projections and stable depth sorting for ties. |
| I · `stable` | Freeze mean, scale and orientation updates for repeatedly supported contributors. Mask Adam momentum too. Appearance can still change and contradictory observations can reactivate geometry. |

These policies preserve the first-frame sampling budget, the map capacity and
the pose optimizer. The stable policy still computes gradients for all visible
rows, so freezing alone does not guarantee a speedup.

## Archived experiments

The FR1 Desk tables use K for combinations of policies. Rows containing E
used the retired [anchor seeding policy](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/blob/de8360d39bf2e260fb8051022c264a54ec5ec4e9/src/mapper/anchors.py)
to select pixels for new Gaussians. The current
[`landmarks` option](#surface-and-tracking-experiments) uses feature tracks
to constrain camera updates instead.

Two standalone rendering prototypes remain available at the same revision.
Neither ran in the SLAM pipeline.

- [G and H · Vulkan compute](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/tree/de8360d39bf2e260fb8051022c264a54ec5ec4e9/experiments/vulkan) tested RGB-D compositing, optimization and ray intersections with tilted Gaussian disks.
- [J · Multiscale splatting](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/tree/de8360d39bf2e260fb8051022c264a54ec5ec4e9/experiments/multiscale) tested trilinear weights and occlusion in PyTorch.

## FR1 Desk replay

Each row is a single 613-frame, stride-one replay on an NVIDIA RTX A6000.
The two cards shared a host. A cached FoundationGeo TensorRT stream supplied
identical RGB, predicted depth, estimated intrinsics and feature inputs.
The mapper used ORB with XFeat fallback, up to 60 tracking iterations,
exposure, local bundle adjustment and semantic regions. Wheel odometry,
loop closure, ROS 2 and the viewer were off. Only evaluation read the
reference poses and depth.

We scored all 613 saved views of the final map, 613 poses after rigid SE(3)
alignment and 206 depth pairs. These views were observed during mapping.
Replay FPS excludes live prediction. Some runs shared GPU time with checks
or scoring. Small differences need repeat runs before drawing conclusions.

F1 uses a 10 cm threshold. ATE and ARE are final trajectory RMSE.
MiB is the mapper's peak PyTorch allocation, excluding the depth model,
the driver and other processes. Assigned is the share of map rows with
a region ID. ID changes count changes among comparable assignments.
Both are internal indicators. Neither measures object segmentation accuracy.

**Keep the control for now.** It had the highest surface F1. B C E F had
the highest PSNR and fewer region ID changes, but precision fell from
60.90% to 55.06% and completeness from 60.09% to 52.03%. C had the lowest
position error, with worse rotation error than the control. The early
pruning rule also deserves a repeat given its lower LPIPS and Chamfer error.

| Policy | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ | F1 ↑ | Chamfer cm ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 18.85 | 0.7358 | 0.2801 | 0.6049 | 14.51 |
| B | 18.90 | 0.7375 | 0.2874 | 0.5833 | 14.63 |
| C | 19.08 | 0.7372 | 0.2793 | 0.5528 | 15.65 |
| D | 18.93 | 0.7323 | 0.2851 | 0.5593 | 15.31 |
| E | 18.89 | 0.7375 | 0.2846 | 0.5812 | 14.95 |
| F | 18.93 | 0.7348 | 0.2887 | 0.5917 | 14.91 |
| I | 18.63 | 0.7163 | 0.3068 | 0.5659 | 15.24 |
| K · C E F | 19.15 | 0.7462 | 0.2687 | 0.5669 | 16.02 |
| K · B C E F | 19.29 | 0.7462 | 0.2682 | 0.5350 | 15.95 |
| Early B | 18.59 | 0.7292 | 0.3134 | 0.5685 | 15.28 |
| Early C | 19.12 | 0.7489 | 0.2617 | 0.5898 | 14.21 |
| Early B C E F I | 18.61 | 0.7202 | 0.3190 | 0.5259 | 16.72 |

| Policy | ATE cm ↓ | ARE ° ↓ | Assigned % | ID changes % ↓ | FPS | MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 16.65 | 1.41 | 84.6 | 6.45 | 4.51 | 291 |
| B | 16.29 | 1.47 | 88.2 | 6.24 | 4.37 | 290 |
| C | 15.89 | 1.60 | 85.7 | 4.31 | 4.09 | 299 |
| D | 16.65 | 1.51 | 84.6 | 7.33 | 4.27 | 291 |
| E | 16.18 | 1.53 | 84.4 | 8.25 | 4.40 | 290 |
| F | 16.25 | 1.46 | 84.8 | 7.95 | 4.44 | 289 |
| I | 16.99 | 1.41 | 82.0 | 6.70 | 4.49 | 294 |
| K · C E F | 16.98 | 1.56 | 85.9 | 4.07 | 4.51 | 298 |
| K · B C E F | 16.54 | 1.67 | 90.7 | 3.71 | 4.27 | 298 |
| Early B | 16.22 | 1.48 | 95.5 | 4.07 | 4.46 | 284 |
| Early C | 16.81 | 1.45 | 89.3 | 4.01 | 4.15 | 299 |
| Early B C E F I | 17.23 | 1.16 | 95.6 | 3.97 | 4.21 | 298 |

Early rows describe prototypes superseded before the B–K SplatSLAM
[pin](https://github.com/jagennath-hari/SplatSLAM/commit/48a70ce3b24bc42586e3ab778a91b0f6baacc767).
Early B suppressed nearly all covered seeds and left 35,563 Gaussians.
Reserving uniform samples brought that back to 52,218. Early C allowed
repeated support to protect very low-opacity splats. The revised rank
scales the contribution bonus by opacity. Early F tested each tile against
the ellipse individually.

The revised F kernel also ran on a frozen FR2 Pioneer SLAM map with 50,397
splats. At 16 uniformly sampled 640 × 480 poses across 2,921 frames it
reduced candidate intersections from 1,356,565 to 1,202,679. RGB, depth
and opacity matched exactly. Pose gradients agreed within a relative
tolerance of 0.0003 and absolute tolerance of 0.00003. Two alternating
timing trials on a shared A6000 showed median paired improvements of
1.7% and 4.6% for rendering plus pose backpropagation. This is a kernel
comparison on saved poses, separate from replay throughput.

## What happens after loop closure

[Local bundle adjustment](https://github.com/jagennath-hari/SplatSLAM/blob/48a70ce3b24bc42586e3ab778a91b0f6baacc767/gaussian_splatting_slam/window_adjustment.py)
already updates up to three recent poses while optimizing the map. The
first pose is fixed. [Revisit correction](../src/mapper/places.py) optimizes
keyframe poses and moves each Gaussian rigidly with its owner. Subsequent
mapping can refine the result. The baseline graph solve uses pose constraints. It does
not reserve mapping updates for newly matched views.

We rescored ten historical FR1 Room logs on the CPU. Each had 86 processed
frames at stride 16, ORB with XFeat fallback, 60 maximum tracking iterations
and revisits enabled on an A6000. Eight used FoundationGeo TensorRT and two
used PyTorch. For each logged correction we replayed all updates through that
frame twice, omitting only the last graph correction in the first replay.
Each trajectory prefix was aligned independently to the reference in SE(3).

| Processed frame index | Poses | Median ATE before → after | Median ARE before → after |
| --- | ---: | ---: | ---: |
| 57 | 58 | 13.10 → 19.56 cm | 12.13° → 7.96° |
| 74 | 75 | 19.38 → 9.26 cm | 8.87° → 5.87° |

Across 51 corrections, 23 reduced immediate ATE and 45 reduced immediate
ARE. The events are correlated. This comparison cannot show how subsequent
tracking would have evolved without a correction.

## Depth and loop experiments

For a matched comparison, enable revisit detection on both runs.

```bash
./run.sh --headless --no-ros --revisit
SPLAT_EXPERIMENTS=spatial,fused,register,confidence,overlap,deform \
  ./run.sh --headless --no-ros --revisit
```

| Stage | Switch | What changes |
| --- | --- | --- |
| L | `multiview` | Estimate one log-depth correction from accepted ORB or XFeat inliers between consecutive processed frames. Compare reprojected and triangulated depths. Require parallax and spatial support. |
| M | `spatial` | Replace the scalar in L with a regularized 4 × 3 grid and bilinear interpolation. Limit the log correction to ±0.06. |
| N | `normalized` | Supervise accumulated axial depth divided by opacity during joint mapping. Pixels below 0.5 opacity contribute only to the RGB objective. |
| O | `register` | Render two disjoint groups of Gaussians into each other's keyframes at half resolution. Optimize a shared rigid transform for up to five updates. Keep PnP unless both scores improve with sufficient coverage. |
| P | `confidence` | Compare forward and reverse PnP. Downweight rotation and translation separately using cycle errors relative to 3° and 5 cm. These are heuristic weights. |
| Q | `overlap` | After graph correction, reserve one historical view slot for matched fixed anchors for up to ten joint steps. The optimizer still adjusts at most three recent poses along with the map. |
| R | `deform` | Split a depth correction with the previous frame when it was a keyframe. Rescale its visible, depth-consistent Gaussians around the camera and update stored observations and feature points. Preserve row identity and clear stale geometry moments. |
| S | `fused` | Run N with a CUDA kernel for loss values and gradients through color, depth, opacity and exposure. |
| S | `fused-adam` | Separately enable PyTorch fused Adam for Gaussian, local camera and exposure updates. |

L and M use predicted depth only. They refine relative consistency after
tracking, so a common metric scale bias can remain. The corrected depth
feeds mapping and the next motion estimate. O–Q require `--revisit` and
use its majority drift vote before storing disagreeing edges. R also
requires `--revisit` for ownership and either L or M for the depth field.
The graph stays in SE(3). Loop registration refines its input measurements.

The selected switches appear in `report.json` under `experiments`.
`experiment_counts` records accepted depth corrections, deformed rows,
graph updates, registration candidates and accepted updates, and joint
steps with a matched anchor. Row counts include repeated adjustments.
See `trajectory.jsonl` for per-frame decisions.

## T · Joint validation across TUM sequences

**Keep the baseline as the default.** The combination improved PSNR, SSIM
and LPIPS in all six comparisons. It lowered ATE in three. Only FR2 Desk
improved both ATE and surface F1, and its region IDs changed more often.
The largest localization improvement came on Plant at stride 16. Full-frame
Desk and Plant lost more than four percentage points of surface F1 each.

We used two RTX A6000s and cached 640 × 480 RGB, FoundationGeo TensorRT
predictions, estimated fixed intrinsics and features. Each pair had identical
timestamps. ORB with XFeat fallback, up to 60 tracking iterations, exposure,
local BA, semantics and revisits were on. ROS, wheels and the viewer were
off. Only evaluation read reference poses and depth. Stride 16 selects one
frame in 16 across the whole sequence. Desk and Plant also ran at stride 1.
These are five TUM scenes across three camera groups. Counts give RGB
frames processed and scored, matched reference poses, and evaluated
depth pairs. Each pair uses the same reference coverage.

Control uses the mapper from [99c83c2](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/tree/99c83c27675277b97eb86fb21ebea0ba099eafdf).
Combined uses the second command in the depth and loop section. M and N + S select `spatial` and `fused`
individually. O–Q selects `register,confidence,overlap`. Combined + Adam
adds `fused-adam`. Plant and Room stride-16 controls are means of two
earlier runs using the same streams. All other rows are single replays.
Seed 42 does not eliminate CUDA variability. Compare magnitudes with
caution, especially near ties. Concurrent jobs and cached inputs prevent
an end-to-end throughput comparison.

ATE and ARE are final RMSE after SE(3) alignment. PSNR, SSIM and LPIPS
score all selected views of the final map, including training views. F1 is
at 10 cm. CD is Chamfer L1. ID Δ is the region ID change rate, an internal
consistency measure. Lower is better for ATE, ARE, LPIPS, CD and ID Δ.

| TUM | Stride | RGB / poses / depth | Run | ATE cm | ARE ° | PSNR dB | SSIM | LPIPS | F1 % | CD cm | ID Δ % |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fr1-desk | 1 | 613 / 613 / 206 | Control | 16.37 | 1.29 | 18.72 | 0.7300 | 0.2944 | 59.90 | 14.43 | 6.96 |
| fr1-desk | 1 | 613 / 613 / 206 | Combined | 16.66 | 1.49 | 19.00 | 0.7310 | 0.2871 | 55.43 | 15.91 | 7.29 |
| fr1-desk | 1 | 613 / 613 / 206 | M | 16.37 | 1.50 | 18.90 | 0.7353 | 0.2893 | 53.63 | 16.32 | 7.00 |
| fr1-desk | 1 | 613 / 613 / 206 | N + S | 16.53 | 1.35 | 18.84 | 0.7261 | 0.2954 | 56.00 | 15.96 | 7.83 |
| fr1-plant | 1 | 1141 / 1135 / 580 | Control | 17.83 | 2.74 | 16.38 | 0.5553 | 0.4695 | 38.19 | 19.75 | 3.87 |
| fr1-plant | 1 | 1141 / 1135 / 580 | Combined | 15.43 | 1.71 | 17.41 | 0.5754 | 0.4323 | 33.88 | 21.11 | 5.13 |
| fr1-plant | 16 | 72 / 72 / 38 | Control | 17.40 | 3.80 | 15.23 | 0.5119 | 0.5369 | 50.76 | 13.78 | 4.23 |
| fr1-plant | 16 | 72 / 72 / 38 | Combined | 12.97 | 3.38 | 16.65 | 0.5378 | 0.4920 | 48.51 | 14.76 | 5.46 |
| fr1-plant | 16 | 72 / 72 / 38 | N + S | 17.45 | 3.17 | 15.63 | 0.5201 | 0.5197 | 49.09 | 13.98 | 5.40 |
| fr1-room | 16 | 86 / 86 / 46 | Control | 28.09 | 10.08 | 16.22 | 0.5732 | 0.5476 | 33.82 | 24.12 | 3.73 |
| fr1-room | 16 | 86 / 86 / 46 | Combined | 29.02 | 8.82 | 17.15 | 0.6019 | 0.5100 | 33.13 | 24.37 | 5.46 |
| fr1-room | 16 | 86 / 86 / 46 | M | 26.82 | 7.59 | 16.11 | 0.5668 | 0.5569 | 36.49 | 22.90 | 4.61 |
| fr1-room | 16 | 86 / 86 / 46 | N + S | 25.56 | 8.31 | 16.80 | 0.5892 | 0.5301 | 34.40 | 21.12 | 4.35 |
| fr1-room | 16 | 86 / 86 / 46 | O–Q | 32.62 | 9.76 | 16.04 | 0.5666 | 0.5577 | 33.72 | 24.84 | 3.43 |
| fr1-room | 16 | 86 / 86 / 46 | Combined + Adam | 28.87 | 9.50 | 16.90 | 0.5912 | 0.5210 | 34.01 | 22.92 | 5.75 |
| fr2-desk | 16 | 186 / 142 / 80 | Control | 24.70 | 1.85 | 19.05 | 0.5914 | 0.4513 | 62.84 | 9.01 | 3.51 |
| fr2-desk | 16 | 186 / 142 / 80 | Combined | 23.65 | 1.05 | 20.05 | 0.6331 | 0.4088 | 65.87 | 8.91 | 3.71 |
| fr3-office | 16 | 162 / 161 / 153 | Control | 30.24 | 1.58 | 18.72 | 0.6793 | 0.3845 | 78.17 | 6.95 | 5.71 |
| fr3-office | 16 | 162 / 161 / 153 | Combined | 31.04 | 1.48 | 18.90 | 0.6815 | 0.3712 | 77.42 | 7.15 | 5.39 |

On full-frame Desk the grid alone and normalized loss alone both reduced
completeness. Neither required a graph update for this effect. On Room
the grid alone had the highest F1 of these runs. More repeats are needed
before choosing a gating rule based on scene or motion.

Both combined full-frame maps lost more completeness than precision at 10 cm.
On Desk, completeness fell from 58.39% to 52.12% despite an increase from
48,919 to 51,451 Gaussians. On Plant it fell from 37.59% to 32.17% with
both maps at the 60,000 Gaussian limit. Neither point count nor rendered
image quality reliably captured this loss.

On FR2 Desk the online ATE increased from 21.92 to 23.65 cm even though
the final ATE improved. The two trajectories differ because the final one
incorporates subsequent camera and graph updates. This result alone does
not demonstrate better localization during navigation.

In the combined full-frame Desk run, 534 depth corrections passed the
gates and no graph correction fired. The geometry regression there can
occur without a loop update. In full-frame Plant, the graph ran 11 times
and bidirectional rendering refined 9 of 20 candidate edges. FR2 Desk
accepted zero of three registration candidates, so its improvement cannot
be attributed to replacing PnP measurements with rendered poses.

In a separate RTX A6000 microbenchmark at 640 × 480, the normalized loss
and gradients including exposure took 600 µs in PyTorch and 197 µs with
the fused kernel. This used cached targets, 50 warm-up iterations and
the median of seven synchronized batches of 200 iterations. It excludes
rasterization, tracking, model inference and the optimizer update.

## Surface and tracking experiments

Start with the viewer change alone. Uncheck **Feature regions** to inspect
the RGB map for washed-out highlights. The second
command exercises all the new mapping and tracking options together.

```bash
SPLAT_EXPERIMENTS=viewcolor ./run.sh
SPLAT_EXPERIMENTS=viewcolor,ray,normal,uncertain,jointdepth,transmit,dual \
  ./run.sh --headless --no-ros --revisit
```

| Stage | Option | What changes |
|---|---|---|
| U | `viewcolor` | Apply the current refined exposure to the camera preview. For orbit views, apply the median log gain and bias of up to 128 recent keyframes before clipping Gaussian colors. Record the pair in `display_exposure`. |
| V | `ray` | Approximate the depth of peak Gaussian density with an inverse-depth tangent plane. Limit its denominator to 0.75–1.25 for grazing rays. Use it for tracking and mapping, with the original center-depth sort. |
| W | `normal` | Penalize depth spread along covered rays and local normal disagreement with predicted or supplied depth. Sample every fourth pixel and exclude holes and depth edges from the normal term. |
| X | `uncertain` | Downweight inconsistent RGB-D residuals using the same detached robust weighting rule in tracking and mapping. The weight has a 0.3 floor. This is a heuristic, with no learned covariance. Incompatible with `fused`. |
| Y | `landmarks` | Chain inlier matches from a keyframe through subsequent frames. Reject inconsistent tracks and constrain local camera updates with up to 256 spatially distributed reprojections per pair. Requires ORB-PnP or ORB with XFeat fallback. |
| Z | `jointdepth` | Includes Y and optimizes a bounded log-depth offset (±0.05) on each retained source ray during local bundle adjustment. A covered, consistent target links the sparse depth to the rendered map. Requires predicted depth. |
| AA | `transmit` | Divide optical thickness between clones. Split along the major axis while matching its variance and the original center transmittance. Projected footprints can still change. |
| AB | `dual` | Learn separate depth and appearance opacities with a weak consistency penalty. Use normalized map depth and a second compositing pass. Save geometric logits alongside the model in `map.pt`. The PLY uses appearance opacity. |
| AC | Automatic | The CUDA surface rasterizer accumulates ray depth and optional second moments together and differentiates both. The standard path skips those calculations. |

The tracks are local. A lost match chain drops the constraint, and sparse
depth offsets expire with the active adjustment. These updates do not replace
the metric depth model or estimate absolute scale independently.

### Pose refinement and region IDs

Try the two independent experiments on top of the Landmarks setting with

```bash
SPLAT_EXPERIMENTS=viewcolor,landmarks,transmit,pnp-guard,region-tracks ./run.sh
```

- `pnp-guard` adds a soft penalty for moving away from the ORB or XFeat
  pose during RGB-D refinement. Inliers must reproject within two pixels
  and agree with current depth to within 10% of projected depth. Each
  cell in a 4 × 3 grid contributes up to 20 votes. The initial weight
  grows linearly from zero at 80 votes to 100 at 200 votes.
  The largest of the normalized frame interval, translation and rotation
  sets the reduction below. The tracker uses the timestamps of consecutive
  observations, so the reduction also works when frames arrive irregularly.
  A zero weight still allows PnP to initialize the pose and the Gaussian
  tracker to refine it. Missing PnP estimates follow the usual fallback.
  Wheel fusion bypasses the guard.
  The trajectory records `pnp_weight` on refined visual PnP frames.
  The report counts frames with positive weight under
  `experiment_counts.guarded_frames`.
- `region-tracks` matches consolidated regions across refreshes by the
  maximum number of shared Gaussian rows. A split can pass its ID to one
  child. A merge can inherit one ID. The viewer and export share these
  identities. Group membership, unassigned rows and the feature codebook
  stay unchanged. The report compares `semantics.raw_id_change_rate` and
  `semantics.id_change_rate` on the same rows assigned at both refreshes.
  These rates measure label continuity. They do not evaluate object
  segmentation accuracy.

| Frame pair measurement | Full weight through | Half weight | Zero from |
|---|---:|---:|---:|
| Elapsed sensor time | 1/15 s | 2/15 s | 0.20 s |
| PnP translation | 5 cm | 10 cm | 15 cm |
| PnP rotation | 3° | 6° | 9° |

The weight decreases linearly between the full and zero limits. The
thresholds are heuristics. See the [adaptive guard results](reconstruction-comparison.md#adaptive-pose-guard)
for the full-rate, intermediate and dropped-frame tests.

### Display check

We rendered 32 evenly spaced estimated poses from each saved full-frame
control map on an RTX A6000. We applied both orbit color policies to the same
splats, with identical geometry and cameras. These are 640 × 480 CUDA renders
that approximate the viewer, without a browser capture. A near-white pixel
has all three channels at least 0.99.

| Map | Near-white input | Original display | Corrected display | Original PSNR | Corrected PSNR |
|---|---:|---:|---:|---:|---:|
| FR1 Desk | 2.60% | 9.48% | 0.15% | 18.95 dB | 20.69 dB |
| FR1 Plant | 7.89% | 2.75% | 3.14% | 16.43 dB | 16.39 dB |

Desk recovered visible contrast on the tabletop but retained blurred edges.
A single reference exposure can also suppress real highlights. The viewer
change leaves saved Gaussian colors and the official image metrics unchanged.

### Replay comparison

We replayed cached 640 × 480 FoundationGeo TensorRT predictions on RTX A6000
GPUs with fixed estimated intrinsics, ORB with XFeat fallback, 60 tracking
steps, local adjustment, exposure, semantic regions and revisits. No wheel
input, live viewer or ROS transport was used. Reference poses and depth were
available only during evaluation. Jobs shared the GPUs, so elapsed times
are unsuitable for comparing throughput.

Combined means the second command above. Controls reuse the earlier runs
with matching timestamps and the same frame, pose and depth-pair counts.
The Plant control and landmark-only rows average two runs each. All other
rows are single runs. Stride 16
uses one in sixteen RGB frames throughout each sequence. All selected images
were scored. We used the same Splatfacto RGB and center-depth evaluation
across methods, including the learned geometry opacity for `dual`. This
tests the saved map separately from any benefit of rendering with ray depth.

Counts are RGB frames / matched reference poses / paired reference depth
frames. ATE and ARE are RMSE. F1 uses a 10 cm tolerance. A lower ID change
rate indicates more consistent regions. The Plant rows labeled jointdepth and jointdepth,transmit
also used the display correction.

| Sequence | Stride | Counts | Options | Online ATE cm | Final ATE cm | Final ARE ° | PSNR dB | SSIM | LPIPS | F1 % | Chamfer cm | ID changes % |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fr1-desk | 1 | 613 / 613 / 206 | Control | 16.38 | 16.37 | 1.29 | 18.72 | 0.7300 | 0.2944 | 59.90 | 14.43 | 6.96 |
| fr1-desk | 1 | 613 / 613 / 206 | dual | 16.17 | 16.40 | 2.91 | 18.68 | 0.7171 | 0.2976 | 56.80 | 15.12 | 6.36 |
| fr1-desk | 1 | 613 / 613 / 206 | uncertain | 16.30 | 16.29 | 1.41 | 18.88 | 0.7386 | 0.2803 | 56.95 | 15.71 | 7.39 |
| fr1-desk | 1 | 613 / 613 / 206 | Combined | 16.12 | 16.16 | 3.62 | 18.54 | 0.7092 | 0.2983 | 56.50 | 15.59 | 5.94 |
| fr1-plant | 16 | 72 / 72 / 38 | Control | 17.57 | 17.40 | 3.80 | 15.23 | 0.5119 | 0.5369 | 50.76 | 13.78 | 4.23 |
| fr1-plant | 16 | 72 / 72 / 38 | dual | 19.64 | 16.78 | 2.74 | 15.69 | 0.5085 | 0.5316 | 52.17 | 13.27 | 4.01 |
| fr1-plant | 16 | 72 / 72 / 38 | jointdepth | 18.34 | 16.13 | 3.14 | 15.74 | 0.5232 | 0.5230 | 52.15 | 13.13 | 4.43 |
| fr1-plant | 16 | 72 / 72 / 38 | jointdepth,transmit | 17.82 | 18.23 | 3.85 | 15.49 | 0.5183 | 0.5297 | 56.05 | 12.33 | 5.26 |
| fr1-plant | 16 | 72 / 72 / 38 | landmarks | 17.65 | 17.31 | 4.17 | 15.38 | 0.5168 | 0.5328 | 53.36 | 13.05 | 5.45 |
| fr1-plant | 16 | 72 / 72 / 38 | normal | 18.06 | 17.64 | 3.46 | 15.16 | 0.5099 | 0.5328 | 49.30 | 14.61 | 4.77 |
| fr1-plant | 16 | 72 / 72 / 38 | ray | 18.51 | 16.18 | 3.31 | 15.76 | 0.5237 | 0.5205 | 49.38 | 14.25 | 5.21 |
| fr1-plant | 16 | 72 / 72 / 38 | ray,normal | 16.88 | 15.46 | 3.56 | 15.89 | 0.5274 | 0.5159 | 48.61 | 14.43 | 6.32 |
| fr1-plant | 16 | 72 / 72 / 38 | transmit | 17.50 | 17.26 | 3.27 | 15.63 | 0.5199 | 0.5349 | 54.21 | 12.68 | 5.84 |
| fr1-plant | 16 | 72 / 72 / 38 | uncertain | 16.94 | 16.38 | 3.77 | 15.57 | 0.5262 | 0.5049 | 49.80 | 14.17 | 6.79 |
| fr1-plant | 16 | 72 / 72 / 38 | Combined | 17.09 | 15.49 | 3.02 | 15.73 | 0.5250 | 0.5217 | 50.83 | 13.82 | 4.98 |
| fr2-desk | 16 | 186 / 142 / 80 | Control | 21.92 | 24.70 | 1.85 | 19.05 | 0.5914 | 0.4513 | 62.84 | 9.01 | 3.51 |
| fr2-desk | 16 | 186 / 142 / 80 | Combined | 24.68 | 26.18 | 1.64 | 19.65 | 0.6139 | 0.4276 | 57.86 | 9.79 | 3.20 |
| fr3-office | 16 | 162 / 161 / 153 | Control | 27.33 | 30.24 | 1.58 | 18.72 | 0.6793 | 0.3845 | 78.17 | 6.95 | 5.71 |
| fr3-office | 16 | 162 / 161 / 153 | Combined | 29.89 | 32.60 | 1.46 | 18.03 | 0.6796 | 0.3921 | 70.42 | 8.31 | 6.04 |

The combined run improved both online and final Plant ATE, with essentially
unchanged F1 and more region ID changes. On FR2 Desk, PSNR improved while
both trajectory errors increased. On Office, the combined run lost 7.75
percentage points of F1. On full-frame Desk, separate opacities alone raised
final rotation error from 1.29° to 2.91°. We keep the controls as defaults.

The two landmark-only Plant runs reached 53.47% and 53.25% F1, compared
with 52.24% and 49.29% for the controls. Final ATE for the landmark runs
ranged from 17.03 to 17.59 cm, spanning both controls. The small difference
in mean ATE is inconclusive. The ID change rate increased in both runs.

### Depth spread and coverage

A pixel can look translucent if splats at different depths contribute to its
color. For each of 32 evenly spaced estimated views, we measured the share
of pixels with appearance opacity above 0.95. Within those pixels we measured
the fraction with more than 10 cm of weighted depth standard deviation.
We used Gaussian center depths and front-to-back appearance contributions
normalized by accumulated opacity. We averaged fractions over views. This
diagnostic includes real occlusion boundaries, so it cannot by itself
identify a reconstruction error.

On Plant, ray depth with normal regularization reduced this fraction from
50.11% to 40.11% while high-opacity coverage went from 96.32% to 95.91%.
With all options, the fraction fell to 37.33% but coverage fell to 80.86%.
On full-frame Desk the combined run reduced spread from 13.28% to 12.57%
while coverage fell from 98.40% to 90.32%. In Office the combined run increased the fraction from 37.02% to 50.38%.
A lower spread can hide lost coverage. Check surface F1 and tracking
alongside this diagnostic.

### CUDA compositing cost

We timed the forward pass on an RTX A6000 at 640 × 480, using camera 306
of the full FR1 Desk control map with 48,919 Gaussians and 169,072
tile intersections. Projection, binning, slope preparation, gradients and
optimization were excluded. Each method ran 30 warm-ups followed by nine
batches of 150 calls in rotating order, timed with CUDA events.

| Compositing work | Median µs per call |
|---|---:|
| Standard RGB and center depth | 121.0 |
| Separate RGB-D and squared center-depth passes | 252.2 |
| Fused RGB-D and squared depth with zero slopes | 139.1 |
| Fused ray-dependent RGB-D and squared depth | 137.8 |

At zero slopes the fused output matched the two-pass calculation within
absolute and relative tolerances of 0.00002. Fusion saved 45% of the
two-pass time for that calculation. The standard pass alone remains faster.
