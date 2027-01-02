# Camera and dataset inputs

## Datasets

`./run.sh` defaults to FR1 Desk. Use `./run.sh --sequence fr2-desk` to
replay all 2,965 RGB frames of FR2 Desk. The standalone
`./scripts/start-splatslam.sh` defaults to FR3 Office and also accepts
`--data DIR` to change the download directory from `data/`.

| Name | Folder | RGB frames |
| --- | --- | ---: |
| `fr1-360` | `rgbd_dataset_freiburg1_360` | 756 |
| `fr1-desk` | `rgbd_dataset_freiburg1_desk` | 613 |
| `fr1-desk2` | `rgbd_dataset_freiburg1_desk2` | 640 |
| `fr1-plant` | `rgbd_dataset_freiburg1_plant` | 1,141 |
| `fr1-room` | `rgbd_dataset_freiburg1_room` | 1,362 |
| `fr1-teddy` | `rgbd_dataset_freiburg1_teddy` | 1,419 |
| `fr2-coke` | `rgbd_dataset_freiburg2_coke` | 2,521 |
| `fr2-desk` | `rgbd_dataset_freiburg2_desk` | 2,965 |
| `fr2-flowerbouquet` | `rgbd_dataset_freiburg2_flowerbouquet` | 2,972 |
| `fr2-pioneer-360` | `rgbd_dataset_freiburg2_pioneer_360` | 1,225 |
| `fr2-pioneer-slam` | `rgbd_dataset_freiburg2_pioneer_slam` | 2,921 |
| `fr2-pioneer-slam2` | `rgbd_dataset_freiburg2_pioneer_slam2` | 2,113 |
| `fr2-pioneer-slam3` | `rgbd_dataset_freiburg2_pioneer_slam3` | 2,544 |
| `fr2-xyz` | `rgbd_dataset_freiburg2_xyz` | 3,669 |
| `fr3-large-cabinet` | `rgbd_dataset_freiburg3_large_cabinet` | 1,011 |
| `fr3-office` | `rgbd_dataset_freiburg3_long_office_household` | 2,585 |
| `fr3-teddy` | `rgbd_dataset_freiburg3_teddy` | 2,409 |
| `fr3-walking-xyz` | `rgbd_dataset_freiburg3_walking_xyz` | 859 |

For a custom sequence use `--sequence-dir DIR` with 640 × 480 images in
`DIR/rgb/` and a `DIR/rgb.txt` containing increasing timestamps in seconds
and relative image paths. Blank lines and comments beginning with # are allowed.

```text
0.000000 rgb/000000.png
0.033333 rgb/000001.png
```

Only the RGB folder and index are mounted read-only into the predictor, except
with `--calibrate-depth`, which also reads sensor depth.
The mapper receives the resulting stream over stdin. A local RGB-only copy
works even if the TUM archive also contains reference depth and poses.

## Supplied calibration

By default FoundationGeo estimates the camera of a replay. If you know the
calibration, pass it in pixels with `--intrinsics FX,FY,CX,CY`:

```bash
./run.sh --headless --no-ros --sequence fr1-desk --intrinsics 517.3,516.5,318.6,255.3
./scripts/start-splatslam.sh --profile splatslam-rgbd --sequence-dir DIR \
  --intrinsics 517.3,516.5,318.6,255.3
```

FoundationGeo uses the horizontal field of view. The tracker and mapper retain all four supplied values, as they do with
`--camera-info-topic` on a live camera. Distortion is not corrected, so use
rectified images when you have them. The TUM Freiburg 1 and 2 images are unrectified.

## Depth scale

**Check transfer before reuse.** The Freiburg 1 example below does not
generalize to every scene. [Alessandro’s measurements](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/pull/16)
range from 0.98 to 1.23 on Freiburg 2 with the same camera. Save the
calibration for the operating conditions in which you measured it.

See the [FoundationGeo calibration experiment](depth-scale-lab.md) for saved
profiles, the TensorRT encoder, wheel odometry and independent A6000 runs.

A depth model can be consistent and still be too short or too long. FoundationGeo
reads about 20% short on the Freiburg 1 camera, and one factor fixes most of it. How
far that factor carries depends on the scene. Median of sensor over predicted depth,
on frames spread along each sequence:

| Camera | Factor by sequence |
|---|---|
| Freiburg 1 | 360 1.21, room 1.23, desk 1.24, desk2 1.26, plant 1.27 |
| Freiburg 2 | flowerbouquet 0.98, coke 1.09, desk 1.23 |
| Freiburg 3 | walking_xyz 1.12, large_cabinet 1.16, teddy 1.26, a flat poster up close 2.33 |

So measure it in the place where the camera will run, and again when the scene
changes. Record a few seconds with a depth sensor next to the RGB camera, in the TUM
layout with `depth/` and `depth.txt` (16-bit PNG, 5,000 units per metre, registered
to RGB), then:

```bash
./scripts/start-splatslam.sh --calibrate-depth --sequence fr1-desk --stride 16 \
  --depth-backend foundationgeo --intrinsics 517.3,516.5,318.6,255.3
```

It prints the factor from the first ten selected images, with its range, and
never reads the reference trajectory. Reuse a verified factor under the same conditions for
that camera, with the same backend and `--intrinsics`:

```bash
./run.sh --depth-backend foundationgeo --intrinsics 517.3,516.5,318.6,255.3 \
  --depth-scale 1.261
```

`--depth-scale` multiplies the predicted depth before tracking and mapping. It
works with any depth backend and with a live RGB camera. With `--depth-topic` the
same option keeps its old meaning, metres per raw sensor unit.

ATE in cm on a T4 with FoundationGeo PyTorch, supplied intrinsics and calibrated
scale. Results show the mean and range across three seeds with `orb-xfeat`
and up to 60 tracking steps, except where indicated.

| Sequence | Stride | FoundationGeo |
|---|---:|---:|
| fr1-desk2 | 8 | 6.7 (6.1 to 7.1) |
| fr1-desk2† | 16 | 9.8 (6.6 to 12.8) |
| fr1-room | 8 | 17.0 (11.0 to 25.3) |
| fr1-room | 16 | 37.9 (24.7 to 46.5) |
| fr1-360 | 8 | 17.5 (16.4 to 19.0) |
| fr1-desk* | 16 | 2.8 (2.5 to 3.0) |
| fr2-desk* | 16 | 7.4 (7.0 to 7.8) |
| fr3-office* | 8 | 6.6 (6.5 to 6.9) |

\* The factor was measured on the same sequence: 1.261, 1.199 and 1.088. The
other five rows reuse the FR1 Desk factor.

† Twelve runs for this sequence and stride. The first three gave
7.7 to 9.1, so three seeds understate the spread here.

Every frame, same settings:

| Sequence | Measure | FoundationGeo |
|---|---|---:|
| fr1-desk2 | ATE (cm) | 5.9 (5.5 to 6.4) |
| fr1-desk2 | ARE (°) | 4.0 (3.8 to 4.1) |
| fr1-desk* | ATE (cm) | 1.7 (1.6 to 1.7) |
| fr1-desk* | ARE (°) | 2.2 (2.2 to 2.3) |
| fr1-desk* | PSNR (dB) | 19.0 (19.0 to 19.1) |
| fr1-desk* | Surface F1 at 10 cm (%) | 76 (73 to 79) |

FR1 Desk2 was held out from calibration. The sensor used for calibration
can itself have scale error, so evaluate transfer on the target scene.

## Wheel odometry

[Watch the four Pioneer drives](gallery.md#pioneer) or compare
[tracking and map quality with and without wheels](full-frame.md#pioneer-with-and-without-wheel-odometry).
The paired runs use estimated intrinsics and no depth scale correction.

For a replay with a level, forward-facing camera, pass a synchronized file of
wheel poses. The RGB-only demo still works without this file. For example, with
the TUM Pioneer 360 ROS bag in the current directory, run

```bash
python3 -m pip install rosbags
python3 scripts/bag_wheels.py rgbd_dataset_freiburg2_pioneer_360.bag wheels.txt
./run.sh --sequence fr2-pioneer-360 --wheels wheels.txt --wheel-offset 0.1,-0.04
```

The converter reads `nav_msgs/Odometry` on `/pose`. Each row of `wheels.txt`
contains timestamp (seconds), x and y (metres), and yaw (radians).
`--wheel-offset` gives the camera position forward and left of the wheel
base, in metres. Use the offset for your robot. The default is zero.

With `--wheels`, the default `graph` mode solves for the current camera pose
relative to the previous one. It weights wheel translation in the ground plane
and visual rotation more strongly. The visual weight depends on PnP inliers.
A scalar Kalman filter estimates the log scale of visual translation from
past steps. The resulting pose initializes Gaussian RGB-D refinement.
With `--revisit`, keyframe graph corrections reuse separate wheel and visual
measurements in place of the corresponding fused steps.

For comparison, `--wheel-fusion scale` uses the original distance prior and
`--wheel-fusion filter` blends translations while keeping the visual rotation.
These settings affect the pose estimate only. To correct the depth as well, add
[`--wheel-depth`](#depth-scale-from-the-wheels).
All modes fall back to visual tracking across wheel sample gaps over 250 ms.
They can use wheel motion alone when matches fail. Sustained slip, clock
offsets and a tilted camera can still bias the result.

The report records the mode, offset and per-step motion source counts.
`points` means visual matches and wheels contributed, `wheels` means wheel
initialization without an accepted visual edge,
`visual` means only visual motion was used, and `unavailable` means there was no
usable wheel interval. The initial frame has no motion estimate.

### Joint pose and depth scale (experimental)

To try the GTSAM solver, use the wheel file extracted from the **same** drive.
For example, with the Pioneer 360 file above, run

```bash
./run.sh --sequence fr2-pioneer-360 --wheels wheels.txt \
  --wheel-offset 0.1,-0.04 --wheel-fusion joint
```

The mapper keeps up to ten camera views spaced by motion. Wheel measurements
constrain relative pose. XFeat and LighterGlue match the incoming frame to an
earlier view, preferring 25 cm of displacement and requiring at least 15 cm.
Reverse PnP uses the incoming raw depth. Its translation is multiplied by the
incoming frame's estimated scale inside a robust pose factor. GTSAM jointly
refines camera poses and log depth scales with Levenberg–Marquardt. The solver
also compares the raw depths of matched surfaces after transforming them into
the earlier camera frame. The median log depth ratio constrains relative scale
when at least 30 valid inliers agree. Adjacent scales have a smoothness prior.
The oldest pose anchors the window.

The solved pose initializes Gaussian raster tracking. The corrected depth feeds
tracking, mapping and the next frame's PnP. Without an accepted visual edge,
the solver keeps the last scale and uses wheel motion when available. Wheel
gaps reset the pose window. With continuous odometry, a long RGB gap can
still carry valid wheel displacement. The graph is local and causal. It does not move
previously mapped Gaussians when an older pose changes inside the window.

Joint mode implies `--wheel-depth` and bypasses both scale filters. It requires
the RGB-D profile with predicted depth and ORB + XFeat. Adding `--revisit`
enables the [incremental graph](#incremental-gaussian-keyframe-graph).
The separate depth refinement experiments remain incompatible. Check
`wheel_fusion` in `report.json` and `wheel_depth_scale`
and `joint_inliers` in `trajectory.jsonl`. To compare against the existing filters,
replace `--wheel-fusion joint` with `--wheel-fusion graph --wheel-depth`.

#### Incremental Gaussian keyframe graph

See the [full-frame comparison](splat-graph.md) for localization and reconstruction results.

Use `--splat-graph` to add a persistent GTSAM iSAM2 graph to RGB-D tracking.
It includes revisit detection. With wheels it requires joint fusion.
For RGB alone, `--revisit` by itself retains the existing batch solver.

```bash
./run.sh --sequence fr1-desk --splat-graph

./run.sh --sequence fr2-pioneer-360 --wheels wheels.txt \
  --wheel-offset 0.1,-0.04 --wheel-fusion joint --splat-graph \
  --wheel-tilt auto --accelerometer data/rgbd_dataset_freiburg2_pioneer_360/accelerometer.txt
```

The [GTSAM rendering factor example](https://gtsam.org/2026/08/04/gaussian-splatting-slam.html)
inspired this experiment. Our graph uses SplatSLAM and keeps only camera poses
in iSAM2. The local window continues to solve for depth scale, poses and
optional gravity, bias and camera tilt.

1. Before a keyframe adds Gaussians, render the existing map at the tracked
   pose. Sample every eighth pixel along both axes, avoiding weak coverage
   and depth edges. PyTorch CUDA computes robust RGB-D warp Jacobians and
   reduces them to a 7 × 7 block. This local approximation freezes visibility
   and appearance. The graph keeps observable directions and limits confidence
   because the tracker sees the same pixels.
2. Anchor that observation to the previous keyframe. Add separate wheel
   and bidirectionally checked PnP measurements when available. If neither
   is reliable, a weak tracking edge keeps the trajectory connected.
   Relative pose noise depends on motion and match quality. The loop gate
   uses endpoint marginal covariances and ignores cross-correlation.
   These uncertainties are heuristic.
3. Trial new factors before accepting a correction. Move each Gaussian
   with its parent keyframe and transport optimizer moments, camera history
   and the local gravity reference. With corrected cameras fixed, try one
   map refinement step, or two for a loop. Keep only steps that reduce the
   sampled RGB-D loss. This local test cannot guarantee better global accuracy.

`report.json` includes `graph_counts` for keyframes, accepted rendering
measurements, factors, loops, corrections and accepted refinement steps.
The keyframe entries in `trajectory.jsonl` record the marginal pose
standard deviations in rotation then translation order, factor support,
rejections and corrections. Evaluation replays the recorded updates to
produce the final trajectory. The online poses remain as originally tracked.

#### Validate graph corrections against the map

The optional `validate-graph` experiment checks proposed corrections before
committing them to iSAM2, the cameras or the live Gaussian map. To reproduce
the experiment with the usual tracking and semantic settings, run

```bash
SPLAT_EXPERIMENTS=viewcolor,landmarks,transmit,pnp-guard,region-tracks,validate-graph \
  ./run.sh --sequence fr1-desk --splat-graph
```

Use the same environment with the Pioneer command above for wheel fusion.
The graph first applies its usual bounds on camera displacement and rotation.
For each remaining nontrivial correction, it renders the two latest keyframes
and each distinct loop anchor twice. The second render uses a copy of the
Gaussian centers and orientations and the proposed camera poses.

Both renders use the same pixels with original opacity of at least 0.8 and
valid input depth beyond the near plane. Each view needs at least 5% support.
The check adds exposure-corrected mean absolute RGB error divided by 0.08
and absolute opacity-normalized depth error divided by `0.02 + 0.04 × depth`
in metres. Each term is capped at 3. A previously supported pixel dropping
below 0.5 opacity receives the maximum combined error of 6.

The trial can increase mean error by at most 1% plus 0.005 and any individual
view's error by at most 5% plus 0.005. These are experimental tolerances.
If a loop proposal fails, the solver retries the same update without the
new loops. If the sensor update also fails, it keeps a weak edge from local
tracking. No rejected trial updates optimizer moments or live cameras.

Inspect `isam_validation` on keyframes in `trajectory.jsonl` for decisions,
loop counts and scores. `report.json` includes `graph_checks` and
`graph_vetoes` under `experiment_counts`. A retry counts as another check.
The score uses mapping inputs only. It measures local consistency and can
reject a useful correction if the current map has already adapted to drift.

#### Validate only loop closures

Use `validate-loops` in place of `validate-graph` to compare the graph with
and without the new loop constraints. The two methods are mutually exclusive.
Ordinary motion updates keep the original graph's acceptance rules.

For each proposed loop, take the Gaussians owned by each endpoint and up to
five neighboring keyframes on either side. Split at the temporal midpoint
so no Gaussian appears on both sides. Render each neighborhood from the
opposite endpoint under both solutions. Require at least 100 Gaussians per
side and at least 10% coverage in each proposed view. Missing pixels receive
the maximum cost. Reject the new loops together if mean cost rises by more
than 0.001 or any view worsens by more than 0.01 on a 0 to 0.5 scale.
These thresholds are experimental. A veto restores the sensor-only trial
and checks its existing displacement limits.

This test draws on [LoopSplat's bidirectional registration](https://github.com/GradientSpaces/LoopSplat/blob/main/src/gsr/solver.py).
It reuses SplatSLAM's renderer and compares relative poses from iSAM2.
Each local neighborhood stays rigid during scoring. The live map still
moves with individual keyframes after acceptance. The report counts one
check per proposed batch, which can contain several loop edges.

#### Validate loops with held-out XFeat matches

For a check that adds no renders or network passes, select `validate-xfeat`
as the only validation method. For example, with RGB alone on GPU 1, run

```bash
SPLAT_EXPERIMENTS=viewcolor,landmarks,transmit,pnp-guard,region-tracks,validate-xfeat \
  ./run.sh --gpu 1 --headless --sequence fr1-desk --splat-graph
```

For each revisit, reserve up to one fifth of XFeat and LighterGlue matches
with valid depth in both images. The sample must have 12–128 matches across
at least three cells of a 4 × 3 grid in the current image. Leave at least
100 depth-valid candidates for each PnP solve. Both directions exclude the
reserved matches. Adjacent keyframe odometry keeps its full match set.

Project each reserved 3D point into the other image using the destination
intrinsics. Compare the median pixel error in each direction for the sensor
solution and the solution with new loops. Projections behind the camera count
as infinite errors. Reject the batch on missing support, a nonfinite
directional median, a mean increase over 0.25 pixels, or a rise
over 1 pixel in any direction. The tracker keeps the sensor-only solution
subject to the usual motion bounds. A single poor edge can reject a batch.

The `before` and `after` scores in `isam_validation` are in pixels.
`matches` counts reserved pairs once, even though each pair is projected
both ways. These matches share the feature detector and predicted depths
with tracking. They test geometry on points withheld from PnP and cannot
independently verify absolute scale.

#### Check depth and wheel motion alongside XFeat

Use `validate-fusion` as the only validation mode. After preparing the
[Pioneer wheel file](#wheel-odometry), run

```bash
SPLAT_EXPERIMENTS=viewcolor,landmarks,transmit,pnp-guard,region-tracks,validate-fusion \
  ./run.sh --gpu 1 --headless --sequence fr2-pioneer-360 --splat-graph \
  --wheels wheels.txt --wheel-offset 0.1,-0.04 --wheel-fusion joint \
  --wheel-tilt auto --accelerometer data/rgbd_dataset_freiburg2_pioneer_360/accelerometer.txt
```

The graph compares each loop proposal with the same update using only the
existing motion and rendering factors. A veto discards the new loop factors
and keeps the motion update subject to the normal safety bounds.
`isam_validation` logs the first veto and all three individual checks.

- **XFeat** uses the held-out test above. A drop of more than half in
  reprojection error counts as strong visual evidence.
- **Depth** stores an 80 × 60 grid per 640 × 480 keyframe, about 19 KiB.
  It projects both ways independently of feature matches and compares depth
  on common pixels. It requires at least 64 samples across three grid cells
  per direction and retains at least 60% of the previous projection count.
  Relative errors are clipped at 15%. A baseline mean over 7.5% is marked
  uncertain and cannot veto. Otherwise, increases over 0.2 percentage points
  on average or 1 point in any direction veto the loop. Strong visual evidence
  relaxes both limits to 2 points.
- **Wheels** compare horizontal displacement and yaw over contiguous
  approaches of up to 1 m or 60° of accumulated motion. A gap stops
  accumulation. Missing odometry abstains. Scores are normalized by
  travel-dependent tolerances. An increase over one tolerance vetoes the
  loop, or two if strong visual evidence coincides with lower depth error.

The checks reuse the estimated depths and raw wheel steps available to
the graph. They can share its biases. See the [stress tests](splat-graph.md#combined-loop-validation)
before enabling this experimental mode.

#### Optional gravity alignment

After downloading Pioneer 360 and extracting its wheel file as above, run

```bash
./run.sh --sequence fr2-pioneer-360 --wheels wheels.txt \
  --wheel-offset 0.1,-0.04 --wheel-fusion joint \
  --accelerometer data/rgbd_dataset_freiburg2_pioneer_360/accelerometer.txt
```

Use the same drive for RGB, wheels and acceleration. The TUM file contains
`timestamp_s ax ay az` in seconds and m/s². The loader converts the apparent
down direction to camera axes as `[ax, ay, -az]`. It samples only the preceding
150 ms, rejects gaps and shocks, and reduces the weight of noisy measurements.
When 400 ms of continuous wheel history is available, changes in camera velocity
further reduce the weight. Above 1 m/s² the graph omits the current reading.

With at least two eligible views, GTSAM fits roll, pitch and a shared three-axis
bias alongside the wheel, visual and scale factors. It compares measured
acceleration with the predicted down vector plus bias using a Huber loss.
Gravity provides no direct yaw, translation or depth-scale measurement.
With a level camera assumed, mounting tilt can appear as sensor bias.
Treat the fitted offset as local to the window. This mode
does not integrate acceleration to recover velocity or position.

Check `accelerometer` in `report.json` for activation. In `trajectory.jsonl`,
`gravity_used` and `gravity_sigma` describe the current observation,
`gravity_factors` counts observations in the solve including older views, and
`accelerometer_bias` holds the latest fitted offset in m/s². With the flag
omitted, the graph uses only vision and wheels.

#### Calibrate the camera mount during turns

For a forward-facing camera rigidly mounted on a planar base, add
`--wheel-tilt auto` to joint mode. The accelerometer is optional. For example,
with the Pioneer SLAM files already extracted, run

```bash
drive=data/rgbd_dataset_freiburg2_pioneer_slam
./run.sh --sequence fr2-pioneer-slam --wheels "$drive/wheels.txt" \
  --wheel-offset 0.1,-0.04 --wheel-fusion joint --wheel-tilt auto \
  --accelerometer "$drive/accelerometer.txt"
```

When the robot turns, the camera sees the same rotation axis in its own
coordinates. The mapper tracks image corners in both directions and checks
that PnP rotations from the two predicted depths agree with each other and
with the signed wheel turn. A turn in place can calibrate the mount even
when there is too little translation to estimate depth scale.

The mapper starts level and requires at least five consistent turn observations.
It keeps up to 96 axes and uses their robust center and spread to constrain
one shared pitch and roll estimate in the GTSAM window. The wheel factors
transform both rotation and translation into camera coordinates. Gravity
factors use the same mount to predict the down direction in the first camera
frame. The turn axis cannot determine mounting yaw or camera position.
Keep the camera facing forward and measure the offset in the base frame.

In `trajectory.jsonl`, check `wheel_tilt_active`, the retained observation count
`wheel_tilt_samples`, and the camera-frame unit vector `wheel_down`. Straight
motion alone leaves calibration inactive. A wheel gap breaks the image pair
and resets the pose window while preserving the mount calibration. The
solver does not retroactively realign the map built before calibration.

#### Full-frame Pioneer comparison

The joint solver reduced final SE(3)-aligned ATE on all four drives. Surface F1
at 10 cm improved on three drives. PSNR fell on all four, so joint mode remains
experimental. Each drive contributes equally to the mean.

| Pioneer | Frames | ATE cm, main → joint | F1 %, main → joint | PSNR dB, main → joint |
| --- | ---: | ---: | ---: | ---: |
| 360 | 1,225 | 21.06 → 18.37 | 43.69 → 43.96 | 18.90 → 17.63 |
| SLAM | 2,921 | 61.89 → 35.97 | 49.47 → 57.40 | 16.97 → 16.36 |
| SLAM2 | 2,113 | 72.33 → 50.72 | 35.30 → 34.13 | 18.27 → 17.22 |
| SLAM3 | 2,544 | 67.01 → 33.11 | 45.47 → 47.95 | 16.06 → 14.77 |
| Mean | | 55.57 → 34.54 | 43.48 → 45.86 | 17.55 → 16.50 |

Mean rotation error fell from 11.86° to 8.39°. Mean translation RPE fell from
1.40 to 1.17 cm over one frame and from 5.15 to 4.63 cm over 30 frames.
Across 5,667 depth views, drive-averaged input depth MAE fell from 54.05 to
47.04 cm. Scale changes exceeding a factor of 1.25 in either direction rose
from 19 to 227 across all frames. Mean Chamfer distance rose from 20.41 to
20.50 cm, semantic ID changes from 3.40% to 3.66% and LPIPS from 0.647 to
0.672. SSIM fell from 0.660 to 0.638.

The first joint solver (`b905374`) reached 116.22 cm ATE on SLAM2. Two RGB
gaps of 3.29 and 3.37 seconds had continuous wheel data. The revision tested
above (`5da1c8e`) retained wheel travel through those gaps and added the
matched-surface scale constraint. The test does not isolate their effects.

The baseline reuses earlier runs of `de93d59` with the same source tree as
`main` at `e5097dd`. Each configuration processed all 8,803 frames once
on two shared RTX A6000 GPUs, with the same GPU per drive. Both used identical
cached FoundationGeo TensorRT predictions, inferred fixed intrinsics, seed 42,
ORB with XFeat fallback, up to 60 tracking steps, local BA, exposure and
semantics. Neither used manual scale calibration, loop closure or acceleration.
Reference poses and sensor depths were reserved for scoring. One run per
configuration cannot establish whether small differences exceed GPU variability.

To try the same mapper settings with fresh inference and the 360 wheel file,
run

```bash
SPLAT_EXPERIMENTS=viewcolor,landmarks,transmit,pnp-guard,region-tracks \
  ./run.sh --headless --sequence fr2-pioneer-360 --wheels wheels.txt \
  --wheel-offset 0.1,-0.04 --wheel-fusion joint
```

#### Gravity comparison

Adding `--accelerometer` did not consistently reduce tilt error. The table
compares the earlier joint runs (`5da1c8e`) with gravity enabled (`b06cbc8`),
using the same cached inputs, settings and GPU per drive as above. Tilt RMSE
measures the angle between the estimated and reference vertical directions
in camera coordinates after the same SE(3) alignment used for ATE.

| Pioneer | ATE cm, off → on | Tilt RMSE °, off → on | Surface F1 %, off → on |
| --- | ---: | ---: | ---: |
| 360 | 18.37 → 18.68 | 5.08 → 5.25 | 43.96 → 47.19 |
| SLAM | 35.97 → 36.14 | 4.64 → 4.83 | 57.40 → 54.57 |
| SLAM2 | 50.72 → 49.49 | 5.87 → 5.93 | 34.13 → 34.64 |
| SLAM3 | 33.11 → 32.20 | 5.08 → 4.91 | 47.95 → 44.89 |
| Mean | 34.54 → 34.13 | 5.17 → 5.23 | 45.86 → 45.32 |

The graph used a current gravity measurement on 7,461 of 8,803 frames.
Including older views, 8,615 solves contained gravity factors. All frames
were mapped. SLAM3 frame 249 used wheels and gravity without raster refinement.
Mean Chamfer distance fell from 20.50 to 19.37 cm and PSNR rose from 16.50 to
16.52 dB. Large scale changes fell from 227 to 226. With one run per drive
and mixed results, leave gravity off unless evaluating it for your camera.

#### Camera mount comparison

On the same four drives, adding `--wheel-tilt auto` to the gravity run reduced
tilt error on every drive. **Horizontal position and heading error increased
on all four.** Keep the level model as the default.

| Pioneer | ATE cm, off → auto | Tilt RMSE °, off → auto | Surface F1 %, off → auto |
| --- | ---: | ---: | ---: |
| 360 | 18.68 → 20.29 | 5.25 → 1.23 | 47.19 → 45.85 |
| SLAM | 36.14 → 41.09 | 4.83 → 1.50 | 54.57 → 68.66 |
| SLAM2 | 49.49 → 52.34 | 5.93 → 1.76 | 34.64 → 47.72 |
| SLAM3 | 32.20 → 37.62 | 4.91 → 1.84 | 44.89 → 63.86 |
| Mean | 34.13 → 37.83 | 5.23 → 1.58 | 45.32 → 56.52 |

Mean rotation error fell from 8.48° to 7.51° and 30-frame translation
RPE fell from 4.68 to 3.94 cm. After trajectory alignment, horizontal ATE
rose from 33.97 to 37.77 cm and heading RMSE from 6.67° to 7.32°. Vertical
ATE fell from 2.83 to 2.10 cm. Heading uses the azimuth of the optical axis
projected onto the horizontal plane. Mean Chamfer distance fell from 19.37 to
15.98 cm, PSNR rose from 16.52 to 16.71 dB and large scale changes increased
from 226 to 256.

The new runs used `f1199d9` and the same full-frame settings as the earlier
gravity runs at `b06cbc8`. Both mapped all 8,803 frames, with one raster
fallback on SLAM3 each. Calibration activated at frames 89, 88, 148 and 76
(zero-based, in table order). The final estimated inclinations ranged from
6.33° to 7.17°. A subsequent CPU replay of all calibration inputs with the
stricter agreement check in `754ff5a` reproduced every activation and prior
angle. The GPU measurements are from the earlier revision. These single
runs do not measure run-to-run variability.

### Pioneer SLAM reconstruction baseline

Download the [Pioneer SLAM bag](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_pioneer_slam.bag)
to extract the wheel poses. The launcher downloads the matching RGB sequence.

```bash
python3 scripts/bag_wheels.py rgbd_dataset_freiburg2_pioneer_slam.bag pioneer-slam-wheels.txt
./run.sh --sequence fr2-pioneer-slam --wheels pioneer-slam-wheels.txt \
  --wheel-offset 0.1,-0.04 --intrinsics 520.9,521.0,325.1,249.7 --depth-scale 1.199
```

One run at [`6733e1f`](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/commit/6733e1f7e15438b6af0b17c6037c80af4953eb90)
on an NVIDIA RTX A6000 processed all 2,921 frames at stride 1. It used FoundationGeo
TensorRT, graph fusion, ORB-XFeat with up to 60 tracking steps, local bundle
adjustment, semantic regions, ROS 2 and the viewer. Loop closure was off.

| Measurement | Baseline |
| --- | --- |
| Surface precision / completeness / F1 at 10 cm | 39.48% / 59.58% / 47.49% |
| Chamfer L1 | 19.90 cm |
| Mean PSNR / SSIM / LPIPS | 17.16 dB / 0.6332 / 0.6948 |
| Final ATE RMSE after rigid alignment | 25.30 cm |
| Mapping throughput / sampled peak device memory | 5.15 FPS / 2,312 MiB |

[Offline evaluation](splatslam-evaluation.md) scored 2,921 images, 1,968
depth pairs and 2,877 matched poses. Compare both directions of the surface
error on the same frames. Removing poorly placed Gaussians can improve
precision while leaving more of the reference surface uncovered.

### Graph comparison

One paired run per drive on RTX A6000 with the same cached FoundationGeo
TensorRT predictions, semantics, ORB-XFeat, local bundle adjustment and up to
60 tracking steps. Both used `--stride 8 --intrinsics 520.9,521.0,325.1,249.7
--depth-scale 1.199` and the offset above. Loop closure was off. FPS measures
the mapper consuming the cached stream. The baseline is the original code in
[PR #17](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/pull/17) on the
same SplatSLAM revision (`0eee15b`). Reference poses and depth were used only
for offline scoring.

| Drive and method | Frames | Final ATE (cm) | ARE (°) | PSNR (dB) | SSIM | LPIPS | F1 at 10 cm | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 360, original | 154 | 22.27 | 4.45 | 19.82 | 0.711 | 0.558 | 74.2% | 3.88 |
| 360, graph | 154 | 9.08 | 3.93 | 20.60 | 0.725 | 0.529 | 67.5% | 3.79 |
| SLAM3, original | 318 | 17.30 | 3.43 | 16.21 | 0.596 | 0.666 | 64.1% | 4.20 |
| SLAM3, graph | 318 | 6.39 | 2.94 | 16.78 | 0.622 | 0.644 | 68.8% | 4.07 |

The trajectory evaluation matched 154 and 311 poses respectively, with rigid
SE(3) alignment. Geometry used 105 and 204 depth pairs. A second 360 pair
gave 22.82 and 9.29 cm ATE. The graph reduced ATE on both drives, but surface
F1 dropped on 360. These runs do not establish performance at full frame rate.

### Original distance prior

ATE in cm on a T4, one frame in 8, with FoundationGeo PyTorch, `--depth-scale 1.199`,
supplied intrinsics and up to 60 tracking steps. Results show the mean and range
across three seeds.

| Sequence | Frames | Images | Images and wheels | Wheels alone |
|---|---:|---:|---:|---:|
| fr2-pioneer-360 | 154 | 35.5 (30.7 to 38.4) | 22.8 (22.6 to 23.0) | 15.8 |
| fr2-pioneer-slam | 366 | 112.1 (96.6 to 133.0) | 29.3 (28.8 to 30.3) | 22.3 |
| fr2-pioneer-slam2 | 265 | 129.0 (125.3 to 131.3) | 44.6 (43.9 to 45.2) | 45.9 |
| fr2-pioneer-slam3 | 318 | 49.9 (42.5 to 58.3) | 16.8 (15.6 to 17.8) | 22.6 |

Over a whole run this is about as good as the wheels alone. Over 30 seconds it is
better than either. Mean error in displacement, in cm:

| Sequence | Images | Images and wheels | Wheels alone |
|---|---:|---:|---:|
| fr2-pioneer-360 | 59 | 33 | 48 |
| fr2-pioneer-slam | 115 | 29 | 41 |
| fr2-pioneer-slam2 | 148 | 46 | 59 |
| fr2-pioneer-slam3 | 83 | 24 | 31 |

The 10 degrees and 20 cm were chosen on these four sequences. The depth itself is
not rescaled here. Wheels that slip pass their error on.

### Depth scale from the wheels

The scale of predicted depth changes along a drive. On the four Pioneer sequences the
factor to the sensor goes from about 1.0 to 1.7. The wheels then correct the poses but not the depth, and the same
wall lands in several places. Add `--wheel-depth` to estimate a correction online.

```bash
./run.sh --sequence fr2-pioneer-slam3 --wheels wheels.txt --wheel-offset 0.1,-0.04 \
  --wheel-depth
```

The mapper keeps up to 16 RGB views and matches the current image to the most
recent retained view at least 15 cm away. Reverse PnP uses the current predicted
depth. Dividing wheel displacement by the PnP translation length gives a scale
measurement. A two-state Kalman filter separates the scene scale from temporary
changes that decay with a 2.5 s time constant. Short PnP translations get less
weight. Measurements inconsistent with either the current estimate or the
longer-term scene scale are rejected.

The correction starts at 1.0. If motion or matches are insufficient, the estimate
relaxes toward the scene scale. The mapper applies the factor before tracking
and mapping. `trajectory.jsonl` records `wheel_depth_scale` for each frame and
`report.json` records whether `wheel_depth` was enabled. Sensor depth is excluded.

#### Original wheel-depth experiment

These results predate the extra scale rejection and baseline weighting described
above. Alessandro Potenza processed one frame in 8 on a T4 with FoundationGeo
PyTorch, supplied intrinsics, no revisits or semantics, and up to 60 tracking
steps. The tables show the mean and range across three seeds.

Without `--depth-scale`:

| Sequence | F1 at 10 cm (%), graph | F1, graph and `--wheel-depth` | ATE (cm), graph | ATE, graph and `--wheel-depth` |
|---|---:|---:|---:|---:|
| fr2-pioneer-360 | 41 (40 to 42) | 62 (59 to 66) | 11.0 (10.9 to 11.0) | 8.9 (8.6 to 9.0) |
| fr2-pioneer-slam | 49 (45 to 54) | 69 (67 to 71) | 21.3 (20.5 to 22.2) | 12.4 (12.1 to 12.5) |
| fr2-pioneer-slam2 | 36 (35 to 38) | 48 (46 to 51) | 28.6 (27.4 to 30.0) | 31.8 (30.2 to 32.6) |
| fr2-pioneer-slam3 | 48 (44 to 49) | 77 (75 to 79) | 9.7 (8.8 to 10.3) | 9.2 (8.6 to 9.9) |
| **Mean** | 43 | 64 | 17.7 | 15.6 |

With `--depth-scale 1.199` in both:

| Sequence | F1 at 10 cm (%), graph | F1, graph and `--wheel-depth` | ATE (cm), graph | ATE, graph and `--wheel-depth` |
|---|---:|---:|---:|---:|
| fr2-pioneer-360 | 61 (57 to 65) | 55 (54 to 58) | 9.7 (9.4 to 10.0) | 8.8 (8.5 to 9.2) |
| fr2-pioneer-slam | 68 (66 to 72) | 75 (69 to 78) | 17.5 (16.4 to 18.5) | 11.6 (11.0 to 12.1) |
| fr2-pioneer-slam2 | 47 (46 to 48) | 50 (49 to 51) | 30.4 (30.1 to 30.7) | 31.1 (30.6 to 31.7) |
| fr2-pioneer-slam3 | 63 (61 to 67) | 73 (72 to 76) | 7.9 (7.8 to 8.0) | 9.5 (8.8 to 9.8) |
| **Mean** | 60 | 64 | 16.4 | 15.2 |

On average the calibrated factor is no longer needed. It still changes single drives.

- With the calibrated factor, surface F1 on 360 drops in all three seeds.
- ATE gets worse on SLAM2 in both tables, and on SLAM3 with the factor, in all three
  seeds.
- The 15 cm, the noise and the 2.5 s were chosen on these same four sequences, after a
  first version that did worse on 360. No other drive has been tested.
- It needs `orb-xfeat` and adds about 35 ms per frame on a T4. Without matches or
  motion the estimate returns to the level of the scene.

## ROS 2 and camera input

Feature regions run automatically with predicted depth. Providing `--depth-topic` disables them, even when the model estimates intrinsics.

Set `ROS_DOMAIN_ID` to match your camera driver (default 0). Use a fixed
lens, rectified 640 × 480 `rgb8` or `bgr8` images and increasing RGB
timestamps. Replace the example topics with your driver's absolute names.

```bash
# RGB camera with estimated intrinsics and depth
./run.sh --rgb-topic /camera/color/image_rect_color

# Calibrated RGB-D camera with the same browser viewer
./run.sh --rgb-topic /camera/color/image_rect_color \
  --camera-info-topic /camera/color/camera_info \
  --depth-topic /camera/aligned_depth_to_color/image_raw
```

| Topics supplied | Intrinsics | Metric depth |
| --- | --- | --- |
| RGB | FoundationGeo, first five frames | FoundationGeo |
| RGB + CameraInfo | Camera | FoundationGeo using the supplied calibration |
| RGB + depth | FoundationGeo, first five frames | Camera |
| RGB + CameraInfo + depth | Camera | Camera |

- `--camera-info-topic` accepts `sensor_msgs/CameraInfo` for the RGB stream.
  The bridge uses the rectified projection matrix `P` when available and
  otherwise uses the pinhole matrix `K`. Calibration must stay fixed.
- `--depth-topic` accepts a registered `sensor_msgs/Image` with axial depth at
  the RGB resolution. Use `16UC1` in millimetres or `32FC1` in metres.
  For another unit, set `--depth-scale` to metres per raw unit. Missing or
  invalid pixels stay at zero. A frame must contain some valid depth.
- The bridge uses best-effort subscriptions and keeps only the latest
  image per topic. It pairs RGB and depth within 15 ms by header stamp,
  discards older unmatched images and waits for requested inputs. It
  never substitutes predictions for missing sensor messages.
- With both optional topics, only the SplatSLAM submodule is required.
  The CPU-only `sensor` image skips the neural model and TensorRT. The mapper
  still needs an NVIDIA GPU. No live mode subscribes to camera poses.

Press Ctrl+C once to finish the frame and save the live map, trajectory and
metrics under `output/validation/live-*/`. Live runs skip TUM downloads and
offline reference scoring. For a bounded headless test, use
`./scripts/start-splatslam.sh --rgb-topic /camera/color/image_rect_color --frames 30`.
Use `./scripts/start-splatslam.sh --ros --sequence fr3-office` to publish a
dataset replay. Dataset replay processes every frame by default.

For ROS, two containers share the host network and IPC namespace for Fast DDS.
They use the same ROS image for camera input and a separate CPU publisher
that reads the mapper's binary output. The mapper has no DDS connection.
A private per-run Unix socket returns only the frame index and stamp to the
predictor after pose publication. RGB, depth and camera information are
released for that stamp. Replay can compute one prediction ahead. The
acknowledgement confirms publication, while `validate-splatslam.sh`
independently measures receipt through DDS.

| Topic | ROS 2 type | Content |
| --- | --- | --- |
| `/splatslam/rgb` | sensor_msgs/Image | RGB8 input |
| `/splatslam/depth` | sensor_msgs/Image | Axial depth in metres, 32FC1 |
| `/splatslam/camera_info` | sensor_msgs/CameraInfo | Intrinsics used for mapping |
| `/splatslam/odom` | nav_msgs/Odometry | Camera pose, no velocity estimate |
| `/tf` | tf2_msgs/TFMessage | `map` to `splatslam_camera_optical` |
| `/tf_static` | tf2_msgs/TFMessage | `map` to `splatslam_z_up` |
| `/splatslam/path` | nav_msgs/Path | Up to 4,096 recent online poses |
| `/splatslam/points` | sensor_msgs/PointCloud2 | Colored Gaussian centers, every fifth frame and on keyframes |
| `/splatslam/trajectory_xy` | geometry_msgs/Point | Estimated map position, plotted as X vs Y in metres |
| `/splatslam/trajectory_xy/ground_truth` | geometry_msgs/Point | Time-matched reference position in the same frame, when available |
| `/splatslam/metrics/*` | std_msgs/Float64 | Frame rate, stage timings, losses, counts and device memory |

The map axes coincide with the first optical frame (right, down, forward).
During ROS replay, only the CPU output publisher gets a read-only mount of
`groundtruth.txt` if present. It aligns the reference to the first matched
estimate for the XY overlay. Neither inference nor mapping receives these poses.
The static transform provides a Z-up view. Original messages stay in `map`.
The pose published for each frame includes any adjustment made to it in
that step. Later revisions of older poses are recorded in the trajectory
log. Use the final TUM export for the revised path. Synchronize images and
poses by header stamp.
