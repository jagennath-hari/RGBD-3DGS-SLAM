# Mapping options and outputs

The `splatslam-rgbd` demo enables [semantic regions](semantic-regions.md) when predicting depth. Use `--no-semantics` for geometry and RGB only.

## Frame selection and optimization budgets

The demo (`./run.sh`) defaults to FR1 Desk with 613 frames. The standalone
launcher (`./scripts/start-splatslam.sh`) defaults to FR3 Office with 2,585 frames.
Both process every frame by default and accept `--stride` and `--tracking-steps`.
Use the standalone launcher for `--start` and `--frames`.

| Option | Default | Meaning |
| --- | ---: | --- |
| `--start` | 0 | First RGB row, counting from zero after comments |
| `--stride` | 1 | Distance between selected rows. A stride of 3 selects rows 0, 3, 6 and so on. Skipping frames makes tracking harder. |
| `--frames` | All | Optional limit for a short debug replay |
| `--profile` | `splatslam-rgbd` with ROS, `splatslam` otherwise | Use `splatslam-rgbd` for joint pose, exposure and map updates, `splatslam-window` for configurable joint updates or `splatslam-keyframes` for single-view replay. |
| `--exposure` | On in `splatslam-rgbd` | Fit log gain and bias to the current image and optimize active keyframe exposures. Optional in `splatslam-window`. |
| `--local-ba` | On in `splatslam-rgbd` | Update the three newest keyframe poses jointly with the map, anchoring frame zero. Optional in `splatslam-window`. |
| `--motion-prior` | Off for keyframe profiles | `last` uses the last pose change. `smooth` estimates motion over up to five changes. `regularized` also penalizes deviations during tracking. The original `splatslam` profile already uses `last`. With `splatslam-rgbd`, those three choices are live-only. Replay and live tracking support `raster` for coarse Gaussian pose search after gaps of at least 1/15 s, [`orb-pnp`](orb-pnp.md) for feature-based initialization, and [`orb-xfeat`](orb-pnp.md#learned-matching-for-large-motion) to add learned matching on hard pairs. All three allow earlier keyframe checks after gaps. |
| `--rotation-keyframes` | Off | After filling the active window, allow a keyframe when rotation from the last keyframe exceeds 0.1 rad and at least five frames have passed. The usual translation rule stays active. |
| `--seed-spacing` | 8 | Pixel spacing of the Gaussian insertion grid. Smaller values increase the number of candidate points. All selected RGB frames still run through tracking and mapping. |
| `--near-plane` | 0.01 | Tracking cutoff in metres. Use 0.2 to match MonoGS. |
| `--stable-projection` | Off | Differentiate the clamped projected footprint in the pose-only CUDA pass. |
| `--adaptive-seeds` | Off | Scale new Gaussians by local three-neighbor spacing and predicted scene depth. |
| `--densify` | Off | Use accumulated RGB-D screen gradients to clone small Gaussians and split large ones. |
| `--raster-overlap` | Off | Use per-Gaussian contributions to decide keyframe overlap and eviction. |
| `--scheduled-pruning` | Off | Use depth support to protect surfaces during opacity resets and cap scheduled online deletions at 2% per pass. |
| `--tracking-steps` | 12 | Maximum Adam updates for camera motion per frame after the first. Keyframe profiles default to 60 with `orb-pnp` or `orb-xfeat` and 100 otherwise. |
| `--revisit` | Off | Recognize places seen before and correct the camera path and the map when they have drifted. Needs `splatslam-rgbd` and `--motion-prior orb-xfeat`. See [Revisited places](revisits.md). |
| `--fixed-camera` | Off | Use one FoundationGeo camera for the full sequence. Average predictions from the first five selected RGB frames or all available frames for a shorter replay. |
| `--intrinsics` | Estimated | Use a known `FX,FY,CX,CY` calibration in pixels for a replay instead of the FoundationGeo camera. Replaces `--fixed-camera`. |
| `--mapping-steps` | 4 | Gaussian updates per incoming frame, with 60 additional updates on the first frame. In all three keyframe profiles the first frame gets 1,050 updates and ordinary frames default to one. |
| `--keyframe-steps` | Profile dependent | Total updates on each later keyframe. Defaults to 10 for either joint profile or 150 for `splatslam-keyframes`. Must cover `--mapping-steps`. |
| `--steps` | Unset | Legacy total mapping budget for explicit `--frames` runs. Replaces the per-frame budget including warmup. The earliest frames receive any remainder. |

All SplatSLAM profiles run without MonoGS. The launcher still accepts
`monogs-native`, `monogs-window` and `monogs` as aliases for
`splatslam-rgbd`, `splatslam-window` and `splatslam-keyframes`, respectively.
The standalone script defaults to `splatslam` without ROS. The demo uses `splatslam-rgbd` even with `--no-ros`.

Use `./scripts/start-splatslam.sh --profile splatslam-rgbd` to run the
[benchmark preset](monogs-native.md) with exposure adjustment,
local bundle adjustment, a 20 cm tracking cutoff, corrected projection
gradients, raster overlap and keyframe-only insertion. This preset samples
1/32 of eligible pixels at initialization and 1/128 on subsequent keyframes.
It applies MonoGS-style density and reset thresholds instead of the
selective pruning policy. All three keyframe profiles enable
`--fixed-camera` unless you pass `--intrinsics`, and use per-frame budgets,
so `--steps` is unavailable.
Only intrinsics are fixed by `--fixed-camera`.

Use `./scripts/start-splatslam.sh --profile splatslam-window` for the
[earlier joint keyframe experiment](monogs-profile.md).

The six refinement options above require `splatslam-keyframes` or `splatslam-window`.
They are independent. See the [full-sequence experiments](splatslam-refinements.md)
for the measured combinations and reproduction commands.

See the [motion and map density experiments](monogs-optimization.md)
for the accuracy and timing tradeoffs. The optional `orb-xfeat` prior uses XFeat and LighterGlue when ORB fails to produce a pose or returns fewer than 100 PnP inliers. Every tracked pose is refined against Gaussian RGB and depth renders.

The first frame defines the world origin. Each later image gets one depth
prediction and one output pose. With the standalone `splatslam` default of `--tracking-steps 12`, the
tracker can refine its pose estimate 12 times against the same RGB and
predicted depth. It scores the final correction with one more render and
keeps the lowest supported loss. See the [tracking benchmarks](raster-tracking.md).

With `--fixed-camera` the predictor buffers up to five images before the
first mapping update. It processes those images again with the shared
camera and uses its rays for every subsequent depth prediction. The predictor replays every buffered image. Both tracker and mapper receive the same intrinsics. This
mode assumes a fixed lens. See the [MonoGS comparison](monogs-comparison.md)
for the evaluation protocol and accuracy results.

A full FR3 Office run with the standalone `splatslam` defaults uses 10,400 updates. Pose tracking and mapping use RGB and metric depth. The launcher accepts `--mode rgbd` for compatibility.

```bash
# All frames with default budgets
./scripts/start-splatslam.sh

# A short smoke test
./scripts/start-splatslam.sh --frames 10

# All frames, with more pose and geometry iterations
./scripts/start-splatslam.sh --tracking-steps 24 --mapping-steps 8
```

Each run creates `output/splatslam/<sequence>-online-*/` (prefix `fr3` for FR3). Change its parent with
`--output`. Missing input, truncated packets or insufficient map coverage
stop the run. The tracker has no fallback to external poses.

| File | Contents |
| --- | --- |
| `map.pt` | Gaussian model, step, timestamp, estimated intrinsics and camera-to-world pose. Replaced atomically at frame indices 0, 50, 100 and so on, and at completion. A render snapshot excludes optimizer and replay state. |
| `trajectory.jsonl` | One entry per processed frame with online pose, intrinsics, tracking residuals, map size, additions, removals and losses. Adjusted runs also record active keyframes and subsequent revisions. The `ms` array records prediction, packet wait, tracking and mapping in that order. |
| `metrics.json` | Revisions, frame and update counts, GPU usage, median stage times excluding startup, final-frame reconstruction and agreement with FoundationGeo |
| `last-frame.png` | Final input image on the left and reloaded map render on the right |
| `last-frame-depth.png` | FoundationGeo prediction on the left and rendered depth on the right, black to white over 0–5 m |
| `last-frame-depth-m.npy` | Rendered float32 axial depth in metres, zero where invalid or opacity below 0.5 |
| `packages.txt` | Mapper Python dependencies |

The last frame provides a reload check. In `splatslam-rgbd` it can be a
non-keyframe, in which case only the active window receives map updates. Depth agreement uses valid predictions and render opacity ≥ 0.5.
Coverage reports the fraction scored. These measurements cannot establish
absolute depth or pose accuracy. See the [online design and measurements](splatslam.md#incremental-rgb-d-mapping).

Use [export and offline scoring](splatslam-evaluation.md) to create
a Gaussian PLY, TUM trajectories, plots and a quality report. Set `run` to the
completed run folder. The standalone geometry action requires a supported
TUM dataset with reference depth and poses. These inputs are mounted
read-only in a separate scoring container.

```bash
./scripts/evaluate-splatslam.sh geometry "$run" > "$run/geometry.json"
```
