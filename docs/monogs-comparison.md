# MonoGS and SplatSLAM on Freiburg 3 office

These measurements use earlier SplatSLAM revisions with exposure
optimization. See the [pose-only comparison](monogs-profile.md) for the
new keyframe profile and its control.

The saved MonoGS run follows the office loop much more closely. The
[CUDA tracker](raster-tracking.md) improves SplatSLAM latency, but the
version that predicts a different camera for every frame still has
**9.4–10.0 times the position RMSE** of MonoGS on the same keyframes.
That performance gap includes differences in camera estimation, mapping,
optimization budgets and pose refinement.

![Camera paths at the 248 common keyframes](monogs-poses.png)

## Matched keyframes

The historical MonoGS run `2026-12-02-23-07-33` processed 2,515 frames
and saved 249 keyframe poses. SplatSLAM used all 2,585 RGB images. The
[comparison script](../tests/compare-monogs-keyframes.py) reconstructs
the MonoGS timestamp selection from the dataset indices and checks every
saved reference pose against that association. It looks up the same RGB
timestamps in each SplatSLAM run. No sensor depth images are read.

### Camera poses

The first keyframe predates the reference trajectory. The other 248
keyframes and 247 consecutive keyframe pairs enter every comparison.
One rigid SE(3) alignment per run preserves scale. We project slightly
nonorthogonal rotations to their nearest proper rotations for scoring.
The [offline evaluator](../tests/evaluate-splatslam-trajectory.py)
interpolates the reference to RGB timestamps and reports RMSE. Relative
errors span adjacent keyframes, whose time intervals vary.

| System | ATE m ↓ | ARE ° ↓ | Relative position mm ↓ | Relative rotation ° ↓ |
| --- | ---: | ---: | ---: | ---: |
| MonoGS | 0.124 | 2.76 | 10.70 | 0.382 |
| Previous SplatSLAM, GPU 0 | 1.538 | 55.12 | 59.65 | 2.344 |
| Previous SplatSLAM, GPU 1 | 1.214 | 40.98 | 55.17 | 2.344 |
| CUDA SplatSLAM, GPU 0 | 1.162 | 32.80 | 52.94 | 1.956 |
| CUDA SplatSLAM, GPU 1 | 1.242 | 41.34 | 53.07 | 2.526 |
| CUDA + fixed camera, GPU 0 | 1.469 | 62.48 | 51.89 | 2.025 |
| CUDA + fixed camera, GPU 1 | 1.206 | 42.92 | 43.75 | 2.095 |

The MonoGS run's own ATE was 0.12449 m over 249 nearest-time associations.
The common evaluator gives 0.12372 m. SplatSLAM's
[all-frame results](raster-tracking.md#trajectory-accuracy-and-stability)
use a different set of timestamps and a different alignment.

### Final map reconstruction

All 249 images enter the reconstruction comparison. The [image evaluator](../tests/evaluate-splatslam-images.py)
loads the MonoGS degree-zero PLY or the SplatSLAM snapshot and uses
Splatfacto at 640 × 480 with each system's own estimated poses and
intrinsics. Scores are arithmetic means across images. They measure
reconstruction on mapped views. MonoGS selected these keyframes for
optimization, so they can favour its map. Its native evaluation normally
excludes keyframes and was disabled in this historical run.

| System | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ | Final Gaussians |
| --- | ---: | ---: | ---: | ---: |
| MonoGS | 17.26 | 0.6754 | 0.4463 | 41,857 |
| Previous SplatSLAM, GPU 0 | 10.78 | 0.4902 | 0.7807 | 16,293 |
| Previous SplatSLAM, GPU 1 | 10.54 | 0.4949 | 0.8230 | 14,457 |
| CUDA SplatSLAM, GPU 0 | 11.52 | 0.4962 | 0.7780 | 15,017 |
| CUDA SplatSLAM, GPU 1 | 10.27 | 0.4934 | 0.7944 | 11,179 |
| CUDA + fixed camera, GPU 0 | 11.11 | 0.4959 | 0.7717 | 11,401 |
| CUDA + fixed camera, GPU 1 | 10.72 | 0.4999 | 0.7873 | 12,276 |

MonoGS did not save its predicted camera matrix. The reconstructed
`fx, fy, cx, cy` are 512.057, 516.333, 323.887, 251.508 pixels, the mean
of five PyTorch UniDepthV2 predictions. Conditioning UniDepthV2 on that
matrix reproduced the first five cached neural depth arrays exactly.
Those arrays were used only to check the reconstruction of the camera.

## Source review

### Camera consistency

[MonoGS's TUM loader](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/dataset.py#L415-L472) estimates
a single camera from the first five RGB frames, then supplies it to
UniDepthV2. With per-image predictions, SplatSLAM's horizontal focal
length ranges from 487.60 to 664.25 pixels on a single physical camera.
The median change between adjacent frames is 5.34 pixels and the 95th
percentile is 18.12 pixels. Changes in focal length can look like motion
along the optical axis. At 200 pixels from the image centre, a 5.34 pixel
focal change around 536 pixels shifts a projection roughly two pixels.

The [fixed-camera option](../docker/splatslam/predict.py) buffers up to
five RGB observations, estimates a shared matrix, and reprocesses the
buffer with the same camera used for later frames. The [CUDA graph](../docker/splatslam/cuda_graph.py)
uses its pinhole rays inside the depth decoder. Tracking and mapping use
the identical matrix. This adds startup latency and assumes a fixed lens.
It requires no supplied calibration.

### Fixed-camera experiment

These runs used `./scripts/start-splatslam.sh --fixed-camera` at parent revision `dc34f1e`.
Both RTX A6000 runs processed all 2,585 RGB frames with the TensorRT
graph and estimated a single camera of (511.85, 516.13, 323.89, 251.52)
pixels. The CUDA tracker, motion prior, mapping and pruning settings were
unchanged. Each run passed the full replay audit. The table below uses all
2,582 matched trajectory timestamps. The keyframe tables above use a
smaller set and therefore a different SE(3) alignment.

| Camera policy | One-frame RPE mm / ° | 30-frame RPE mm / ° | ATE m | ARE ° | Loop seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Per frame, GPU 0 | 12.71 / 0.413 | 108.04 / 4.266 | 1.321 | 34.31 | 291.68 |
| Fixed, GPU 0 | 8.94 / 0.406 | 126.62 / 4.644 | 1.692 | 64.91 | 289.86 |
| Per frame, GPU 1 | 12.65 / 0.476 | 111.81 / 5.202 | 1.424 | 44.39 | 299.31 |
| Fixed, GPU 1 | 7.60 / 0.394 | 105.28 / 4.667 | 1.371 | 44.35 | 300.47 |

One-frame translation RMSE fell **30% and 40%**. Long-range accuracy
was inconsistent, including a large rotation regression on GPU 0. The
fixed-camera mode remains opt-in. To compare matched runs at the same
SplatSLAM revision use `tests/compare-splatslam-replays.py` with
`--allow-camera-change`. Improved short-term motion alone is insufficient
evidence of a stable map.

Over all 2,585 final-map renders the fixed-camera runs averaged
11.34 and 11.04 dB PSNR, 0.4985 and 0.5026 SSIM, and 0.7593 and 0.7708
LPIPS. The matched keyframe scores above show a similarly small change.

![Matched keyframe paths with a fixed camera](fixed-poses.png)

### Pose optimization

[MonoGS](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/slam_frontend.py#L130-L205) uses the reference
pose to initialize the map, starts subsequent frames from the last pose
and composes small increments with separate rotation and translation
learning rates. This run allowed up to 100 tracking iterations and 1,050
initialization updates. Although the configuration lists 150 mapping
steps, the [threaded backend](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/slam_backend.py#L418-L433)
uses 10 steps on each new RGB-D keyframe and performs extra updates
while waiting for input. SplatSLAM
starts at identity and uses no reference poses during replay. Its
[motion predictor](../docker/splatslam/scene.py#L36-L54) extrapolates
80% of the previous motion. The [tracker](https://github.com/jagennath-hari/SplatSLAM/blob/c5e6973056b053d4574da8c4bb6ba3a094584ed3/gaussian_splatting_slam/raster_tracking.py)
uses 12 Adam updates with one decaying rate for translation and rotation.
The archived MonoGS telemetry spans 2,846 seconds. The two CUDA runs
took 292 and 299 seconds. Different timing boundaries, work budgets and
an unverified historical GPU make this a rough comparison only.

### Keyframes and pose refinement

[MonoGS](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/slam_frontend.py#L211-L299) uses translation
relative to scene depth and visible-splat overlap to select keyframes.
Its [backend](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/slam_backend.py#L146-L317) revisits older
views and can update recent poses and exposure. The SplatSLAM
[online mapper](https://github.com/jagennath-hari/SplatSLAM/blob/c5e6973056b053d4574da8c4bb6ba3a094584ed3/gaussian_splatting_slam/online.py#L159-L185)
freezes accepted poses. Its four updates visit offsets 0, 1, 0 and 2
because the index resets on every frame. The two oldest slots in the
five-frame window never contribute at the default budget.

The [keyframe profile](monogs-profile.md) preserves current-frame RGB-D
updates and spends replay steps on distinct, overlapping keyframes,
including older views. It freezes all accepted poses. The per-frame
camera runs peaked below 19,000 active Gaussians,
well below the 60,000 limit. Raising the limit alone would not have
retained more geometry.

### Photometric and geometry losses

[MonoGS's RGB-D objective](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/slam_utils.py#L63-L89)
selects textured pixels for RGB, weights color by opacity and uses
depth only where opacity exceeds 0.95. SplatSLAM uses squared opacity
on valid predictions and caps the depth residual at 0.5 m. An edge mask
changes the effective RGB weight as well as pixel selection. Test the
mask separately from any loss weight or iteration change.

[MonoGS's pose update](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/pose_utils.py#L76-L94)
composes each step in camera coordinates and stops when the increment
norm falls below 0.0001. Its rotation and translation rates were 0.003
and 0.001, respectively. Test separate rates with a convergence check
and a larger maximum for difficult frames. Compare median and 95th
percentile latency, as well as pose errors. Reducing the translation
rate without allowing more steps can leave too little motion per frame.

## Reproduction

The host scripts require NumPy and SciPy. Set `MONO` to a completed
MonoGS TUM run with `plot/trj_final.json` and a degree-zero
`point_cloud/final/point_cloud.ply`. Set `PYTORCH` to a full per-frame
UniDepthV2 PyTorch replay, and `RUN` to the candidate SplatSLAM directory.
The keyframe comparison can accept multiple SplatSLAM runs at once.

```bash
sequence=data/rgbd_dataset_freiburg3_long_office_household
keys=output/splatslam/monogs-kfs.json
python3 tests/compare-monogs-keyframes.py "$MONO" "$sequence" "$RUN" --export "$keys"
./scripts/evaluate-splatslam.sh images "$RUN" --keyframes "$keys"
./scripts/evaluate-splatslam.sh images "$PYTORCH" --keyframes "$keys" \
    --monogs-ply "$MONO/point_cloud/final/point_cloud.ply"
```

Use the same RGB sequence in all runs. The CPU comparison reads the
reference trajectory and depth timestamps only for offline evaluation.
The exported manifest contains RGB indices and MonoGS **estimates**.
The image evaluator uses no reference poses. In MonoGS mode it uses
the PyTorch replay for its first five predicted intrinsics and replaces
all selected poses with the saved MonoGS estimates.
