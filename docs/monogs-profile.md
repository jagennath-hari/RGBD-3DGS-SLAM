# MonoGS-style tracking and mapping in SplatSLAM

These are controlled experiments with the [SplatSLAM fork](https://github.com/jagennath-hari/SplatSLAM/tree/feat/splatslam-metric-rgbd).
The input is the entire RGB sequence and its timestamps. UniDepthV2 ViT-L/14
predicts metric depth and camera intrinsics. The first camera defines the
origin. A differentiable Gaussian render supplies all subsequent pose
gradients. Each accepted pose stays fixed. There is no exposure adjustment,
bundle adjustment, auxiliary visual odometry or supplied calibration.

The joint window came closest to the saved MonoGS run. It reduced matched
ATE by 87.5% compared with the fixed-camera control and gained 4.90 dB
PSNR. It still trailed MonoGS by 0.105 m ATE and 0.83 dB PSNR. The control
ran faster and had slightly lower one-frame relative pose RMSE. The joint
window improved relative motion over 30 frames and across the full loop.

See the [motion and density experiments](monogs-optimization.md) for subsequent
trials using this joint window as the baseline.

## Freiburg 3 office results

All three replays processed 2,585 RGB frames in timestamp order. Each used
a single RTX A6000, seed 42 and `trt-tuned-graph`. The fixed camera was
`fx=511.85, fy=516.13, cx=323.89, cy=251.52` pixels. The control and
single-view run used [de29ef3](https://github.com/jagennath-hari/SplatSLAM/tree/de29ef3be6e27982a68ffd9124c0c3f1265b437c).
The [joint mapper](https://github.com/jagennath-hari/SplatSLAM/tree/997d20746cb5fab68948d95317ebbd860238001b)
added gradient accumulation. The subsequent fork commit updates its README.

### Same keyframes as MonoGS

![Estimated and reference camera paths on matched keyframes](monogs-profile-poses.png)

Each trajectory uses one rigid SE(3) alignment without scale correction
on 248 common timestamps. Relative pose error covers 247 successive
keyframe pairs. Errors are RMSE. The first of the 249 saved MonoGS views
predates the reference trajectory and contributes only to image metrics.

| Run | ATE m ↓ | ARE ° ↓ | Relative position mm ↓ | Relative rotation ° ↓ |
| --- | ---: | ---: | ---: | ---: |
| Historical MonoGS | 0.124 | 2.76 | 10.70 | 0.382 |
| Control | 1.830 | 62.60 | 48.27 | 1.999 |
| Single view | 0.504 | 25.12 | 34.28 | 1.959 |
| Joint window | 0.229 | 6.27 | 29.73 | 1.456 |

The same Splatfacto renderer scored final maps on all 249 views using
each run's estimated poses and intrinsics. These are mapped views selected
by MonoGS, so they can favor its map. These scores measure reconstruction,
with no held-out test set.

| Run | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ | Final Gaussians |
| --- | ---: | ---: | ---: | ---: |
| Historical MonoGS | 17.26 | 0.6754 | 0.4463 | 41,857 |
| Control | 11.53 | 0.5028 | 0.7656 | 10,862 |
| Single view | 13.84 | 0.5465 | 0.7174 | 18,362 |
| Joint window | 16.43 | 0.5963 | 0.6006 | 23,680 |

The [historical MonoGS run](monogs-comparison.md#matched-keyframes)
processed 2,515 associated images, initialized from a reference pose and
could refine earlier poses and exposure. Its camera was reconstructed from
PyTorch predictions. Its telemetry spans 2,846 seconds, about 0.88 FPS.
The GPU and timing boundaries are unverified, so this is a reference
point for quality and approximate throughput. SplatSLAM used only RGB
and timestamps at runtime.

### Full-sequence results

Offline scoring matched 2,582 poses to interpolated ground truth after
excluding three timestamps outside its range. Each run has its own
alignment fitted on these frames. Image metrics average all 2,585 images.

| Run | ATE m ↓ | ARE ° ↓ | 1-frame RPE mm / ° ↓ | 30-frame RPE mm / ° ↓ | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 2.064 | 65.29 | 7.38 / 0.374 | 116.27 / 4.675 | 11.79 | 0.5058 | 0.7514 |
| Single view | 0.538 | 23.57 | 8.65 / 0.501 | 82.10 / 4.236 | 14.05 | 0.5507 | 0.7068 |
| Joint window | 0.259 | 6.69 | 7.91 / 0.406 | 56.08 / 2.914 | 16.54 | 0.5971 | 0.5927 |

| Run ID | Keyframes | Adam map updates | Mapping view renders | Median tracking ms | Loop seconds | FPS | Sampled device peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control `27lvgm04` | — | 10,400 | 10,400 | 23.45 | 281.80 | 9.17 | 3,016 |
| Single view `1bqrhpcm` | 229 | 37,606 | 37,606 | 134.30 | 682.01 | 3.79 | 2,555 |
| Joint window `qkc0mtgv` | 251 | 5,884 | 28,024 | 131.32 | 620.80 | 4.16 | 2,962 |

FPS includes input wait, initialization, pose tracking, mapping and
periodic snapshots. It excludes image builds and offline scoring. Runs
overlapped on separate GPUs. GPU 1 also drove a display. Sampled memory
includes other device allocations and can miss brief peaks. An RTX 4070
laptop remains untested. These are single trials on one sequence.

The single-view launcher was edited while its replay ran. Its shell
reported a parse error after the mapper saved all results. The complete
trajectory and map passed the audit and independent image evaluation.
The final launcher also passed a separate 40-frame single-view replay.

### A turn where tracking still drifts

Between RGB indices 921 and 1,036, the reference camera rotated 79.0°.
These endpoints are common MonoGS keyframes. The rotation error of the
relative transform was 1.34° for MonoGS, 11.36° for the control, 45.41°
for single-view updates and 16.64° for the joint window. The corresponding
translation errors were 5.5, 20.1, 25.7 and 9.1 cm.

The single-view run had nearly complete opacity support during the failure.
Coverage alone cannot establish pose accuracy. The next comparison should
keep the tracker fixed and test renderer-based Gaussian visibility and
the MonoGS split, clone and pruning schedule independently. Measure the
same turn alongside full-sequence errors before attributing drift to
any one difference.

## Reproduce the runs

Follow the [Docker prerequisites](../docker/README.md#online-splatslam).
The check runs TensorRT and synthetic tests without the dataset. Each
replay below writes a separate directory under `output/splatslam/`.

```bash
git submodule update --init -- SplatSLAM UniDepth
./scripts/start-splatslam.sh --profile splatslam-window --check
./scripts/start-splatslam.sh --fixed-camera
./scripts/start-splatslam.sh --profile splatslam-keyframes
./scripts/start-splatslam.sh --profile splatslam-window
```

All three commands that replay the sequence average five initial UniDepthV2
camera predictions and reprocess those frames. The fixed camera conditions
depth inference, tracking and mapping. The ordinary launcher without
`--fixed-camera` still uses per-frame intrinsics in the default profile.

| Setting | Control | Single view | Joint window |
| --- | --- | --- | --- |
| Profile | `splatslam` with `--fixed-camera` | `splatslam-keyframes` | `splatslam-window` |
| Tracking resolution | 320 × 240 | 640 × 480 | 640 × 480 |
| Initial estimate | Damped previous motion | Previous pose | Previous pose |
| Maximum pose updates per image | 12 | 100 | 100 |
| Gaussian updates on first image | 64 | 1,050 | 1,050 |
| Updates on ordinary images | 4 | 1 | 1 |
| Updates on later keyframes | No keyframe selection | 150 | 10 |
| Views per keyframe update | — | 1 | All active and up to 2 older |

### What the profiles reproduce

The [MonoGS TUM configuration](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/configs/rgbd/tum/base_config.yaml)
provides the thresholds, weights and iteration budgets. The two keyframe
profiles share the following choices.

* **Tracking.** Following the [frontend](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/slam_frontend.py#L140-L209),
  apply incremental SE(3) motion in camera coordinates. Adam uses rotation
  and translation learning rates of 0.003 and 0.001. Stop below a twist norm
  of `1e-4` or at the iteration limit. Keep the lowest supported objective
  and abort if initial depth coverage is below 2.5%.
* **RGB-D loss.** Use the [MonoGS masks and reductions](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/slam_utils.py#L63-L133).
  Weight RGB L1 by 0.9 and accumulated axial depth L1 by 0.1. During tracking,
  Scharr gradients above 1.1 times the median select textured pixels. Weight
  color by opacity and use valid predicted depth where opacity exceeds 0.95.
  Reduce errors over the entire image. Mapping uses all valid observations,
  view-independent color, a black background and a scale isotropy penalty
  weighted by 10. The position learning rate decays from 0.00096 to
  0.0000096 over 30,000 optimizer updates.
* **Keyframes.** While filling the eight-view window, wait at least five
  frames and require overlap below 0.9. Once full, accept a keyframe if
  translation exceeds 8% of median predicted depth, or exceeds 5% with
  overlap below 0.9. Protect the two newest views, then evict an old view
  with low overlap or a spatially redundant one. Keep a uniform sample of
  up to 16 evicted views for replay.

### Why compare two mapping schedules?

The [MonoGS backend](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/slam_backend.py#L418-L475)
uses 10 steps on arrival of a keyframe in the initialized threaded RGB-D
path. The configuration's 150 steps apply to the single-thread path.
The threaded backend can also optimize while waiting for a new keyframe.

* **Joint window** mirrors the [multi-view objective](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/slam_backend.py#L150-L231).
  Each step sums gradients across all active keyframes and up to two
  distinct historical views. It backpropagates one render at a time to bound
  memory, adds the shape penalty once and takes one Adam step on Gaussian
  parameters. A full window with two older views gives 100 view renders
  for ten steps.
* **Single view** is a comparison with 150 single-view updates. It starts
  with the current observation, shuffles the active views and uses an older
  view every fourth update when available.

The schedules change both the optimizer step count and the number of views.
This experiment cannot isolate the effect of either change by itself.
`--keyframe-steps` sets total updates at each later keyframe.
`--tracking-steps` sets the pose update limit without skipping any images.

### Remaining differences

SplatSLAM runs synchronously and supervises the map on every RGB frame.
Overlap uses depth-consistent projected Gaussian centers in place of the
per-Gaussian pixel counts from MonoGS. SplatSLAM inserts points on a sparse
grid and prunes by opacity, free-space conflicts and a 60,000-point budget.
MonoGS also splits and clones Gaussians and resets opacity. These runs do
not implement that refinement cycle or any background mapping passes.

## Offline evaluation

Use the run directories printed by the launcher. The trajectory evaluator
reads ground truth only after mapping. The image evaluator renders the
saved final map at the estimated poses. The two keyframe profiles record
tracking iterations, keyframe decisions and optimizer steps per frame.
The joint profile also records the number of individual mapping views.

```bash
sequence=data/rgbd_dataset_freiburg3_long_office_household
python3 tests/verify-splatslam-replay.py "$RUN" "$sequence/rgb.txt"
python3 tests/evaluate-splatslam-trajectory.py "$RUN" "$sequence/groundtruth.txt"
./scripts/evaluate-splatslam.sh images "$RUN"
```

For a saved MonoGS run, follow the [matched evaluation protocol](monogs-comparison.md#matched-keyframes).
Set `MONO` to its results directory and `RUN` to each SplatSLAM run in turn.

```bash
keys=output/splatslam/monogs-kfs.json
python3 tests/compare-monogs-keyframes.py "$MONO" "$sequence" "$RUN" --export "$keys"
./scripts/evaluate-splatslam.sh images "$RUN" --keyframes "$keys"
```
