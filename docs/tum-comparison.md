# SplatSLAM and MonoGS on three TUM RGB-D sequences

## Standard settings

On TUM, SplatSLAM achieved lower ATE, higher PSNR and higher surface F1
on all three sequences. MonoGS had lower ARE on two. The FR2 PSNR gap
was only 0.02 dB. Both systems processed all 6,867 RGB timestamps.
The results apply to these three recordings and the specified hardware.

SplatSLAM led in 10 of 13 sequence means. Its mean ATE was 5.47% lower,
and surface F1 was 3.02 percentage points higher. MonoGS had lower mean
absolute and relative rotation error and slightly higher mean reference
depth coverage (99.987% vs 99.978%). All 6,867 timestamps matched between
the runs. Offline scoring matched 6,864 reference poses and 4,892 depth
pairs. Depth RMSE includes only covered reference pixels.

Each pair lists **SplatSLAM / MonoGS**. Each sequence has equal weight
in the macro mean. Wins use unrounded scores, so a displayed tie may
have a winner. The arrows indicate the preferred direction.

### TUM RGB-D

| Metric | fr1-desk | fr2-xyz | fr3-office | Macro mean | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| ATE (cm) ↓ | 3.89 / 4.11 | 2.20 / 2.35 | 12.52 / 13.23 | 6.20 / 6.56 | 3 / 0 |
| ARE (°) ↓ | 2.39 / 2.52 | 1.41 / 1.38 | 2.64 / 2.32 | 2.15 / 2.08 | 1 / 2 |
| RPE (mm) ↓ | 41.46 / 43.15 | 5.40 / 5.42 | 26.87 / 28.74 | 24.58 / 25.77 | 3 / 0 |
| RPE (°) ↓ | 1.95 / 1.83 | 0.34 / 0.35 | 0.63 / 0.65 | 0.97 / 0.94 | 2 / 1 |
| PSNR (dB) ↑ | 17.92 / 17.28 | 15.85 / 15.83 | 17.61 / 17.12 | 17.13 / 16.74 | 3 / 0 |
| SSIM ↑ | 0.6879 / 0.6731 | 0.7239 / 0.7177 | 0.6667 / 0.6724 | 0.6928 / 0.6878 | 2 / 1 |
| LPIPS ↓ | 0.3288 / 0.3419 | 0.2579 / 0.2847 | 0.4135 / 0.4341 | 0.3334 / 0.3536 | 3 / 0 |
| Depth RMSE (cm) ↓ | 30.36 / 32.57 | 68.18 / 66.65 | 56.77 / 62.41 | 51.77 / 53.88 | 2 / 1 |
| Depth coverage (%) ↑ | 99.96 / 99.96 | 99.98 / 100.00 | 100.00 / 100.00 | 99.98 / 99.99 | 0 / 3 |
| Chamfer (cm) ↓ | 7.96 / 8.89 | 5.60 / 6.04 | 8.49 / 10.45 | 7.35 / 8.46 | 3 / 0 |
| F1 at 10 cm (%) ↑ | 73.81 / 70.04 | 83.67 / 80.74 | 80.75 / 78.40 | 79.41 / 76.39 | 3 / 0 |
| Loop FPS ↑ | 3.17 / 1.12 | 5.07 / 1.89 | 4.06 / 1.39 | 4.10 / 1.47 | 3 / 0 |
| Sampled peak (MiB) ↓ | 2537.12 / 5882.00 | 3027.88 / 5470.00 | 2537.12 / 6340.00 | 2700.71 / 5897.33 | 3 / 0 |

## ROS 2 delivery on full replays

The observer received every expected RGB, depth, camera, odometry, TF,
path and frame-index message. It received all 1,759 scheduled point
clouds. Receipt skew is the absolute time between an image callback and
its matching odometry callback. Columns show median / p95 in milliseconds.
Odometry Hz uses the time between first and last pose receipts, excluding
startup. The loop FPS includes initialization and input waits. The
real-time factor divides the capture duration by the loop duration.

| Sequence | Poses | Source Hz | Loop FPS | Real-time factor | Odom Hz | RGB skew ms | Depth skew ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fr1-desk | 613 | 29.99 | 3.17 | 0.105 | 3.45 | 13.6 / 24.1 | 17.0 / 27.3 |
| fr2-xyz | 3,669 | 29.99 | 5.07 | 0.169 | 5.18 | 54.4 / 102.7 | 57.4 / 105.5 |
| fr3-office | 2,585 | 29.65 | 4.06 | 0.137 | 4.16 | 40.6 / 73.0 | 43.5 / 76.3 |

On the same FR3 replay with the original transport (`fr3-online-yrijkna8`),
the median RGB skew was 11,707 ms and p95 was 14,054 ms. All 2,585
poses arrived. That run processed 4.30 FPS versus 4.06 with synchronization.
It measured 12.24 cm ATE and 18.00 dB PSNR. Run-to-run variation and
concurrent workloads limit causal attribution to the transport change.

### Run identifiers

| Sequence | SplatSLAM | MonoGS | GPU | SplatSLAM ROS 2 |
| --- | --- | --- | --- | --- |
| fr1-desk | `fr1-desk-online-u8c22nyk` | `native-fr1-desk-qvVoVaHt` | NVIDIA RTX A6000 | True |
| fr2-xyz | `fr2-xyz-online-0ex3eytk` | `native-fr2-xyz-i4Q63dcF` | NVIDIA RTX A6000 | True |
| fr3-office | `fr3-online-xr2ed0yq` | `native-ypJWgsav` | NVIDIA RTX A6000 | True |

The tests used two RTX A6000 cards with one online run per GPU. Both
systems used the same set of images for each pair. The MonoGS FR3
reference was reused from the [earlier benchmark](monogs-native.md).
The standard runs used SplatSLAM `b35a533` or MonoGS `a34c53b`, with UniDepth
`ca501ce`. The FR1 validation recorded `216f717-dirty` during development.
The FR2 and FR3 validations used `14af0b9`. That revision guards the
pinned gsplat 0.1.3 tile table
when the number of intersections falls below the number of image tiles.
These runs do not establish RTX 4070 laptop performance.

## How to reproduce the runs

Start with the [validation setup](splatslam-validation.md). Only the
separate comparison needs the MonoGS submodule. Keep one workload per GPU
for timing and use a free ROS domain. For offline MonoGS scoring the
host needs Python 3.10+, NumPy and SciPy.

```bash
git submodule update --init --recursive -- MonoGS
```

Repeat the following for `fr1-desk`, `fr2-xyz` and `fr3-office`. The
validator downloads missing TUM data. The two launchers print unique
output directories. Set `splat_run` to the directory containing
`metrics.json` and `mono_run` to the directory containing `estimates.json`.

```bash
seq=fr3-office
gpu=0
ROS_DOMAIN_ID=81 ./scripts/validate-splatslam.sh --sequence "$seq" --gpu "$gpu"
./scripts/benchmark-monogs.sh "$gpu" native --sequence "$seq"
./scripts/evaluate-monogs.sh "$mono_run" "$gpu"
python3 tests/compare-splatslam-monogs.py --pair "$splat_run" "$mono_run"
```

Repeat `--pair` on the last command to aggregate multiple sequences. The
comparison rejects partial frame counts, incompatible evaluation settings,
different GPU models and the fixed-pose control. With complete run folders
it checks timestamp equality. With standalone reports it can only check
the aggregate coverage recorded by the scorers.

## What is compared

* Both online systems receive only the RGB index and images. UniDepthV2
  supplies metric depth and a fixed camera estimated from five images.
  The SplatSLAM mapper runs without MonoGS. The separate MonoGS adapter
  uses its standard RGB-D optimization, including exposure and local pose
  adjustment. Its input adapter bypasses sensor depth, calibration,
  reference-pose association and subsampling.
* SplatSLAM uses `splatslam-rgbd`, the TensorRT graph and a 60,000 Gaussian
  limit. MonoGS uses its PyTorch depth implementation. SplatSLAM has an
  independent DDS subscriber. MonoGS publishes in its isolated container
  and its frame-by-frame telemetry log is audited. MonoGS image
  publication depends on subscriptions. Its external DDS delivery was
  unmeasured. Loop speed and sampled
  device memory measure these complete pipelines. The timing boundaries
  differ, and the measurements cannot isolate rasterizer speed.
* ATE and ARE use the original online poses and one rigid alignment,
  without rescaling. RPE uses 30 RGB intervals, about one second on TUM.
  The shared renderer scores the final maps at revised poses with raw map color. PSNR, SSIM and LPIPS include
  training views. Reference poses and depth enter only during offline
  geometry and trajectory evaluation. See the [scoring guide](splatslam-evaluation.md).
* The standard tables include one run per system per sequence. The results measure these
  particular runs and cannot establish statistical significance.

## Live camera test

```bash
python3 tests/stress-splatslam-ros.py --gpu 0
python3 tests/stress-splatslam-ros.py --summarize "$stress_run" --score-motion
```

Set `stress_run` to the folder printed by the first command. After 30
warmup poses on a repeating static view, a separate process publishes
750 consecutive FR3 frames at their original spacing, about 29.67 Hz.
It matches odometry by sensor stamp and times the interval from RGB
publication to odometry callback on the same host clock. Delayed poses
after the last input count toward latency. This excludes camera hardware
latency. Only the second command reads the original reference trajectory.

| Live FR3 measurement | Original transport | Synchronized transport |
| --- | ---: | ---: |
| Moving frames with a pose | 116 / 750 | 75 / 750 |
| Pose estimates per second of source motion | 4.60 | 2.97 |
| Median camera-to-odometry delay | 12,849 ms | 286 ms |
| p95 camera-to-odometry delay | 16,033 ms | 556 ms |
| Longest gap in source frame intervals | 178 | 17 |
| Time from source stop to last pose | 14.10 s | 0.53 s |
| Selected-frame online ATE | 105.87 cm | 41.15 cm |
| Selected-frame online ARE | 45.75° | 17.40° |

The two live runs selected different frames. Their trajectory errors
describe those subsets only. The original transport queued predictions
in Docker pipes. A private acknowledgement now gates acquisition of the
next live frame. The live queue keeps only the latest image after startup.
The tracker still cannot process a 30 Hz camera at full rate. Full dataset
replays retain every image and are measured separately.

### Live speed and accuracy

The same warmup and motion protocol was repeated with these settings.
Each row has one run. The faster settings change both the time between
selected frames and which frames enter mapping. The table includes
every successful setting tested. The initial 20-update run had a shell
error at shutdown after the launcher changed. Its complete rerun is used.

| Max updates | Motion prior | Poses / 750 | Hz | Median / p95 ms | ATE cm | ARE ° |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 100 | off | 75 | 2.97 | 286 / 556 | 41.15 | 17.40 |
| 100 | raster | 52 | 2.06 | 581 / 688 | 26.13 | 10.62 |
| 60 | smooth | 85 | 3.37 | 274 / 495 | 18.35 | 7.57 |
| 40 | raster | 80 | 3.17 | 346 / 533 | 64.15 | 28.06 |
| 40 | smooth | 94 | 3.72 | 201 / 589 | 32.77 | 14.60 |
| 40 | last | 99 | 3.92 | 184 / 530 | 26.04 | 11.51 |
| 20 | last | 142 | 5.63 | 131 / 412 | 48.79 | 20.26 |
| 12 | last | 167 | 6.62 | 115 / 380 | 72.65 | 33.67 |

For a live camera the 60-update smooth prior had the lowest selected-frame
ATE in this test. Use `--tracking-steps 60 --motion-prior smooth` with
`--rgb-topic /camera/image_raw` or with the stress command. The 12-update
run had the shortest median delay and the highest ATE of the synchronized
settings. The live launcher keeps its existing 100-update default.

### Optional pose search for large frame gaps

`--motion-prior raster` uses additional renders when consecutive inputs
are at least 1/15 s apart. It scores stationary and constant-velocity
hypotheses, then searches four scales of translation and rotation at
quarter resolution. It compares rendered color and depth with the current
RGB image and UniDepthV2 prediction, penalizing low overlap. The normal
full-resolution differentiable tracker refines the chosen pose. The
mapper may check overlap earlier while building its first window. All
keyframe decisions remain independent of reference data. This option
is excluded from the standard full replays. The two FR3 live tests with
this option used SplatSLAM `54174c5`. Its extra renders cost time, and
neither tested budget outperformed 60 updates with smooth motion on
latency or selected-frame ATE.
