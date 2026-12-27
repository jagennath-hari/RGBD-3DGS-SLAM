# Comparing SplatSLAM and MonoGS across datasets

## How to reproduce the runs

Start with the [validation setup](splatslam-validation.md). Only the
separate comparison needs the MonoGS submodule. Keep one workload per GPU
for timing and use a free ROS domain. For benchmark preparation and
scoring the host needs Python 3.10+, NumPy, SciPy and Pillow.

Use the full TUM Freiburg 1 Desk, Freiburg 2 XYZ and Freiburg 3 Office
recordings. The validator downloads missing TUM data. The second dataset
uses both P003 and P006 from TartanAir V2 ArchVizTinyHouseDay, Data_easy.
Provide the original left front RGB, depth and pose files plus
`imu/cam_time.npy` from each trajectory. The latter contains camera times.
No inertial measurements are used.

```bash
git submodule update --init --recursive -- MonoGS
python3 scripts/prepare-tartanair.py /path/to/ArchVizTinyHouseDay/Data_easy
```

The adapter retains the middle 480 rows of every 640 × 640 image. This
keeps the horizontal field of view and avoids resizing. Offline scoring
uses the [TartanAir V2 pinhole model](https://tartanair.org/modalities.html)
with a 320 px focal length and the cropped principal point (320, 240).
The adapter converts forward/right/down to optical camera axes and
exports metric poses in an east/north/up world. The shared TUM depth
format stores 5,000 units per metre. Depth over 13.107 m is excluded from
both systems' reference geometry, affecting 5.87% of P003 and 1.57% of
P006 pixels. The reference check projects pixels into the next view.
Median absolute axial depth differences were 0.78 mm and 0.86 mm on the
sampled grid, respectively. This checks the conversion, independent of SLAM.

Run the following once for each of `fr1-desk`, `fr2-xyz`, `fr3-office`,
`ta-house-p003` and `ta-house-p006`. The two launchers print unique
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
  and its frame-by-frame telemetry log is audited. Loop speed and sampled
  device memory measure these complete pipelines. The timing boundaries
  differ, and the measurements cannot isolate rasterizer speed.
* ATE and ARE use the original online poses and one rigid alignment,
  without rescaling. RPE uses 30 RGB intervals, about one second on TUM
  and three seconds on TartanAir. The shared renderer scores the final
  maps at revised poses with raw map color. PSNR, SSIM and LPIPS include
  training views. Reference poses and depth enter only during offline
  geometry and trajectory evaluation. See the [scoring guide](splatslam-evaluation.md).
* Both TartanAir trajectories share one synthetic environment. Each
  sequence contributes one run per system. The results measure these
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
