# Independent SplatSLAM test

This check runs [Alessandro Potenza's SplatSLAM](https://github.com/alepot55/SplatSLAM)
with [our incremental RGB-D changes](https://github.com/jagennath-hari/SplatSLAM/tree/feat/splatslam-metric-rgbd)
and UniDepthV2. It uses color images and timestamps to estimate a metric
trajectory and Gaussian map. The origin is the first camera. Reference
poses and sensor depth are available only to the offline scoring container.

## Run on a fresh machine

Use Linux x86_64, an NVIDIA GPU with its driver and `nvidia-smi`, Docker
Engine with Buildx and NVIDIA Container Toolkit, Git, Python 3, tar and curl
or wget. Run as a regular user with Docker access. No desktop, ROS host
installation, calibration file or MonoGS checkout is required.

```bash
git clone --branch feat/splatslam-metric-rgbd https://github.com/jagennath-hari/RGBD-3DGS-SLAM.git
cd RGBD-3DGS-SLAM
git submodule update --init -- SplatSLAM UniDepth
./scripts/validate-splatslam.sh --sequence fr3-office --gpu 0
```

The first invocation downloads the build dependencies, UniDepthV2 weights
and missing TUM data. It compiles the CUDA extensions and builds a local
TensorRT engine. A later run can reuse those caches. Keep the machine
plugged in and close other GPU workloads for comparable timing and memory
measurements. For a 4070-only build you can set `TORCH_CUDA_ARCH_LIST=8.9`
before running the command. This reduces the architectures compiled.
It does not set a memory limit.

The launcher keeps a separate directory under `output/validation/` for
each invocation. It prints its name at startup. A successful run includes
the following steps.

1. Check inference and CUDA tracking and mapping without dataset input.
2. Replay every RGB image with `splatslam-rgbd` and TensorRT. The predictor
   buffers five frames for intrinsics and processes them again. The first
   pose is identity. The mapper estimates all subsequent poses by rendering
   RGB and axial depth. Exposure fitting and local bundle adjustment are on.
3. Verify all timestamps, poses, revisions, map counts and updates against
   the RGB index. A missing frame or an incomplete map fails the audit.
4. Export a 3DGS PLY and two camera trajectories. Evaluate RGB, trajectory
   and surfaces using the available offline references. For the standard
   test keep the whole downloaded TUM directory, including the references.

Use `--sequence fr1-desk` for a shorter full run or `--sequence fr2-xyz`
for a longer one. The default includes ROS 2 and a separate CPU subscriber.
Use an idle ROS domain, for example by prefixing the command with
`ROS_DOMAIN_ID=81`. For concurrent runs use different domains. The observer
rejects unknown stamps or duplicate samples. Use `--no-ros` to disable both
publishing and observation. The mapping input stays RGB-only.
See [TUM results](tum-comparison.md) for the separate MonoGS comparison. The optional
`--motion-prior raster` tests pose hypotheses with downsampled RGB-D
renders when successive timestamps are at least 1/15 second apart.
The standard benchmark leaves the motion prior off.

## Inspect the results

| Location inside the validation folder | What to check |
| --- | --- |
| `revision.txt`, `gpu.csv` | Parent commit, GPU model, driver and installed device memory |
| `check.log`, `replay.log` | Startup, TensorRT engine selection, test output and replay progress |
| `samples.csv`, `peak-device-mib.txt` | Whole-device sampling every 500 ms through checks, replay and scoring |
| `audit.json` | Frame counts, map edits, loop FPS, real-time factor, per-topic delivery counts, missing samples and timing |
| `ros-receipts.csv` | Subscriber times from the host monotonic clock paired with source stamps or frame indices |
| `*-online-*/metrics.json` | Fork and model revisions, settings, device, stage timings and last-frame check |
| `*-online-*/evaluation/report.json` | Aggregate offline trajectory, rendering and surface results |
| `*-online-*/evaluation/` | Map, original and corrected TUM trajectories, plots |

The real-time factor divides the time spanned by the camera timestamps by
the mapping loop duration. A factor of 1 means the loop kept pace on average.
Dataset replay retains every frame and runs at processing speed. In
`ros_delivery`, `delivery_skew_ms` measures the absolute difference between
receipt of a pose and its matching RGB or depth. This measures dashboard
synchronization. For camera-to-odometry latency, use the live stress test
described in the [comparison](tum-comparison.md).

On Freiburg 3 office, expect **2,585 frames and 2,584 tracked poses after
initialization**. The [integration tests](splatslam-integration-results.md) measured
12.27 cm online ATE and 17.82 dB PSNR on an RTX A6000. The
[earlier comparison](monogs-native.md) measured 12.74 cm and 17.66 dB.
Use these observations as a reference when interpreting your results. Floating-point reductions, hardware and TensorRT tactics can
change the result. The system performs local camera refinement without
global loop closure. The image metrics include training views.

The independent tester can record the command, revision, whether the run
finished, visual observations, failures and the files above. The validation
command never uploads a result. Device-wide sampling includes other
processes and can miss short peaks. The mapping peak alone cannot establish
a cold-start VRAM requirement. A laptop RTX 4070 needs its own test.

## Troubleshooting

- **Docker cannot see the GPU.** Check `nvidia-smi`, `docker info` and
  `docker buildx version` as the same user. Check the Container Toolkit
  configuration before troubleshooting SLAM.
- **CUDA build exhausts system RAM.** Try `MAX_JOBS=1`. Record whether a
  memory error occurred during compilation, TensorRT plan creation,
  inference, mapping or evaluation.
- **An interrupted download or missing frames.** Check that the selected
  TUM directory contains `rgb.txt` and every referenced image. Move an
  incomplete directory aside before retrying the download.
- **No trajectory score.** Check the dataset's `groundtruth.txt`. A copy
  with just RGB images can still map. A live recording can be exported
  with [the CPU export command](splatslam-evaluation.md).
- **No ROS messages.** Match the ROS domain, check the topic name and image
  format, and use the [ROS instructions](../docker/README.md#ros-2-and-camera-input).
  To exercise the ROS path without a camera, run
  `./tests/test-splatslam-ros.sh /path/to/640x480.png` on a free GPU 0.
  It publishes a repeated image on test domain 87 with fresh timestamps.
  Set `SPLATSLAM_TEST_DOMAIN` to an unused domain if needed. This is a
  transport check. A moving physical camera requires separate validation.
