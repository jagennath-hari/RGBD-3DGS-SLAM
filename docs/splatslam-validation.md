# Independent SplatSLAM test

This check runs [Alessandro Potenza's SplatSLAM](https://github.com/alepot55/SplatSLAM)
with [our incremental RGB-D changes](https://github.com/jagennath-hari/SplatSLAM/tree/feat/splatslam-metric-rgbd)
and UniDepthV2. It uses color images and timestamps to estimate a metric
trajectory and Gaussian map. The origin is the first camera. During replay,
the viewer and ROS output publisher read reference poses for the XY plot. The predictor
and mapper have no access to the reference file. Offline scoring uses both
reference poses and sensor depth.

## Run on a fresh machine

Use Linux x86_64, an NVIDIA GPU with its driver and `nvidia-smi`, Docker
Engine with Buildx and NVIDIA Container Toolkit, Git, Python 3, setsid (util-linux), tar and curl
or wget. Run as a regular user with Docker access. No desktop, ROS host
installation or calibration file is required.

```bash
git clone --recurse-submodules \
  https://github.com/jagennath-hari/RGBD-3DGS-SLAM.git
cd RGBD-3DGS-SLAM
./run.sh
```

A recursive clone checks out SplatSLAM and UniDepth at their pinned
commits. If you skipped that option, `./run.sh` initializes missing
submodules automatically.

For a metrics-only run on any supported machine, use `./run.sh --headless`.
This skips the viewer build, live map updates and browser launch. ROS 2,
map export and offline evaluation stay enabled. Share the `evaluation/report.json`
file printed at the end. Check that the run completed all 613 frames for FR1 Desk.

The first run downloads build dependencies, UniDepthV2 weights and missing
TUM data, compiles the CUDA extensions and builds a local TensorRT engine.
The default `trt-tuned-graph` uses FP16 and FP32 in the encoder and replays
inference with a CUDA graph. No manual conversion or INT8 calibration is
needed. The launcher uses GPU 0 by default and compiles for its CUDA
architecture when recognized. If detection fails it uses the project's
multi-architecture build. An explicit `TORCH_CUDA_ARCH_LIST` takes precedence.

After Docker finishes, the terminal shows UniDepthV2 download progress in
megabytes. Cached weights go straight to loading. TensorRT compilation shows
elapsed time because the builder does not report an overall percentage.
Mapping and scoring bars use actual frame and depth-pair counts. Detailed
messages remain in the validation directory.

Run `./run.sh` again to reuse Docker layers, data, weights and TensorRT
plans. Each invocation builds each image once and uses the same image IDs
for checks, replay and scoring. To test a clean Docker build, use
`./run.sh --fresh-build`. This pulls base images and bypasses cached layers.
BuildKit may reuse package downloads. Keep the machine plugged in and close
other GPU workloads for comparable timing and memory measurements.

The launcher keeps a separate directory under `output/validation/` for
each invocation. It prints its name at startup. A successful run includes
the following steps.

1. Prepare TensorRT and check inference. On a desktop, the launcher builds
   the [Viser dashboard](splatslam-viewer.md) and opens the local URL in
   the default browser before mapping. Enable WebGL 2 and hardware acceleration. For a headless benchmark including the full CUDA test
   suite, use `./scripts/validate-splatslam.sh` instead of `./run.sh`.
2. Replay every RGB image with `splatslam-rgbd` and TensorRT. The predictor
   buffers five frames for intrinsics and processes them again. The first
   pose is identity. The mapper estimates all subsequent poses by rendering
   RGB and axial depth. Exposure fitting and local bundle adjustment are on.
3. Verify all timestamps, poses, revisions, map counts and updates against
   the RGB index. A missing frame or an incomplete map fails the audit.
4. Export a 3DGS PLY and two camera trajectories. Evaluate RGB, trajectory
   and surfaces using the available offline references. For the standard
   test keep the whole downloaded TUM directory, including the references.

FR1 Desk is the default and shortest supported sequence with **613 RGB frames**.
The other options are `--sequence fr2-desk`, `--sequence fr2-xyz` and
`--sequence fr3-office`. Validation includes ROS 2 and a separate CPU subscriber.
Use an idle ROS domain, for example by prefixing the command with
`ROS_DOMAIN_ID=81`. For concurrent runs use different domains. The observer
rejects unknown stamps or duplicate samples. Use `--no-ros` to disable both
publishing and observation. The mapping input stays RGB-only.
See [TUM results](tum-comparison.md) for the separate MonoGS comparison. The optional
`--motion-prior raster` tests pose hypotheses with downsampled RGB-D
renders when successive timestamps are at least 1/15 second apart.
The experimental [`--motion-prior orb-pnp`](orb-pnp.md) uses matched
features and predicted depth to initialize Gaussian tracking. Its maximum
is 60 pose updates per tracked frame. Override it with `--tracking-steps N`.
Use `--stride 8` to test dropped frames. The audit checks every selected
timestamp, starting at RGB row zero. Coverage refers to the selected rows.
The standard benchmark leaves the motion prior off.

## Stop early and keep the metrics

After you see `Frame 0` or later, press **Ctrl+C once**. Keep the terminal
open while queued frames finish, the map is saved and offline scoring runs.
The command prints the number of saved frames, loop FPS, peak device memory,
PSNR, SSIM, LPIPS and, when there is enough reference data, ATE, ARE and
geometry scores. The report explains skipped scores. A short trajectory
may have too few distinct camera positions for rigid alignment.

An interrupted validation exits with status 130 after writing its report.
Only an explicit stop permits a shorter replay. All saved timestamps must
match the beginning of the sequence. Interrupted runs are excluded from
full-sequence comparisons. Running the command again starts a new replay.
Stopping the initial build, check or download leaves no mapped frames to score.
Ctrl+C during scoring finishes the current image or depth pair and saves
the available scores. The report distinguishes mapped frames from scored
views. A forced kill can prevent saving. If the map and `metrics.json` are present, you can
[run offline evaluation again](splatslam-evaluation.md).

## Inspect the results

| Location inside the validation folder | What to check |
| --- | --- |
| `revision.txt`, `gpu.csv` | Parent commit, GPU model, driver and installed device memory |
| `images.txt` | Docker image IDs for UniDepthV2 and SplatSLAM in that order |
| `check.log`, `replay.log` | Startup, TensorRT engine selection, test output and replay progress |
| `viewer.log`, `scoring.log` | Dashboard startup when enabled and offline evaluation diagnostics |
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
  format, and use the [ROS instructions](inputs.md#ros-2-and-camera-input).
  To exercise the ROS path without a camera, run
  `./tests/integration/camera.sh /path/to/640x480.png` on a free GPU 0.
  It publishes a repeated image on test domain 87 with fresh timestamps.
  Set `SPLATSLAM_TEST_DOMAIN` to an unused domain if needed. This is a
  transport check. A moving physical camera requires separate validation.
