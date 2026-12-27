# Docker deployment

Linux x86_64 with an NVIDIA GPU. Install Docker Engine with Buildx and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
on the host. Run the launcher as your regular user with Docker access, without
sudo. No host CUDA toolkit, Python environment, Conda, or ROS installation is
needed for mapping. Validation and offline evaluation use host Python 3.
A compatible NVIDIA driver is required to run SLAM.

There are two independent multi-stage builds. [SplatSLAM](#online-splatslam)
uses CUDA 11.8 and Nerfstudio for incremental mapping. The MonoGS stack
uses Ubuntu 22.04, CUDA 12.1.1, Python 3.10, ROS 2 Humble,
PyTorch 2.4.1, torchvision 0.19.1 and xformers 0.0.28.post1. This meets UniDepth's
PyTorch minimum and uses PyTorch's [CUDA 12.1 version pairing](https://pytorch.org/get-started/previous-versions/).
It does not target GPUs requiring newer CUDA/PyTorch, such as Blackwell.

## Online SplatSLAM

For a complete FR1 Desk replay, run `./run.sh` from the repository root.
It initializes the required submodules, builds the images with Docker's
default local builder and opens PlotJuggler on a supported desktop.
The dashboard shares ROS 2 layers with the predictor and skips PyTorch
and TensorRT. The mapper uses a separate CUDA 11.8 environment.

For standalone developer checks and replay without the dashboard, only
the SplatSLAM and UniDepth submodules are required.

```bash
git clone --branch feat/splatslam-metric-rgbd https://github.com/jagennath-hari/RGBD-3DGS-SLAM.git
cd RGBD-3DGS-SLAM
git submodule update --init -- SplatSLAM UniDepth
./scripts/start-splatslam.sh --check --profile splatslam-rgbd
./scripts/start-splatslam.sh --profile splatslam-rgbd
```

The launcher builds two images. The `unidepth` target in the
[shared Dockerfile](Dockerfile) reuses the CUDA 12.1 base and skips the
MonoGS extension builder. The [mapper image](splatslam/Dockerfile) contains
the incremental fork of [Alessandro Potenza's SplatSLAM](https://github.com/alepot55/SplatSLAM).
Both run on the same GPU with your UID/GID and dropped capabilities.
A pipe carries timestamped RGB, predicted depth and estimated camera intrinsics.
The mapper has no dataset mount. No display or host ROS environment is required.

- `--build-only` builds the images without inference or training.
- `--check` runs UniDepthV2 on synthetic input and checks the stream, CUDA
  compositing, six-axis camera gradients, RGB and depth tracking, visibility,
  optimizer state and bounded mapping. No dataset
  is needed. Weights download at first use.
- `--gpu 1` selects device 1 for both containers. The default is 0.
- `--cache` sets the mapper cache (default `.cache/splatslam`). The separate
  `--depth-cache` defaults to `.cache/docker` to reuse existing UniDepth weights.

The `unidepth-trt` image adds ONNX and TensorRT to the predictor.
The default `trt-tuned-graph` uses a level 5 TensorRT encoder and captures the fixed-shape
depth and camera prediction in a CUDA graph. The graph requires a 640×480
RGB frame. The benchmark runs the selected profile and two PyTorch controls
on identical frames. See [TensorRT tuning](../docs/tensorrt-tuning.md)
for precision choices, timing and trajectory measurements.

```bash
./scripts/start-splatslam.sh --check --depth-backend trt-tuned-graph
./scripts/start-splatslam.sh --benchmark-depth --depth-backend trt-tuned-graph --frames 128 --stride 20
./scripts/start-splatslam.sh --depth-backend trt-tuned-graph
```

Use `--depth-backend pytorch` for the original upstream autocast policy or
`--depth-backend fp32` to disable it. Both use the smaller `unidepth` image.

Plans are executable GPU artifacts. Keep the writable `--depth-cache` local
and trusted. The first run exports a temporary ONNX graph and builds a plan
under `.cache/docker/tensorrt/`. The build can use more memory than inference.
A 1 GiB builder workspace limit does not cap total GPU memory. Plans are keyed
by the selected precision groups, graph source, weights, UniDepth revision,
PyTorch, TensorRT, input shape, GPU UUID and driver version. Remove the affected
local plan to rebuild after a load failure. There is no silent fallback.
See [the precision study](../docs/unidepth-precision.md) for the other profiles,
operation group tests and full replay results.

### Datasets

Select a sequence with `--sequence`. The launcher downloads missing TUM
archives under `data/`. Change that parent with `--data DIR`.

| Name | Folder | RGB frames |
| --- | --- | ---: |
| `fr3-office` (default) | `rgbd_dataset_freiburg3_long_office_household` | 2,585 |
| `fr1-desk` | `rgbd_dataset_freiburg1_desk` | 613 |
| `fr2-xyz` | `rgbd_dataset_freiburg2_xyz` | 3,669 |

For a custom sequence use `--sequence-dir DIR` with 640 × 480 images in
`DIR/rgb/` and a `DIR/rgb.txt` containing increasing timestamps in seconds
and relative image paths. Blank lines and comments beginning with # are allowed.

```text
0.000000 rgb/000000.png
0.033333 rgb/000001.png
```

Only the RGB folder and index are mounted read-only into the predictor.
The mapper receives the resulting stream over stdin. A local RGB-only copy
works even if the TUM archive also contains reference depth and poses.

### ROS 2 and camera input

```bash
# Publish a complete RGB replay
./scripts/start-splatslam.sh --ros --sequence fr3-office

# Or subscribe to a live sensor_msgs/msg/Image
./scripts/start-splatslam.sh --rgb-topic /camera/image_raw
```

Both commands select `splatslam-rgbd` by default. The predictor accepts
`rgb8` and `bgr8` at 640 × 480 with strictly increasing header timestamps.
Use a fixed lens. The first five observations estimate intrinsics.
There is no live dataset mount or subscription to calibration, poses or depth.
The input subscription uses best effort and a queue of one to bound latency.
After the five-frame startup, the predictor waits for the current pose to
be published before accepting the latest live image. Older live images
can be dropped. Dataset replay processes all frames
unless explicitly subsampled. Stop a live recording with Ctrl-C and let
the mapper finish writing the run, or set `--frames N`.

For ROS, two containers share the host network and IPC namespace for Fast DDS.
They use the UniDepth image for camera input and a separate CPU publisher
that reads the mapper's binary output. The mapper has no DDS connection.
A private per-run Unix socket returns only the frame index and stamp to the
predictor after pose publication. RGB, depth and camera information are
released for that stamp. Replay can compute one prediction ahead. The
acknowledgement confirms publication, while `validate-splatslam.sh`
independently measures receipt through DDS.
Set the same `ROS_DOMAIN_ID` in all terminals. The default is 0.
Use `--viewer plotjuggler` to launch the dashboard and enable publishing
together, or run the [standalone viewer](../docs/splatslam-viewer.md)
before the replay. The optional viewer requires the PlotJuggler submodule,
a local X11 or XWayland display and xauth.

| Topic | ROS 2 type | Content |
| --- | --- | --- |
| `/splatslam/rgb` | sensor_msgs/Image | RGB8 input |
| `/splatslam/depth` | sensor_msgs/Image | Predicted axial depth in metres, 32FC1 |
| `/splatslam/camera_info` | sensor_msgs/CameraInfo | Estimated intrinsics |
| `/splatslam/odom` | nav_msgs/Odometry | Camera pose, no velocity estimate |
| `/tf` | tf2_msgs/TFMessage | `map` to `splatslam_camera_optical` |
| `/tf_static` | tf2_msgs/TFMessage | `map` to `splatslam_z_up` for the PlotJuggler orbit camera |
| `/splatslam/path` | nav_msgs/Path | Up to 4,096 recent online poses |
| `/splatslam/points` | sensor_msgs/PointCloud2 | Colored Gaussian centers, every fifth frame and on keyframes |
| `/splatslam/trajectory_xy` | geometry_msgs/Point | Estimated map position, plotted as X vs Y in metres |
| `/splatslam/trajectory_xy/ground_truth` | geometry_msgs/Point | Time-matched reference position in the same frame, when available |
| `/splatslam/metrics/*` | std_msgs/Float64 | Frame rate, stage timings, losses, counts and device memory |

The map axes coincide with the first optical frame (right, down, forward).
During ROS replay, only the CPU output publisher gets a read-only mount of
`groundtruth.txt` if present. It aligns the reference to the first matched
estimate for the XY overlay. Neither inference nor mapping receives these poses.
PlotJuggler displays the path and cloud with axes right, forward and up
using the static transform. The original messages stay in `map`.
The pose published for each frame includes any adjustment made to it in
that step. Later revisions of older poses are recorded in the trajectory
log. Use the final TUM export for the revised path. Synchronize images and
poses by header stamp.

### Full sequence and optimization budgets

The default command processes all 2,585 RGB timestamps in order, including
the last frame. Frame selection and computation are independent.

| Option | Default | Meaning |
| --- | ---: | --- |
| `--start` | 0 | First RGB row, counting from zero after comments |
| `--stride` | 1 | Distance between selected rows. A stride of 3 selects rows 0, 3, 6 and so on. Skipping frames makes tracking harder. |
| `--frames` | All | Optional limit for a short debug replay |
| `--profile` | `splatslam-rgbd` with ROS, `splatslam` otherwise | Use `splatslam-rgbd` for joint pose, exposure and map updates, `splatslam-window` for configurable joint updates or `splatslam-keyframes` for single-view replay. |
| `--exposure` | On in `splatslam-rgbd` | Fit log gain and bias to the current image and optimize active keyframe exposures. Optional in `splatslam-window`. |
| `--local-ba` | On in `splatslam-rgbd` | Update the three newest keyframe poses jointly with the map, anchoring frame zero. Optional in `splatslam-window`. |
| `--motion-prior` | Off for keyframe profiles | `last` uses the last pose change. `smooth` estimates motion over up to five changes. `regularized` also penalizes deviations during tracking. The original `splatslam` profile already uses `last`. With `splatslam-rgbd`, those three choices are live-only. Both replay and live tracking support `raster`, which searches coarse Gaussian renders for gaps of at least 1/15 s and allows earlier keyframe checks. |
| `--rotation-keyframes` | Off | After filling the active window, allow a keyframe when rotation from the last keyframe exceeds 0.1 rad and at least five frames have passed. The usual translation rule stays active. |
| `--seed-spacing` | 8 | Pixel spacing of the Gaussian insertion grid. Smaller values increase the number of candidate points. All selected RGB frames still run through tracking and mapping. |
| `--near-plane` | 0.01 | Tracking cutoff in metres. Use 0.2 to match MonoGS. |
| `--stable-projection` | Off | Differentiate the clamped projected footprint in the pose-only CUDA pass. |
| `--adaptive-seeds` | Off | Scale new Gaussians by local three-neighbor spacing and predicted scene depth. |
| `--densify` | Off | Use accumulated RGB-D screen gradients to clone small Gaussians and split large ones. |
| `--raster-overlap` | Off | Use per-Gaussian contributions to decide keyframe overlap and eviction. |
| `--scheduled-pruning` | Off | Use depth support to protect surfaces during opacity resets and cap scheduled online deletions at 2% per pass. |
| `--tracking-steps` | 12 | Maximum Adam updates for camera motion per frame after the first. Defaults to 100 for all three keyframe profiles. |
| `--fixed-camera` | Off | Use one UniDepthV2 camera for the full sequence. Average predictions from the first five selected RGB frames or all available frames for a shorter replay. |
| `--mapping-steps` | 4 | Gaussian updates per incoming frame, with 60 additional updates on the first frame. In all three keyframe profiles the first frame gets 1,050 updates and ordinary frames default to one. |
| `--keyframe-steps` | Profile dependent | Total updates on each later keyframe. Defaults to 10 for either joint profile or 150 for `splatslam-keyframes`. Must cover `--mapping-steps`. |
| `--steps` | Unset | Legacy total mapping budget for explicit `--frames` runs. Replaces the per-frame budget including warmup. The earliest frames receive any remainder. |

All SplatSLAM profiles run without MonoGS. The launcher still accepts
`monogs-native`, `monogs-window` and `monogs` as aliases for
`splatslam-rgbd`, `splatslam-window` and `splatslam-keyframes`, respectively.
Without ROS the default remains `splatslam`.

Use `./scripts/start-splatslam.sh --profile splatslam-rgbd` to run the
[benchmark preset](../docs/monogs-native.md) with exposure adjustment,
local bundle adjustment, a 20 cm tracking cutoff, corrected projection
gradients, raster overlap and keyframe-only insertion. This preset samples
1/32 of eligible pixels at initialization and 1/128 on subsequent keyframes.
It applies MonoGS-style density and reset thresholds instead of the
selective pruning policy. All three keyframe profiles enable
`--fixed-camera` and use per-frame budgets, so `--steps` is unavailable.
Only intrinsics are fixed by `--fixed-camera`.

Use `./scripts/start-splatslam.sh --profile splatslam-window` for the
[earlier joint keyframe experiment](../docs/monogs-profile.md).

The six refinement options above require `splatslam-keyframes` or `splatslam-window`.
They are independent. See the [full-sequence experiments](../docs/splatslam-refinements.md)
for the measured combinations and reproduction commands.

See the [motion and map density experiments](../docs/monogs-optimization.md)
for the accuracy and timing tradeoffs. The motion prior uses only earlier
poses estimated by Gaussian rasterization. Every pose after initialization
still requires RGB and UniDepthV2 depth supervision.

The first frame defines the world origin. Each later image gets one depth
prediction and one output pose. At the default `--tracking-steps 12`, the
tracker can refine its pose estimate 12 times against the same RGB and
predicted depth. It scores the final correction with one more render and
keeps the lowest supported loss. See the [tracking benchmarks](../docs/raster-tracking.md).

With `--fixed-camera` the predictor buffers up to five images before the
first mapping update. It processes those images again with the shared
camera and uses its rays for every subsequent depth prediction. The predictor replays every buffered image. Both tracker and mapper receive the same intrinsics. This
mode assumes a fixed lens. See the [MonoGS comparison](../docs/monogs-comparison.md)
for the evaluation protocol and accuracy results.

In the default run the mapper
performs 10,400 updates. Both pose tracking and mapping use RGB and predicted
depth. The launcher accepts `--mode rgbd` for compatibility.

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
| `metrics.json` | Revisions, frame and update counts, GPU usage, median stage times excluding startup, final-frame reconstruction and agreement with UniDepthV2 |
| `last-frame.png` | Final input image on the left and reloaded map render on the right |
| `last-frame-depth.png` | UniDepthV2 prediction on the left and rendered depth on the right, black to white over 0–5 m |
| `last-frame-depth-m.npy` | Rendered float32 axial depth in metres, zero where invalid or opacity below 0.5 |
| `packages.txt` | Mapper Python dependencies |

The last frame provides a reload check. In `splatslam-rgbd` it can be a
non-keyframe, in which case only the active window receives map updates. Depth agreement uses valid predictions and render opacity ≥ 0.5.
Coverage reports the fraction scored. These measurements cannot establish
absolute depth or pose accuracy. See the [online design and measurements](../docs/splatslam.md#incremental-rgb-d-mapping).

Use [export and offline scoring](../docs/splatslam-evaluation.md) to create
a Gaussian PLY, TUM trajectories, plots and a quality report. Set `run` to the
completed run folder. The standalone geometry action requires a supported
TUM dataset with reference depth and poses. These inputs are mounted
read-only in a separate scoring container.

```bash
./scripts/evaluate-splatslam.sh geometry "$run" > "$run/geometry.json"
```

The [Dockerfile](splatslam/Dockerfile) installs the [locked dependencies](splatslam/requirements.lock)
and compiles gsplat 0.1.3 and the SplatSLAM RGB-D tracker in separate layers
of the CUDA development stage. The runtime copies the virtual environment and
both compiled extensions into a CUDA base image. BuildKit caches the compiler
layers independently of changes to the Python plugin and
experiment scripts. `MAX_JOBS` limits compiler parallelism. The default
`TORCH_CUDA_ARCH_LIST` includes SM 8.6 and 8.9. To build only for an RTX 4070,
use `TORCH_CUDA_ARCH_LIST=8.9 ./scripts/start-splatslam.sh`. Operating system
packages still come from the Ubuntu repositories. The [architecture review](../docs/splatslam.md)
explains why the two Python environments are separate.

## MonoGS build and run

From the repository root:

```bash
git submodule update --init --recursive
./scripts/start.sh --headless
```

The default config subscribes to the ROS camera topics in `config/ros.yaml`.
Edit that file to match your camera. The launcher uses host networking, so DDS
shares the host network. Match `ROS_DOMAIN_ID` and `RMW_IMPLEMENTATION` to your
ROS deployment. Host camera drivers may publish topics independently; direct
USB/RealSense passthrough is not configured by this launcher.
The container also uses `--pid host` and `--ipc host`, sharing the host process
and IPC namespaces and host shared memory. There is no separate `--shm-size` setting.

For the existing GUI, run from an X11 or XWayland desktop with `xauth` installed:

```bash
./scripts/start.sh --gui
```

The launcher copies the current X11 authentication cookie into a temporary file
and removes it on exit. It does not change global X server permissions. Native
Wayland and remote desktop forwarding are not configured.

## PlotJuggler viewer

PlotJuggler runs inside Docker; no host PlotJuggler installation is required.
Use the same X11/XWayland desktop and host `xauth` setup as the Open3D viewer:

```bash
git submodule update --init PlotJuggler
./scripts/start.sh --viewer plotjuggler --config config/tum.yaml
```

For live ROS input, omit `--config` or select `config/ros.yaml`. Viewer choices
are `--viewer none` (default), `--viewer open3d` (equivalent to `--gui`) and
`--viewer plotjuggler`. Display options follow command-line order; the last one
wins. With PlotJuggler selected, MonoGS always runs with `--headless`.

The launcher selects the `plotjuggler` target built on top of the SLAM
runtime. `PlotJuggler/` is an upstream submodule pinned to release
4.2.3. The image installs that version's official Linux Debian package instead
of compiling Qt and the full application from source. The package includes an
isolated Qt runtime. `config/plotjuggler/releases.env` pins SHA256 digests for
the application, ROS CDR parser and ROS 2 Topic Subscriber plugins. The plugin
bundle includes its Humble implementation; older PJ3 ROS plugins are not used.
The Docker build checks the app version against the submodule's `versions.env`.
Updating the submodule alone does not rebuild its source: update the release
artifact pins together when selecting another PlotJuggler release.

The default layout at `config/plotjuggler/monogs.pj4.xml` starts ROS streaming.
The first tab shows the colored Gaussian centers, trajectory as RGB coordinate
frames, input RGB image and a metric-depth heatmap (initial range 0–5 metres;
adjust Near/Far in the depth layer for larger scenes). The second tab plots ATE,
frame rate, frontend timing, tracking loss, Gaussian count and frame/keyframe
progress. Coordinate frames use all three axes rather than a single arrow;
these are axis triads, not camera frustums.

| Topic | Message / units | Meaning |
| --- | --- | --- |
| `/monoGS/cloud` | `sensor_msgs/PointCloud2` | Gaussian centers and colors, on map updates |
| `/monoGS/trajectory` | `nav_msgs/Path` | Estimated camera poses in the `map` frame |
| `/monoGS/rgb` | `sensor_msgs/Image`, `rgb8` | Current RGB frame used by tracking |
| `/monoGS/depth` | `sensor_msgs/Image`, `32FC1` | Depth supplied to SLAM, in metres; UniDepth predictions for TUM |
| `/monoGS/metrics/ate_rmse_m` | `std_msgs/Float64`, metres | Aligned keyframe trajectory translation RMSE |
| `/monoGS/metrics/fps` | `std_msgs/Float64`, Hz | Processed-frame rate, including waits between frontend steps |
| `/monoGS/metrics/data_ms` | `std_msgs/Float64`, ms | Frame loading, depth inference/cache read and camera construction |
| `/monoGS/metrics/tracking_ms` | `std_msgs/Float64`, ms | Pose tracking, synchronized with CUDA |
| `/monoGS/metrics/frontend_ms` | `std_msgs/Float64`, ms | Active frontend work through tracking; excludes later mapping requests, ATE plotting and waits |
| `/monoGS/metrics/tracking_loss` | `std_msgs/Float64` | Final tracking-iteration loss; not an accuracy percentage |
| `/monoGS/metrics/gaussian_count` | `std_msgs/Float64` | Gaussian count from the latest backend synchronization |
| `/monoGS/metrics/keyframe_count` | `std_msgs/Float64` | Current keyframe count |
| `/monoGS/metrics/frame_idx` | `std_msgs/Float64` | Current processed frame index |

ATE telemetry is computed independently of result-file saving, every five
keyframes and once at completion. It needs at least three nondegenerate poses
and is available for TUM, Replica and EuRoC, which provide ground truth. Live
camera sessions do not publish a fabricated ATE value. Alignment matches the
existing evo evaluation: rigid alignment for RGB-D, with scale correction for
monocular runs. Samples represent the current keyframe trajectory, not an
unaligned instantaneous error for every image.

`Telemetry` in `config/tum.yaml` and `config/ros.yaml` controls publication:
`enabled`, `image_every_n_frames` (default 1), and `ate_every_n_keyframes`
(default 5), `history_csv` and the fallback `history_dir`. Image serialization is skipped unless a subscriber is present.
RGB and depth share a publication timestamp; scalar plots use arrival time.
Scalar topics retain their latest value for late subscribers. The layout uses
PlotJuggler's native maximum live buffer of 999 seconds (16 minutes 39 seconds).
This remains a rolling window and also applies to images and clouds, subject
to the viewer's existing memory limits. The unmodified viewer does not provide
unlimited live scalar history.

MonoGS also saves every published metric to `metrics.csv` in the run's results
directory, independently of the live buffer. Load that CSV in PlotJuggler to
review the full run after it finishes. Its `time` column is elapsed seconds;
rows hold the latest known metric values between updates, with `nan` before a
metric's first observation. CSV history is written when
`Telemetry.history_csv` is true (the default). If result-file saving is disabled,
a unique telemetry directory is created beneath the configured results path
(or `results/` when no path was supplied).
The ROS depth topic carries input sensor depth when a live camera provides it;
it is not labelled as a neural prediction in that case.

The cloud is a point representation, not Gaussian splat rendering. The full
cloud, depth images and trajectory use canonical ROS objects; the scalar array
clamp does not truncate these rendered objects. No bridge or additional host
service is required. Discovery can take a few seconds. Saved-layer warnings
before data arrives describe deferred restores; layers fill after the source
and their first samples become available.

### Ground-truth trajectory comparison

A third tab uses a native **X–Y plot**, with X horizontally and Y vertically
in metres, overlaying the estimated trajectory (blue) and ground truth (green).
The topics `/monoGS/trajectory_xy/estimated` and
`/monoGS/trajectory_xy/ground_truth` publish `geometry_msgs/Point`; each curve
pairs the `x` and `y` fields of the same topic. No PlotJuggler changes are needed.

The comparison freezes the first successful ATE alignment (rigid for RGB-D,
including scale correction for monocular runs). It appends newly processed
positions at the ATE cadence and at completion. Historical points are not revised
when the backend refines old poses. ATE metrics continue to use a fresh alignment
on every evaluation. The plot appears once enough nondegenerate keyframes are
available; sessions without ground truth leave it empty.

Like the other native curves, the live X–Y plot retains the configured 999-second
buffer; it does not retain an unlimited trajectory history.

Closing PlotJuggler stops SLAM. If SLAM finishes normally, the viewer stays open
for inspection; if either process fails, the container stops. Ctrl+C stops both.
Qt settings and installed extensions persist below the selected `--cache`
directory. Save customized layouts to `/output` to keep them on the host.
The saved layout is source-bound and reconnects its selected ROS topics at
startup. If no data appears, use the Stream panel to check the ROS 2 Topic
Subscriber and the two topic names; also check `ROS_DOMAIN_ID`.

Image and metric publication lives in standalone MonoGS's
`utils/ros_telemetry.py`, called by `utils/slam_frontend.py`. Commit and push
those changes from `/home/user/MonoGS`, then update this repository's MonoGS
submodule reference before building the image. UniDepth needs no changes.
SLAM pause/resume controls are not exposed by this integration yet.

### Host Codex integration

Codex runs on the host using your existing sign-in. It connects over stdio to
PlotJuggler's MCP server inside Docker:

```text
Host Codex → scripts/plotjuggler-mcp.sh → docker exec → PlotJuggler MCP
```

Install Codex CLI on the host. The bridge also needs Python 3 and Docker access.
Start a viewer in one terminal:

```bash
./scripts/start-tum-fr3-office.sh --output output/fr3-office
# or ./scripts/start-tum-fr1-desk.sh --output output/fr1-desk
```

In a second terminal, launch Codex with MCP connected automatically:

```bash
./scripts/codex.sh
```

The script opens the host sign-in flow if needed and configures the MCP bridge
for that launch. It leaves `~/.codex/config.toml` unchanged. Codex starts in the
checkout directory and accepts options or an initial prompt:

```bash
./scripts/codex.sh "Read FPS, tracking time and data-processing time from the live session and plot them."
```

Use `/mcp` to check the connection. Ask Codex to inspect the live topics, read
measured FPS and timing values, and create plots in a new tab. Paths passed to
PlotJuggler are container paths: `/output` for results and `/data` for datasets.

The default container name is `rgbd-3dgs-slam`. Set `CONTAINER_NAME` in
`config/docker.env` or use the same environment override for the launcher and
bridge. The viewer must remain running while Codex uses its tools.

For use with plain `codex` instead of the launcher, register the bridge once:

```bash
codex mcp add plotjuggler -- "$PWD/scripts/plotjuggler-mcp.sh"
```

For persistent custom timeouts, use `config/plotjuggler/codex.toml.example`
instead, replacing the example path with your checkout's path.
The Python adapter handles the initialization compatibility between
PlotJuggler 4.2.1 and Codex 0.172. Authentication stays on the host; the bridge
requires no API keys, credential mounts, or Codex installation in the image.

## TUM dataset

For the TUM office sequence, select the supplied config. The launcher downloads
and extracts `rgbd_dataset_freiburg3_long_office_household` into `data/` if it is
missing, then reuses it on later launches:

```bash
./scripts/start.sh --gui --config config/tum.yaml
```

To run the Freiburg 3 office sequence with PlotJuggler:

```bash
./scripts/start-tum-fr3-office.sh --output output/fr3-office
```

To run the Freiburg 1 desk sequence with PlotJuggler:

```bash
./scripts/start-tum-fr1-desk.sh --output output/fr1-desk
```

This downloads `rgbd_dataset_freiburg1_desk` into `data/` on the first run
and reuses it afterwards. It uses `config/tum-fr1-desk.yaml` and accepts the
same options as `start.sh`, for example `--headless` or `--output output/fr1-desk`.

To use another host directory:

```bash
./scripts/start.sh --headless --config config/tum.yaml \
  --data /path/to/tum --output /path/to/results
```

Before opening the GUI, the TUM loader estimates fixed intrinsics from the
first five frames. Set `Dataset.intrinsics_calibration_frames` in `config/tum.yaml`
to change this positive count (use `1` for the shortest calibration). After this
short calibration, depth is inferred only when MonoGS requests each frame, using
the same fixed intrinsics as tracking. Separate progress bars show calibration
and depth generation during SLAM; the full sequence is not preprocessed first.

Generated metric depths are stored as float32 `.npy` files in `neural_depth/`.
Repeated frame access during the same run reuses those files. A new run
regenerates depth as needed so changes to the model or calibration do not reuse
stale results. Existing files are not deleted at startup. UniDepth remains on
the GPU while frames are being processed alongside MonoGS, so this mode uses
more GPU memory during tracking than the previous full preprocessing pass.

Automatic download applies to the bundled `config/tum.yaml` and
`config/tum-fr1-desk.yaml` configs and is skipped for
live ROS configs and `--shell`. The host needs `tar` and either `curl` or `wget`.
Downloads are extracted in a temporary directory and moved into place after
checking the required index files and image directories. An existing incomplete
sequence is left untouched; move it aside and relaunch for a fresh download.

Additional options:

```bash
./scripts/start.sh --shell                # Interactive Bash with ROS and Python
./scripts/start.sh --headless --config config/tum.yaml -- --eval
./scripts/start.sh --help
```

The MonoGS launcher uses GPU access and host networking, PID and IPC namespaces.
Neither launcher needs privileged mode. Each launch builds one selected
target and runs the resulting image ID. Intermediate stages stay in BuildKit's
cache. A failed build stops the launch. Use `./scripts/start.sh --build-only`
or `./scripts/start.sh --viewer plotjuggler --build-only` to build without
starting a container.

The script resolves repository paths from its own location. Paths supplied in
arguments are relative to your current directory. No Compose file is required.
Use Ctrl+C to stop the application; containers are removed when they exit.

## Files and permissions

- [docker/Dockerfile](Dockerfile) has a `base` stage for ROS and Python,
  a CUDA `builder` for wheels, and a `runtime` target that installs the wheels
  through a temporary build mount. The optional `plotjuggler` target adds
  verified packages from a separate `downloads` stage.
- `config/docker.env` holds image names, CUDA images, CUDA architecture targets,
  compilation parallelism and the ROS domain.
- `config/requirements-docker.txt` contains selected inference dependencies.
  The legacy install script and full training/development dependency list are
  not used. NumPy stays at 1.26.4 for the ROS `cv_bridge` binary ABI and MonoGS
  loaders, instead of upstream's full training environment's NumPy 2.x requirement.
  Direct dependencies are pinned; transitive and apt packages are not
  a fully locked environment. CUDA tags can be replaced with digest references
  through the environment settings.

The image creates `appuser` with the invoking user's UID/GID. Each launch
passes the current IDs to the runtime build, so Docker rebuilds the user layer
when they change.
Installed code remains root-owned; mounted results and model caches are owned
by your host user. Supplementary host groups are passed to the container.

Default host mounts (created on demand):

| Host | Container | Purpose |
| --- | --- | --- |
| `data/` or `--data` | `/data` | Datasets, including generated neural depth maps |
| `output/` or `--output` | `/output` | Results when enabled in the SLAM config |
| `.cache/docker/` or `--cache` | `/home/appuser/.cache` | Hugging Face, Torch, and other caches |
| Selected config's parent directory | `/config` (read-only) | SLAM YAML and sibling files |

Model weights download on first use; internet access is needed until all model
caches are populated. MonoGS uses `torch.hub.load(..., source="local")` with the
UniDepth submodule's `hubconf.py` and bundled V2 configuration. It does not fetch
moving source code from GitHub at runtime. The upstream Hub entrypoint still
downloads `pytorch_model.bin` from Hugging Face, using the persistent cache.
The previous historical model revision pin is no longer used.

Keep dataset mounts writable because the loader generates `neural_depth`
alongside the input data. Results are saved only when enabled in the YAML.
`--output` overrides `Results.save_dir` without enabling results.

SLAM YAML paths, including `inherit_from`, resolve relative to
`/opt/RGBD-3DGS-SLAM/MonoGS`. Use built-in paths such as
`configs/live/ROS.yaml`, absolute `/config/...` for sibling config files, and
`/data/...` for datasets. The two supplied configs illustrate these conventions.

## MonoGS changes

The MonoGS submodule's `feat/docker` branch adds mutually exclusive `--headless`
and `--gui` flags, plus `--output`. Explicit display flags override live-mode and
evaluation defaults. Without a display flag the application retains its
existing behavior.

The UniDepth submodule's `feat/docker` branch merges upstream `main` through
`8d8cfe4` (all nine upstream commits missing from the original fork). Merge
conflicts use upstream's requirements, demo, ignore rules and demo asset. The
manual decoder backport is replaced by the full upstream update. MonoGS loads
the current V2 model through Torch Hub and sets it to evaluation mode.

Commit and push changes in each modified submodule first, then commit its
updated reference in this repository. Use the `MonoGS/` and `UniDepth/` submodule
checkouts inside this repository.

A full SLAM run needs a working host GPU driver and camera topics or a prepared
dataset. `MAX_JOBS=2` limits CUDA build memory use by default. Increase it if the
build host has sufficient memory. GPU architectures can be changed through
`TORCH_CUDA_ARCH_LIST`, but must be supported by CUDA 12.1 and PyTorch.
