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
default local builder and opens the [Gaussian viewer](../docs/splatslam-viewer.md)
on a desktop. The viewer runs on loopback in a CPU-only container. Its
separate build stage keeps Viser 1.1.1 independent of Nerfstudio's Viser
pin. Node builds the WebGL client and stays out of the runtime image.
The predictor uses the CUDA 12.1 base and ROS 2 layers. The mapper uses
a separate CUDA 11.8 environment.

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

`./run.sh` defaults to FR1 Desk. Use `./run.sh --sequence fr2-xyz` or
`./run.sh --sequence fr3-office` for another full replay. The standalone
`./scripts/start-splatslam.sh` defaults to FR3 Office and also accepts
`--data DIR` to change the download directory from `data/`.

| Name | Folder | RGB frames |
| --- | --- | ---: |
| `fr3-office` | `rgbd_dataset_freiburg3_long_office_household` | 2,585 |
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
| RGB | UniDepthV2, first five frames | UniDepthV2 |
| RGB + CameraInfo | Camera | UniDepthV2 using the supplied calibration |
| RGB + depth | UniDepthV2, first five frames | Camera |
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
git submodule update --init --recursive -- MonoGS UniDepth
./scripts/start.sh --headless
```

The default config subscribes to the ROS camera topics in `config/ros.yaml`.
Set `ROS_topics.camera_topic` to your RGB stream. Supply `camera_info_topic`
and `depth_topic` independently or leave either as the string `'None'` to
use UniDepthV2 for the missing input. The launcher uses host networking, so DDS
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

## TUM dataset

For the TUM office sequence, select the supplied config. The launcher downloads
and extracts `rgbd_dataset_freiburg3_long_office_household` into `data/` if it is
missing, then reuses it on later launches:

```bash
./scripts/start.sh --gui --config config/tum.yaml
```

To run the Freiburg 3 office sequence with Open3D:

```bash
./scripts/start-tum-fr3-office.sh --output output/fr3-office
```

To run the Freiburg 1 desk sequence with Open3D:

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
to build without
starting a container.

The script resolves repository paths from its own location. Paths supplied in
arguments are relative to your current directory. No Compose file is required.
Use Ctrl+C to stop the application; containers are removed when they exit.

## Files and permissions

- [docker/Dockerfile](Dockerfile) shares the ROS base between the sensor
  bridge and inference images. Only the optional MonoGS runtime builds
  its CUDA extension wheels.
- `config/docker.env` holds image names, CUDA images, CUDA architecture targets,
  compilation parallelism and the ROS domain.
- `config/requirements-unidepth.txt` pins inference dependencies.
  `config/requirements-docker.txt` includes those pins and adds MonoGS
  packages such as Open3D. NumPy stays at 1.26.4 for the ROS `cv_bridge`
  binary ABI and MonoGS loaders. Transitive and apt package versions may vary.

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
