# Docker deployment

Linux x86_64 with an NVIDIA GPU. Install Docker Engine with Buildx and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
on the host. Run the launcher as your regular user with Docker access, without
sudo. No host CUDA toolkit, Python environment, Conda, or ROS installation is
needed. A compatible NVIDIA driver is required to run SLAM.

The initial stack is Ubuntu 22.04, CUDA 12.1.1, Python 3.10, ROS 2 Humble,
PyTorch 2.4.1, torchvision 0.19.1 and xformers 0.0.28.post1. This meets UniDepth's
PyTorch minimum and uses PyTorch's [CUDA 12.1 version pairing](https://pytorch.org/get-started/previous-versions/).
It does not target GPUs requiring newer CUDA/PyTorch, such as Blackwell.

## Build and run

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

The launcher builds an additional `rgbd-3dgs-slam/plotjuggler` image on top of
the SLAM runtime. `PlotJuggler/` is an upstream submodule pinned to release
4.2.1. The image installs that version's official Linux Debian package instead
of compiling Qt and the full application from source. The package includes an
isolated Qt runtime. `config/plotjuggler/releases.env` pins SHA256 digests for
the application, ROS CDR parser and ROS 2 Topic Subscriber plugins. The plugin
bundle includes its Humble implementation; older PJ3 ROS plugins are not used.
The Docker build checks the app version against the submodule's `versions.env`.
Updating the submodule alone does not rebuild its source: update the release
artifact pins together when selecting another PlotJuggler release.

The default layout at `config/plotjuggler/monogs.pj4.xml` starts ROS streaming and
shows `/monoGS/cloud` as colored Gaussian centers and `/monoGS/trajectory` as
camera poses in the `map` frame. These are the existing MonoGS ROS publications,
updated when its backend sends a map update. They do not reproduce Gaussian
splat rendering. The full cloud and trajectory are canonical ROS objects;
the scalar array clamp does not truncate these rendered objects. No bridge or
additional host service is required. Discovery can take a few seconds, and
layers stay empty until MonoGS produces its first map update.

Closing PlotJuggler stops SLAM. If SLAM finishes normally, the viewer stays open
for inspection; if either process fails, the container stops. Ctrl+C stops both.
Qt settings and installed extensions persist below the selected `--cache`
directory. Save customized layouts to `/output` to keep them on the host.
The saved layout is source-bound and reconnects its selected ROS topics at
startup. If no data appears, use the Stream panel to check the ROS 2 Topic
Subscriber and the two topic names; also check `ROS_DOMAIN_ID`.

No MonoGS or UniDepth source changes are needed for this initial cloud and
trajectory integration. Additional timing/error telemetry and SLAM pause/resume
controls are not exposed by this integration yet.

## TUM dataset

For the TUM office sequence, select the supplied config. The launcher downloads
and extracts `rgbd_dataset_freiburg3_long_office_household` into `data/` if it is
missing, then reuses it on later launches:

```bash
./scripts/start.sh --gui --config config/tum.yaml
```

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

Automatic download applies to the bundled `config/tum.yaml` and is skipped for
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

The launcher runs Docker with `--privileged`, GPU access and host networking.

Every launch builds the three SLAM images in order, plus the PlotJuggler image
when selected, reusing Docker's cached layers
where inputs are unchanged. A failed build stops the launch.

The script resolves repository paths from its own location. Paths supplied in
arguments are relative to your current directory. No Compose file is required.
Use Ctrl+C to stop the application; containers are removed when they exit.

## Files and permissions

- `docker/Dockerfile.base` installs runtime libraries, ROS and Python packages.
- `docker/Dockerfile.build` uses the matching CUDA development image to compile
  extension wheels, and copies the MonoGS application source.
- `docker/Dockerfile.runtime` copies the wheels and application onto the base.
  Compilers and CUDA headers are left in the builder image.
- `docker/Dockerfile.plotjuggler` adds the optional PlotJuggler application and
  ROS 2 plugins to the runtime.
- `config/docker.env` holds image names, CUDA images, CUDA architecture targets,
  compilation parallelism, shared memory size and the ROS domain.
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
