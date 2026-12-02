# Docker deployment

Linux x86_64 with an NVIDIA GPU. Install Docker Engine with Buildx and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
on the host. Run the launcher as your regular user with Docker access, without
sudo. No host CUDA toolkit, Python environment, Conda, or ROS installation is
needed. A compatible NVIDIA driver is required to run SLAM.

The initial stack is Ubuntu 22.04, CUDA 12.1.1, Python 3.10, ROS 2 Humble,
PyTorch 2.1.1, torchvision 0.16.1 and xformers 0.0.23. This follows the exported
project environment and PyTorch's [CUDA 12.1 version pairing](https://pytorch.org/get-started/previous-versions/).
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

For the TUM office sequence, mount the directory containing the extracted
`rgbd_dataset_freiburg3_long_office_household` folder:

```bash
./scripts/start.sh --headless --config config/tum.yaml \
  --data /path/to/tum --output /path/to/results
```

Additional options:

```bash
./scripts/start.sh --shell                # Interactive Bash with ROS and Python
./scripts/start.sh --headless --config config/tum.yaml -- --eval
./scripts/start.sh --help
```

Every launch builds all three images in order, reusing Docker's cached layers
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
- `config/docker.env` holds image names, CUDA images, CUDA architecture targets,
  compilation parallelism, shared memory size and the ROS domain.
- `config/requirements-docker.txt` contains selected inference dependencies.
  The legacy install script and full training/development dependency list are
  not used. Direct dependencies are pinned; transitive and apt packages are not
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
caches are populated. MonoGS pins the UniDepth model config and weights to
revision `1d0d3c52f60b5164629d279bb9a7546458e6dcc4`, which matches the pinned
UniDepth source. Hugging Face `main` uses a newer decoder and configuration;
updating UniDepth requires updating the source and model revision together.
Keep dataset mounts writable because the loader generates
`neural_depth` alongside the input data. Results are saved only when enabled in
the YAML. `--output` overrides `Results.save_dir` without enabling results.

SLAM YAML paths, including `inherit_from`, resolve relative to
`/opt/RGBD-3DGS-SLAM/MonoGS`. Use built-in paths such as
`configs/live/ROS.yaml`, absolute `/config/...` for sibling config files, and
`/data/...` for datasets. The two supplied configs illustrate these conventions.

## MonoGS changes

The MonoGS submodule's `feat/docker` branch adds mutually exclusive `--headless`
and `--gui` flags, plus `--output`. Explicit display flags override live-mode and
evaluation defaults. Without a display flag the application retains its
existing behavior. UniDepth needs no source changes.

Commit and push the MonoGS changes first, then commit the updated MonoGS
submodule reference in this repository together with the Docker files.
Changes must be committed from the `MonoGS/` submodule checkout used by this
repository.

A full SLAM run needs a working host GPU driver and camera topics or a prepared
dataset. `MAX_JOBS=2` limits CUDA build memory use by default. Increase it if the
build host has sufficient memory. GPU architectures can be changed through
`TORCH_CUDA_ARCH_LIST`, but must be supported by CUDA 12.1 and PyTorch.
