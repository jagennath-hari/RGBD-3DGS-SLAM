# Docker deployment

Linux x86_64 with an NVIDIA GPU. Install Docker Engine with Buildx and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
on the host. Run the launcher as your regular user with Docker access, without
sudo. No host CUDA toolkit, Python environment, Conda, or ROS installation is
needed for mapping. Validation and offline evaluation use host Python 3.
A compatible NVIDIA driver is required to run SLAM.

| Build | Runtime code | Purpose |
| --- | --- | --- |
| [Camera](camera/Dockerfile) | [src/camera](../src/camera) | ROS 2 Humble with a calibrated RGB-D sensor or FoundationGeo predicted depth |
| [Mapper](mapper/Dockerfile) | [src/mapper](../src/mapper) | SplatSLAM, Nerfstudio and compiled CUDA 11.8 extensions |
| [Viewer](viewer/Dockerfile) | [src/viewer](../src/viewer) | Viser and a prebuilt WebGL client |

The images share [stream and telemetry code](../src/shared). The launcher uses
the repository root as the build context. Developer tests and benchmarks are
mounted read-only on demand. [Evaluation](../evaluation) runs separately.

## Online SplatSLAM

For a complete FR1 Desk replay, run `./run.sh` from the repository root.
It initializes the required submodules, builds the images with Docker's
default local builder and opens the [Gaussian viewer](../docs/splatslam-viewer.md)
on a desktop. The viewer runs on loopback in a CPU-only container. Its
separate build keeps Viser 1.1.1 independent of Nerfstudio's Viser
pin. Node builds the WebGL client and stays out of the runtime image.

See [camera topics and datasets](../docs/inputs.md), [mapping options and outputs](../docs/mapping.md)
and [developer checks](../tests/README.md). For standalone scripts, initialize
the submodules first with `git submodule update --init --recursive`.

For RGB input the launcher builds a [FoundationGeo](../docs/semantic-regions.md#foundationgeo-v11)
camera and a mapper containing the incremental fork of [Alessandro Potenza's SplatSLAM](https://github.com/alepot55/SplatSLAM).
Both run on the same GPU with your UID/GID and dropped capabilities.
A pipe carries timestamped RGB, predicted depth and camera intrinsics, plus an optional FP16 feature grid.
The mapper has no dataset mount. No display or host ROS environment is required.

The following options apply to `./scripts/start-splatslam.sh`.

- `--build-only` builds the images without inference or training.
- `--check` runs FoundationGeo on synthetic input and checks the stream, CUDA
  compositing, six-axis camera gradients, RGB and depth tracking, visibility,
  optimizer state and bounded mapping. No dataset
  is needed. Weights download at first use.
- `--gpu 1` selects device 1 for both containers. The default is 0.
- `--cache` sets the mapper cache (default `.cache/splatslam`). The separate
  `--depth-cache` defaults to `.cache/docker` to reuse existing FoundationGeo weights.

## Depth prediction

The default `foundationgeo-trt` target runs the mixed-precision DINOv3 encoder
and decoder with a CUDA graph. If the decoder cannot be built, the predictor
reports the fallback to fused CUDA upsampling. Use `--depth-backend foundationgeo`
to run PyTorch. Providing registered depth and CameraInfo selects the small
`sensor` target without Torch or TensorRT.

The launcher caches weights and device-specific TensorRT plans under
`.cache/docker/`. Keep that directory local and trusted. See the
[performance study](../docs/depth-scale-lab.md#foundationgeo-tensorrt-camera).

## Mapper build

The [Dockerfile](mapper/Dockerfile) installs the [locked dependencies](mapper/requirements.lock)
and compiles gsplat 0.1.3 and the SplatSLAM RGB-D tracker in separate layers
of the CUDA development stage. The runtime copies the virtual environment and
both compiled extensions into a CUDA base image. BuildKit caches the compiler
layers independently of changes to the Python plugin and
experiment scripts. `MAX_JOBS` limits compiler parallelism. The default
`TORCH_CUDA_ARCH_LIST` includes SM 8.6 and 8.9. To build only for an RTX 4070,
use `TORCH_CUDA_ARCH_LIST=8.9 ./scripts/start-splatslam.sh`. Operating system
packages still come from the Ubuntu repositories. The [architecture review](../docs/splatslam.md)
explains why the two Python environments are separate.


The mapper image copies XFeat, LighterGlue, their weights and the license from
[accelerated_features at e92685f](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a).
The [Kaggle installer](../notebooks/setup.sh) checks out the same revision.
