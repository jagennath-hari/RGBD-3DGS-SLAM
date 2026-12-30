# Docker deployment

Linux x86_64 with an NVIDIA GPU. Install Docker Engine with Buildx and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
on the host. Run the launcher as your regular user with Docker access, without
sudo. No host CUDA toolkit, Python environment, Conda, or ROS installation is
needed for mapping. Validation and offline evaluation use host Python 3.
A compatible NVIDIA driver is required to run SLAM.

| Build | Runtime code | Purpose |
| --- | --- | --- |
| [Camera](camera/Dockerfile) | [src/camera](../src/camera) | ROS 2 Humble with a calibrated RGB-D sensor, UniDepthV2, FoundationGeo or DepthMaster |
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

For RGB input the launcher builds the selected camera image (UniDepthV2 by default,
[FoundationGeo](../docs/semantic-regions.md#foundationgeo-v11) or
[DepthMaster](../docs/semantic-regions.md#depthmaster)) and a mapper image containing
the incremental fork of [Alessandro Potenza's SplatSLAM](https://github.com/alepot55/SplatSLAM).
Both run on the same GPU with your UID/GID and dropped capabilities.
A pipe carries timestamped RGB, predicted depth and estimated camera intrinsics.
The mapper has no dataset mount. No display or host ROS environment is required.

The following options apply to `./scripts/start-splatslam.sh`.

- `--build-only` builds the images without inference or training.
- `--check` runs UniDepthV2 on synthetic input and checks the stream, CUDA
  compositing, six-axis camera gradients, RGB and depth tracking, visibility,
  optimizer state and bounded mapping. No dataset
  is needed. Weights download at first use.
- `--gpu 1` selects device 1 for both containers. The default is 0.
- `--cache` sets the mapper cache (default `.cache/splatslam`). The separate
  `--depth-cache` defaults to `.cache/docker` to reuse existing UniDepth weights.

## Depth prediction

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
