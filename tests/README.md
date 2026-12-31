# Developer checks

The demo runs independently of this suite. Run checks from the repository root.

| Command | Coverage |
| --- | --- |
| `python3 -m unittest discover -s tests` | Camera input, stream integrity, ROS synchronization, viewer transforms, Ctrl+C, scoring and exports |
| `bash tests/test-docker-launchers.sh` | Docker arguments and mount isolation with a simulated Docker CLI |
| `bash tests/integration/ros.sh` | ROS 2 Humble bridge tests including a real DDS round trip in a CPU-only container |
| `./scripts/start-splatslam.sh --check --profile splatslam-rgbd` | FoundationGeo inference, CUDA gradients, tracking and mapping on synthetic data |
| `./tests/integration/camera.sh /path/to/640x480.png` | Live ROS 2 camera, mapping and output on an isolated ROS domain |

The first two commands run on Linux without a GPU. Use Python 3.10+ with
NumPy, SciPy and Pillow. The host suite skips DDS unless `rclpy` is
available and `ROS_LOCALHOST_ONLY=1`. The third command requires Docker
with BuildKit. It builds the sensor stage on Ubuntu 22.04 and runs the
packaged bridge on loopback with no external network. The last two
commands require the [GPU Docker setup](../docker/README.md).

[Replay audits and scoring](../evaluation) are part of the normal pipeline.
See [export and evaluation](../docs/splatslam-evaluation.md) for saved maps.

## FoundationGeo camera

Run the following inside the FoundationGeo TensorRT image. Mount
`tests/integration` at `/checks` and set the entrypoint to Bash.
The first command runs on CPU. The second needs CUDA. The last one
also needs cached model weights under `/cache` and a 640 × 480 TUM RGB
sequence at `/data` with at least 35 frames.

```bash
export PYTHONPATH="/opt/inference:$PYTHONPATH"
python /checks/check_foundation_inference.py
python /checks/check_fused_decoder.py
python /checks/check_foundation_graph.py
```

See the [camera comparison](../docs/depth-scale-lab.md#camera-benchmark)
for the three decoder paths and the replay setup.

## GitHub Actions

[CI](../.github/workflows/ci.yml) runs the [local hooks](../.github/CONTRIBUTING.md#local-checks)
and the first three checks on pull requests to `main` and pushes to `main`.
The required **Docker and viewer** job fails if the DDS round trip is
missing, skipped, times out or fails.
It also verifies submodule revisions, runs actionlint, checks the camera
and mapper Dockerfiles and starts the viewer. [CodeQL](../.github/workflows/codeql.yml)
scans Python, JavaScript and Actions workflows. CUDA and live ROS 2 tests
remain local checks.

Each successful push to `main` provides a viewer image in the Actions run
for seven days. Download and unzip the `gaussian-viewer-<commit>` artifact,
then run `docker load -i gaussian-viewer.tar` to inspect that build.
The normal `./run.sh` workflow builds its own images.

The `kaggle-notebooks-<commit>` artifact contains both notebooks for manual
import into Kaggle. CI validates the schema, cell syntax, accelerator settings
and the format of the GPU notebook's pinned Git revision. It leaves execution
and publication to the maintainer.
