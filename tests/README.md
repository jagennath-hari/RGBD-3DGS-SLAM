# Developer checks

The demo runs independently of this suite. Run checks from the repository root.

| Command | Coverage |
| --- | --- |
| `python3 -m unittest discover -s tests` | Camera input, stream integrity, ROS synchronization, viewer transforms, Ctrl+C, scoring and exports |
| `bash tests/test-docker-launchers.sh` | Docker arguments and mount isolation with a simulated Docker CLI |
| `./scripts/start-splatslam.sh --check --profile splatslam-rgbd` | UniDepthV2 inference, CUDA gradients, tracking and mapping on synthetic data |
| `./tests/integration/camera.sh /path/to/640x480.png` | Live ROS 2 camera, mapping and output on an isolated ROS domain |

The first two commands run on Linux without a GPU. Use Python 3.10+ with
NumPy, SciPy and Pillow. The DDS round trip runs when ROS 2 is installed.
The last two commands require the [Docker setup](../docker/README.md).

[Replay audits and scoring](../evaluation) are part of the normal pipeline.
See [export and evaluation](../docs/splatslam-evaluation.md) for saved maps.

## GitHub Actions

[CI](../.github/workflows/ci.yml) runs the [local hooks](../CONTRIBUTING.md#local-checks)
and the first two tests on pull requests to `main` and on every merge.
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
