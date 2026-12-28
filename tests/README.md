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

[CI](../.github/workflows/ci.yml) runs the first two checks on pull requests to
`main` and on every merge. It also checks the camera and mapper Dockerfiles,
builds the viewer and verifies that it starts. CUDA and live ROS 2 tests
remain local checks.

Each successful push to `main` provides a viewer image in the Actions run
for seven days. Download and unzip the `gaussian-viewer-<commit>` artifact,
then run `docker load -i gaussian-viewer.tar` to inspect that build.
The normal `./run.sh` workflow builds its own images.
