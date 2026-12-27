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
