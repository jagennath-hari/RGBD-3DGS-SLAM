# RGBD-3DGS-SLAM

This branch runs [Alessandro Potenza's SplatSLAM](https://github.com/alepot55/SplatSLAM)
with UniDepthV2, TensorRT and ROS 2 Humble. The only sensor input is
**timestamped RGB**. UniDepthV2 predicts metric depth and camera intrinsics.
Differentiable Gaussian rasterization estimates motion and optimizes the map.
You can replay a dataset, subscribe to a camera, or run without ROS.

[![Live Gaussian reconstruction of Freiburg 1 Desk with paired RGB and depth views and XY trajectories](assets/splatslam-fr1-gaussians.png)](docs/splatslam-viewer.md)

## Quick start

Use Linux x86_64 with an NVIDIA GPU, Docker Engine, Buildx and NVIDIA
Container Toolkit. The validation script also uses Git, Python 3, tar,
setsid and curl or wget. Run as your regular user with Docker access.

```bash
git clone --branch feat/splatslam-metric-rgbd https://github.com/jagennath-hari/RGBD-3DGS-SLAM.git
cd RGBD-3DGS-SLAM
./run.sh
```

`./run.sh` runs all 613 frames of TUM FR1 Desk on GPU 0 with ROS 2 and
prints a summary of speed, memory use, trajectory accuracy and map quality.
The first run fetches SplatSLAM, UniDepthV2, model weights and data, builds
the Docker images and prepares TensorRT. Run the same command again to
reuse cached work. Use `./run.sh --help` for other datasets and GPUs.

On a desktop, the [live Gaussian viewer](docs/splatslam-viewer.md)
opens in your browser. Drag to orbit the growing map or enable **Follow
camera**. Compare the input RGB and predicted depth against the map renders.
The XY plot shows the estimate in blue and the available reference in green.
If the browser doesn't open, use the local URL printed in the terminal.
Keep the tab open after scoring to inspect the final map. Headless runs
use terminal progress. The developer test suite is separate from the demo.

**To stop early**, press Ctrl+C once during mapping or scoring. Wait for
the partial report under `output/validation/`. The terminal prints its path
and the available metrics. An interrupted run exits with status 130.
See the
[testing guide](docs/splatslam-validation.md) and
[TUM comparison with MonoGS](docs/tum-comparison.md).

| Task | Command |
| --- | --- |
| Run developer checks without replay | `./scripts/start-splatslam.sh --check` |
| Publish a replay to ROS 2 | `./scripts/start-splatslam.sh --ros --sequence fr1-desk` |
| Track a live 640 × 480 camera | `./scripts/start-splatslam.sh --rgb-topic /camera/image_raw` |
| Run and score another dataset | `./run.sh --sequence fr2-xyz` |
| Replay a custom RGB index | `./scripts/start-splatslam.sh --profile splatslam-rgbd --sequence-dir /path/to/sequence` |
| Export Gaussian PLY and both TUM trajectories | `./scripts/evaluate-splatslam.sh export "$run"` |
| Score a full dataset run and export | `./scripts/evaluate-splatslam.sh all "$run"` |

Set `run` to the directory containing `metrics.json` under
`output/validation/` or, for direct launches, `output/splatslam/`.
See [ROS topics and input format](docker/README.md#ros-2-and-camera-input),
[PlotJuggler](docs/splatslam-viewer.md) and
[export and evaluation](docs/splatslam-evaluation.md).
The viewer and ROS output publisher can read reference poses for the XY plot. Only offline
scoring reads sensor depth.

Dataset replay retains every frame. Live tracking samples the latest
available camera image after each pose. See the [live latency and accuracy
measurements](docs/tum-comparison.md#live-speed-and-accuracy) before
choosing a pose update budget. These configurations do not achieve 30 Hz
tracking on the tested RTX A6000.

## Online SplatSLAM in Docker

This branch integrates [Alessandro Potenza's SplatSLAM](https://github.com/alepot55/SplatSLAM)
through a [pinned fork](https://github.com/jagennath-hari/SplatSLAM).
The launcher takes RGB frames and timestamps. [UniDepthV2](https://github.com/lpiccinelli-eth/UniDepth)
predicts metric depth and camera intrinsics from each image. A
[differentiable CUDA tracker](docs/raster-tracking.md) estimates camera
motion by rendering RGB and depth from the existing Gaussian map, then the
mapper inserts, optimizes and prunes Gaussians. Every optimization step uses
RGB and predicted depth. No calibration file, sensor depth or ground-truth
trajectory is mounted in the predictor or mapper.

Each replay writes `map.pt`, `trajectory.jsonl`, `metrics.json` and
RGB/depth comparisons to a unique output directory. The ROS publisher
and standalone dashboard run independently of MonoGS.
The online launcher defaults to `trt-tuned-graph`. It uses TensorRT for
the UniDepthV2 transformer blocks and a CUDA graph for metric depth and
camera prediction. The first run builds a plan on the selected GPU. Use
`--depth-backend pytorch` for the original model. See the
[performance and tracking measurements](docs/tensorrt-tuning.md) before
comparing trajectories or choosing another precision profile.
For a fixed lens, `./scripts/start-splatslam.sh --fixed-camera` estimates
one camera from the first five RGB frames and uses it to condition depth
and rendering.

To run SplatSLAM with exposure adjustment and local bundle adjustment, use

```bash
./scripts/start-splatslam.sh --profile splatslam-rgbd
```

This [SplatSLAM preset](docs/monogs-native.md) estimates exposure and
jointly refines up to three recent camera poses with the Gaussian map.
The first camera anchors the world frame. The output preserves each
tracking estimate and all later revisions for offline scoring. All
SplatSLAM profiles run independently of MonoGS. ROS runs default to
`splatslam-rgbd`. Non-ROS runs retain the earlier `splatslam` default.

Run `./scripts/start-splatslam.sh --profile splatslam-window` for the
[configurable joint window](docs/monogs-profile.md). It estimates a
fixed camera, tracks at full resolution and revisits overlapping keyframes.
Use `--profile splatslam-keyframes` to replay those views one at a time.
These earlier profiles keep exposure and accepted poses fixed by default.
The joint window also accepts `--exposure` and `--local-ba` independently.

The [tracking and mapping experiments](docs/splatslam-refinements.md)
compare camera gradients, Gaussian scale and density, visibility and pruning.
For the lowest trajectory error in the fixed-pose trials, run

```bash
./scripts/start-splatslam.sh --profile splatslam-window --near-plane 0.2 \
    --stable-projection --adaptive-seeds --densify
```

The [geometry evaluation](docs/geometry-fr3.md) measures depth error,
surface accuracy, Chamfer distance and completeness against sensor data
after mapping has finished.

See the [motion and density comparison](docs/monogs-optimization.md) for
full-sequence accuracy and throughput with optional motion prediction.

The [full-sequence MonoGS rerun](docs/monogs-rebenchmark.md) compares both
trackers on all 2,585 Freiburg 3 office images. The primary reference
uses exposure and backend pose updates. The fixed run is a control.
The report also checks CUDA pose
gradients, Gaussian initialization and near-plane filtering on frozen maps.

See the [earlier MonoGS comparison](docs/monogs-comparison.md),
[Docker guide](docker/README.md#online-splatslam) and
[online mapper design](docs/splatslam.md#incremental-rgb-d-mapping).

## Separate MonoGS comparison stack

The following setup, figures and launchers describe the original MonoGS
backend. The SplatSLAM quick start above needs only its two listed submodules.

<div align="center">
    <img src="assets/plotjuggler4_slam_map.png" alt="PlotJuggler showing the SLAM map, camera trajectory, RGB input and predicted depth" width="1000"/>
    <p>SLAM map, trajectory, RGB input and UniDepth predictions in PlotJuggler.</p>
</div>

### MonoGS dependencies

Clone the repo and the submodules using
```
git clone https://github.com/jagennath-hari/RGBD-3DGS-SLAM --recursive
```

Install the packages using
```
cd RGBD-3DGS-SLAM && chmod +x install.sh && source ./install.sh
```

Or build from source using these libraries.

1) PyTorch ([Official Link](https://pytorch.org/)).
2) MonoGS ([Official Link](https://github.com/muskie82/MonoGS)).
3) UniDepth ([Official Link](https://github.com/lpiccinelli-eth/UniDepth)).
4) RoboStack ROS 2 Humble ([Offical Link](https://robostack.github.io/GettingStarted.html)).

There is also enviroment.yml file, you can install or use as a reference using
```
conda env create -f environment.yml
```

### MonoGS Docker deployment

On Linux x86_64 with an NVIDIA GPU and Docker, run either sequence from the repo root:

```bash
# Freiburg 3 office
./scripts/start-tum-fr3-office.sh --output output/fr3-office

# Freiburg 1 desk
./scripts/start-tum-fr1-desk.sh --output output/fr1-desk
```

Run one at a time. Each script builds the selected Docker target, downloads its dataset
if needed, and opens PlotJuggler. Results go into the selected output folder.

<div align="center">
    <img src="assets/plotjuggler4_slam_metrics.png" alt="PlotJuggler dashboard with trajectory error, FPS, timing, tracking loss, Gaussian count and progress" width="1000"/>
    <p>Live SLAM metrics in PlotJuggler.</p>
</div>

### Codex via MCP

To use Codex with the running viewer, open a second terminal in the repo:

```bash
./scripts/codex.sh
```

Requires Codex CLI and Python 3 on the host. Sign in if prompted; MCP connects
automatically with no API keys. See [Docker setup](docker/README.md) for details.

For example, ask Codex to plot the full trajectory after a run:

<table>
  <tr>
    <td align="center">
      <img src="assets/plotjuggler4_mcp_codex_chat1.png" alt="Asking Codex to display the full trajectory and checking the PlotJuggler session over MCP" width="480"/>
    </td>
    <td align="center">
      <img src="assets/plotjuggler4_mcp_codex_chat2.png" alt="Codex using MCP to display the trajectory and capture the result" width="480"/>
    </td>
  </tr>
</table>

<div align="center">
    <img src="assets/plotjuggler4_mcp_codex_output.png" alt="Trajectory plot created by Codex in PlotJuggler, comparing the final estimate in blue with ground truth in green" width="1000"/>
    <p>Trajectory plot created through MCP: final estimate in blue, ground truth in green.</p>
</div>

## Downloading TUM dataset
```
cd MonoGS && bash scripts/download_tum.sh
```

*Tested on Ubuntu 22.04 and PyTorch 2.3.*

## ⌛️ Running SLAM on TUM
```cd MonoGS``` Move to this directory.
### TUM office
You can run the system on the TUM dataset using the same method from the [original repository](https://github.com/muskie82/MonoGS).

#### Monocular mode
```
python slam.py --config configs/mono/tum/fr3_office.yaml
```

#### RGB-D mode without using the ground truth data
The code has been refactored to not use the ground truth depth but the depth from UniDepthV2 instead. It can be executed similary provided by [original repository](https://github.com/muskie82/MonoGS). A new directory called `neural_depth` will get created and new Depth Maps from UniDepthV2 will be available in it. 

```
python slam.py --config configs/rgbd/tum/fr3_office.yaml
```

##### Comparison

<table>
  <tr>
    <td align="center">
      <img src="assets/ground_truth_depth.png" width="400" height="350" alt="Ground truth Depth Map from TUM dataset" />
      <br>
      <i>Ground truth Depth Map from TUM dataset</i>
    </td>
    <td align="center">
      <img src="assets/neural_depth.png" width="400" height="350" alt="Neural Depth Map produced by UniDepthV2" />
      <br>
      <i>Neural Depth Map produced by UniDepthV2</i>
    </td>
  </tr>
</table>


##### Cloud Viewer
An online [Guassian Viewer](https://antimatter15.com/splat/) can be used to view the cloud in the `result` directory.


## MonoGS with ROS 2
To run using any camera you can leverage ROS 2 publisher-subscriber (DDS) protocol. A new config file `MonoGS/configs/live/ROS.yaml` will allow you to use ROS 2.

You can change the topic names in the config file. An example given below.

```
ROS_topics:
  camera_topic: '/zed2i/zed_node/rgb/image_rect_color'
  camera_info_topic: '/zed2i/zed_node/rgb/camera_info'
  depth_topic: '/zed2i/zed_node/depth/depth_registered'
  depth_scale: 1
```

The `camera topic` is mandatory, but `camera_info_topic` and `depth_topic` are optional.

The other combinations are
1) An uncalibrated camera with Depth Maps.
```
ROS_topics:
  camera_topic: '/zed2i/zed_node/rgb/image_rect_color'
  camera_info_topic: 'None'
  depth_topic: '/zed2i/zed_node/depth/depth_registered'
  depth_scale: 1
```
2) A calibrated camera without Depth Maps.
```
ROS_topics:
  camera_topic: '/zed2i/zed_node/rgb/image_rect_color'
  camera_info_topic: '/zed2i/zed_node/rgb/camera_info'
  depth_topic: 'None'
  depth_scale: 1
```
3) An uncalibrated camera without Depth Maps.
```
ROS_topics:
  camera_topic: '/zed2i/zed_node/rgb/image_rect_color'
  camera_info_topic: 'None'
  depth_topic: 'None'
  depth_scale: 1
```
[UniDepthV2](https://github.com/lpiccinelli-eth/UniDepth) will estimate both camera intrinsics and metric Depth Map. So an RGB-D Image will be produced regardless.

To execute the SLAM system
Move to MonoGS directory if not already ```cd MonoGS```.

To start the system

```
python slam.py --config configs/live/ROS.yaml
```

### ⚠️ Note
Depth Maps can be of different scales, make sure to set the depth scale in the ROS topics infos.

UniDepthV2 is not perfect and the estimated intrinsics and Depth Maps may not be accurate, it is advised to use a calibrated camera and use Depth Maps if available.

### ROS 2 message outputs
During operation the system will output two topics when a new keyframe is created:
1) /monoGS/cloud (sensor_msgs/PointCloud2)
2) /monoGS/trajectory (nav_msgs/Path)

## 📖 Citation
If you found this code/work to be useful in your own research, please considering citing the following:
```bibtex
@inproceedings{Matsuki:Murai:etal:CVPR2024,
  title={{G}aussian {S}platting {SLAM}},
  author={Hidenobu Matsuki and Riku Murai and Paul H. J. Kelly and Andrew J. Davison},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2024}
}
```
```bibtex
@inproceedings{piccinelli2024unidepth,
    title={UniDepth: Universal Monocular Metric Depth Estimation},
    author = {Piccinelli, Luigi and Yang, Yung-Hsu and Sakaridis, Christos and Segu, Mattia and Li, Siyuan and Van Gool, Luc and Yu, Fisher},
    booktitle = {IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
    year={2024}
}
```

## 🪪 License
This software is released under BSD-3-Clause license. You can view a license summary [here](LICENSE). [MonoGS](https://github.com/muskie82/MonoGS) and [UniDepth](https://github.com/lpiccinelli-eth/UniDepth) have their own licenses respectively.

[PlotJuggler](https://github.com/PlotJuggler/PlotJuggler) is licensed under the [Mozilla Public License 2.0 (MPL-2.0)](https://github.com/PlotJuggler/PlotJuggler/blob/main/LICENSE).

## 🙏 Acknowledgement
This work incorporates many open-source codes.

- [Viser](https://github.com/nerfstudio-project/viser) renders the interactive Gaussian map in the browser.
- [PlotJuggler](https://github.com/PlotJuggler/PlotJuggler) — provides the live SLAM visualization, timing plots, and MCP server used by our host Codex integration. Thanks to the PlotJuggler maintainers and contributors.
- [Gaussian Splatting SLAM](https://github.com/muskie82/MonoGS)
- [UniDepth: Universal Monocular Metric Depth Estimation](https://github.com/lpiccinelli-eth/UniDepth)
- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
- [Differential Gaussian Rasterization
](https://github.com/graphdeco-inria/diff-gaussian-rasterization)
- [SIBR_viewers](https://gitlab.inria.fr/sibr/sibr_core)
- [Tiny Gaussian Splatting Viewer](https://github.com/limacv/GaussianSplattingViewer)
- [Open3D](https://github.com/isl-org/Open3D)
- [Point-SLAM](https://github.com/eriksandstroem/Point-SLAM)
- [splat](https://github.com/antimatter15/splat)
