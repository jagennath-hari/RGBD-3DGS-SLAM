<h1 align="center">RGBD-3DGS-SLAM</h1>

<p align="center">
  <a href="https://www.kaggle.com/code/hari4747/splatslam-interactive-3d-gaussian-reconstruction">
    <img width="364" src="https://img.shields.io/badge/Kaggle-View%20results%20%28no%20GPU%29-00698F?style=for-the-badge&amp;logo=kaggle&amp;logoColor=20BEFF" alt="View results on Kaggle without a GPU">
  </a>
  <a href="https://www.kaggle.com/code/hari4747/rgbd-3dgs-slam-splatslam">
    <img width="319" src="https://img.shields.io/badge/Kaggle-Run%20SLAM%20%28T4%20GPU%29-00698F?style=for-the-badge&amp;logo=kaggle&amp;logoColor=20BEFF" alt="Run SLAM on Kaggle with a T4 GPU">
  </a>
</p>

Build a **3D Gaussian map from RGB video** with [SplatSLAM](https://github.com/alepot55/SplatSLAM).
[FoundationGeo](https://github.com/mx-liu6/FoundationGeo) estimates depth and camera intrinsics.
The mapper reuses its features to group Gaussians into persistent regions without class labels.

![FR1 Desk as the RGB map and semantic regions grow around the estimated camera path](docs/assets/fr1-desk-regions.gif)

<p align="center">
  <b>FR1 Desk · RGB input only</b> · Yellow marks the camera. Cyan traces its path.<br>
  <a href="#wheel-odometry">Wheel fusion</a> ·
  <a href="#first-person-clips">First-person clips</a> ·
  <a href="docs/gallery.md">All 18 sequences</a> ·
  <a href="docs/full-frame.md">Benchmarks</a>
</p>

## Run the demo

[Requirements](docs/splatslam-validation.md#run-on-a-fresh-machine) · Linux x86-64, NVIDIA GPU, Docker with Buildx and NVIDIA Container Toolkit.

```bash
git clone --branch main --recurse-submodules https://github.com/jagennath-hari/RGBD-3DGS-SLAM.git
cd RGBD-3DGS-SLAM
./run.sh
```

The first run downloads TUM FR1 Desk and the model, builds TensorRT engines
and opens the [3D viewer](docs/splatslam-viewer.md). Drag to orbit or toggle
**Feature regions** to see RGB. Use `./run.sh --headless` without a display.

The demo tracks all 613 frames using [ORB with XFeat fallback](docs/orb-pnp.md).
Press **Ctrl+C once** during mapping to finish early. Find `report.json`,
the map and trajectories under `output/validation/`.

<p align="center">
  <a href="https://github.com/jagennath-hari/RGBD-3DGS-SLAM/releases/tag/fr1-desk-7e3b251">Download the FR1 Desk replay and report</a> ·
  <a href="notebooks/README.md#run-the-pipeline">Choose a Kaggle dataset</a> ·
  <a href="docs/splatslam-viewer.md#third-person-recordings">More recordings</a>
</p>

## Wheel odometry

On a mobile robot, [wheel odometry](docs/inputs.md#wheel-odometry) can help initialize
camera motion before Gaussian tracking refines the pose. The demo uses RGB alone
unless you supply a wheel file.

![Pioneer 360 mapping with wheel odometry, rendered in RGB and semantic colors](docs/assets/fr2-pioneer-360-wheels-regions.gif)

<p align="center">
  <b>FR2 Pioneer 360 · RGB and wheels</b> · 1,225 frames<br>
  <a href="https://www.kaggle.com/code/hari4747/rgbd-3dgs-slam-splatslam">Run on Kaggle</a> ·
  <a href="docs/gallery.md#pioneer">Compare with and without wheels</a> ·
  <a href="docs/full-frame.md#run-the-same-settings">Reproduce both runs</a>
</p>

## First-person clips

Follow the estimated camera through each final map. The left panel shows
rendered RGB. The right shows region IDs. Gray marks unassigned Gaussians.

<p align="center">
  <img src="docs/assets/replays/fr1-plant.webp" alt="FR1 Plant with a potted plant and desk">
</p>

<p align="center">
  <img src="docs/assets/replays/fr2-xyz.webp" alt="FR2 XYZ with a monitor, keyboard and teddy bear">
</p>

<p align="center">
  <img src="docs/assets/replays/fr3-office.webp" alt="FR3 Office with a globe and desk">
</p>

[Browse all 22 clips](docs/gallery.md) from the [full-frame experiments](docs/full-frame.md).
The overhead recordings use the same experimental settings in separate runs.

## ROS 2 camera

Use rectified 640 × 480 RGB. [Intrinsics and aligned depth](docs/inputs.md#ros-2-and-camera-input)
are optional. Supplying both skips FoundationGeo. Sensor depth disables semantic regions.

```bash
./run.sh --rgb-topic /camera/color/image_rect_color \
  --camera-info-topic /camera/color/camera_info \
  --depth-topic /camera/aligned_depth_to_color/image_raw
```

<p align="center">
  <a href="docs/inputs.md">Datasets</a> ·
  <a href="docs/inputs.md#depth-scale">Depth calibration</a> ·
  <a href="docs/README.md">Guides</a> ·
  <a href=".github/CONTRIBUTING.md">Contributing</a> ·
  <a href="LICENSE">License</a>
</p>

## Citation

This project extends [Alessandro Potenza’s SplatSLAM](https://github.com/alepot55/SplatSLAM)
and uses [FoundationGeo](https://github.com/mx-liu6/FoundationGeo) for monocular geometry.

### [SplatSLAM](https://github.com/alepot55/SplatSLAM)

```bibtex
@software{potenza2024splatslam,
  title  = {SplatSLAM},
  author = {Potenza, Alessandro},
  year   = {2024},
  url    = {https://github.com/alepot55/SplatSLAM},
  note   = {Bachelor's thesis, Sapienza University of Rome}
}
```

### [FoundationGeo](https://github.com/mx-liu6/FoundationGeo)

```bibtex
@inproceedings{liu2026foundationgeo,
  title={FoundationGeo: Learning Spatial Pixel-Wise Fields for Monocular Metric Geometry},
  author={Liu, Muxin and Lyu, Xiaoyang and Ren, Tianhe and Dai, Peng and Wu, Xiaoshan and Zhang, Zhiyue and Zhang, Jiaqi and Lin, Jiehong and Shi, Shaoshuai and Qi, Xiaojuan},
  booktitle={European Conference on Computer Vision},
  pages={353--371},
  year={2026},
  organization={Springer}
}
```
