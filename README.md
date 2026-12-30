<h1 align="center">RGBD-3DGS-SLAM</h1>

<p align="center">
  <a href="https://www.kaggle.com/code/hari4747/splatslam-interactive-3d-gaussian-reconstruction">
    <img width="364" src="https://img.shields.io/badge/Kaggle-View%20results%20%28no%20GPU%29-00698F?style=for-the-badge&amp;logo=kaggle&amp;logoColor=20BEFF" alt="View results on Kaggle without a GPU">
  </a>
  <a href="https://www.kaggle.com/code/hari4747/rgbd-3dgs-slam-splatslam">
    <img width="319" src="https://img.shields.io/badge/Kaggle-Run%20SLAM%20%28T4%20GPU%29-00698F?style=for-the-badge&amp;logo=kaggle&amp;logoColor=20BEFF" alt="Run SLAM on Kaggle with a T4 GPU">
  </a>
</p>

Track a camera and build a **3D Gaussian map with persistent semantic regions**
from RGB video. This project extends [Alessandro Potenza’s SplatSLAM](https://github.com/alepot55/SplatSLAM)
with online RGB-D tracking, incremental mapping, ROS 2 and an interactive Viser viewer.

[FoundationGeo](https://github.com/mx-liu6/FoundationGeo) predicts depth and camera intrinsics.
The mapper reuses its encoder features to group Gaussians across views.
Colors represent regions without class names. Gray marks unassigned Gaussians.

## Run the demo

Use Linux x86-64, an NVIDIA GPU, Docker Engine with Buildx and the NVIDIA
Container Toolkit. See [setup and troubleshooting](docs/splatslam-validation.md#run-on-a-fresh-machine).

```bash
git clone --recurse-submodules https://github.com/jagennath-hari/RGBD-3DGS-SLAM.git
cd RGBD-3DGS-SLAM
./run.sh
```

The first run builds the images, downloads the weights and TUM FR1 Desk,
and prepares TensorRT on your GPU. Later runs reuse the cache. The launcher
also initializes missing SplatSLAM and FoundationGeo submodules.

On a desktop, the [viewer](docs/splatslam-viewer.md) opens in your browser.
Drag to orbit, select **Follow camera** or turn off **Feature regions** to see RGB.
Keep the tab open after mapping to explore the final scene.

The demo tracks all 613 frames using only RGB and timestamps. Reference poses
and sensor depth are reserved for visualization and scoring. Find
`report.json`, `gaussians.ply`, `regions.npz` and trajectories under
`output/validation/`. Press **Ctrl+C once** during mapping or scoring to save partial results.

| To run | Command |
|---|---|
| Without a viewer | `./run.sh --headless` |
| Without semantic mapping | `./run.sh --no-semantics` |
| With feature matching for fast motion | `./run.sh --motion-prior orb-xfeat` |
| Another sequence | `./run.sh --sequence fr1-plant` |

Predicted scale can vary with the scene. [Check calibration](docs/inputs.md#depth-scale) before using distances for navigation.

The optional `orb-xfeat` mode starts with ORB and PnP. If PnP fails or has
fewer than 100 inliers, it tries [XFeat and LighterGlue](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a).
The Gaussian tracker then refines the pose for up to 60 steps.

## RGB and semantic maps

Each pair shows the same map at the same tracked pose. Left is RGB, right is
[semantic region color](docs/semantic-regions.md). The clips show excerpts from two ORB-XFeat runs.

**TUM FR1 Plant** · Every fourth input frame

![FR1 Plant Gaussian map rendered in RGB and semantic region colors](assets/fr1-plant-regions.gif)

**TUM FR3 Office** · Every eighth input frame

![FR3 Office Gaussian map rendered in RGB and semantic region colors](assets/fr3-office-regions.gif)

[Viewer walkthrough](docs/splatslam-viewer.md) · [Full-resolution screenshot](assets/splatslam-fr3-office-gaussians.png)

## Kaggle notebooks

| Notebook | Accelerator | What you get |
|---|---|---|
| [Explore saved results](notebooks/kaggle-results.ipynb) | None | Download an interactive 3D replay, report, trajectory, Gaussian map and semantic regions. |
| [Run the full pipeline](notebooks/kaggle.ipynb) | T4 GPU | Enable Internet and choose **Run All** for FR1 Desk with FoundationGeo, TensorRT, ORB-XFeat and semantic mapping. |

Download the [recorded 3D replay and report](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/releases/tag/fr1-desk-7e3b251) or import the repository notebooks for the current version. The Kaggle pages
above may still show an earlier release. [Notebook instructions](notebooks/README.md)
cover setup, downloads and the temporary public Viser link.

## Use your own ROS 2 camera

Supply rectified 640 × 480 RGB. [Camera intrinsics and registered depth](docs/inputs.md#ros-2-and-camera-input)
are optional. Supplying both skips FoundationGeo and TensorRT. Sensor depth
automatically disables feature regions.

```bash
./run.sh --rgb-topic /camera/color/image_rect_color \
  --camera-info-topic /camera/color/camera_info \
  --depth-topic /camera/aligned_depth_to_color/image_raw
```

[Datasets and calibration](docs/inputs.md) · [Evaluation](docs/splatslam-evaluation.md) ·
[Documentation](docs/README.md) · [Contributing](CONTRIBUTING.md) · [License](LICENSE)

## Citation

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

### Historical benchmarks · [UniDepthV2](https://arxiv.org/abs/2502.20110)

```bibtex
@misc{piccinelli2025unidepthv2,
  title         = {{UniDepthV2}: Universal Monocular Metric Depth Estimation Made Simpler},
  author        = {Piccinelli, Luigi and Sakaridis, Christos and Yang, Yung-Hsu and
                   Segu, Mattia and Li, Siyuan and Abbeloos, Wim and Van Gool, Luc},
  year          = {2025},
  eprint        = {2502.20110},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2502.20110}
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
