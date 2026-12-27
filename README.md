# RGBD-3DGS-SLAM

Build a 3D Gaussian map and track the camera from **RGB images**.
This project extends [Alessandro Potenza’s SplatSLAM](https://github.com/alepot55/SplatSLAM)
with online RGB-D tracking and mapping, ROS 2, and a live browser viewer.
[UniDepthV2](https://github.com/lpiccinelli-eth/UniDepth) predicts metric depth and
camera intrinsics from timestamped RGB. The demo uses no ground-truth
depth or poses for tracking or mapping.

[![Time-lapse of the FR1 Desk Gaussian map, RGB, depth and camera paths](assets/splatslam-fr1.gif)](docs/splatslam-viewer.md)

*TUM FR1 Desk time-lapse, frames 185–413.* [Full-resolution screenshot](assets/splatslam-fr1-gaussians.png)

## Run the demo

Use Linux x86-64 with an NVIDIA GPU, Docker Engine, Buildx and NVIDIA
Container Toolkit. See [prerequisites](docs/splatslam-validation.md#run-on-a-fresh-machine).

```bash
git clone --branch feat/splatslam-metric-rgbd --recurse-submodules \
  https://github.com/jagennath-hari/RGBD-3DGS-SLAM.git
cd RGBD-3DGS-SLAM
./run.sh
```

The clone includes SplatSLAM and UniDepth. If you already cloned without
`--recurse-submodules`, `./run.sh` fetches any missing submodules.

The first run builds the Docker images, downloads the weights and TUM FR1
Desk dataset, and prepares TensorRT for your GPU. Later runs reuse the cache.

On a desktop, the [viewer](docs/splatslam-viewer.md) opens in your browser.
Drag to orbit or select **Follow camera**. Keep the tab open after the run
to explore the map. Headless runs show progress in the terminal.

The demo processes all 613 frames and saves the map, trajectories and
scores under `output/validation/`. Press **Ctrl+C once** during mapping
or scoring to save a partial report.

## Use your own ROS 2 camera

Use rectified 640 × 480 RGB. You can also provide [camera intrinsics,
aligned depth or both](docker/README.md#ros-2-and-camera-input).
With both, the pipeline skips UniDepthV2 and TensorRT.

```bash
./run.sh --rgb-topic /camera/color/image_rect_color \
  --camera-info-topic /camera/color/camera_info \
  --depth-topic /camera/aligned_depth_to_color/image_raw
```

[Other datasets](docker/README.md#datasets) ·
[Export and evaluation](docs/splatslam-evaluation.md) ·
[Benchmarks and documentation](docs/README.md) ·
[License](LICENSE)

## Citation

If you use this work in your research, please cite [SplatSLAM](https://github.com/alepot55/SplatSLAM).
For runs that use UniDepthV2, please also cite the [UniDepth papers](https://github.com/lpiccinelli-eth/UniDepth#citation).

```bibtex
@software{potenza2024splatslam,
  title  = {SplatSLAM},
  author = {Potenza, Alessandro},
  year   = {2024},
  url    = {https://github.com/alepot55/SplatSLAM},
  note   = {Bachelor's thesis, Sapienza University of Rome}
}

@inproceedings{piccinelli2024unidepth,
  title     = {{UniDepth}: Universal Monocular Metric Depth Estimation},
  author    = {Piccinelli, Luigi and Yang, Yung-Hsu and Sakaridis, Christos and
               Segu, Mattia and Li, Siyuan and Van Gool, Luc and Yu, Fisher},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2024}
}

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
