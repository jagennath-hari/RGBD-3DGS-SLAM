<h1 align="center">RGBD-3DGS-SLAM</h1>

<p align="center">
  <a href="https://www.kaggle.com/code/hari4747/splatslam-interactive-3d-gaussian-reconstruction">
    <img width="364" src="https://img.shields.io/badge/Kaggle-View%20results%20%28no%20GPU%29-00698F?style=for-the-badge&amp;logo=kaggle&amp;logoColor=20BEFF" alt="View results on Kaggle without a GPU">
  </a>
  <a href="https://www.kaggle.com/code/hari4747/rgbd-3dgs-slam-splatslam">
    <img width="319" src="https://img.shields.io/badge/Kaggle-Run%20SLAM%20%28T4%20GPU%29-00698F?style=for-the-badge&amp;logo=kaggle&amp;logoColor=20BEFF" alt="Run SLAM on Kaggle with a T4 GPU">
  </a>
</p>

Build a 3D Gaussian map and track the camera from **RGB images**.
This project extends [Alessandro Potenza’s SplatSLAM](https://github.com/alepot55/SplatSLAM)
with online RGB-D tracking and mapping, ROS 2, and a live browser viewer.
[UniDepthV2](https://github.com/lpiccinelli-eth/UniDepth) predicts metric depth and
camera intrinsics from timestamped RGB. The demo uses no ground-truth
depth or poses for tracking or mapping.

[![TUM FR3 Office time-lapse showing the growing Gaussian map, RGB, depth and camera paths](assets/splatslam-fr3-office.gif)](docs/splatslam-viewer.md)

*TUM FR3 Office, frames 180–480.* [Full-resolution screenshot](assets/splatslam-fr3-office-gaussians.png)

## Kaggle notebooks

| Notebook | Accelerator | What to do |
|---|---|---|
| [View FR1 Desk results](notebooks/kaggle-results.ipynb) | None | Open the notebook to see the recorded renders, trajectory and metrics. Download the [3D replay](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/releases/download/fr1-desk-77d1039/FR1-Desk-77d1039.html), [report](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/releases/download/fr1-desk-77d1039/report.json) or [map](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/releases/download/fr1-desk-77d1039/gaussians.ply) without running a cell. |
| [Run SLAM end to end](notebooks/kaggle.ipynb) | T4 GPU | Enable **Internet** and choose **Run All** to track all 613 frames with ORB + PnP and up to 60 Gaussian pose updates per frame. |

The recorded FR1 Desk run used 20 tracking steps. Import the GPU notebook
above to run the current 60-step configuration.

Interactive sessions request a temporary **public** Viser link. Click
**Open live 3D viewer** to orbit the map or follow the camera. Anyone with the
link can view the scene and download `report.json` and `gaussians.ply` after
scoring. Stop the session to close the link.

The inline preview refreshes every 10 frames. If Viser cannot connect, or
you use a batch run, the notebook still shows the preview and provides
both downloads in the last cell.

## Run the demo

Use Linux x86-64 with an NVIDIA GPU, Docker Engine, Buildx and NVIDIA
Container Toolkit. See [prerequisites](docs/splatslam-validation.md#run-on-a-fresh-machine).

```bash
git clone --recurse-submodules \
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
to explore the map. Use `./run.sh --headless` to skip the viewer and get
the same evaluation. The terminal prints the path to `report.json`.

Try [experimental feature regions](docs/semantic-regions.md) with
`./run.sh --semantics`. Toggle **Feature regions** in the viewer to switch
between persistent region colors and the original RGB map.
To try [FoundationGeo v1.1](docs/semantic-regions.md#foundationgeo-v11) for
both depth and regions, run `./run.sh --depth-backend foundationgeo --semantics`.
See the [DepthMaster experiment and license caveat](docs/semantic-regions.md#depthmaster)
before trying that backend.

The default demo processes all 613 frames of FR1 Desk. To run the sequence
shown above, use `./run.sh --sequence fr3-office`. Try FR2 Desk with
[`./run.sh --sequence fr2-desk --motion-prior orb-pnp`](docs/orb-pnp.md).
This prior allows up to 60 pose updates per tracked frame. Use
`--tracking-steps 20` to reproduce the previous budget.

Maps, trajectories and scores are saved under `output/validation/`. Press
**Ctrl+C once** during mapping or scoring to save a partial report.

## Use your own ROS 2 camera

Use rectified 640 × 480 RGB. You can also provide [camera intrinsics,
aligned depth or both](docs/inputs.md#ros-2-and-camera-input).
With both, the pipeline skips UniDepthV2 and TensorRT.

```bash
./run.sh --rgb-topic /camera/color/image_rect_color \
  --camera-info-topic /camera/color/camera_info \
  --depth-topic /camera/aligned_depth_to_color/image_raw
```

[Other datasets](docs/inputs.md#datasets) ·
[Export and evaluation](docs/splatslam-evaluation.md) ·
[Benchmarks and documentation](docs/README.md) ·
[Contributing](CONTRIBUTING.md) ·
[License](LICENSE)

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

### [UniDepthV2](https://arxiv.org/abs/2502.20110)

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
