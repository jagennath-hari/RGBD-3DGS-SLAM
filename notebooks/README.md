# SplatSLAM on Kaggle

Open a notebook on Kaggle and select **Copy & Edit** to run your own copy.
For a manual import, use **Download raw file** on GitHub, then **Import
Notebook** on Kaggle.

| Published on Kaggle | Import from this branch | Accelerator | Internet |
|---|---|---|---|
| [Explore the saved reconstruction](https://www.kaggle.com/code/hari4747/splatslam-interactive-3d-gaussian-reconstruction) | [kaggle-results.ipynb](kaggle-results.ipynb) | None | Needed to download files |
| [Map Pioneer 360 or another TUM sequence](https://www.kaggle.com/code/hari4747/rgbd-3dgs-slam-splatslam) | [kaggle.ipynb](kaggle.ipynb) | T4 GPU | On |

## Explore without a GPU

The notebook shows FR1 Desk with RGB input and FR2 Pioneer 360 with wheel
fusion. In each recording the left panel shows rendered RGB and the right
shows persistent region IDs. [Browse all 22 clips](../docs/gallery.md) or
[compare the four Pioneer drives](../docs/full-frame.md#pioneer-with-and-without-wheel-odometry).

### Interactive FR1 Desk download

The interactive scene and its files come from the earlier [`7e3b251`
run](../docs/tum-comparison.md#recorded-maps). Its scores belong to that map.

Download the [interactive 3D replay](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/releases/download/fr1-desk-7e3b251/FR1-Desk-7e3b251.html)
and open the HTML file in a WebGL 2 browser. The replay samples 24 states
from a 613-frame run. Switch to **RGB map** or **Semantic regions** to
inspect the final scene. Drag to orbit, right-drag to pan and scroll to zoom.

The [release](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/releases/tag/fr1-desk-7e3b251)
includes the evaluation report, PLY, region features and trajectory.
The notebook's optional download cell checks each file against the release
manifest. Keep the PLY and region array together because their rows correspond.

## Run the pipeline

Select a **T4 GPU**, enable **Internet** and choose **Run All**. The notebook
uses one GPU. It builds isolated camera and mapper environments, compiles
the CUDA extensions and builds TensorRT engines. The first setup downloads
several GB. No Docker daemon or ROS installation is needed.

**Pioneer 360** is the notebook default. The desktop demo still starts on
FR1 Desk. To change the sequence, edit the last cell and run it again.
The notebook downloads the selected dataset automatically.

| Set `sequence` to | Frames | Default inputs |
|---|---:|---|
| `"fr1-desk"` | 613 | RGB |
| `"fr3-office"` | 2,585 | RGB |
| `"fr2-pioneer-360"` | 1,225 | RGB + wheels |
| `"fr2-pioneer-slam"` | 2,921 | RGB + wheels |
| `"fr2-pioneer-slam2"` | 2,113 | RGB + wheels |
| `"fr2-pioneer-slam3"` | 2,544 | RGB + wheels |

All [18 supported sequences](../docs/inputs.md#datasets) work with RGB alone.
On a Pioneer drive, the notebook downloads the matching ROS bag, extracts
`/pose` and caches the wheel samples. [Graph fusion](../docs/inputs.md#wheel-odometry)
uses the camera offset of 10 cm forward and 4 cm right. To replay the same
drive without wheels, set `use_wheels = False` and rerun the last cell.
Each run writes to a new directory. The RGB pipeline uses FoundationGeo
for depth, intrinsics and region features. Only offline scoring reads
reference poses and sensor depth.

### View and download

An interactive run requests a temporary **public Viser link**. Anyone with
the link can see the map and download the report, PLY and regions after
scoring. Stop the session to close the link. Batch runs skip sharing.
The inline preview and file links work without Viser.

The last cell prints trajectory errors, PSNR, SSIM, LPIPS and surface F1
at 10 cm. Open [Kaggle Output](https://www.kaggle.com/code/hari4747/rgbd-3dgs-slam-splatslam/output)
for the published run. In `report.json`, check `sequence`, `frames` and
`wheel_odometry`. The wheel runs also record `wheel_motion_sources`.

Use the [matching Docker commands](../docs/full-frame.md#run-the-same-settings)
to compare both modes locally. Scores can vary across runs and GPUs.

The notebook pins a complete Git revision. When updating it, publish the
runner commit first, update the pin and run `python scripts/check_notebooks.py`.
