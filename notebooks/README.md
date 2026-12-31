# SplatSLAM on Kaggle

For the version in this branch, open a GitHub file below, select **Download
raw file**, then use **Import Notebook** in Kaggle. The published copies
are updated separately and may run an earlier revision.

| Published on Kaggle | Import from this branch | Accelerator | Internet |
|---|---|---|---|
| [Explore the saved reconstruction](https://www.kaggle.com/code/hari4747/splatslam-interactive-3d-gaussian-reconstruction) | [kaggle-results.ipynb](kaggle-results.ipynb) | None | Needed to download files |
| [Run SLAM on FR1 Desk](https://www.kaggle.com/code/hari4747/rgbd-3dgs-slam-splatslam) | [kaggle.ipynb](kaggle.ipynb) | T4 GPU | On |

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

Enable Internet, select a T4 and choose **Run All**. The notebook uses the
first GPU. It installs isolated camera and mapper environments under `/tmp`,
compiles the CUDA extensions and builds TensorRT engines on that GPU.
The first setup downloads several GB. Repeat the last cell to run again
within the same session.

An interactive session requests a temporary **public Viser link**. Anyone with
that link can see the map and download the report, PLY and regions when
scoring finishes. Stop the session to close the link. Batch runs skip
sharing. If Viser is unavailable, follow the inline preview and use the
download links in the final cell.

The GPU notebook runs the [full-frame settings](../docs/full-frame.md)
on FR1 Desk. It processes all 613 RGB frames with FoundationGeo, ORB and
XFeat, with no wheels, supplied intrinsics, reference poses or depth
measurements. Only the offline evaluator uses reference data. The last
cell prints ATE, ARE, PSNR, SSIM, LPIPS and surface F1 at 10 cm.

To run the same options in Docker from the repository root, use

```bash
SPLAT_EXPERIMENTS=viewcolor,landmarks,transmit,pnp-guard,region-tracks \
  ./run.sh --headless --no-ros --sequence fr1-desk
```

Scores can vary across runs and GPUs.

The notebook pins a complete Git revision. When updating it, publish the
runner commit first, update the pin and run `python scripts/check_notebooks.py`.
