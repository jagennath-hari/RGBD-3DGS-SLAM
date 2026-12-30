# SplatSLAM on Kaggle

Download either notebook below, then use **Import Notebook** in a new Kaggle notebook.

| Notebook | Accelerator | Internet |
|---|---|---|
| [Explore the saved reconstruction](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/releases/download/fr1-desk-7e3b251/kaggle-results.ipynb) | None | Needed to download files |
| [Run SLAM on FR1 Desk](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/releases/download/fr1-desk-7e3b251/kaggle.ipynb) | T4 GPU | On |

## Explore without a GPU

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

The runner uses FoundationGeo, feature regions and the ORB-XFeat prior.
The comparable Docker command is `./run.sh --motion-prior orb-xfeat --no-ros`.
Both process every RGB image. No reference pose, sensor depth or fitted
scale is supplied to the tracker. Outputs vary across runs and GPUs.

The notebook pins a complete Git revision. When updating it, publish the
runner commit first, update the pin and run `python tools/check_notebooks.py`.
