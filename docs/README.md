# SplatSLAM guides

Start with the [one-command demo](../README.md#run-the-demo). The default
`splatslam-rgbd` profile tracks against a Gaussian map, adjusts exposure
and refines recent camera poses together with the map.

| Task | Guide |
| --- | --- |
| Run a fresh checkout or stop early | [Validation and troubleshooting](splatslam-validation.md) |
| Inspect the scene and camera path | [Browser viewer](splatslam-viewer.md) |
| Use a ROS 2 camera or replay your own images | [Input formats and topics](inputs.md#datasets) |
| Explore persistent feature regions | [Semantics](semantic-regions.md) |
| Run or view results on Kaggle | [Notebooks](../notebooks/README.md) |
| Adjust tracking, mapping and keyframes | [Mapping options](mapping.md) |
| Test reconstruction policies and rendering prototypes | [Reconstruction experiments](reconstruction.md) |
| Build images or run developer checks | [Docker](../docker/README.md) and [tests](../tests/README.md) |
| Save a PLY, score trajectories or measure image quality | [Export and evaluation](splatslam-evaluation.md) |
| Choose a motion prior | [ORB, PnP and XFeat](orb-pnp.md) |
| Correct drift when the camera returns to a place | [Revisited places](revisits.md) |
| Compare tracking speed, accuracy and reconstruction | [FoundationGeo replays on TUM](tum-comparison.md) |

## Common commands

Run these from the repository root after the demo has initialized the submodules.

```bash
# Run another full sequence with the browser viewer and scoring
./run.sh --sequence fr2-desk
./run.sh --sequence fr2-xyz
./run.sh --sequence fr3-office

# Subscribe to a 640 × 480 RGB topic
./run.sh --rgb-topic /camera/image_raw

# Run the CUDA and inference checks without a dataset
./scripts/start-splatslam.sh --check
```

## Dependencies

The recursive clone in the [quick start](../README.md#run-the-demo) checks out
[SplatSLAM](https://github.com/jagennath-hari/SplatSLAM/tree/2e49bea4ead97384463187fc8ceab42922ae4b7c)
and [FoundationGeo](https://github.com/mx-liu6/FoundationGeo) at pinned commits.
After pulling changes to those pins, run `git submodule update --init --recursive`.

## Architecture and measurements

- [Mapper architecture](splatslam.md) and [differentiable tracking](raster-tracking.md)
- [Depth calibration and TensorRT](depth-scale-lab.md) and [surface metrics](geometry-fr3.md)
- [Archived benchmark reports, figures and model credits](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/tree/9fdbd27da950768d857f089336b200f0543872fd/docs) for earlier depth backends and MonoGS comparisons

## Credits

See the [SplatSLAM and FoundationGeo citations](../README.md#citation).
The integration uses
[Nerfstudio](https://github.com/nerfstudio-project/nerfstudio),
[gsplat](https://github.com/nerfstudio-project/gsplat),
[Viser](https://github.com/nerfstudio-project/viser),
[XFeat](https://github.com/verlab/accelerated_features) and
[Kornia](https://github.com/kornia/kornia).
The [project license](../LICENSE) covers this repository. Dependencies and
model weights have their own licenses.
