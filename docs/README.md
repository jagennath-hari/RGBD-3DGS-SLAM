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
| Build images or run developer checks | [Docker](../docker/README.md) and [tests](../tests/README.md) |
| Save a PLY, score trajectories or measure image quality | [Export and evaluation](splatslam-evaluation.md) |
| Compare 20 and 60 tracking steps | [ORB + PnP on four TUM sequences](orb-pnp.md) |
| Correct drift when the camera returns to a place | [Revisited places](revisits.md) |
| Compare tracking speed, accuracy and reconstruction | [Three TUM sequences and MonoGS](tum-comparison.md) |

## Common commands

Run these from the repository root after the demo has initialized the submodules.

```bash
# Run another full sequence with the browser viewer and scoring
./run.sh --sequence fr2-desk --motion-prior orb-pnp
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

The [original MonoGS implementation](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/tree/feat/docker)
lives on `feat/docker`. This branch keeps the [benchmark results](tum-comparison.md)
and links to the [archived comparison tools](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/tree/bd7cfac8f989f6e19767733575d5d7046e9533a9/tests).

## Design and earlier experiments

The UniDepthV2 benchmarks below document earlier commits. For current depth and semantic mapping, see [FoundationGeo](semantic-regions.md#foundationgeo-v11).

- [Mapper architecture](splatslam.md) and [RGB-D profile](monogs-native.md)
- [UniDepthV2 precision](unidepth-precision.md) and [TensorRT tuning](tensorrt-tuning.md)
- [Raster tracking](raster-tracking.md), [Gaussian refinement](splatslam-refinements.md) and [surface metrics](geometry-fr3.md)
- [Earlier integration checks](splatslam-integration-results.md), [keyframe profiles](monogs-profile.md) and [motion prediction](monogs-optimization.md)
- [Initial MonoGS comparison](monogs-comparison.md) and [full office rerun](monogs-rebenchmark.md)

## Credits

See the [SplatSLAM and FoundationGeo citations](../README.md#citation) and the
[UniDepthV2 paper](https://arxiv.org/abs/2502.20110). The integration uses
[Nerfstudio](https://github.com/nerfstudio-project/nerfstudio),
[gsplat](https://github.com/nerfstudio-project/gsplat),
[Viser](https://github.com/nerfstudio-project/viser),
[XFeat](https://github.com/verlab/accelerated_features) and
[Kornia](https://github.com/kornia/kornia).
The [project license](../LICENSE) covers this repository. Dependencies and
model weights have their own licenses.
