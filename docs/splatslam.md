# SplatSLAM architecture

[Alessandro Potenza’s SplatSLAM](https://github.com/alepot55/SplatSLAM)
adapts Splatfacto for incremental mapping. The
[project fork](https://github.com/jagennath-hari/SplatSLAM/tree/2e49bea4ead97384463187fc8ceab42922ae4b7c)
adds online RGB-D optimization and CUDA tracking. This repository handles
camera input, motion initialization, semantic regions, visualization and
evaluation.

## Scope and checkout

Existing checkouts can initialize the two required submodules from the repository root.

```bash
git submodule update --init -- SplatSLAM FoundationGeo
git submodule status -- SplatSLAM FoundationGeo
```

The parent records each submodule commit, so
updating the fork's `main` alone leaves this checkout unchanged. Make future
mapper changes on a branch in the fork, publish those commits there, then advance
the parent pointer. Keep Docker, dataset adapters and evaluation in the parent.
Use the [SplatSLAM launcher](../scripts/start-splatslam.sh) for replay or ROS.

## Incremental RGB-D mapping

The [demo launcher](../scripts/validate-splatslam.sh) selects the
`splatslam-rgbd` profile. The [camera](../src/camera) and
[mapper](../src/mapper) run in separate Docker images so each can use
its own CUDA and PyTorch dependencies.

1. **Camera.** FoundationGeo estimates a fixed camera from up to five
   RGB images, then predicts metric depth and extracts features for
   every image, including the buffered frames. The first frame defines
   the origin. [Live ROS 2](inputs.md#ros-2-and-camera-input) can supply
   calibration and registered depth, bypassing inference when both are
   supplied.
2. **Initialization.** [ORB and PnP](../src/mapper/orb_pnp.py) estimate
   the motion between successive images. Weak matches trigger
   [XFeat and LighterGlue](../src/mapper/xfeat_match.py). See the
   [fallback rules](orb-pnp.md) for insufficient matches or map coverage.
3. **Tracking.** [MapTracker](../src/mapper/scene.py) refines the pose
   against Gaussian RGB and depth renders, with exposure adjustment.
   The default budget is 60 steps. The [standalone tracker](raster-tracking.md)
   uses a different budget and loss.
4. **Map updates.** The mapper inserts Gaussians on keyframes, optimizes
   the active camera window and map, and controls density through cloning,
   splitting and pruning. See [mapping options](mapping.md). Optional
   [revisit correction](revisits.md) adjusts the map and trajectory.
5. **Regions.** [Semantic mapping](semantic-regions.md) associates
   FoundationGeo features across views and stores region IDs separately
   from RGB appearance. Supplying sensor depth disables this stage.

The [viewer](splatslam-viewer.md) consumes snapshots. Reference data stays
outside tracking and mapping. The [offline evaluator](splatslam-evaluation.md)
scores the saved model and trajectories. See [replay results](tum-comparison.md)
for the settings and frame coverage.

## Original SplatSLAM implementation

The notes below describe the upstream training code at `a2c79d0`.

## What runs during one original RGB training step

| Component | Behavior at `a2c79d0` | Implication |
| --- | --- | --- |
| [Package](https://github.com/jagennath-hari/SplatSLAM/blob/a2c79d085011a1bf38ee8f369a2781879fc8c5f9/pyproject.toml) and [method](https://github.com/jagennath-hari/SplatSLAM/blob/a2c79d085011a1bf38ee8f369a2781879fc8c5f9/gaussian_splatting_slam/config.py) | Nerfstudio [discovers](https://github.com/nerfstudio-project/nerfstudio/blob/v1.0.1/nerfstudio/plugins/registry.py#L41-L51) the `my-method` entry point and registers `Method.config.method_name`. | The CLI name is `gaussian_splatting_slam`. Test discovery before running training. |
| [Data manager](https://github.com/nerfstudio-project/nerfstudio/blob/v1.0.1/nerfstudio/data/datamanagers/full_images_datamanager.py#L279-L296) | Caches full images as uint8 on CPU by default, draws cameras randomly without replacement until refill, and supplies `cam_idx`. | All poses and the training set size are known up front. The ten-camera window does not bound dataset memory. |
| [Pipeline](https://github.com/jagennath-hari/SplatSLAM/blob/a2c79d085011a1bf38ee8f369a2781879fc8c5f9/gaussian_splatting_slam/pipeline.py) | Accepts the first ten draws, then compares a candidate to every stored camera. It evicts the oldest accepted camera and sends one accepted image to the model. | The window filters samples. There is no joint window optimization or sequential keyframe ingestion. |
| [Model](https://github.com/jagennath-hari/SplatSLAM/blob/a2c79d085011a1bf38ee8f369a2781879fc8c5f9/gaussian_splatting_slam/model.py) | Applies a training-time pose adjustment, then calls [Splatfacto](https://github.com/nerfstudio-project/nerfstudio/blob/v1.0.1/nerfstudio/models/splatfacto.py#L636-L784) for projection and rasterization. | The inherited renderer produces RGB and opacity during training. Depth is computed only during evaluation. When every projected radius is zero, the renderer returns RGB alone. |
| [Loss and refinement](https://github.com/nerfstudio-project/nerfstudio/blob/v1.0.1/nerfstudio/models/splatfacto.py#L821-L859) | The default loss combines 80% RGB L1 and 20% SSIM dissimilarity. Splatfacto owns Gaussian splitting, duplication, culling and Adam state updates. | The plugin has no depth loss or operation to insert points from newly seen RGB-D surfaces. |

The [parser](https://github.com/nerfstudio-project/nerfstudio/blob/v1.0.1/nerfstudio/data/dataparsers/nerfstudio_dataparser.py#L352-L416)
requests sparse 3D points. [Initialization](https://github.com/nerfstudio-project/nerfstudio/blob/v1.0.1/nerfstudio/models/splatfacto.py#L178-L212)
uses those points and their colors when available, otherwise 50,000 random
positions. It initializes log scales from neighbor distances. Check which path
actually ran when comparing datasets. A parser entry for depth filenames alone
does not provide depth supervision.

### Camera selection and refinement

- **Overlap.** Each view selects projected Gaussian IDs with positive radius and
  depth below the mean. These are candidate projections, with no occlusion test.
  The code halves the intersection count, giving `|A ∩ B| / (2 |A ∪ B|)`,
  or zero for an empty union. The maximum is 0.5. The method's 0.8 override
  and the pipeline class's 0.6 default both accept every candidate. Even then,
  each full-window draw makes 20 projection calls before rendering. Lowering the
  threshold can leave the retry loop running indefinitely. For streaming, examine
  each arrival once, record acceptance or rejection and handle empty visibility.
  If downscaling is enabled, avoid repeatedly rescaling stored cameras in place.
- **Schedule.** Compared with [stock Splatfacto](https://github.com/nerfstudio-project/nerfstudio/blob/v1.0.1/nerfstudio/configs/method_configs.py#L594-L642),
  training runs 60,000 steps instead of 30,000. The initial position learning
  rate drops from 1.6e-4 to 1.6e-5, still decaying to 1.6e-6 over 30,000 steps.
  Mixed precision is off. Checkpoints are scheduled every 3,999 steps.
- **Callback interaction.** On a fresh run starting at zero, the pre-step toggle
  selects tracking on even steps and mapping on odd steps. Refinement runs only
  on mapping multiples of 199 after step 1,000. The first opportunities are
  1,393, 1,791 and 2,189. An even interval would suppress all of them.
  [Splatfacto's additional tests](https://github.com/nerfstudio-project/nerfstudio/blob/v1.0.1/nerfstudio/models/splatfacto.py#L369-L483)
  gate densification on the number of training images and stop splitting at
  15,000. In particular, the opacity reset requires `step % (59 × 199) == 199`.
  Before 15,000 the candidates are 199 (warmup) and 11,940 (tracking).
  **Neither reset runs under these defaults.** Preserve this behavior for
  reproduction and use explicit mapping iteration counters in the online version.

### Why the camera stays fixed

1. [Tracker](https://github.com/jagennath-hari/SplatSLAM/blob/a2c79d085011a1bf38ee8f369a2781879fc8c5f9/gaussian_splatting_slam/tracker.py) allocates one
   SE(3) offset per training camera. The model calls inherited `apply_to_camera`,
   never the helper `apply_to_camera2`. The [trainer](https://github.com/nerfstudio-project/nerfstudio/blob/v1.0.1/nerfstudio/engine/trainer.py#L214-L254)
   sets up [optimizers](https://github.com/nerfstudio-project/nerfstudio/blob/v1.0.1/nerfstudio/engine/optimizers.py#L81-L111)
   once while the model is in mapping mode. It sees only `xyz`, `features_dc`,
   `features_rest`, `opacity`, `scaling` and `rotation`. The `camera_opt` config
   has no registered parameters. Toggling the mode later leaves Gaussian
   optimizers active on both kinds of step.
2. Even with a pose optimizer, [gsplat 0.1.3 projection backward](https://github.com/nerfstudio-project/gsplat/blob/v0.1.3/gsplat/project_gaussians.py#L151-L207)
   returns `None` for the view and projection matrices. The appearance direction
   also detaches the camera in Splatfacto. Optimizing camera poses through this
   path requires a different gradient path.
