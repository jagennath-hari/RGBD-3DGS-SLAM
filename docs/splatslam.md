# SplatSLAM architecture and dependency review

The [online launcher](../scripts/start-splatslam.sh) consumes RGB frames and
timestamps, estimates poses and uses UniDepthV2 supervision on every update.
See the [Docker instructions](../docker/README.md#online-splatslam) to reproduce
the experiment. The [previous offline experiments](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/blob/e0e380575f70adfe6dcfb03836277aeef4baf07c/docs/splatslam.md#stage-5-metric-depth)
used supplied poses and sensor depth. Their results are historical and cannot
be compared directly with this replay.

## Scope and checkout

The parent repository pins [Jagennath Hari's fork](https://github.com/jagennath-hari/SplatSLAM)
at [1a675fe](https://github.com/jagennath-hari/SplatSLAM/tree/1a675fe49276ed6a05e97774ac580a930cb5c297).
It adds an online mapper and a metric plugin to [Alessandro Potenza's original SplatSLAM](https://github.com/alepot55/SplatSLAM)
at `a2c79d0`. The [upstream README](https://github.com/alepot55/SplatSLAM/blob/a2c79d085011a1bf38ee8f369a2781879fc8c5f9/README.md#citation)
identifies the project as MIT licensed. This revision has no standalone license file.
Preserve the attribution and obtain the upstream notice before redistributing copied source.

Existing checkouts can initialize the two required submodules from the repository root.

```bash
git submodule update --init -- SplatSLAM UniDepth
git submodule status -- SplatSLAM UniDepth
```

A recursive clone includes it automatically. The parent records a commit, so
updating the fork's `main` alone leaves this checkout unchanged. Make future
mapper changes on a branch in the fork, publish those commits there, then advance
the parent pointer. Keep Docker, dataset adapters and evaluation in the parent.
The current [launcher](../scripts/start.sh) still starts MonoGS.

## Incremental RGB-D mapping

### Prediction and motion

The [predictor](../docker/splatslam/predict.py) reads the timestamp index in
order. It supplies FR3 calibration to the pinned [UniDepthV2 ViT-L/14 model](https://huggingface.co/lpiccinelli/unidepth-v2-vitl14/tree/52b349b514bd8b47642f67ac78cb7b5dc5c51dd9).
The [packet format](../docker/splatslam/stream.py) carries RGB8 and float32
camera-axis depth in metres. Predictions come directly from the current RGB
frame. The mapper masks invalid depths and stops on an empty prediction or a
truncated stream. Neither process reads a depth index, sensor PNGs, trajectory
files or the MonoGS neural depth cache.

[Visual odometry](../docker/splatslam/scene.py) places the first camera at
the origin. It tracks corners with pyramidal Lucas–Kanade flow, rejects
forward/backward discrepancies of one pixel or more, and backprojects
previous-frame tracks using their predicted depths. PnP with RANSAC
estimates the transform from the previous camera to the current camera.
It requires at least 25 inliers and a 40% inlier fraction, then refines on
inliers. The new world pose is the previous camera-to-world matrix times
the inverse relative transform. Failed motion estimation stops the run.

Trajectory entries use OpenCV camera axes. The mapper flips y and z for
Nerfstudio and adds half a pixel to the principal point. Poses are fixed
during Gaussian optimization. Calibration is known, and absolute scale comes
from the network. Depth bias and pose drift can accumulate. Loop closure,
global pose refinement, relocalization and live ROS ingestion are outside
this implementation.

### Map updates

The [incremental mapper](https://github.com/jagennath-hari/SplatSLAM/blob/1a675fe49276ed6a05e97774ac580a930cb5c297/gaussian_splatting_slam/online.py)
uses the fork's metric Splatfacto model, Gaussian learning rates and RGB-D
objective. A causal update loop replaces the original full-dataset sampler
and periodic split callbacks.

1. Initialize from the first frame on an eight-pixel grid. Before optimizing
   each subsequent frame, render the existing map at its estimated pose.
   Insert grid samples where opacity is below 0.5 or predicted depth is less
   than 80% of rendered depth, indicating possible foreground.
2. Remove Gaussians with opacity below 0.01. At the 60,000-point cap, release
   up to 10% of capacity per frame from the lowest-opacity survivors as needed.
   Apply the same row selection to all six Gaussian parameter tensors and
   Adam's two moment tensors. New rows start with zero moments.
3. Optimize the current view first. Alternate it with older views from a
   five-frame window. Every update combines the original RGB loss with 0.2
   times masked depth L1. The separate depth rasterization uses axial depth as
   a differentiable feature divided by opacity. Supervision requires finite
   positive predictions and opacity ≥ 0.1. Missing supervision fails the step.
4. Replace the render snapshot after each mapping frame. Estimate the pose of
   one additional RGB frame from the previous frame, reload the snapshot and
   render that view. Its prediction is used only to measure agreement. It
   never enters the map or replay window.

### Replay measurements

Both runs used the same RTX A6000, driver 620.73.04 and an input folder
containing only `rgb.txt` and `rgb/`. The start row was 60. The table reports
one run per setting. Stride and clip length change the evaluation view.

| Mapping frames | Stride | Updates | Minimum PnP inliers | Final Gaussians | Next-view PSNR | UniDepthV2 agreement RMSE | Coverage |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 6 | 1,500 | 324 | 4,489 | 21.26 dB | 0.296 m | 99.92% |
| 64 | 3 | 640 | 360 | 5,679 | 20.58 dB | 0.105 m | 100% |

The 64-frame run added 3,636 Gaussians after initialization and removed 2,757.
Both runs reloaded the map. The default render preserved the tabletop layout
but blurred fine detail. Depth agreement measures consistency with the same
network used for training. There is no independent depth or pose reference.

UniDepthV2 peaked at 2,644 MiB of PyTorch allocations. The mapper peaked
at about 144 MiB. Device usage sampled after prediction and mapping reached
3,815 MiB on the longer run. Sampling can miss peaks and includes other
processes. These results do not verify RTX 4070 compatibility or real-time
camera throughput.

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

## Dependency boundary

The fork's package metadata requires only unversioned `nerfstudio`. Use the
[documented baseline](https://github.com/jagennath-hari/SplatSLAM/blob/a2c79d085011a1bf38ee8f369a2781879fc8c5f9/README.md#try-it) and
[Nerfstudio 1.0.1 metadata](https://github.com/nerfstudio-project/nerfstudio/blob/v1.0.1/pyproject.toml#L16-L70)
when building the reproduction image. The comparison below uses the parent
[base image](../docker/Dockerfile) and [runtime pins](../config/requirements-docker.txt).

| Dependency | Current MonoGS image | SplatSLAM baseline | Consequence |
| --- | --- | --- | --- |
| Python / NumPy | 3.10 / 1.26.4 | 3.10 / <2 | Common starting point |
| CUDA / Torch / torchvision | 12.1.1 / 2.4.1 / 0.19.1 | 11.8 / 2.1.2+cu118 / 0.16.2+cu118 | Different documented stacks. Keep xformers and compiled extensions paired with their own Torch builds. |
| Renderer | MonoGS rasterizer and simple-knn | gsplat 0.1.3 | The plugin calls the legacy six-output projection API directly. |
| OpenCV | 4.9.0.80 | 4.8.0.76 | Conflicting exact pins |
| timm | 0.9.16 | 0.6.7 | Conflicting exact pins |
| Matplotlib | 3.5.3 | ≥3.6.0 | Incompatible requirements |
| Other dependencies | Selected UniDepth inference packages | nerfacc 0.5.2, viser 0.1.21, protobuf ≤3.20.3 excluding 3.20.0 | Full [UniDepth training requirements](https://github.com/lpiccinelli-eth/UniDepth/blob/ca501ce2c621132d62090e6b1e4805b2d79593f4/requirements.txt) also require protobuf ≥4.25.3, Torch ≥2.4 and NumPy ≥2. The [builder](../docker/Dockerfile) deliberately skips them. |

**Stage 4 build.** The [isolated Dockerfile](../docker/splatslam/Dockerfile)
compiles the legacy extension in a CUDA 11.8 development stage. The final
stage uses the CUDA base image with the prebuilt module installed as
`gsplat.csrc`, which [gsplat's loader](https://github.com/nerfstudio-project/gsplat/blob/v0.1.3/gsplat/cuda/_backend.py#L54-L97)
tries first. The [launcher](../scripts/start-splatslam.sh) can verify this
path with a real render and gradient check. COLMAP and FFmpeg are needed
for upstream video preprocessing.
