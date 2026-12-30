# SplatSLAM architecture and dependency review

During dataset replay, the [online launcher](../scripts/start-splatslam.sh) consumes RGB frames and
timestamps, estimates poses and uses FoundationGeo depth supervision on every update.
For [live ROS 2 input](inputs.md#ros-2-and-camera-input), the camera can supply intrinsics, registered depth or both.
See the [Docker instructions](../docker/README.md#online-splatslam) to reproduce
the experiment. The [previous offline experiments](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/blob/e0e380575f70adfe6dcfb03836277aeef4baf07c/docs/splatslam.md#stage-5-metric-depth)
used supplied poses and sensor depth. Their results are historical and cannot
be compared directly with this replay.

## Scope and checkout

The earlier replay reviewed below pinned [Jagennath Hari's fork](https://github.com/jagennath-hari/SplatSLAM)
at [adeeb50](https://github.com/jagennath-hari/SplatSLAM/tree/adeeb5054e9693553f41d1d123869261326bbf42).
It adds an online mapper and a metric plugin to [Alessandro Potenza's original SplatSLAM](https://github.com/alepot55/SplatSLAM)
at `a2c79d0`. The [upstream README](https://github.com/alepot55/SplatSLAM/blob/a2c79d085011a1bf38ee8f369a2781879fc8c5f9/README.md#citation)
identifies the project as MIT licensed. This revision has no standalone license file.
Preserve the attribution and obtain the upstream notice before redistributing copied source.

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

The following describes the earlier standalone `splatslam` profile. The
[MonoGS-style profiles](monogs-profile.md) change the pose solver, loss
functions, camera policy and mapping schedule. All use the same Gaussian
renderer for tracking and insert and prune points. The [demo profile](monogs-native.md)
refines recent poses and exposure during mapping.

### Prediction and camera tracking

In the historical baseline the [predictor](../src/camera/predict.py) passed the current RGB image
alone to [UniDepthV2 ViT-L/14](https://huggingface.co/lpiccinelli/unidepth-v2-vitl14/tree/52b349b514bd8b47642f67ac78cb7b5dc5c51dd9).
The [packet](../src/shared/stream.py) contains RGB8, float32 axial depth
in metres and estimated focal lengths and principal point. The tracker and
mapper use the same estimates for that frame. The end marker distinguishes a
completed sequence from a broken pipe. No sensor depth, ground-truth poses,
calibration files or MonoGS prediction cache are read.

The design draws on [MonoGS pose tracking](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/slam_frontend.py#L140-L209)
and its [RGB-D tracking loss](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/slam_utils.py#L87-L121).
The [SplatSLAM tracker](https://github.com/jagennath-hari/SplatSLAM/blob/adeeb5054e9693553f41d1d123869261326bbf42/gaussian_splatting_slam/raster_tracking.py)
runs before each mapping update after initialization.

1. Define the origin at the first camera. Start the next pose at the previous
   estimate, then use a damped constant-velocity prediction once two poses
   are available. The [camera adapter](../src/mapper/scene.py)
   re-orthogonalizes the axes. It logs OpenCV camera-to-world poses and flips
   y and z for Nerfstudio.
2. Freeze the Gaussian map. The pinned gsplat projection kernel lacks view
   matrix gradients. Apply the inverse motion to detached Gaussian centres
   and rotations about the current camera centre. Differentiating through
   the transformed Gaussians gives both translation and rotation gradients
   while keeping the map fixed.
3. Rasterize RGB and camera-axis depth together at half resolution with the
   [tracking CUDA extension](raster-tracking.md). Keep
   equal-depth groups in stable compositing order during a local solve.
   The depth feature retains the actual projected z. Normalize by opacity.
4. Optimize the six motion parameters with Adam.
   Weight RGB L1 and clipped depth L1 by squared opacity on valid predictions.
   The depth term has weight 0.2 and a 0.5 m residual cap. Use the best
   supported loss observed in the iteration budget. If initial weighted
   coverage falls below 2.5%, stop before corrupting the map.

There is no optical flow, PnP or supplied-pose fallback. Camera intrinsics and
metric scale are predictions. Their errors can accumulate as drift. The current
implementation does not relocalize a lost camera. Loop closure is available
as an [experimental option](revisits.md) and off by default. [Live ROS 2 ingestion](inputs.md#ros-2-and-camera-input)
is now available in the parent launcher.

### Map updates

The [incremental mapper](https://github.com/jagennath-hari/SplatSLAM/blob/adeeb5054e9693553f41d1d123869261326bbf42/gaussian_splatting_slam/online.py)
uses the fork's metric Splatfacto model, Gaussian learning rates and RGB-D
objective. A causal update loop replaces the original full-dataset sampler
and periodic split callbacks.

1. Initialize from the first frame on an eight-pixel grid. Before optimizing
   each subsequent frame, render the existing map at its estimated pose.
   Insert grid samples where opacity is below 0.5 or predicted depth is less
   than 80% of rendered depth, indicating possible foreground.
2. Track support and contradictions for each Gaussian across incoming views.
   Inspired by [MonoGS observation counts](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/slam_backend.py#L236-L270),
   use a projected-centre depth test with tolerance `0.05 m + 0.15 × predicted depth`.
   A centre inside the tolerance gains support. One in front by more than the
   tolerance contradicts the predicted free space. Occluded, invalid and
   out-of-frame samples are ignored. Prune after at least three contradictions
   with fewer than two supporting observations. This is an approximation to
   visibility. The gsplat renderer does not expose MonoGS pixel touch counts.
   Also remove Gaussians with opacity below 0.01. At the 60,000-point cap, release
   up to 10% of capacity per frame from the lowest-opacity survivors as needed.
   Apply the same row selection to all six Gaussian parameter tensors and
   Adam's two moment tensors, support and contradiction counters. New rows start with zero moments and counters.
3. Optimize the current view first. Alternate it with older views from a
   five-frame window. Every update combines the original RGB loss with 0.2
   times masked depth L1. The separate depth rasterization uses axial depth as
   a differentiable feature divided by opacity. Supervision requires finite
   positive predictions and opacity ≥ 0.1. Missing supervision fails the step.
4. Record each pose and update in `trajectory.jsonl`. Save render
   snapshots every 50 frames and at completion. Reload the final snapshot
   and reconstruct the last mapped image. There is no withheld frame.

### Full-sequence verification

The [audit script](../evaluation/audit.py) checks every input
timestamp against the trajectory, proper rigid transforms, tracking losses,
coverage, median tracking time, step counts, the replay window, Gaussian insertions and removals, and final
artifacts. Run it with Python 3.8+ against a completed full replay.

```bash
python3 evaluation/audit.py output/splatslam/fr3-online-RUN_ID \
    data/rgbd_dataset_freiburg3_long_office_household/rgb.txt
```

### Freiburg 3 office results

See the [motion and density experiments](monogs-optimization.md) for the latest
image quality, offline trajectory errors, repeatability and latency measurements.
The results below use earlier revisions.

The [full replay](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/tree/0f710796ed152457f2e1d3154b0162fc9e7babd8)
passed the audit using an RGB-only dataset directory and one RTX A6000.
The two containers shared GPU 0. Other tests ran on a separate GPU on
the same host during part of this run. Timing and map counts vary between runs.

| Measurement | Result |
| --- | ---: |
| RGB timestamps processed in order | 2,585 / 2,585 |
| Initial camera / tracked poses | 1 / 2,584 |
| Mapping updates | 10,400 |
| Mapping loop including input, warmup and snapshots | 403.97 s (6.40 frames/s) |
| Median prediction / packet wait / tracking / mapping | 62.72 / 1.60 / 67.10 / 39.69 ms |
| Gaussians initialized or added / removed | 97,357 / 85,591 |
| Removed for repeated depth contradictions | 11,122 |
| Peak / final active Gaussians | 12,179 / 11,766 |
| Peak sampled device memory | 3,813 MiB |
| Final-frame reconstruction PSNR / SSIM | 20.44 dB / 0.701 |
| Final-frame depth agreement RMSE | 0.478 m |

Tracking reduced its objective on 2,367 transitions. On 217 transitions it
retained the initial estimate. The predicted horizontal focal length ranged
from 488 to 665 pixels for a single camera, a potential source of drift.
The audit checks consistency. Absolute trajectory and depth accuracy remain
unmeasured. Device memory samples can miss short peaks. The RTX 4070 remains
untested.

![Freiburg 3 office timing, active map size and RGB-D tracking loss over all frames](splatslam-fr3-profile.png)

### GPU contention with PyTorch

I tested GPU contention on one RTX A6000 by sending the first 128 predictions
to the mapper and saving the same binary packets. I replayed the packets
through the same mapper image on that device with the inference process
absent. Both runs used the default tracking and mapping budgets. The table
excludes initialization and checkpoint writes.

| Measurement | Live UniDepthV2 | Cached packets |
| --- | ---: | ---: |
| Median packet wait and transfer | 1.65 ms | 1.52 ms |
| Median tracking time | 75.81 ms | 60.01 ms |
| Median mapping time | 37.87 ms | 35.99 ms |
| Median total time per frame | 115.76 ms | 100.41 ms |
| 90th percentile total time | 226.86 ms | 120.23 ms |

The total is computed per frame before taking percentiles. Inference
overlaps mapping and took a median of 60.37 ms on the live run. Removing
concurrent inference reduced median processing time by 13.3% in this pair.
A short packet wait can hide GPU contention. Timing varies with the scene
and system load. The two runs ended with slightly different Gaussian counts.

The [UniDepthV2 precision study](unidepth-precision.md) measures actual
TensorRT engines separately. It compares predicted depth and camera
intrinsics against FP32 and checks the full online replay. The PyTorch control uses the upstream model's FP16 autocast policy.
The [CUDA graph study](tensorrt-tuning.md) measures the later TensorRT profiles.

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
when building the reproduction image. The historical comparison uses the archived
[base image](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/blob/6cab061b6c8039a031b49362e76ce84346353473/docker/Dockerfile) and [runtime pins](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/blob/6cab061b6c8039a031b49362e76ce84346353473/config/requirements-docker.txt).

| Dependency | Historical MonoGS image | SplatSLAM baseline | Consequence |
| --- | --- | --- | --- |
| Python / NumPy | 3.10 / 1.26.4 | 3.10 / <2 | Common starting point |
| CUDA / Torch / torchvision | 12.1.1 / 2.4.1 / 0.19.1 | 11.8 / 2.1.2+cu118 / 0.16.2+cu118 | Different documented stacks. Keep xformers and compiled extensions paired with their own Torch builds. |
| Renderer | MonoGS rasterizer and simple-knn | gsplat 0.1.3 | The plugin calls the legacy six-output projection API directly. |
| OpenCV | 4.9.0.80 | 4.8.0.76 | Conflicting exact pins |
| timm | 0.9.16 | 0.6.7 | Conflicting exact pins |
| Matplotlib | 3.5.3 | ≥3.6.0 | Incompatible requirements |
| Other dependencies | Selected UniDepth inference packages | nerfacc 0.5.2, viser 0.1.21, protobuf ≤3.20.3 excluding 3.20.0 | Full [UniDepth training requirements](https://github.com/lpiccinelli-eth/UniDepth/blob/ca501ce2c621132d62090e6b1e4805b2d79593f4/requirements.txt) also require protobuf ≥4.25.3, Torch ≥2.4 and NumPy ≥2. The [builder](../docker/camera/Dockerfile) deliberately skips them. |

**Stage 4 build.** The [isolated Dockerfile](../docker/mapper/Dockerfile)
compiles the legacy extension and `_splatslam_rgbd` in a CUDA 11.8 development stage. The final
stage uses the CUDA base image with the prebuilt module installed as
`gsplat.csrc`, which [gsplat's loader](https://github.com/nerfstudio-project/gsplat/blob/v0.1.3/gsplat/cuda/_backend.py#L54-L97)
tries first. The [launcher](../scripts/start-splatslam.sh) can verify this
path with a real render and gradient check. COLMAP and FFmpeg are needed
for upstream video preprocessing.
