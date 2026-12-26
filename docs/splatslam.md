# SplatSLAM architecture and dependency review

The [Stage 5 mapper](#stage-5-metric-depth) uses known camera poses and registered
sensor depth from a short Freiburg 3 office sequence. The original RGB method
remains available in the same image. MonoGS runs separately.
Two independent issues prevent direct reuse for tracking. The trainer does
not register camera parameters and the renderer omits camera gradients.

## Scope and checkout

The parent repository pins [Jagennath Hari's fork](https://github.com/jagennath-hari/SplatSLAM)
at [8961c68](https://github.com/jagennath-hari/SplatSLAM/tree/8961c6884e5196104e26326c68ebd74319a2bf32).
It adds a metric plugin to [Alessandro Potenza's original SplatSLAM](https://github.com/alepot55/SplatSLAM)
at `a2c79d0`. The [upstream README](https://github.com/alepot55/SplatSLAM/blob/a2c79d085011a1bf38ee8f369a2781879fc8c5f9/README.md#citation)
identifies the project as MIT licensed. This revision has no standalone license file.
Preserve the attribution and obtain the upstream notice before redistributing copied source.

Existing checkouts can initialize just this submodule from the repository root.

```bash
git submodule update --init --recursive -- SplatSLAM
git submodule status -- SplatSLAM
```

A recursive clone includes it automatically. The parent records a commit, so
updating the fork's `main` alone leaves this checkout unchanged. Make future
mapper changes on a branch in the fork, publish those commits there, then advance
the parent pointer. Keep Docker, dataset adapters and evaluation in the parent.
The current [launcher](../scripts/start.sh) still starts MonoGS.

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
for upstream video preprocessing. Our [posed TUM fixture](../docker/splatslam/scene.py)
uses training-view feature matches for the original RGB baseline.

## Metric integration boundary

### Input and coordinate conventions

[MonoGS's TUM parser and dataset](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/dataset.py) match a depth
timestamp but discard its index, build `neural_depth` cache paths and estimate
intrinsics from RGB. The sensor experiment must keep the matched PNG path, use
known intrinsics and bypass UniDepth. [TUM's format](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)
uses registered RGB and depth. Divide nonzero PNG values by 5,000 once. Retain
a validity mask, reject non-finite values and identify the depth source.
For ROS, check the image encoding and scale at ingestion. The current subscriber
stores `depth_scale` but passes through the depth array and can remap only RGB.

Use an explicit frame ID, timestamps, aligned RGB, camera-axis depth in metres,
validity mask, calibrated intrinsics, image size and pose convention at the
boundary. Keep ground-truth poses separate from estimated poses.

1. Backproject valid pixels as `p_camera = z K⁻¹ [u, v, 1]ᵀ`. The local
   parser stores world-to-camera `T_cw`. Transform points to world coordinates
   with its inverse. For Nerfstudio supply
   `T_wc_ns = inverse(T_cw) · diag(1, -1, -1, 1)`, taking the first three rows.
   Splatfacto reverses the axis flip internally. Do not invert a raw TUM
   camera-to-world pose a second time.
2. Disable [automatic pose scaling, centering and orientation](https://github.com/nerfstudio-project/nerfstudio/blob/v1.0.1/nerfstudio/data/dataparsers/nerfstudio_dataparser.py#L231-L249)
   for a shared metric frame. Check any supplied dataset transforms. Apply
   resizing and distortion corrections consistently to RGB, depth, masks and
   intrinsics. Verify pixel centers against the [gsplat convention](https://github.com/nerfstudio-project/gsplat/blob/v0.1.3/gsplat/cuda/csrc/helpers.cuh#L7-L9).
3. Start with subsampled RGB-D seeds, then add masked depth supervision.
   Rasterize camera-space z as a feature and normalize by accumulated opacity
   where coverage is sufficient. The [rasterizer](https://github.com/nerfstudio-project/gsplat/blob/v0.1.3/gsplat/rasterize.py#L227-L239)
   differentiates features, while its sorting-depth input gets no gradient.
   [Projection backward](https://github.com/nerfstudio-project/gsplat/blob/v0.1.3/gsplat/cuda/csrc/backward.cu#L348-L357)
   can propagate feature-depth gradients to Gaussian centers. Verify on a
   known plane, low opacity, missing pixels and an empty map before training.

### Checks on local TUM data

Replayed the parser's nearest-neighbor association with both offsets below
80 ms and successive accepted RGB timestamps more than 1/32 s apart. All
matched RGB and depth paths existed. These counts describe the input only.

| Sequence | RGB rows | Retained frames | Distinct depth files used | RGB–depth absolute offset, median / p95 / max (ms) |
| --- | ---: | ---: | ---: | ---: |
| [Freiburg 1 desk](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/configs/rgbd/tum/fr1_desk.yaml) | 613 | 592 | 549 | 11.83 / 17.09 / 50.43 |
| [Freiburg 3 office](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/configs/rgbd/tum/fr3_office.yaml) | 2,585 | 2,515 | 2,463 | 0.026 / 0.85 / 35.15 |

The first, middle and last retained pairs per sequence had 640×480 RGB and
16-bit grayscale depth. A float64 pinhole backprojection and same-view
reprojection through the proposed pose conversion recovered valid pixels to
within 1e-9 pixels. This checks algebra only. Cross-view alignment, distortion
and renderer sampling still need tests. Start with Freiburg 3 for its tighter
typical synchronization and already undistorted images. Log reused depth
indices and avoid sharing a depth file across training and held-out views.

### Tracker and map exchange

[MonoGS tracking](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/slam_frontend.py) renders at each pose update
and uses [RGB-D losses](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/slam_utils.py), exposure, opacity,
median depth and per-Gaussian visibility. The [backend](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/utils/slam_backend.py)
receives initialization and keyframe messages and returns a cloned map, visibility
masks and updated keyframe poses. A point cloud alone cannot support this loop.

- **First tracking experiment.** Keep the [MonoGS pose-gradient renderer](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/gaussian_splatting/gaussian_renderer/__init__.py)
  on the frontend. Export a detached, versioned snapshot from the mapper with
  positions, log scales, quaternions, opacity logits, spherical harmonics and
  active degree. Check parameter order and activation functions. Compare two
  renders at fixed poses before optimizing a perturbed pose. Verify nonzero,
  finite rotation and translation gradients and decreasing pose error.
- **Renderer differences.** The [MonoGS kernel](https://github.com/rmurai0610/diff-gaussian-rasterization-w-pose/blob/43e21bff91cd24986ee3dd52fe0bb06952e50ec7/cuda_rasterizer/forward.cu#L365-L390)
  accumulates weighted depth without alpha normalization and counts selected
  pixel contributions in `n_touched`. Splatfacto divides by alpha in evaluation.
  Match depth semantics explicitly. Compute visibility in the tracking renderer
  for each active keyframe against the same map revision. Projected radii alone
  cannot reproduce `n_touched`.
- **Online mapping.** Replace random sampling with ordered keyframe arrival,
  bounded replay and a finite work budget. Keep Adam moments aligned when
  inserting or pruning rows. Invalidate stale masks after map changes. Measure
  the combined memory of mapper, tracker snapshots, image cache and UniDepth
  before choosing limits for the RTX 4070. A ten-camera window alone gives
  no VRAM guarantee.

## Reproduction acceptance checks

1. In a clean container, run `pip check` and verify
   `ns-train gaussian_splatting_slam --help`. Log the submodule SHA and resolved
   dependencies. Keep the original method and its defaults as a control.
2. Train on a small prepared scene with known poses and sparse points. Confirm
   finite loss, changing Gaussian means, fixed cameras and a successful step
   beyond the first eligible refinement. Checkpoint and reload for a held-out
   render. Record peak VRAM and separate cold compilation from training time.
3. For metric mapping compare RGB-only, depth initialization alone
   and initialization plus depth loss on identical views. Measure held-out
   depth RMSE with valid coverage and RGB quality. Report trajectory error only
   when estimating poses, using rigid alignment without scale correction.

See the [Docker guide](../docker/README.md#splatslam-offline-baseline) for
the commands and output definitions. Streaming and tracker integration remain
future work.

### Stage 4 reference run

The default launcher ran the unmodified plugin at `a2c79d0` on one RTX A6000
with driver 620.73.04, CUDA 11.8 and seed 42. The input was 16 training views
and one held-out view of Freiburg 3 office with supplied poses. The renderer
passed the forward and gradient checks. Gaussian centers changed on the first
update, training losses stayed finite and the pose offsets remained zero.

| Measurement | Result |
| --- | ---: |
| Steps | 1,500 |
| Initial sparse points / final Gaussians | 4,353 / 5,019 |
| Training loop including evaluation and save | 32.33 s |
| Peak PyTorch allocation / reservation | 124.9 / 154 MiB |
| Peak device usage sampled every 10 steps | 513.6 MiB |
| Held-out PSNR / SSIM / LPIPS after reload | 24.95 dB / 0.822 / 0.284 |

These values describe one run. Repeated GPU runs varied slightly even with
the same seed. The held-out render preserved the tabletop objects but blurred
the foreground chair and some boundaries. The memory sample excludes scene
preparation and checkpoint reload. The RTX 4070 and larger maps remain untested.

### Stage 5 metric depth

The [scene adapter](../docker/splatslam/scene.py) pairs each of the 17 selected
RGB frames with its nearest depth timestamp within 20 ms. It rejects reuse of a
depth file. The largest observed offset was 0.741 ms. Frame 108 (zero-based
RGB row, timestamp `1341847984.343094`) is reserved for validation and testing.
Its RGB and depth are excluded from the point cloud and training samples.

The adapter converts 16-bit PNG depth to float32 metres once and stores the
source timestamp in `transforms.json`. For depth initialization, it samples
every eighth pixel on each axis, transforms valid points with the supplied
TUM camera-to-world pose, then keeps one colored point per 3 cm voxel.
Backprojection uses OpenCV pixel indices. Nerfstudio receives the flipped
camera axes and a half-pixel principal point adjustment.

The [RGB-D plugin](https://github.com/jagennath-hari/SplatSLAM/blob/8961c6884e5196104e26326c68ebd74319a2bf32/gaussian_splatting_slam/metric.py)
disables scene normalization and requires matching full-resolution depth arrays.
A separate training projection preserves the original RGB screen-space gradients
for refinement. A second rasterization accumulates camera-axis z as a color
channel. Dividing by opacity gives expected depth. The RGB-D objective adds
0.2 times the mean absolute depth residual over positive, finite sensor pixels
with opacity at least 0.1. A view with no eligible pixels contributes zero
depth loss. The weight and thresholds are initial choices for this experiment.

The [launcher](../scripts/start-splatslam.sh) checks the parsed coordinate
frame, Gaussian updates, fixed poses and checkpoint reload. Its `--check`
option also verifies unit conversion, temporal association, held-out geometry
exclusion, invalid depth masks and the gradient of a synthetic plane at 2 m.

**Reference comparison.** Each run used seed 42, 1,500 steps, 16 training
views, one held-out view and an RTX A6000 with driver 620.73.04. Both depth
modes used byte-identical seed clouds. After checkpoint reload, all three
renders covered the same 257,003 valid sensor pixels at opacity ≥ 0.5.
No alignment or scale fit was applied to the rendered depths.

| Mode | Depth RMSE (m) | Depth MAE (m) | Coverage | PSNR (dB) | SSIM | LPIPS | Initial / final Gaussians | Training (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rgb` | 1.0526 | 0.5568 | 100% | 24.93 | 0.828 | 0.280 | 4,353 / 5,232 | 32.76 |
| `depth-init` | 0.2593 | 0.1138 | 100% | 26.90 | 0.869 | 0.180 | 23,757 / 20,505 | 34.81 |
| `rgbd` | 0.1945 | 0.0515 | 100% | 26.70 | 0.866 | 0.182 | 23,757 / 17,812 | 39.10 |

Depth seeding changed both the point distribution and the number of points.
With identical seeds, adding depth supervision reduced RMSE by 25.0% and
cost 0.20 dB of RGB PSNR on this view. The rendered surface extends into
holes in the sensor map. Those pixels have no reference and are excluded.
This small fixed-pose test measures reconstruction only. It gives no estimate
of trajectory drift or generalization to other sequences.

The RGB-D run peaked at 163.7 MiB allocated and 194 MiB reserved by PyTorch
during training. Sampled device usage reached 553.6 MiB. These figures
exclude checkpoint reload and any online tracker. The RTX 4070 still needs
a hardware test.
