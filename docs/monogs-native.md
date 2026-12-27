# SplatSLAM with exposure and local bundle adjustment

Run the standard-optimizer comparison from the parent checkout.

```bash
./scripts/start-splatslam.sh --profile splatslam-rgbd
```

On this sequence, **SplatSLAM reached 12.74 cm online ATE at 4.20 FPS**
versus 13.23 cm at 1.39 FPS for the standard MonoGS optimizer. Absolute
rotation error was slightly higher at 2.41° versus 2.32°. The largest
relative rotation error over any 30-frame span fell from 2.91° in
MonoGS to 1.76° in the shared-render run.

The new mapper revised 253 of 254 keyframes. Online and final ATE
differed by less than 0.01 cm. The online estimates already include
the effect of earlier map and keyframe corrections. Comparing these
two numbers alone cannot isolate the benefit of local adjustment.

On the 2,485 views with matched sensor depth, the shared-render map
reached **82.3% surface F1** at 10 cm versus **78.4%** for MonoGS.
Chamfer distance fell from 10.45 cm to 7.67 cm. On the full RGB sequence,
SplatSLAM gained 0.54 dB in PSNR and lowered LPIPS by 0.0199, while
MonoGS led by 0.0082 in SSIM. The sequence includes training keyframes,
so this experiment does not measure performance on unseen views.

## Freiburg 3 office

All errors are RMSE on 2,582 matched timestamps, using one rigid alignment
without rescaling. The first two columns use the original tracking outputs.
The next two use the final revised trajectory. Relative pose errors (RPE)
span 30 input frames using the original tracking estimates.

| Run | Online ATE cm ↓ | Online ARE ° ↓ | Final ATE cm ↓ | Final ARE ° ↓ | RPE mm ↓ | RPE ° ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 4 | 13.72 | 3.19 | 13.72 | 3.19 | 35.05 | 1.29 |
| Stage 4 + cameras | 13.51 | 2.70 | 13.50 | 2.70 | 30.40 | 0.97 |
| Separate renders | 14.77 | 2.34 | 14.76 | 2.34 | 24.53 | 0.69 |
| Shared render | 12.74 | 2.41 | 12.74 | 2.41 | 25.10 | 0.61 |
| MonoGS standard | 13.23 | 2.32 | 13.22 | 2.32 | 28.74 | 0.65 |

Scores below use all 2,585 input images and 2,485 matched sensor views.
Depth RMSE uses reference cameras. F1 uses a 10 cm surface tolerance.

| Run | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ | Depth RMSE cm ↓ | Chamfer cm ↓ | F1 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 4 | 17.60 | 0.6208 | 0.4946 | 71.10 | 9.93 | 77.4% |
| Stage 4 + cameras | 17.16 | 0.6294 | 0.4778 | 65.01 | 8.35 | 78.3% |
| Separate renders | 17.11 | 0.6250 | 0.4473 | 63.24 | 8.72 | 78.0% |
| Shared render | 17.66 | 0.6642 | 0.4142 | 58.29 | 7.67 | 82.3% |
| MonoGS standard | 17.12 | 0.6724 | 0.4341 | 62.41 | 10.45 | 78.4% |

| Run | ID | Keyframes revised / total | Final Gaussians | Loop FPS ↑ | Median tracking ms ↓ | Sampled peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Stage 4 | `2spuklke` | 0 / 256 | 59,918 | 4.20 | 124.3 | 2,974 |
| Stage 4 + cameras | `zyxbzk_x` | 255 / 256 | 60,000 | 4.06 | 127.4 | 2,581 |
| Separate renders | `pw8kn14l` | 253 / 254 | 60,000 | 3.20 | 135.5 | 3,146 |
| Shared render | `hdf4r4yx` | 253 / 254 | 60,000 | 4.20 | 131.7 | 2,539 |
| MonoGS standard | `native-ypJWgsav` | 249 / 250 | 37,646 | 1.39 | 501.5 | 6,340 |

![Online position error and relative rotation error over the sequence](monogs-native.png)

### How to compare the runs

* **Stage 4** is the previous [fixed-pose baseline](splatslam-refinements.md)
  at fork revision `949fb58`. **Stage 4 + cameras** adds only exposure and
  local pose adjustment to that configuration (`84a7b50`). It keeps the
  original Splatfacto map gradients and uses a separate pose derivative.
* **Separate renders** is an intermediate measurement at fork revision
  `babbaf9` with keyframe-only insertion and replay between keyframes.
  It still used separate renders for pose and map updates, a reservoir
  of 16 evicted views, the earlier bootstrap regularizer and a reset
  that preserved visible opacity. It is included to document the
  intermediate result. The current preset uses the shared render.
* **Shared render** used fork revision `87402e0`. The launcher called this
  preset `monogs-native` at the time and now calls it `splatslam-rgbd`. It includes
  the changes described below. The comparison with separate renders
  covers several changes at once.
* **MonoGS standard** is the archived standard-optimizer replay from the
  [MonoGS benchmark](monogs-rebenchmark.md). Its 17.12 dB PSNR and
  13.23 cm online ATE are the relevant targets for this experiment.
  The older 19.71 dB result came from the fixed control.

Each run used one RTX A6000. The stage 4 camera run and the shared render
used GPU 0. The separate renders used GPU 1. Some runs overlapped on
separate devices. Loop timing includes initialization, input waits, tracking,
map work and output. Device memory samples can include a display and miss
short peaks. This is one replay per configuration on one sequence. No
laptop RTX 4070 was tested.

Median mapping time was 32.5 ms in the shared-render run and 72.5 ms
in the intermediate separate-render run. Both supervised about 48,300
mapping views. Changes to the optimizer and historical sampling also
affect timing. The pipeline FPS and sampled memory figures cannot be
attributed to the renderer alone.

### Validation

The Docker suite passed 49 GPU checks, including gradients against
PyTorch for color, opacity, axial depth, projected centers and conics.
The joint camera derivative matched the separate pose derivative on a
rotated and translated synthetic view. CPU tests cover revision replay,
time association, geometry and trajectory scoring.

Two initial synthetic recovery tests with constant-depth textures failed
when re-rendered at the estimated pose. Exact depth ties can change
compositing order under tiny rotations. Both tests passed on sloped
surfaces with the original thresholds. A separate coplanar tracking test
also passes. The ambiguous visibility order remains a limitation.

## MonoGS reference configuration

The reference is [MonoGS at a34c53b](https://github.com/jagennath-hari/MonoGS/tree/a34c53b46d3163d88012d666e831f23a624c5d24)
with its standard RGB-D optimizer. The earlier [MonoGS fixed run](monogs-rebenchmark.md)
disabled both camera refinements for a controlled comparison. We keep
that historical run separate. The [TUM defaults](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/configs/rgbd/tum/base_config.yaml)
set `eval_rendering: False`. The separate post-run color refinement in
MonoGS evaluation mode is outside this online benchmark.

Both pipelines use every RGB input, identity initialization and UniDepthV2
predictions for metric depth and fixed intrinsics. Both estimate poses from
Gaussian rasterization. As in the previous reference benchmark, the MonoGS
adapter replaces the stock TUM sensor and pose loader to avoid ground-truth
inputs and runs headless. SplatSLAM uses TensorRT and a synchronous
mapper. The reference uses PyTorch, publishes ROS 2 telemetry and runs an
asynchronous backend. They are different pipelines.

### What the SplatSLAM preset enables

* **Tracking.** Optimize the camera's six motion parameters and a scalar
  log gain and bias. Compare `exp(a) * rendered_rgb + b` with observed RGB.
  Initialize the two exposure values at zero for each frame. Use Adam at
  0.003 for rotation, 0.001 for translation and 0.01 for exposure. Use up
  to 100 pose updates, stopping below a twist norm of 0.0001. Accept the
  final supported iterate. Require RGB and metric depth throughout.
* **Local bundle adjustment.** Refine the newest three keyframe poses
  in an eight-keyframe window while optimizing the map. Anchor the
  first pose and its exposure. Optimize log gain and bias on all other
  active keyframes. Use 0.0015 and 0.0005 for local rotation and translation
  updates and 0.01 for exposure. Rebuild the camera optimizer on window
  changes and retain its moments between updates. Pose increments are
  composed in camera coordinates. The latest refined keyframe can seed the
  next tracking solve. There is no global pose graph.
* **Map updates.** Use one 20 cm cutoff and one RGB-D rasterization per
  supervised view, with derivatives for map parameters, camera increments
  and exposure from the same residuals. Keep the tracker on its lighter
  backward path for a frozen map. During the 1,050 bootstrap iterations
  keep the position learning rate constant and use RGB-D alone. Thereafter
  apply the isotropy penalty once per optimizer step and decay the learning
  rate. Accumulate one view at a time to release each computation graph.
* **Insertion.** Select keyframes before adding points. Use the median
  rendered depth on supported pixels for the translation test. Draw 1/32
  of eligible pixels on the first keyframe and 1/128 on later ones. Apply
  the keyframe exposure to seed colors. Initialize scales from three-neighbor
  spacing and median depth, rotations at identity and opacity at 0.5.
* **Density.** Use the reference scene radius of 6 m. The split boundary
  is 1.8 m at initialization and 0.06 m subsequently. Draw two child
  offsets in each parent's local Gaussian frame. Run density control at
  bootstrap iterations 0, 100, …, 1,000 and at step 50 modulo 150 after
  initialization. Apply the reference 0.005 and 0.7 opacity thresholds.
  At step 500 reset opacity to 0.01. At multiples of 2,001 reproduce the
  [fork's reset](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/gaussian_splatting/scene/gaussian_model.py#L444-L457)
  literally, including its assignment of visible probabilities directly to
  the logit parameter. This converts a visible opacity p to sigmoid(p).
  Invisible points receive opacity 0.4.

### Remaining implementation differences

MonoGS takes additional mapping steps whenever its queue is idle.
SplatSLAM schedules one window step per ordinary frame and ten per
subsequent keyframe. Each step samples up to two distinct evicted views
from all earlier keyframes. Evicted RGB-D images use host memory, roughly
2.05 MiB per keyframe at 640 × 480, so CPU memory grows with keyframes.
We keep the 60,000-Gaussian capacity, 100-point floor and minimum
tracking support guard. The reference uses separate rasterization and
nearest-neighbor libraries. SplatSLAM uses gsplat projection, its own CUDA
compositor and a CPU KD-tree. Random sampling and floating-point reductions
can differ. These choices preclude exact numerical equivalence.

## Reproduce

The [Docker instructions](../docker/README.md#online-splatslam) describe the
prerequisites. The [archived benchmark](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/blob/6cab061b6c8039a031b49362e76ce84346353473/docs/monogs-native.md#reproduce)
includes the separate MonoGS launcher. To run SplatSLAM on this branch, use

```bash
./scripts/start-splatslam.sh --gpu 0 --profile splatslam-rgbd
```

To isolate changes to the camera optimizer on the earlier stage 4 map
configuration, use the following control. The two adjustment flags can
also be tested separately with this profile.

```bash
./scripts/start-splatslam.sh --profile splatslam-window --near-plane 0.2 \
    --stable-projection --adaptive-seeds --densify --exposure --local-ba
```

Set `run` to the printed SplatSLAM replay directory. The RGB-only auditor
checks causal keyframe membership, first-frame anchoring, finite exposures,
rigid poses, view counts and map edits. Original per-frame estimates are
immutable. Later updates live in each row's `keyframe_updates` list.

```bash
data=data/rgbd_dataset_freiburg3_long_office_household
python3 tests/verify-splatslam-replay.py "$run" "$data/rgb.txt"
python3 tests/evaluate-splatslam-trajectory.py "$run" "$data/groundtruth.txt"
python3 tests/evaluate-splatslam-trajectory.py "$run" "$data/groundtruth.txt" --final
./scripts/evaluate-splatslam.sh images "$run"
./scripts/evaluate-splatslam.sh geometry "$run"
```

Only offline scoring uses the reference trajectory and sensor depth.
Image scoring uses final poses and raw map color, with no per-view exposure
correction during scoring. See the [geometry protocol](geometry-fr3.md)
for timestamp pairing, rigid alignment and surface sampling.
