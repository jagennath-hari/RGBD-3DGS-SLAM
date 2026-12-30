# Experimental feature regions

Run `./run.sh --semantics` for FR1 Desk with the normal RGB tracking
defaults. In Viser, **Feature regions** switches between region colors and
the original RGB appearance. Gray means the Gaussian has no current assignment.
The toggle also works after mapping finishes.

For a paired experiment on one GPU, run the following commands sequentially.

```bash
./run.sh --headless --no-ros --motion-prior orb-pnp
./run.sh --headless --no-ros --motion-prior orb-pnp --semantics
```

The experiment uses the Docker RGB-D profile with predicted depth and the
default UniDepthV2 TensorRT CUDA graph. A supplied camera calibration is supported.
Omit `--semantics` when using an external depth topic. The existing sensor
path can skip the encoder completely. The Kaggle notebooks keep their pinned
runner and recorded results.

If you already have a checkout, run `git submodule update --init --recursive`
after updating this branch. The feature pass requires the pinned SplatSLAM
CUDA extension. The launcher rebuilds it when the source changes.

## FoundationGeo v1.1

```bash
./run.sh --depth-backend foundationgeo --semantics
```

For the [optimized encoder, decoder and CUDA graph](depth-scale-lab.md#foundationgeo-tensorrt-camera)
use `./run.sh --depth-backend foundationgeo-trt --semantics`.

The `foundationgeo` backend selects a separate PyTorch camera image. The first run downloads the
[pinned model](https://huggingface.co/mxliu-hku/FoundationGeo-1.1/tree/d2d95d9e8c1c7484b3097292138e4354aee340e2)
to the Docker cache. It skips UniDepthV2 and TensorRT. Omit `--semantics` for
depth and camera estimation alone. For a sensor depth topic, leave out both
options to use the existing RGB-D path.

The adapter uses the [FoundationGeo inference code](https://github.com/mx-liu6/FoundationGeo/blob/66cf25886b34808405049a8b4579ed9c583a22e9/foundationgeo/model/v1.py)
with FP16 autocast and a 1,640-token budget. It reads axial Z in metres from
`depth_metric` and marks invalid pixels with zero. The model's `depth` field
is relative. For replay, the first five RGB frames determine a fixed camera
with centered principal point and equal focal lengths in pixels. With ROS
CameraInfo, the depth model uses the horizontal field of view derived from
the supplied focal length. The mapper keeps the full supplied calibration.

Its metric scale needs one correction per camera. See [Depth scale](inputs.md#depth-scale).

The [checkpoint card](https://huggingface.co/mxliu-hku/FoundationGeo-1.1)
lists MIT. The DINOv3 backbone has [separate terms](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/LICENSE.md).
The image includes a copy at `/opt/geo/DINOV3-LICENSE.md`.

## DepthMaster

**License review is pending.** PolyU lists its [code](https://github.com/PolyU-VCLab/DepthMaster)
and [checkpoint](https://huggingface.co/VCLab-PolyU/DepthMaster) as MIT.
Its [Mirror module](https://github.com/PolyU-VCLab/DepthMaster/tree/b6a80836343438f63c1b55883a8e7da94e29e6bc/depthmaster/model/mirror_vgt)
identifies code adapted from HunyuanWorld-Mirror.
[Tencent's terms](https://github.com/Tencent-Hunyuan/HunyuanWorld-Mirror/blob/main/License.txt)
exclude the EU, UK and South Korea. Confirm applicable permissions with
the authors before deployment or redistribution. The default image skips
this model entirely.

```bash
./run.sh --depth-backend depthmaster --semantics
```

The launcher builds a separate camera image and caches the 1.54 GB
checkpoint. It uses perspective mode, a 1,610-token budget and PyTorch
scaled dot product attention. The model estimates metric axial depth
and a centered pinhole camera from RGB. With ROS CameraInfo, as for
FoundationGeo, only the horizontal field of view conditions the depth
prediction. The mapper uses all four supplied camera parameters.

For regions, the adapter taps MirrorLite block 18, drops the camera and
conditioning tokens and subtracts the mean patch vector for each image.
Without centering, 42,446 of 47,292 labeled Gaussians shared one ID in
the first FR1 Desk run. After centering, the largest ID covered 3,196 of
27,159 labeled Gaussians. The new map still has many small fragments,
including 322 singletons across 1,514 regions. These were independent
replays. The feature changes do not feed into pose estimation.

## How IDs persist

1. Reuse layer 18 of UniDepthV2 ViT-L/14, FoundationGeo DINOv3 ViT-L/16 or DepthMaster MirrorLite ViT-L/14
   during depth prediction. Project each patch to
   64 dimensions with a fixed random matrix, normalize it and transmit a
   35 × 46 FP16 grid with each RGB-D frame. The mapper decides which frames
   are keyframes downstream, so the extra 206,080 bytes travel on every frame.
2. On keyframes, form fine and coarse connected patch groups using feature
   similarity, RGB contrast and depth continuity. Blend a patch with each
   group descriptor only if they agree. Rasterize at the refined pose. Each pixel votes
   for the Gaussians that contributed to it, weighted by opacity times
   remaining transmittance. The vote tapers to zero when the axial depth
   residual reaches 3 cm plus 6% of observed depth. Even a rejected
   foreground Gaussian occludes the surface behind it.
3. Keep a unit descriptor and a bounded weight per Gaussian. Reject footprints
   with less than 0.1 effective pixel mass or mean feature length below 0.65.
   Cap new evidence at one per view and total weight at eight. Cosine agreement
   strengthens an update. Below 0.55, a conflicting observation can reduce
   the weight by at most 0.25 and cannot write a descriptor or vote on an ID.
   When the weight reaches zero, later observations can initialize it again.
4. For each coarse group,
   pool compatible fused descriptors of contributing Gaussians whose projected
   centers also agree in depth. Compare this result with overlapping region
   prototypes. An existing ID needs cosine similarity of at least 0.78, three
   votes and 60% of compatible votes. An ambiguous vote leaves the IDs alone.
   A contrary assignment reduces support by one before a row can change IDs.
   Update a matched prototype once per keyframe from its largest matching group.
5. Preserve row identity through pruning. Clones inherit their parent's state.
   Split children get its ID and descriptor with half the feature weight and
   half the support rounded up. Fresh observations start unknown.
6. At each grouping pass with three recent keyframes, project the current
   map into those cameras using their latest poses. Sample one ray per
   patch center. Composite visible feature vectors front to back with
   depth weighting. Require at least 32 reliable patch centers per view.
   Take one bounded cosine-loss step using the first and last views. Only
   descriptors visible in both can move. Keep the update if the fitting
   loss and the middle view's loss both fall. Poses, opacity, color and
   geometry stay frozen. The middle view already contributed to feature
   fusion, so this check cannot establish accuracy on unseen images.
7. On the first keyframe, every six keyframes thereafter, after map corrections
   and at the end, group adjacent fragments in 3D. Require contact at three
   or more separate Gaussian centers on each side and agreement with a common
   anchor. This limits merges through thin bridges. For weakly supported rows,
   compare local votes for the leading two IDs and check the winning prototype.
   Skip close calls. Reject new collisions across strong feature boundaries.
   The next pass can undo a merge because it starts from the direct observations.

These are surface groups, with IDs local to one run. Two objects can share a
region and one object can span multiple regions. Fine details can disappear
at patch resolution, and revisiting a surface after all its rows were pruned
can produce a new ID. Grouping uses no class names or text prompts.
Very small regions can disappear, especially with fewer than eight Gaussians.

The two group scales follow the idea of [LangSplat's multiscale masks](https://github.com/minghanqin/LangSplat/blob/main/preprocess.py).
We reuse the depth encoder and refine the online feature average. [Feature 3DGS](https://github.com/ShijieZhou-UCLA/feature-3dgs/blob/main/train.py)
and [LangSplatV2](https://github.com/ZhaoYujie2002/LangSplatV2/blob/main/train.py)
train against rendered feature maps. Our local vote uses existing region prototypes
and requires no offline training, learned codebook or additional model.

## Outputs

The mapper saves region data alongside the model in `map.pt`. The evaluator
writes `regions.npz` next to `gaussians.ply`. Each PLY row has a grouped
`region_id` for the viewer, a `direct_region_id` from keyframe votes and
`support` for that direct assignment. A propagated ID adds no support.
ID zero means unknown. Each `prototype_id` identifies the corresponding
group's normalized mean in `descriptors`. IDs may have gaps.

The `embedding` array holds one 64-dimensional FP16 feature per PLY row.
`feature_weight` holds the corresponding FP32 evidence. A zero weight means
no current descriptor. A Gaussian can have a feature before it has a region ID.
Online memory uses FP32 for both, about 14.9 MiB at 60,000 Gaussians, excluding
temporary buffers.

The `semantics` section in `report.json` records the number of rows with
feature evidence (`embedded`), active regions, assigned
Gaussians, and those with evidence of at least two (`confirmed`). Support
is capped at eight and decreases on disagreement. The `agreement` fraction
counts known votes for the winner among accepted matches only. It measures
internal consistency and excludes ambiguous and unseen regions. Measuring
object accuracy requires independently annotated data. Compare `regions`
and `assigned` with `direct_regions` and `direct_assigned` to check how much
grouping changed the map. Median and mean keyframe times include periodic
grouping passes. The mean captures their cost better. Use end-to-end FPS
to include the feature projection and transfer cost.

`feature_refinements` records each eligible trial. Compare `fit` with
`fit_trial` and `check` with `check_trial` for cosine loss before and
after each proposed step. Lower is better. Rejected proposals have
`accepted` set to false and leave the feature memory unchanged.

## Checking fragmentation

On three previously exported maps, we ran one grouping pass with no prior
group assignments. Gaussian rows, embeddings, direct IDs and camera poses
were fixed. Coverage is the percentage of Gaussians with a nonzero ID.

| Map | IDs before → after | IDs under 10 rows | Coverage |
| --- | ---: | ---: | ---: |
| FR1 Room, FoundationGeo | 1,670 → 379 | 1,307 → 57 | 69.3% → 76.5% |
| FR1 Desk, FoundationGeo | 520 → 159 | 341 → 44 | 77.4% → 84.1% |
| FR1 Desk, UniDepthV2 | 662 → 212 | 458 → 41 | 71.4% → 76.4% |

Suppression of small fragments directly affects these counts. Inspect
the same views for lost objects and merged boundaries before drawing
conclusions about segmentation quality.

A separate RTX A6000 replay with FoundationGeo TensorRT, FR1 Room at
stride 16, calibrated depth scale and loop closure processed 86 frames.
The final map had 1,596 direct IDs and 363 grouped IDs. Semantic processing
over 79 keyframes took 10.6 ms median, 44.2 ms mean and 196.9 ms at the
95th percentile. The periodic CPU grouping pass can cause visible pauses.

### Three-view refinement trial

Repeating those Room settings with sampled feature rendering accepted
13 of 15 proposals over 78 keyframes. Averaging across all trials and
counting rejected steps as unchanged, the middle view's cosine loss fell
from 0.2770 to 0.2727. Mean semantic time was 46.5 ms per keyframe and
the median was 11.1 ms. The final map had 369 regions covering 76.7% of
60,000 rows, compared with 363 regions and 77.7% in the previous replay.
The two runs selected different keyframes. These results show a small
improvement in feature agreement during refinement. Object boundary
quality remains unverified.

## FR1 Desk experiments

[PR #11](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/pull/11) tracks the
comparison with per-Gaussian memory. To evaluate stability, compare IDs on
the same surviving Gaussian rows before and after each keyframe. Count lost
assignments separately from changes caused by pruning. Coverage alone can
increase when unrelated objects merge.

### Depth backend comparison

```bash
./run.sh --headless --no-ros --motion-prior orb-pnp --semantics
./run.sh --headless --no-ros --motion-prior orb-pnp --semantics --depth-backend foundationgeo
./run.sh --headless --no-ros --motion-prior orb-pnp --semantics --depth-backend depthmaster
```

One run per listed revision on the same RTX A6000 with all 613 RGB frames,
per-Gaussian feature memory and up to 60 tracking steps. The first two
runs were recorded earlier. All used the same SplatSLAM pin. Timing
includes the different runtime optimizations available for each backend.

| Measure | UniDepthV2 TensorRT (`61fd7e0`) | FoundationGeo PyTorch (`9bbbfed`) | DepthMaster PyTorch (`ed565cc`) |
| --- | ---: | ---: | ---: |
| Model parameters (millions) | 353.83 | 313.00 | 385.19 |
| Median camera inference including transfer (ms) | 42.46 | 94.39 | 103.07 |
| Loop FPS | 3.54 | 3.24 | 3.23 |
| Sampled device peak during mapping (MiB) | 2,661 | 3,621 | 4,757 |
| Final SE(3) ATE RMSE (cm) | 3.36 | 16.71 | 12.60 |
| Final ARE RMSE (degrees) | 2.19 | 1.49 | 7.62 |
| PSNR (dB) | 17.88 | 18.89 | 16.81 |
| SSIM | 0.6863 | 0.7328 | 0.6603 |
| LPIPS | 0.3282 | 0.2902 | 0.3664 |
| Assigned Gaussians | 74.1% | 77.4% | 47.3% |
| Gaussians with support ≥ 2 | 51.4% | 56.4% | 21.8% |

FoundationGeo produced a smaller trajectory. Fitting a single scale of
1.234 to the final camera positions offline reduced its ATE to 2.38 cm.
This diagnostic uses reference poses and cannot establish metric accuracy.
Tracking and the reported SE(3) scores use no scale correction.

### Depth-only checks

Each predictor received the full 613-frame RGB sequence. Offline evaluation
paired 206 predictions with registered sensor depth using mutual nearest
timestamps within 10 ms. We averaged per-frame absolute relative error
(AbsRel) and RMSE over valid pixels. The ratio column reports the median
of each frame's median predicted-to-sensor depth ratio. A value of 1 means
the two depths agree in scale. The geometry scores in `report.json` use
rendered maps and measure something different.

| Raw prediction | AbsRel ↓ | RMSE (cm) ↓ | Ratio |
| --- | ---: | ---: | ---: |
| UniDepthV2 | 12.14% | 14.91 | 1.082 |
| FoundationGeo | 12.23% | 20.10 | 0.886 |
| DepthMaster | 10.28% | 15.78 | 1.058 |
| Metric3D ViT-S + GeoCalib | 13.48% | 24.13 | 0.859 |
| DA3Metric-Large + GeoCalib | 19.23% | 27.92 | 0.814 |
| Depth Anything V2 Small, Hypersim | 50.46% | 45.14 | 1.416 |
| Metric Video Depth Anything Small, streaming | 49.79% | 44.59 | 1.272 |
| Metric Video Depth Anything Small, offline | 50.13% | 44.80 | 1.317 |

The last two rows are standalone tests of the [Small metric checkpoint](https://huggingface.co/depth-anything/Metric-Video-Depth-Anything-Small/tree/273d090f2ce17df50c2872d82c8322c45da5b4dd)
with the [upstream implementation](https://github.com/DepthAnything/Video-Depth-Anything/tree/4f5ae23172ba60fd7bc11ef671cca678842c7072),
518-pixel input setting and FP16 autocast. Streaming used only past frames
and took a median 33.95 ms after ten warmup frames on an RTX A6000.
Offline inference used overlapping clips with future frames. Neither mode
supplied camera intrinsics. These tests measured depth alone and did not
run Gaussian tracking. The Docker launcher does not include this model.

The other standalone tests used [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small)
at 518 pixels with a 20 m indoor range, [Metric3D ViT-S](https://huggingface.co/onnx-community/metric3d-vit-small)
at 616 × 1,064 in FP32 and [DA3Metric-Large](https://huggingface.co/Heliosoph/da3metric-large-onnx)
at 504 × 504 in FP16. The two ONNX exports used aspect-preserving resize
and padding. [GeoCalib](https://github.com/cvg/GeoCalib) jointly estimated
one focal length from the first five RGB frames for each ONNX run
(453.65 px for Metric3D and 451.11 px for DA3Metric). We converted canonical
depth with the resized focal length divided by 1,000 and 300, respectively.
Errors for these models include camera estimation error. No measured
calibration or reference poses were supplied.

### Original baseline

One run per setting on the same RTX A6000, using all 613 RGB frames, the
60-step ORB + PnP profile, TensorRT, and the headless commands above.
The control used main at `91ee200`. Both runs used the same submodule pins.

| Measure | Control | Initial regions (`6af8289`) |
| --- | ---: | ---: |
| Loop FPS | 3.48 | 3.52 |
| Sampled device peak during mapping (MiB) | 2,523 | 2,537 |
| Final ATE RMSE (cm) | 3.61 | 3.58 |
| Final ARE RMSE (degrees) | 2.24 | 2.23 |
| PSNR (dB) | 18.04 | 17.85 |
| SSIM | 0.6979 | 0.6875 |
| LPIPS | 0.3253 | 0.3411 |

Initial fusion took a median 6.66 ms over 139 keyframes. Of 56,457 final Gaussians,
21,358 had a region ID (37.8%) and 15,152 had support of at least two.
The map retained 122 regions. A single pair of runs cannot establish a speed
or quality difference. The control selected 140 keyframes and ended with
57,320 Gaussians. The two trajectories and maps evolved independently.

In this initial run, an ID shared by many desk Gaussians persisted across
visually distinct objects. The revised association rule filters incompatible
candidates before voting and limits descriptor drift. The initial measurements
above document the first experiment. Check each new run's report and inspect
the RGB and region views side by side.
