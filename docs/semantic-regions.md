# Semantic feature regions

`./run.sh` builds persistent regions by default. In Viser, **Feature regions**
switches between region colors and RGB. Gray means a Gaussian has no
assignment. A region can cover part of an object or span several objects.

Compare the two modes with identical tracking settings.

```bash
./run.sh --headless --no-ros
./run.sh --headless --no-ros --no-semantics
```

Supplied intrinsics work in both modes. Supplying a depth topic disables
regions. The mapper keeps descriptors separate from view-dependent appearance.
The [semantic package](../src/mapper/semantics) handles patch grouping,
feature refinement, region voting and surface consolidation.

## FoundationGeo v1.1

The default [TensorRT encoder and decoder](depth-scale-lab.md#foundationgeo-tensorrt-camera)
use mixed precision and CUDA graph replay. Use `./run.sh --depth-backend foundationgeo`
for the PyTorch implementation. Both download the
[pinned model](https://huggingface.co/mxliu-hku/FoundationGeo-1.1/tree/d2d95d9e8c1c7484b3097292138e4354aee340e2)
to the Docker cache.

The adapter uses the [FoundationGeo inference code](https://github.com/mx-liu6/FoundationGeo/blob/66cf25886b34808405049a8b4579ed9c583a22e9/foundationgeo/model/v1.py)
with FP16 autocast and a 1,640-token budget. It reads axial Z in metres from
`depth_metric` and marks invalid pixels with zero. The model's `depth` field
is relative. For replay, the first five RGB frames determine a fixed camera
with centered principal point and equal focal lengths in pixels. With ROS
CameraInfo, the depth model uses the horizontal field of view derived from
the supplied focal length. The mapper keeps the full supplied calibration.

Its metric scale needs a measured correction. See [Depth scale](inputs.md#depth-scale).

The [checkpoint card](https://huggingface.co/mxliu-hku/FoundationGeo-1.1)
lists MIT. The DINOv3 backbone has [separate terms](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/LICENSE.md).
The image includes a copy at `/opt/geo/DINOV3-LICENSE.md`.

## How IDs persist

1. Combine normalized DINOv3 features from blocks 5, 12, 18 and 24
   during depth prediction. [PatchProjection](../src/camera/semantic_projection.py) weights block 18 most heavily. Project each patch to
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

On two previously exported maps, we ran one grouping pass with no prior
group assignments. Gaussian rows, embeddings, direct IDs and camera poses
were fixed. Coverage is the percentage of Gaussians with a nonzero ID.

| Map | IDs before → after | IDs under 10 rows | Coverage |
| --- | ---: | ---: | ---: |
| FR1 Room, FoundationGeo | 1,670 → 379 | 1,307 → 57 | 69.3% → 76.5% |
| FR1 Desk, FoundationGeo | 520 → 159 | 341 → 44 | 77.4% → 84.1% |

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

See [TUM results](tum-comparison.md) for region counts and assignment coverage on the demo maps.
