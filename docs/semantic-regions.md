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
default TensorRT CUDA graph. A supplied camera calibration is supported.
Omit `--semantics` when using an external depth topic. The existing sensor
path can skip the encoder completely. The Kaggle notebooks keep their pinned
runner and recorded results.

If you already have a checkout, run `git submodule update --init --recursive`
after updating this branch. The feature pass requires the pinned SplatSLAM
CUDA extension. The launcher rebuilds it when the source changes.

## How IDs persist

1. Reuse layer 18 of the UniDepthV2 ViT-L/14 encoder. Project each patch to
   64 dimensions with a fixed random matrix, normalize it and transmit a
   35 × 46 FP16 grid with each RGB-D frame. The mapper decides which frames
   are keyframes downstream, so the extra 206,080 bytes travel on every frame.
2. On keyframes, rasterize the map at the refined pose. Each pixel votes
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
4. Form connected patch groups using appearance, RGB and depth. For each group,
   pool compatible fused descriptors of contributing Gaussians whose projected
   centers also agree in depth. Compare this result with overlapping region
   prototypes. An existing ID needs cosine similarity of at least 0.78, three
   votes and 60% of compatible votes. An ambiguous vote leaves the IDs alone.
   A contrary assignment reduces support by one before a row can change IDs.
   Update a matched prototype once per keyframe from its largest matching group.
5. Preserve row identity through pruning. Clones inherit their parent's state.
   Split children get its ID and descriptor with half the feature weight and
   half the support rounded up. Fresh observations start unknown. The feature
   pass has no gradients and does not feed into tracking or map optimization.

These are surface groups, with IDs local to one run. Two objects can share a
region and one object can span multiple regions. Fine details can disappear
at patch resolution, and revisiting a surface after all its rows were pruned
can produce a new ID. Grouping uses no class names or text prompts.

## Outputs

The mapper saves region data alongside the model in `map.pt`. The evaluator
writes `regions.npz` next to `gaussians.ply`. Each `region_id` and `support`
entry corresponds to the same row in the PLY. ID zero is unknown. The
`prototype_id` array identifies the rows of `descriptors`. IDs may have gaps.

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
object accuracy requires independently annotated data. The median keyframe
time includes visibility and fusion. Use end-to-end FPS to include the
feature projection and transfer cost.

## FR1 Desk experiments

[PR #11](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/pull/11) tracks the
comparison with per-Gaussian memory. To evaluate stability, compare IDs on
the same surviving Gaussian rows before and after each keyframe. Count lost
assignments separately from changes caused by pruning. Coverage alone can
increase when unrelated objects merge.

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
