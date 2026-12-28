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

## How IDs persist

1. Reuse layer 18 of the UniDepthV2 ViT-L/14 encoder. Project each patch to
   64 dimensions with a fixed random matrix, normalize it and transmit a
   35 × 46 FP16 grid with each RGB-D frame. The mapper decides which frames
   are keyframes downstream, so the extra 206,080 bytes travel on every frame.
2. On a keyframe, connect neighboring patches with similar descriptors, RGB
   and depth. Discard patches inconsistent with their component's average
   descriptor and ignore groups with fewer than three coherent patches. Project visible
   Gaussian centers with the updated camera pose and reject depth conflicts.
3. Compare the component descriptor with the prototypes of overlapping
   regions. Only IDs with cosine similarity of at least 0.78 can win. Require
   three votes and at least 60% of compatible votes. Ambiguous components
   abstain. If no ID is compatible, unassigned rows can start a new region.
   Previously assigned rows lose one vote on a contradiction. A region's
   prototype updates at most once per keyframe, from its largest matched group.
4. Keep the IDs of surviving Gaussian rows through pruning. Insertions,
   clones and split children start unknown and acquire evidence on keyframes.
   Unused descriptors are discarded. The semantic state never enters the
   pose or map optimization loss.

These are surface groups, with IDs local to one run. Two objects can share a
region and one object can span multiple regions. Fine details can disappear
at patch resolution, and revisiting a surface after all its rows were pruned
can produce a new ID. This first version uses no class names or text prompts.

## Outputs

The mapper saves region data alongside the model in `map.pt`. The evaluator
writes `regions.npz` next to `gaussians.ply`. Each `region_id` and `support`
entry corresponds to the same row in the PLY. ID zero is unknown. The
`prototype_id` array identifies the rows of `descriptors`. IDs may have gaps.

The `semantics` section in `report.json` records active regions, assigned
Gaussians, and those with evidence of at least two (`confirmed`). Support
is capped at eight and decreases on disagreement. The `agreement` fraction
counts known votes for the winner among accepted matches only. It measures
internal consistency and excludes ambiguous and unseen regions. Measuring
object accuracy requires independently annotated data. The median keyframe
time includes visibility and fusion. Use end-to-end FPS to include the
feature projection and transfer cost.

## FR1 Desk experiments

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
