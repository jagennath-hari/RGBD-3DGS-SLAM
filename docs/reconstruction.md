# Reconstruction experiments

The standard demo keeps its current mapper. To try an experiment on the same
FR1 Desk sequence, select the policies in the environment before launch.

```bash
./run.sh --headless
SPLAT_EXPERIMENTS=anchors,prune,tiles ./run.sh --headless
```

The launcher passes the selection only to the mapper. The RGB-D preset checks
the names before training and records them in `metrics.json` and the exported
`report.json`. Omit the variable for the control. Each run writes a separate
directory under `output/validation/`.

## Online experiments

| Selection | What changes |
| --- | --- |
| B · `coverage` | Reserve up to half of the remaining seed budget for low-opacity pixels and newly exposed foreground. Sample detail elsewhere, excluding pixels behind confident occluders. Reject occupied 1 cm cells. |
| C · `prune` | Accumulate per-Gaussian opacity times incoming transmittance over pixels. Combine it with depth agreement and opacity to rank removals. Scheduled pruning protects new rows for 30 updates and removes at most 10% per pass. Capacity eviction can still remove younger rows. |
| D · `surface` | Estimate depth normals from opposite slopes. Flatten reliable 3D ellipsoids along the normal and regularize tangent scales. Keep isotropic initialization at discontinuities. |
| E · `anchors` | Carry ORB or XFeat PnP inliers across consecutive observations. Require three observations, depth agreement and reprojection within two pixels after pose refinement. Reserve at most a quarter of new keyframe seeds for these tracks. Lost tracks expire immediately. |
| F · `tiles` | Clip projected CUDA tile ranges to conservative bounds derived from the opacity cutoff and conic. Retain the original support for ill-conditioned projections and stable depth sorting for ties. |
| I · `stable` | Freeze mean, scale and orientation updates for repeatedly supported contributors. Mask Adam momentum too. Appearance can still change and contradictory observations can reactivate geometry. |

These policies preserve the first-frame sampling budget, the map capacity and
the pose optimizer. Anchors require `orb-pnp` or `orb-xfeat`. A feature track
selects a measured pixel for backprojection. It adds no independent constraint
to the pose graph. The stable policy still computes gradients for all visible
rows, so freezing alone does not guarantee a speedup.

K denotes a combination of the named policies. For example, B C E F
corresponds to `SPLAT_EXPERIMENTS=coverage,prune,anchors,tiles`.

## Separate rendering prototypes

- [G and H · Vulkan compute](../experiments/vulkan/README.md) tests an RGB-D
  compositor, on-device optimization and ray intersections with a tilted
  Gaussian disk. The disk has depth that varies across its footprint.
- [J · Multiscale splatting](../experiments/multiscale/README.md) tests
  trilinear weights and occlusion with PyTorch. Its dense allocation limits
  it to small synthetic inputs.

Both prototypes run independently of the SLAM launcher. They add no runtime
dependencies or submodules. Their gradient checks do not measure tracking
accuracy, reconstruction quality or real-time performance.

## FR1 Desk replay

Each row is a single 613-frame, stride-one replay on an NVIDIA RTX A6000.
The two cards shared a host. A cached FoundationGeo TensorRT stream supplied
identical RGB, predicted depth, estimated intrinsics and feature inputs.
The mapper used ORB with XFeat fallback, up to 60 tracking iterations,
exposure, local bundle adjustment and semantic regions. Wheel odometry,
loop closure, ROS 2 and the viewer were off. Only evaluation read the
reference poses and depth.

We scored all 613 saved views of the final map, 613 poses after rigid SE(3)
alignment and 206 depth pairs. These views were observed during mapping.
Replay FPS excludes live prediction. Some runs shared GPU time with checks
or scoring. Small differences need repeat runs before drawing conclusions.

F1 uses a 10 cm threshold. ATE and ARE are final trajectory RMSE.
MiB is the mapper's peak PyTorch allocation, excluding the depth model,
the driver and other processes. Assigned is the share of map rows with
a region ID. ID changes count changes among comparable assignments.
Both are internal indicators. Neither measures object segmentation accuracy.

**Keep the control for now.** It had the highest surface F1. B C E F had
the highest PSNR and fewer region ID changes, but precision fell from
60.90% to 55.06% and completeness from 60.09% to 52.03%. C had the lowest
position error, with worse rotation error than the control. The early
pruning rule also deserves a repeat given its lower LPIPS and Chamfer error.

| Policy | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ | F1 ↑ | Chamfer cm ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 18.85 | 0.7358 | 0.2801 | 0.6049 | 14.51 |
| B | 18.90 | 0.7375 | 0.2874 | 0.5833 | 14.63 |
| C | 19.08 | 0.7372 | 0.2793 | 0.5528 | 15.65 |
| D | 18.93 | 0.7323 | 0.2851 | 0.5593 | 15.31 |
| E | 18.89 | 0.7375 | 0.2846 | 0.5812 | 14.95 |
| F | 18.93 | 0.7348 | 0.2887 | 0.5917 | 14.91 |
| I | 18.63 | 0.7163 | 0.3068 | 0.5659 | 15.24 |
| K · C E F | 19.15 | 0.7462 | 0.2687 | 0.5669 | 16.02 |
| K · B C E F | 19.29 | 0.7462 | 0.2682 | 0.5350 | 15.95 |
| Early B | 18.59 | 0.7292 | 0.3134 | 0.5685 | 15.28 |
| Early C | 19.12 | 0.7489 | 0.2617 | 0.5898 | 14.21 |
| Early B C E F I | 18.61 | 0.7202 | 0.3190 | 0.5259 | 16.72 |

| Policy | ATE cm ↓ | ARE ° ↓ | Assigned % | ID changes % ↓ | FPS | MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 16.65 | 1.41 | 84.6 | 6.45 | 4.51 | 291 |
| B | 16.29 | 1.47 | 88.2 | 6.24 | 4.37 | 290 |
| C | 15.89 | 1.60 | 85.7 | 4.31 | 4.09 | 299 |
| D | 16.65 | 1.51 | 84.6 | 7.33 | 4.27 | 291 |
| E | 16.18 | 1.53 | 84.4 | 8.25 | 4.40 | 290 |
| F | 16.25 | 1.46 | 84.8 | 7.95 | 4.44 | 289 |
| I | 16.99 | 1.41 | 82.0 | 6.70 | 4.49 | 294 |
| K · C E F | 16.98 | 1.56 | 85.9 | 4.07 | 4.51 | 298 |
| K · B C E F | 16.54 | 1.67 | 90.7 | 3.71 | 4.27 | 298 |
| Early B | 16.22 | 1.48 | 95.5 | 4.07 | 4.46 | 284 |
| Early C | 16.81 | 1.45 | 89.3 | 4.01 | 4.15 | 299 |
| Early B C E F I | 17.23 | 1.16 | 95.6 | 3.97 | 4.21 | 298 |

Early rows describe prototypes superseded before the final SplatSLAM
[pin](https://github.com/jagennath-hari/SplatSLAM/commit/48a70ce3b24bc42586e3ab778a91b0f6baacc767).
Early B suppressed nearly all covered seeds and left 35,563 Gaussians.
Reserving uniform samples brought that back to 52,218. Early C allowed
repeated support to protect very low-opacity splats. The revised rank
scales the contribution bonus by opacity. Early F tested each tile against
the ellipse individually.

The revised F kernel also ran on a frozen FR2 Pioneer SLAM map with 50,397
splats. At 16 uniformly sampled 640 × 480 poses across 2,921 frames it
reduced candidate intersections from 1,356,565 to 1,202,679. RGB, depth
and opacity matched exactly. Pose gradients agreed within a relative
tolerance of 0.0003 and absolute tolerance of 0.00003. Two alternating
timing trials on a shared A6000 showed median paired improvements of
1.7% and 4.6% for rendering plus pose backpropagation. This is a kernel
comparison on saved poses, separate from replay throughput.

## What happens after loop closure

[Local bundle adjustment](https://github.com/jagennath-hari/SplatSLAM/blob/48a70ce3b24bc42586e3ab778a91b0f6baacc767/gaussian_splatting_slam/window_adjustment.py)
already updates up to three recent poses while optimizing the map. The
first pose is fixed. [Revisit correction](../src/mapper/places.py) optimizes
keyframe poses and moves each Gaussian rigidly with its owner. Subsequent
mapping can refine the result. The graph solve itself has no rendered
RGB-D residual, and no dedicated optimization of the overlap follows it.

We rescored ten historical FR1 Room logs on the CPU. Each had 86 processed
frames at stride 16, ORB with XFeat fallback, 60 maximum tracking iterations
and revisits enabled on an A6000. Eight used FoundationGeo TensorRT and two
used PyTorch. For each logged correction we replayed all updates through that
frame twice, omitting only the last graph correction in the first replay.
Each trajectory prefix was aligned independently to the reference in SE(3).

| Processed frame index | Poses | Median ATE before → after | Median ARE before → after |
| --- | ---: | ---: | ---: |
| 57 | 58 | 13.10 → 19.56 cm | 12.13° → 7.96° |
| 74 | 75 | 19.38 → 9.26 cm | 8.87° → 5.87° |

Across 51 corrections, 23 reduced immediate ATE and 45 reduced immediate
ARE. The events are correlated. This comparison cannot show how subsequent
tracking would have evolved without a correction.

A follow-up experiment could freeze an old keyframe, refine the candidate
loop transform against its visible Gaussians, and use the resulting
uncertainty to weight rotation and translation separately in the graph.
After solving, jointly refine the overlap using a few old and new views.
Keep a separate view out of the optimization to test the update before
committing it. Reference poses and sensor depth remain evaluation-only.
