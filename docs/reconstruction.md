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
