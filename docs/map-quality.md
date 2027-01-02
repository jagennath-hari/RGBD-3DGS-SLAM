# Online map quality

See also the [RGB-D experiments for observed-view PSNR](psnr-experiments.md).

These five experiments are opt-in. The [XFeat and iSAM2 baseline](splat-graph.md#fixed-baseline-for-mapping-experiments)
keeps the same camera model, motion prior, loop checks and 60-step tracking
budget. The estimated poses can still change because the next frame tracks
against the updated map.

| Experiment | What changes |
| --- | --- |
| A · `inverse-seeds` | Initialize new Gaussian colors with `(observed − bias) × exp(−log_gain)`. Keep clipped channels at their observed value. |
| B · `color-refine` | Try one bounded color update on each new keyframe once three active views exist. Hold geometry, opacity, exposure and cameras fixed during this step. |
| C · `subtiles` | Skip a Gaussian for a 16 × 2 pixel strip when a conservative ellipse bound excludes the entire warp. Use the same test in the forward and backward passes. |
| D · `footprint-ids` | Pool visible region votes across the Gaussian footprint and across tiles before matching to persistent IDs. |
| E · `region-confidence` | Downweight semantic observations when the visible depths along a ray disagree with the input depth. A conflicting foreground still occludes the background. |

**Color.** B fits the oldest and newest of the last three active keyframes
using exposure-adjusted RGB. Only channels with agreeing gradients can
move, by at most 0.01 in the constant spherical harmonic coefficient.
It excludes clipped observations, low opacity and inconsistent depth.
All three views must improve, including the middle view held out of the fit.
The check costs six renders and two backward passes per attempt. The
`experiment_counts` section of `evaluation/report.json` records
`color_refine_attempted` and `color_refine_accepted`.

**Rasterization.** C adapts the spatial filtering idea from
[VkSplat](https://harry7557558.github.io/vksplat/) to the CUDA compositor.
It preserves the sorted list and falls back to per-pixel evaluation for
ill-conditioned bounds. The existing `tiles` experiment filters whole
tiles before sorting and can be selected separately.

**Regions.** D and E use the existing FoundationGeo descriptors and
require semantic regions. D reserves eight label and weight pairs per
Gaussian during fusion. A winner needs more than 60% of labeled weight
and at least 25% of total feature weight. A full histogram or an ambiguous
vote produces no assignment from that observation. Descriptor history
can veto a winner. E adds a visibility pass on semantic keyframes, inspired
by [VCS-SLAM](https://arxiv.org/abs/2606.29494). It estimates reliability
from the fraction of composited mass supported by predicted depth, with
quadratic falloff to zero at twice the feature fusion depth tolerance.
Neither experiment needs another model. The sensor-depth path can use A–C.

## Run a comparison

Run once with `SPLAT_EXPERIMENTS="$base"` and again with the desired
experiments appended. The examples enable all five.

```bash
base=viewcolor,landmarks,transmit,pnp-guard,region-tracks,validate-xfeat
extra=inverse-seeds,color-refine,subtiles,footprint-ids,region-confidence
SPLAT_EXPERIMENTS="$base,$extra" ./run.sh --gpu 1 --headless --no-ros \
  --sequence fr1-desk --splat-graph
```

For [Pioneer 360](inputs.md#wheel-odometry), prepare the matching
`wheels.txt` and accelerometer file first. Select the GPU available on
your machine.

```bash
SPLAT_EXPERIMENTS="$base,$extra" ./run.sh --gpu 1 --headless --no-ros \
  --sequence fr2-pioneer-360 --stride 8 --splat-graph \
  --wheels wheels.txt --wheel-offset 0.1,-0.04 --wheel-fusion joint \
  --wheel-depth --wheel-tilt auto \
  --accelerometer data/rgbd_dataset_freiburg2_pioneer_360/accelerometer.txt
```

For a paired Pioneer 360 comparison, repeat the command above at
`SPLAT_SEED=41`, `42` and `43`. For each seed, first set
`SPLAT_EXPERIMENTS="$base"`, then `SPLAT_EXPERIMENTS="$base,color-refine,footprint-ids"`
(B+D). Keep the same wheel data and stride. Compare each pair using the
`seed` in `evaluation/report.json`. This sets the mapper's Python, NumPy
and PyTorch seeds (default 42). CUDA reductions can still vary.

## Replay results

We tested [mapper 95718f2](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/commit/95718f2)
and [SplatSLAM 50783fc](https://github.com/jagennath-hari/SplatSLAM/commit/50783fc)
on one RTX A6000 (GPU 1). The first baseline and A/B runs used the
previous CUDA binary with updated Python. C–E and the combined runs
used the new CUDA build. We repeated the Pioneer baseline and A/B using
the final Docker image, also used for B+D. These are individual runs.
Each configuration replayed the same cached FoundationGeo TensorRT
predictions and feature grids for its sequence. The commands above
regenerate those predictions. Concurrent jobs and cached inference make
these replays unsuitable for comparing FPS or peak device memory.

- **Pioneer 360** used 154 of 1,225 RGB frames at stride 8, joint wheel
  fusion, wheel depth scaling, automatic tilt and accelerometer input.
  Geometry evaluation matched 105 depth frames.
- **FR1 Desk** used all 613 RGB frames with no wheel or accelerometer input.
  Geometry evaluation matched 206 depth frames.

Image scores use raw rendered colors on all processed views. ATE is
rigidly aligned RMSE in centimeters, before and after pose corrections.
Chamfer L1 is in centimeters and surface F1 uses 10 cm. Assigned is the
fraction of final Gaussians with region IDs. ID changes only count rows
assigned at consecutive refreshes. Neither measures object segmentation
accuracy. Color reports accepted updates over attempts.

| Sequence | Mode | Online ATE ↓ | Final ATE ↓ | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ | Chamfer ↓ | F1 % ↑ | Assigned % ↑ | ID changes % ↓ | Color |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pioneer 360 | base | 13.66 | 7.99 | 18.49 | 0.6851 | 0.6173 | 10.92 | 65.95 | 59.90 | 2.34 | — |
| Pioneer 360 | A | 11.92 | 7.35 | 17.53 | 0.6544 | 0.6218 | 9.47 | 76.61 | 63.20 | 1.91 | — |
| Pioneer 360 | B | 12.91 | 8.06 | 18.52 | 0.6861 | 0.6180 | 9.49 | 73.24 | 61.22 | 1.82 | 47/60 |
| Pioneer 360 | C | 14.07 | 7.96 | 18.45 | 0.6854 | 0.6161 | 11.37 | 66.06 | 59.61 | 1.67 | — |
| Pioneer 360 | D | 13.01 | 8.48 | 18.50 | 0.6852 | 0.6141 | 9.48 | 73.52 | 66.35 | 1.50 | — |
| Pioneer 360 | E | 13.87 | 8.06 | 18.43 | 0.6852 | 0.6205 | 11.15 | 67.08 | 56.29 | 1.66 | — |
| Pioneer 360 | ABCDE | 11.77 | 7.39 | 17.24 | 0.6438 | 0.6231 | 9.40 | 77.79 | 70.01 | 2.03 | 45/58 |
| Pioneer 360 repeat | base | 13.79 | 8.15 | 18.42 | 0.6847 | 0.6220 | 8.78 | 73.54 | 59.91 | 1.80 | — |
| Pioneer 360 repeat | A | 11.35 | 8.81 | 17.63 | 0.6602 | 0.6117 | 11.74 | 62.70 | 65.09 | 1.84 | — |
| Pioneer 360 repeat | B | 19.36 | 7.19 | 18.66 | 0.6910 | 0.6200 | 10.08 | 75.78 | 61.88 | 2.12 | 50/60 |
| Pioneer 360 | B+D | 13.83 | 7.94 | 18.38 | 0.6845 | 0.6229 | 8.65 | 77.74 | 66.56 | 1.91 | 47/59 |
| FR1 Desk | base | 17.22 | 17.03 | 18.04 | 0.6980 | 0.3127 | 15.23 | 57.52 | 87.04 | 2.53 | — |
| FR1 Desk | ABCDE | 16.59 | 16.78 | 18.39 | 0.7057 | 0.2986 | 16.04 | 56.54 | 88.69 | 2.11 | 128/139 |

**Decision.** Keep all five optional. On FR1 Desk the combined run improved
PSNR by 0.35 dB and assigned 1.65 percentage points more Gaussians, but
surface F1 fell by 0.98 points. On Pioneer, A reduced PSNR in both runs.
The two Pioneer baselines differed by 7.59 points in F1. This variation
makes small differences hard to interpret. B+D is worth repeating because
it assigned 66.56% of the map while staying within 0.04 dB of the packaged
baseline. Its online ATE and ID change rate were both slightly higher.

## CUDA timings

The [subtile benchmark](../tests/gpu/subtile_checks.py) uses one synthetic
scene and the last saved camera of each baseline map. The forward image,
transmittance and last contribution indices matched exactly in all three.
Synthetic gradient comparisons allow 1e-4 absolute and relative error for
unordered floating-point reductions.

Each cell gives baseline → C in milliseconds per call on the RTX A6000
after the replays finished. CUDA events measured five batches of 100
calls after warmup, alternating backend order. We report the median.
Inputs are already projected, sorted and binned at 640 × 480.

| Input | Gaussian–tile pairs | Forward | Tracking backward | Mapping backward |
| --- | ---: | ---: | ---: | ---: |
| Synthetic | 153,600 | 0.127 → 0.077 | 0.364 → 0.302 | 0.516 → 0.476 |
| FR1 Desk | 229,825 | 0.193 → 0.149 | 0.649 → 0.633 | 0.852 → 0.818 |
| Pioneer 360 | 134,193 | 0.114 → 0.108 | 0.418 → 0.429 | 0.693 → 0.656 |

Forward time dropped on both saved views. The tracking backward pass
took slightly longer on Pioneer. A full pipeline speedup remains unproven.
To reproduce inside the mapper image with `tests/gpu` mounted at `/checks`,
run `PYTHONPATH=/opt/experiment python /checks/subtile_checks.py --benchmark`.
Append the mounted path to a saved `map.pt` to time its final camera.
