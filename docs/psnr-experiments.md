# RGB-D experiments for observed-view PSNR

These options extend the [online map experiments](map-quality.md). They are
off by default. All runs keep the depth term at 0.1 and the RGB term at 0.9.
FoundationGeo supplies depth, intrinsics and features from RGB. On Pioneer,
wheel motion also informs depth scale. Only the evaluator has access to the
dataset depth and reference poses.

## What changes

| ID | Add to `SPLAT_EXPERIMENTS` | Effect |
| --- | --- | --- |
| F | `color-ls` | Take a bounded least-squares color step after a keyframe update. |
| G | `absgrad` | Accumulate per-pixel RGB-D gradient magnitudes in the CUDA rasterizer to detect detail that cancels in signed gradients. |
| H | `ssim-loss` | Use 80% L1 and 20% masked 1 − SSIM inside the photometric term. Keep exposure gradients and the existing depth loss. |
| I | `residual-seeds` | Spend more of the fixed insertion budget on visible detail with matching depth. Reduce the retention score of weak contributors in poorly fitted areas at capacity. |
| J | `structure-split` | Choose a Gaussian axis from projected image variation away from depth edges. Split along that axis with transmittance compensation. |
| K | `mip-floor` | Store the finest supported pixel pitch for each Gaussian, floor its widths and compensate opacity when the floor increases its volume. |
| L | `adaptive-views` | Select one hard or stale historical view and one random companion from up to eight candidates. Keep the same replay budget and loop overrides. |
| M | `selective-sh` | Extend F with a bounded first-order spherical harmonic correction along the observed angular baseline. |

**Color and visibility.** The [CUDA solver](https://github.com/jagennath-hari/SplatSLAM/blob/f2fefe5332849ea0eea3de5c5613e9f3f3e389f2/gaussian_splatting_slam/cuda/color_solve.cuh)
accumulates residuals with front-to-back visibility weights. It uses a
diagonal bound on the coupled color equations. A pixel needs at least
50% opacity and normalized rendered depth within 5 cm plus 10% of input
depth. Each contributor must also pass the depth check. Occluders still
consume transmittance even when excluded from fitting.

The solver fits raw observed RGB on two or three active views per keyframe.
It requires support in at least two views and checks both the newest view
and a separate penultimate view withheld from this color step. Both total
and depth-supported squared RGB error must fall in each. The color step
freezes poses, geometry, opacity and exposure. Subsequent tracking and
mapping see the changed colors, so trajectory and geometry can still change.
M needs three supporting views with angular separation for a directional
update. Graph corrections rotate first-order coefficients with the map.
The free-orbit Viser point preview displays the constant color component.
The scored map uses its directional coefficients.

**Detail and filtering.** G borrows the idea of accumulating detail before
reduction from [Brush](https://github.com/ArthurBrussee/brush/blob/532458cac6414a948b95e4fe388d3ce965b23655/crates/brush-render/src/bwd/kernels/rasterize_backwards.rs#L365-L378)
and [AbsGS](https://arxiv.org/abs/2404.10484). Only the density score uses
the extra statistic. The optimizer still receives signed derivatives.
H uses an 11 × 11 Gaussian window normalized over lit pixels. J checks depth
at the center and its four neighbors before using luminance variation.
K adapts the sampling idea from [Mip-Splatting](https://arxiv.org/abs/2311.16493)
as a 3D width floor of √0.1 times camera distance divided by the larger
focal length. It leaves the screen-space raster filter unchanged.

Use F or M in place of the earlier `color-refine` step. M already includes
F. The visibility pass for F, I and M assumes a single opacity and center
depth. It cannot be combined with `dual` or `ray`.

## Reproduce

From the repository root, compare the baseline alone with each addition.
For example, run F and I together on FR1 Desk. Remove `--stride 8` for
every frame. Use the GPU number available on your host.

```bash
base=viewcolor,landmarks,transmit,pnp-guard,region-tracks,validate-xfeat
SPLAT_EXPERIMENTS="$base" ./run.sh --gpu 1 --headless --no-ros \
  --sequence fr1-desk --splat-graph --stride 8
SPLAT_EXPERIMENTS="$base,color-ls,residual-seeds" ./run.sh --gpu 1 --headless --no-ros \
  --sequence fr1-desk --splat-graph --stride 8
```

For the [wheel-assisted comparison](inputs.md#wheel-odometry), prepare the
matching wheel file and accelerometer samples before running.

```bash
SPLAT_EXPERIMENTS="$base,color-ls,residual-seeds" ./run.sh --gpu 1 --headless --no-ros \
  --sequence fr2-pioneer-360 --stride 8 --splat-graph \
  --wheels wheels.txt --wheel-offset 0.1,-0.04 --wheel-fusion joint \
  --wheel-depth --wheel-tilt auto \
  --accelerometer data/rgbd_dataset_freiburg2_pioneer_360/accelerometer.txt
```

Inspect `evaluation/report.json` under the run directory. The
`experiment_counts` fields include color attempts and acceptances,
directional row updates, width adjustments and adaptive view selections.
A row can be updated multiple times.
