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

## Brush splits and second-order color

The first-person clips on the README use older full-sequence maps. At
640 × 480 the plant already has blurred leaf boundaries and the globe
appears in more than one location. Check the raw renders before judging
the WebP encoder. Our comparison uses the same timestamps in shorter
sequences to measure local detail separately from long-term retention.

| Option | Method |
| --- | --- |
| `brush-split` | Replace each selected parent with two children, including small splats that would otherwise be cloned. |
| `quadratic-sh` | Fit degree-one and degree-two color coefficients with the depth-gated solver. |
| `detail-budget` | Raise the map limit from 60,000 to 120,000 Gaussians. The optimizer can use fewer. |

**Splitting.** We adapted the [split rule in Brush](https://github.com/ArthurBrussee/brush/blob/532458cac6414a948b95e4fe388d3ce965b23655/crates/brush-train/src/train.rs#L669-L771)
to our existing RGB-D candidate selection, maintenance schedule and capacity
limit. For local widths `s`, compute the per-axis shrink factors
`q = 1 − (1 − 1/√2) s² / max(s²)`. Give both children widths `s q`
and offset them in opposite directions by `s √(1 − q²)` in the parent
coordinate system. This preserves the centroid and variance along each
parent axis. Off-diagonal covariance can change. Child opacity uses
`1 − (1 − α)^(1/√2)` clamped to [1/255, 254/255]. The RGB-D mapper
does not implement Brush's optional screen-extent cap or its separate
[selection and replacement policy](https://github.com/ArthurBrussee/brush/blob/532458cac6414a948b95e4fe388d3ce965b23655/crates/brush-train/src/train.rs#L526-L621).
Choose either this split rule or J.

**Direction-dependent color.** Choose M or `quadratic-sh`. The latter
uses the same three fitting views, visibility and acceptance checks. It
estimates one regularized direction in the eight-dimensional nonconstant
SH basis per update. The color coefficients rotate with each graph
correction, including the second-order component. This changes the
appearance model. The spatial primitives remain 3D Gaussian ellipsoids.
The `sh2_updated` counter sums changed rows across accepted updates.
The saved checkpoint and PLY retain directional appearance.

For example, run the detail configuration on the full Plant sequence.

```bash
base=viewcolor,landmarks,transmit,pnp-guard,region-tracks,validate-xfeat
detail=brush-split,absgrad,ssim-loss,residual-seeds,detail-budget
SPLAT_EXPERIMENTS="$base,$detail,quadratic-sh" ./run.sh --gpu 1 --headless --no-ros \
  --sequence fr1-plant --splat-graph
```

## Comparison protocol

We used GPU 1 on one RTX A6000 with 640 × 480 FoundationGeo TensorRT
replays, semantic features, seed 42, ORB with XFeat fallback, XFeat loop
validation and the incremental iSAM2 graph. Each frame has up to 60 pose
updates. The first frame has 1,050 mapping steps. Subsequent frames use
one mapping step, or ten for a keyframe. The tests used identical cached
packets per selection. The demo commands above regenerate the predictions.
Concurrent GPU sharing and cached inference preclude FPS and peak VRAM
comparisons. Each cell comes from one run.

Image metrics average all scored raw RGB views after map reload, using
each run's own final estimated cameras. These are observed views and can
include training keyframes. PSNR is in dB. Depth MAE uses matched sensor
depth at estimated cameras. MAE and rigidly aligned trajectory RMSE are
in centimeters. F1 is a percentage at 10 cm. Assigned is the percentage
of final Gaussians with a region ID. ID changes measure churn between
successive assignments. Neither is labeled segmentation accuracy.
Color counts accepted steps over attempts.

### Object detail at native resolution

Each clip starts a new map, with no frame skipping or wheel input. The
cached camera intrinsics come from the beginning of the original RGB
stream. Frame numbers are zero-based and crop bounds exclude the far
edge. The following measurements use five fixed crops per object. Each
crop includes surrounding context to capture ghost copies.

| Clip | Inclusive source frames | Crop frames | Horizontal pixels | Vertical pixels |
| --- | --- | --- | --- | --- |
| FR1 Plant | 190–310 | 256, 258, 260, 262, 264 | [75, 375) | [120, 466) |
| FR3 Office | 92–252 | 179, 181, 183, 185, 187 | [0, 330) | [0, 190) |

Crop PSNR averages per-view `−10 log10(mean((RGB − input)²))` on
unit-range RGB before display encoding. The rest of the image metrics
cover all 121 or 161 views. The split and SH rows change only one option
from the baseline. Detail combines the split rule, G, H, I and the
larger capacity limit with the indicated SH order. The final variant
also enables the existing conservative `prune` policy.

| Clip | Mode | Crop PSNR ↑ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | MAE ↓ | F1 ↑ | ATE ↓ | Assigned ↑ | Final splats |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plant | base | 20.94 | 20.34 | 0.6564 | 0.3581 | 50.31 | 12.89 | 11.03 | 82.89 | 20,334 |
| Plant | split | 22.28 | 21.12 | 0.6796 | 0.3220 | 51.24 | 11.91 | 11.00 | 84.70 | 25,775 |
| Plant | SH1 | 24.08 | 21.38 | 0.6940 | 0.3192 | 51.58 | 12.54 | 10.94 | 84.91 | 24,481 |
| Plant | SH2 | 23.93 | 21.34 | 0.6937 | 0.3233 | 50.33 | 13.35 | 10.92 | 84.18 | 25,449 |
| Plant | detail + SH1 | 24.55 | 21.54 | 0.7109 | 0.3013 | 54.56 | 13.19 | 10.95 | 85.04 | 34,824 |
| Plant | detail + SH2 | 24.29 | 21.66 | 0.7179 | 0.2850 | 53.52 | 11.76 | 10.79 | 86.18 | 35,690 |
| Plant | detail + SH2 + prune | 23.86 | 22.19 | 0.7266 | 0.2324 | 52.99 | 15.37 | 11.21 | 83.69 | 120,000 |
| Office | base | 24.34 | 24.31 | 0.8279 | 0.1833 | 36.60 | 33.01 | 9.90 | 89.69 | 34,725 |
| Office | split | 23.99 | 24.30 | 0.8290 | 0.1741 | 35.63 | 33.11 | 8.72 | 88.45 | 36,896 |
| Office | SH1 | 25.95 | 25.85 | 0.8411 | 0.1678 | 36.21 | 26.19 | 9.80 | 90.21 | 36,252 |
| Office | SH2 | 26.27 | 25.66 | 0.8353 | 0.1734 | 36.75 | 29.35 | 9.76 | 89.71 | 35,814 |
| Office | detail + SH1 | 26.17 | 26.21 | 0.8654 | 0.1378 | 35.77 | 24.90 | 9.36 | 89.84 | 51,843 |
| Office | detail + SH2 | 25.94 | 26.41 | 0.8666 | 0.1370 | 35.27 | 26.85 | 9.88 | 90.24 | 52,727 |
| Office | detail + SH2 + prune | 26.22 | 25.55 | 0.8424 | 0.1300 | 36.16 | 28.04 | 9.98 | 92.60 | 120,000 |

**What this tells us.** The split rule alone raised mean plant crop
PSNR by 1.34 dB and lowered the globe crop by 0.35 dB. Detail + SH1
gave the strongest plant crop. SH2 alone gave the strongest globe crop.
Both SH modes include the constant color fit, so comparing either with
the baseline does not isolate the effect of the angular coefficients.
The SH1 and SH2 rows compare the harmonic orders directly.

Conservative pruning retained 120,000 Gaussians in each clip and
produced the lowest LPIPS. On Office its surface F1 fell from 33.01% to
28.04%. Even the best whole-clip Office PSNR, 26.41 dB with detail +
SH2, came with a 6.16 percentage point F1 drop. None of these results
justifies promoting a configuration to the default.

The [older full maps](full-frame.md) loaded at the same cameras gave
13.20 dB for the plant and 15.77 dB for the globe crops. The local
baseline already rendered a single globe. The older maps had different
tracking settings and far more subsequent updates. Their scores are
context only. These clips cannot establish whether detail will survive
the rest of a full sequence or a later revisit.

## Cross-sequence comparisons

These runs use the original 60,000-Gaussian limit. FH and FI combine
two options. All combines G through M, including the F solver within M.
This uses J for splitting and first-order color. It is a separate
experiment from the Brush and SH2 comparisons above. Desk uses RGB
alone. Pioneer uses joint wheel fusion, wheel depth scaling, automatic
tilt, offset (0.1, −0.04) m and accelerometer input.

The baseline used [155d459](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/commit/155d459)
with [50783fc](https://github.com/jagennath-hari/SplatSLAM/commit/50783fc).
F–M were built during development of
[e5ab981](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/commit/e5ab981)
and [f2fefe5](https://github.com/jagennath-hari/SplatSLAM/commit/f2fefe5).
The object runs add the [detail mapper](https://github.com/jagennath-hari/SplatSLAM/commit/3cd59cb)
to that integration. Some development images report the preceding Git
revision. We reran affected directional comparisons after correcting
coefficient rotation and residual rendering. All reported runs passed
the timestamp audit. Incomplete attempts are excluded.

### FR1 Desk at stride 1

| Mode | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Depth MAE ↓ | F1 ↑ | Online ATE ↓ | Final ATE ↓ | Assigned ↑ | ID changes ↓ | Color |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 18.458 | 0.7090 | 0.3071 | 17.78 | 57.47 | 16.60 | 16.74 | 84.01 | 2.64 | — |
| F | 20.183 | 0.7037 | 0.3244 | 18.53 | 56.06 | 17.61 | 17.56 | 85.35 | 2.30 | 127/139 |
| All | 20.329 | 0.7315 | 0.2877 | 18.27 | 55.53 | 16.57 | 16.32 | 84.65 | 2.95 | 123/139 |

613 scored RGB views and 206 matched depth views per run.

### FR1 Desk at stride 8

| Mode | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Depth MAE ↓ | F1 ↑ | Online ATE ↓ | Final ATE ↓ | Assigned ↑ | ID changes ↓ | Color |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 19.257 | 0.7116 | 0.3077 | 18.47 | 69.16 | 16.99 | 16.77 | 80.34 | 3.23 | — |
| F | 20.736 | 0.7176 | 0.3161 | 18.54 | 68.02 | 16.96 | 16.80 | 77.34 | 3.03 | 55/72 |
| G | 19.157 | 0.7096 | 0.3079 | 18.35 | 71.06 | 17.11 | 16.75 | 82.63 | 2.33 | — |
| H | 19.051 | 0.7369 | 0.2794 | 18.62 | 68.93 | 16.30 | 16.20 | 74.86 | 3.41 | — |
| I | 19.373 | 0.7100 | 0.3008 | 18.01 | 73.71 | 16.69 | 16.22 | 82.36 | 2.82 | — |
| J | 19.275 | 0.7078 | 0.3095 | 18.44 | 69.27 | 16.81 | 16.66 | 80.72 | 2.95 | — |
| K | 19.199 | 0.7120 | 0.3026 | 18.12 | 70.07 | 17.01 | 16.77 | 79.41 | 3.13 | — |
| L | 19.261 | 0.7067 | 0.3073 | 18.53 | 69.86 | 17.25 | 17.00 | 80.81 | 3.56 | — |
| M | 20.728 | 0.7157 | 0.3165 | 18.60 | 67.83 | 16.85 | 16.65 | 78.37 | 2.70 | 57/72 |
| FH | 20.819 | 0.7528 | 0.2684 | 18.43 | 67.63 | 16.15 | 16.02 | 72.56 | 3.29 | 59/72 |
| FI | 20.791 | 0.7185 | 0.3128 | 18.33 | 68.49 | 16.64 | 16.55 | 79.94 | 3.14 | 58/72 |
| All | 20.617 | 0.7428 | 0.2842 | 18.58 | 69.15 | 16.15 | 16.17 | 78.00 | 2.96 | 59/72 |

77 scored RGB views and 25 matched depth views per run.

### Pioneer 360 at stride 8

| Mode | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Depth MAE ↓ | F1 ↑ | Online ATE ↓ | Final ATE ↓ | Assigned ↑ | ID changes ↓ | Color |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 18.827 | 0.6917 | 0.6060 | 42.08 | 76.27 | 12.22 | 7.41 | 59.77 | 2.40 | — |
| F | 18.845 | 0.6905 | 0.6066 | 40.80 | 67.35 | 14.67 | 7.93 | 62.12 | 1.45 | 47/60 |
| G | 18.612 | 0.6880 | 0.6199 | 45.73 | 78.28 | 18.88 | 7.12 | 61.29 | 2.19 | — |
| H | 18.578 | 0.6929 | 0.5780 | 43.02 | 74.03 | 10.42 | 7.95 | 62.15 | 2.05 | — |
| I | 18.194 | 0.6749 | 0.6140 | 48.75 | 57.19 | 11.74 | 8.07 | 70.02 | 2.01 | — |
| J | 18.424 | 0.6836 | 0.6191 | 41.17 | 73.12 | 14.13 | 8.01 | 60.70 | 1.58 | — |
| K | 18.447 | 0.6854 | 0.6218 | 40.65 | 74.73 | 13.86 | 8.32 | 58.14 | 1.44 | — |
| L | 18.524 | 0.6876 | 0.6243 | 43.06 | 72.14 | 13.22 | 7.93 | 60.73 | 2.19 | — |
| M | 18.775 | 0.6903 | 0.6121 | 43.44 | 67.98 | 14.33 | 7.92 | 61.57 | 1.66 | 48/60 |
| FH | 18.900 | 0.6958 | 0.5739 | 42.35 | 74.45 | 10.86 | 7.71 | 61.73 | 3.06 | 47/61 |
| FI | 18.958 | 0.6937 | 0.5946 | 44.89 | 79.47 | 12.17 | 8.90 | 72.19 | 1.50 | 48/67 |
| All | 19.070 | 0.7021 | 0.5602 | 42.26 | 75.50 | 11.59 | 7.60 | 70.45 | 1.48 | 55/70 |

154 scored RGB views and 105 matched depth views per run.

**Decision.** Keep these settings optional. On all 613 Desk frames, All
raised PSNR by 1.87 dB and reduced final ATE by 0.42 cm, while depth MAE
increased by 0.49 cm and F1 fell by 1.94 percentage points. At stride 8,
FH gave the highest Desk PSNR. On Pioneer, All improved PSNR by 0.24 dB
and reduced ID changes from 2.40% to 1.48%, but lost 0.77 F1 points
and increased final ATE by 0.19 cm. Single runs cannot establish whether
the small trajectory differences are reproducible.

## Online detail and adaptive appearance

These experiments use [SplatSLAM 8d63b7d](https://github.com/jagennath-hari/SplatSLAM/commit/8d63b7dd5368fab1bef889b0611bafae2469c018).
In the previous detail + SH2 test, 84% of Plant splits and 86% of Office
splits happened on frame zero. The first subsequent maintenance pass
removed 67.7% and 54.9% of the respective maps. Those totals describe
turnover. They cannot identify which children survived.

| Add to `SPLAT_EXPERIMENTS` | Behavior |
| --- | --- |
| `persistent-stats` | Clear bootstrap statistics on the first subsequent keyframe. Preserve surviving rows across insertions until the next density update. |
| `reserve-growth` | Limit first-frame growth to one third of capacity, keeping existing seeds. Later views can use the full budget. |
| `protect-children` | Protect split children from opacity pruning with one net depth agreement in their first 150 steps and two later. Only visible input keyframes count. Conflicts, opacity below 0.05 or size over 0.6 m disqualify them. Capacity eviction still applies. |
| `frequency-split` | A CUDA stencil measures missing RGB contrast at one and two pixels. Rank visible splats using depth-gated contributions and the second strongest vote among up to four distinct recent keyframes. |
| `contrast-children` | Initialize opposing colors from exposure-corrected samples at both projected child centers. Require consistent contrast and depth in at least two keyframes. |
| `spatial-texture` | Fit affine RGB slopes over a 3 × 3 stencil and bake them into child colors. Accepted fits override direct contrast estimates. Both preserve the pair's mean color. |
| `adaptive-sh` | Attempt a depth-gated color update each mapped frame once three keyframes exist. Use up to five fit cameras and reserve the penultimate camera for validation. Allow degrees one, two and three at 3, 4 and 5 supported views with angular spans of at least 3°, 6° and 12°. |

The directional update uses centered basis gradients with a bounded step.
Acceptance requires reduced raw and depth-supported image error on both
the newest and withheld keyframes. Graph corrections rotate all three bands.
The free-orbit point preview displays constant color. The saved map and
scored renders include directional coefficients. Texture baking adds no
atlas or extra renderer requirement. Report counters count updates, so
two methods may update the same pair.

The design draws on [Brush's refinement statistics](https://github.com/ArthurBrussee/brush/blob/532458cac6414a948b95e4fe388d3ce965b23655/crates/brush-train/src/stats.rs#L39-L50),
[Improved-GS](https://arxiv.org/abs/2508.12313),
[CAFe-GS](https://github.com/InterDigitalInc/CAFe-GS) and
[Content-Aware Texturing](https://arxiv.org/abs/2512.02621).
We use the existing RGB-D rasterizer. The frequency score uses local
contrast differences with occlusion and depth checks. The spatial model
only exists at split time.

### Running the comparison

Use the same base and seed for each pair. The example uses all frames of
FR1 Plant. The object measurements below use the shorter selections defined
in [Object detail](#object-detail-at-native-resolution).

```bash
base=viewcolor,landmarks,transmit,pnp-guard,region-tracks,validate-xfeat
detail=brush-split,absgrad,ssim-loss,residual-seeds,detail-budget
growth=persistent-stats,reserve-growth,protect-children
multiview=$base,$detail,$growth,adaptive-sh,frequency-split,contrast-children,spatial-texture
SPLAT_SEED=42 SPLAT_EXPERIMENTS="$base" ./run.sh --gpu 1 --headless --no-ros \
    --sequence fr1-plant --splat-graph
SPLAT_SEED=42 SPLAT_EXPERIMENTS="$multiview" ./run.sh --gpu 1 --headless --no-ros \
    --sequence fr1-plant --splat-graph
```

For conservative pruning, append `,prune` to the multiview list. Use
`adaptive-sh`, `quadratic-sh` or `selective-sh` individually. Frequency
and child color options require standard projection, as does color fitting.

### Object comparison

We used the same cached packets, GPU 1 (RTX A6000), 640 × 480 RGB,
seed 42, depth weight 0.1, semantic regions, XFeat loop checks, iSAM2
and 60 tracking updates as above. These are single runs from development
builds. Their recorded revisions may precede the edits. We checked the
input hashes, timestamps, frame counts and per-experiment counters.
The baseline has 60k slots. The detail comparisons have 120k. Growth
adds the first three options to Detail SH2. Growth adaptive replaces
SH2 with adaptive fitting. Multiview also enables frequency selection,
child contrast and spatial texture.

Reject a setting if final ATE rises by more than 2 cm on any tested
sequence relative to the matched baseline. Deltas use unrounded values.
F1 and ID changes are percentages. Depth MAE, final ATE and its change
are in cm. Crop and whole-image PSNR are in dB.

| Sequence | Mode | PSNR ↑ | Crop ↑ | SSIM ↑ | LPIPS ↓ | Depth MAE ↓ | F1 ↑ | ATE ↓ | Δ ATE | ID changes ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fr1-plant | Base | 20.34 | 20.94 | 0.6564 | 0.3581 | 50.31 | 12.89 | 11.03 | +0.00 | 3.61 |
| fr1-plant | Detail SH2 | 21.66 | 24.29 | 0.7179 | 0.2850 | 53.52 | 11.76 | 10.79 | -0.24 | 2.29 |
| fr1-plant | Growth SH2 | 21.88 | 24.89 | 0.7227 | 0.2639 | 52.84 | 11.82 | 11.00 | -0.03 | 2.12 |
| fr1-plant | Growth adaptive | 22.08 | 25.29 | 0.7256 | 0.2644 | 52.47 | 11.76 | 10.95 | -0.08 | 2.21 |
| fr1-plant | Multiview | 21.85 | 25.11 | 0.7186 | 0.2803 | 54.47 | 11.11 | 11.05 | +0.03 | 2.29 |
| fr1-plant | Multiview + prune | 22.48 | 24.46 | 0.7337 | 0.2291 | 51.14 | 15.15 | 11.23 | +0.20 | 2.26 |
| fr3-office | Base | 24.31 | 24.34 | 0.8279 | 0.1833 | 36.60 | 33.01 | 9.90 | +0.00 | 4.50 |
| fr3-office | Detail SH2 | 26.41 | 25.94 | 0.8666 | 0.1370 | 35.27 | 26.85 | 9.88 | -0.01 | 3.47 |
| fr3-office | Growth SH2 | 25.35 | 24.74 | 0.8400 | 0.1363 | 37.08 | 31.68 | 9.43 | -0.47 | 3.13 |
| fr3-office | Growth adaptive | 25.82 | 25.09 | 0.8468 | 0.1325 | 36.21 | 28.60 | 10.20 | +0.31 | 2.18 |
| fr3-office | Multiview | 25.95 | 26.20 | 0.8490 | 0.1351 | 37.92 | 30.31 | 10.71 | +0.82 | 2.61 |
| fr3-office | Multiview + prune | 27.00 | 27.61 | 0.8704 | 0.1231 | 37.56 | 26.93 | 10.51 | +0.62 | 2.48 |

Both clips met the trajectory tolerance in all these runs. Conservative
pruning gave the best whole-image PSNR. It also improved Plant F1 by
2.26 points, while Office F1 fell by 6.08 points. The highest plant crop
score came from Growth adaptive. For the globe it came from Multiview +
prune. The extra coverage can blur fine details in one scene and retain
them in another.

As a separate check, we scored the strongest 10% of input edges by
Sobel gradient magnitude on luma in the five saved 8-bit RGB crops,
excluding the outer pixel border. Mean PSNR on those pixels rose from
15.81 to 19.14 dB for Plant with Multiview, or to 17.94 dB with the
additional pruning option. Office increased from 19.33 to 19.59 or
21.21 dB respectively. These masks also include background edges and
are sensitive to camera alignment.

### Wider validation

At stride 8, Multiview raised FR1 Desk PSNR from 19.26 to 21.18 dB
and lowered final ATE from 16.77 to 16.35 cm across 77 frames. Surface
F1 moved from 69.16% to 67.91%. On 154 wheel-assisted Pioneer 360 frames,
PSNR rose from 18.83 to 19.26 dB, final ATE rose from 7.41 to 7.67 cm
and F1 moved from 76.27% to 79.72%. The earlier [Pioneer repeats](map-quality.md#replay-results)
show substantial variation. Keep these options experimental until repeated
runs establish that the gains hold.

## Surface geometry and three-view tracks

These six options are independent. The standard launcher enables none of
them. They use [SplatSLAM c01611e](https://github.com/jagennath-hari/SplatSLAM/commit/c01611e447f7447f2a9864dc777cd630da6963ed).

| Option | What changes | Evidence in `experiment_counts` |
| --- | --- | --- |
| `triangulated-depth` | Estimate a smooth 4 × 3 log-depth correction from three adjacent keyframes. Move the newest keyframe's supported Gaussians along their rays and rescale their footprints. | `triangulated_tracks`, `triangulated_keyframes`, `deformed_rows` |
| `landmark-graph` | Add 6–12 log-depth variables anchored at the latest keyframe to iSAM2. Two robust reprojection factors and one depth prior constrain each batch. | `isam_landmarks`, plus three factors per accepted batch in the trajectory |
| `tangent-split` | Project child offsets onto a plane when depth and normals agree in at least two of the last four active views. | `tangent_pairs` |
| `geometry-lock` | Dampen Adam updates to position, rotation and scale by up to 90% on repeatedly visible surfaces. Conflicts release the constraint. Color and opacity remain adjustable. | `geometry_damped` sums affected rows on the last step of each keyframe |
| `surface-retention` | Give one reliable contributor per 2 cm voxel priority during capacity eviction and protection during scheduled pruning. | `surfaces_preserved` counts weak rows exempted from scheduled pruning |
| `ray-distortion` | Use CUDA to penalize depth variance along opaque rays from the first two composited depth moments. Skip missing depth, silhouettes and depth edges. | Check `experiments` in the report. Incompatible with `normal`. |

The two track options require predicted depth and `--splat-graph`.
They share adjacent XFeat matches after a forward/backward motion check.
Joining by middle keypoint keeps the three observations on the same
track. We reject low parallax, inconsistent depths and reprojection errors
over 2.5 pixels. Pure rotation can therefore yield no update.

The depth field needs at least 24 spatially distributed tracks. It has
zero mean in log space and a maximum absolute log correction of 0.035.
It cannot recover a missing global metric scale. The graph optimizes
the landmark depths jointly with camera poses. The dense field uses the
corrected poses and retriangulates the tracks. A rejected graph step
discards its landmark variables and skips deformation. Keep `spatial`,
`multiview`, `jointdepth` and `deform` off with either track option.

### Paired replay

Use the shell variables from [Running the comparison](#running-the-comparison).
For Desk, compare the baseline, the previous detail settings and the same
detail settings with all six options. Run each pair with identical input.

```bash
surface=tangent-split,geometry-lock,surface-retention,ray-distortion
tracks=triangulated-depth,landmark-graph
for seed in 41 42; do
  for mode in "$base" "$multiview" "$multiview,$surface,$tracks"; do
    SPLAT_SEED=$seed SPLAT_EXPERIMENTS=$mode ./run.sh --gpu 1 --headless --no-ros \
      --sequence fr1-desk --stride 8 --splat-graph
  done
done
```

Use the [wheel settings](map-quality.md#run-a-comparison) for Pioneer 360.
For the Plant and Office clips, append `,prune` to both detail variants.
Keep the 120k limit for both. The baseline has a 60k limit. To isolate
the graph and depth changes, also run `$multiview,prune,$surface`.

Compare surface precision and completeness at 10 cm separately. A ray
can have high opacity while hitting a surface at the wrong depth. Use the
same frame timestamps for each seed. Reject any configuration that adds
more than 2 cm of final ATE on an individual sequence. Check whether it
preserves 90% of the previous PSNR gain, improves depth MAE and maintains
baseline surface F1 and semantic ID stability. See [PR #30](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/pull/30)
for the paired measurements.
