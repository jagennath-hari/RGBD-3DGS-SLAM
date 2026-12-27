# Reconstructed geometry on Freiburg 3 office

**Stage 4 recovered more of the measured scene than MonoGS fixed at a
10 cm tolerance. MonoGS fixed located its reconstructed points more
accurately on average.** Stage 4 reached 85.4% completeness and 70.8%
precision, versus 83.5% and 74.0% for MonoGS fixed. Their symmetric
Chamfer distances were 9.93 cm and 8.79 cm respectively.

**For the closest surface match, use stage 5S.** Adding raster overlap
and selective pruning to stage 4 brought Chamfer down to 9.05 cm and
F1 up to 78.3%, close to MonoGS fixed at 78.5%. The tradeoff was higher
trajectory error (16.78 cm ATE versus 13.72 cm) and lower PSNR (16.99 dB
versus 17.60 dB). These single runs cannot establish a reliable ranking
for differences of a few tenths of a percentage point.

![Reference-camera depth errors by range and surface agreement for the baseline, stages 4 and 5S and MonoGS fixed](geometry-fr3.png)

Two findings matter when interpreting those numbers.

* **Range matters.** Up to 4 m, pooled reference-camera depth RMSE was
  54.90 cm for the baseline, 35.32 cm for stage 4 and 34.62 cm for
  MonoGS fixed. Pixels beyond 4 m accounted for only 6.4% of valid sensor
  readings but 76.9% of stage 4's squared depth error. In this band
  rendered depth fell short of measured depth by 1.63 m on average.
* **Different measures favor different maps.** Relative to the baseline,
  stage 4 improved surface F1 at 10 cm from 72.2% to 77.4%. Its Chamfer
  distance rose from 9.38 to 9.93 cm. More points passed the threshold
  in both directions, while larger misses increased the mean distance
  from reconstruction to reference. Estimated-camera RMSE also increased
  from 55.04 to 56.71 cm. The improvement in trajectory accuracy did
  not carry over to every geometry measure.

The [tracking and mapping report](splatslam-refinements.md) defines the
stage numbers and lists the commands, trajectory errors and image metrics.
Stage 4 uses corrected projection gradients, a 20 cm tracking near plane,
adaptive seeds and gradient-based splitting and cloning. The primary
comparison is [MonoGS fixed](monogs-rebenchmark.md), which also keeps
accepted poses and exposure fixed.

## Depth error

Errors are in centimetres. The first two columns use each system’s
estimated poses and intrinsics. The next four use the reference cameras.
Coverage is the percentage of valid sensor pixels that have rendered
depth. The last column includes uncovered pixels as misses.

| Map | Estimated RMSE ↓ | Estimated MAE ↓ | Reference RMSE ↓ | Reference MAE ↓ | Coverage ↑ | Within 10 cm ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 55.04 | 24.96 | 73.14 | 33.22 | 99.979% | 34.1% |
| 1 · Near plane | 75.38 | 31.32 | 107.76 | 60.10 | 98.867% | 19.7% |
| 2 · Pose gradients | 55.03 | 25.30 | 74.68 | 31.47 | 99.987% | 38.5% |
| 3 · Adaptive seeds | 56.84 | 26.03 | 76.78 | 31.93 | 99.987% | 38.7% |
| 4 · Split and clone | 56.71 | 25.04 | 71.10 | 28.42 | 99.993% | 44.1% |
| 5 · Raster overlap | 57.40 | 26.57 | 75.52 | 31.38 | 99.998% | 39.6% |
| 6 · Initial pruning | 53.74 | 26.85 | 67.81 | 29.92 | 98.489% | 39.9% |
| 4S · Selective pruning | 56.24 | 25.11 | 75.38 | 30.19 | 99.934% | 45.1% |
| 5S · Overlap and selective pruning | 54.45 | 23.95 | 71.96 | 28.70 | 99.951% | 42.2% |
| MonoGS fixed | 51.96 | 22.59 | 66.03 | 26.66 | 99.996% | 43.9% |
| MonoGS reference | 51.13 | 22.36 | 62.41 | 25.47 | 99.996% | 45.9% |

## Surface distances and completeness

All distances are in centimetres. Accuracy measures distance from reconstructed
to measured points. The reverse distance measures how close each measured
point is to a reconstruction. Chamfer is the average of the two mean distances.

| Map | Accuracy ↓ | Reverse ↓ | Chamfer ↓ | Precision at 10 cm ↑ | Completeness at 10 cm ↑ | F1 at 10 cm ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 11.03 | 7.73 | 9.38 | 65.5% | 80.3% | 72.2% |
| 1 · Near plane | 20.64 | 16.94 | 18.79 | 47.6% | 61.7% | 53.7% |
| 2 · Pose gradients | 12.07 | 8.23 | 10.15 | 69.4% | 82.4% | 75.3% |
| 3 · Adaptive seeds | 12.63 | 9.93 | 11.28 | 63.4% | 77.9% | 69.9% |
| 4 · Split and clone | 12.50 | 7.36 | 9.93 | 70.8% | 85.4% | 77.4% |
| 5 · Raster overlap | 11.57 | 9.23 | 10.40 | 68.5% | 79.4% | 73.6% |
| 6 · Initial pruning | 11.41 | 8.29 | 9.85 | 65.9% | 81.9% | 73.0% |
| 4S · Selective pruning | 11.88 | 8.72 | 10.30 | 70.8% | 81.3% | 75.7% |
| 5S · Overlap and selective pruning | 10.58 | 7.52 | 9.05 | 73.6% | 83.6% | 78.3% |
| MonoGS fixed | 10.60 | 6.98 | 8.79 | 74.0% | 83.5% | 78.5% |
| MonoGS reference | 12.36 | 8.53 | 10.45 | 72.8% | 85.0% | 78.4% |

### Sensitivity to the distance threshold

Each entry gives precision, completeness and their harmonic mean (F1).

| Map | 5 cm | 10 cm | 20 cm |
| --- | ---: | ---: | ---: |
| Baseline | 46.6% / 68.9% / 55.6% | 65.5% / 80.3% / 72.2% | 85.5% / 89.5% / 87.5% |
| 4 · Split and clone | 53.0% / 74.9% / 62.0% | 70.8% / 85.4% / 77.4% | 87.0% / 92.1% / 89.5% |
| 5S · Overlap and selective pruning | 55.3% / 72.1% / 62.6% | 73.6% / 83.6% / 78.3% | 88.1% / 91.8% / 89.9% |
| MonoGS fixed | 56.0% / 71.2% / 62.7% | 74.0% / 83.5% / 78.5% | 88.7% / 92.6% / 90.6% |

## Error by sensor range

Each entry gives reference-camera RMSE and signed mean error in centimetres.
Negative bias means the rendered depth is too short on average. The last
column gives the share of total squared depth error from pixels beyond 4 m.

| Map | Up to 2 m | Over 2 through 4 m | Beyond 4 m | Far error share |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 41.12 / 4.31 | 80.41 / -16.80 | 199.50 / -115.00 | 47.2% |
| 1 · Near plane | 80.43 / 16.27 | 106.28 / -29.48 | 281.26 / -193.17 | 36.4% |
| 2 · Pose gradients | 29.39 / -1.69 | 56.19 / -27.84 | 256.25 / -161.62 | 74.8% |
| 3 · Adaptive seeds | 27.49 / -4.14 | 54.60 / -28.58 | 269.35 / -181.00 | 78.2% |
| 4 · Split and clone | 27.83 / -2.11 | 49.81 / -22.68 | 247.20 / -163.15 | 76.9% |
| 5 · Raster overlap | 28.44 / -2.66 | 57.13 / -27.53 | 260.20 / -167.07 | 75.5% |
| 6 · Initial pruning | 30.98 / 3.98 | 50.89 / -19.52 | 237.01 / -143.12 | 71.1% |
| 4S · Selective pruning | 29.44 / -2.18 | 55.56 / -25.66 | 260.91 / -167.96 | 75.6% |
| 5S · Overlap and selective pruning | 30.06 / -1.39 | 52.00 / -24.05 | 247.10 / -145.32 | 74.6% |
| MonoGS fixed | 26.19 / -1.71 | 50.34 / -21.17 | 225.57 / -127.77 | 74.3% |
| MonoGS reference | 24.77 / -1.22 | 47.99 / -19.60 | 212.81 / -124.61 | 74.0% |

## How to interpret the scores

**Depth** compares sensor and rendered depths at corresponding pixels.
The evaluator renders opacity-weighted expected axial depth for each
saved final map. At an occlusion boundary, several Gaussians can contribute
to one pixel. Even if the predicted and measured surfaces are close in
3D, a slightly displaced edge can put the pixel on the wrong surface.

**Surface accuracy** and **completeness** use nearest neighbors anywhere
in 3D. At a given tolerance, precision is the share of reconstructed
voxel centers near the sensor cloud. Completeness is the share of sensor
voxel centers near the reconstruction. Extra points can raise completeness
even when they make precision worse. A high completeness score alone
cannot establish that free space is represented correctly.

For stage 4 the reconstructed cloud has 1,069,337 supported voxels.
MonoGS fixed has 981,983. The sensor cloud has 628,905. These are
samples from rendered surfaces, separate from the count of Gaussians
stored by the mapper.

## Evaluation protocol

* **Inputs.** The [saved replays](splatslam-refinements.md) used RGB and
  UniDepthV2 predictions. Only the offline evaluator reads registered
  depth PNGs, reference poses and the [Freiburg 3 calibration](https://github.com/jagennath-hari/MonoGS/blob/a34c53b46d3163d88012d666e831f23a624c5d24/configs/rgbd/tum/fr3_office.yaml).
  The benchmark compares frozen final maps on the mapped sequence.
  MonoGS fixed keeps exposure and past poses fixed. The separate MonoGS
  reference row uses the original backend and its final poses.
* **Pairing.** Among 2,585 RGB and 2,509 sensor timestamps, 2,488 pairs
  are mutual nearest neighbors within 10 ms. Three depth timestamps fall
  outside the reference trajectory. All 2,485 remaining pairs are scored
  once, with a median offset of 0.026 ms and a maximum of 8.24 ms.
* **Alignment.** Fit one rigid transform to the 2,582 RGB camera centers
  with reference poses, using the [trajectory evaluator](../tests/evaluate-splatslam-trajectory.py).
  Preserve scale. Apply no further registration. Interpolate translation
  and rotation at the sensor timestamps. For the estimated-camera score,
  render from the original recorded RGB poses with predicted intrinsics.
  For the reference-camera score, transform the reference cameras into
  each map frame and render with the same calibrated intrinsics.
* **Depth.** Use the same gsplat depth renderer for all maps at 640 × 480.
  Divide raw PNG values by 5,000 to obtain metres and ignore zero values.
  The sensor supplied 636,438,540 valid pixels. Pool errors across pixels
  with positive finite rendered depth and opacity of at least 0.5. There
  is no upper depth cutoff. Coverage and within-10-cm rates use **all**
  valid sensor pixels in the denominator.
* **Geometry.** Sample every fourth row and column on every matched
  frame at valid sensor pixels. Backproject measured depth using the
  reference pose and intrinsics. Backproject covered predicted depth using
  the estimated pose and intrinsics, then apply the rigid transform.
  Quantize each cloud separately on the same 2 cm grid. Keep voxel centers
  observed in at least three distinct frames. Use Euclidean nearest
  neighbors in each direction and average the two means without squaring.
* **Limits.** The reference is a cloud fused from sensor observations
  with holes and measurement noise. Unobserved surfaces cannot be
  evaluated. The distance threshold, voxel size, visibility mask and
  frame support affect the result. This is a one-sequence comparison,
  with no held-out views or independent survey of the room.

## Reproduce

Use the existing [mapper image and cache](../docker/README.md#online-splatslam)
and a complete Freiburg 3 office dataset. The offline command accepts
a saved SplatSLAM run or a MonoGS replay with its final PLY, camera poses
and timestamps. The default scores every matched pair.

```bash
./scripts/evaluate-splatslam.sh geometry "$run" --gpu 0 > "$run/geometry.json"
```

The [raw metrics CSV](geometry-fr3.csv) includes run IDs, distances in
metres, rates as fractions and counts. The [evaluator](../tests/evaluate-splatslam-geometry.py)
also reports signed bias, mean absolute error, RMSE and coverage by range.
