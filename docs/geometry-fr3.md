# TUM depth and surface evaluation

The [offline evaluator](../evaluation/geometry.py) compares the frozen
Gaussian map with registered sensor observations from the same sequence.
Reference poses and sensor depth are only used for scoring the RGB demo.

## Evaluation protocol

* **Pairing.** Match processed RGB and sensor frames by mutual nearest
  timestamp within 10 ms. Discard pairs outside reference pose support.
  Coverage depends on the selected sequence and stride.
* **Alignment.** Fit one rigid transform to the estimated and reference
  camera centers using the [trajectory evaluator](../evaluation/trajectory.py).
  Preserve scale. Apply no further registration. Interpolate translation
  and rotation at the sensor timestamps. For the estimated-camera score,
  render from the recorded RGB poses with the intrinsics used for tracking.
  For the reference-camera score, transform the reference cameras into
  the map frame and render with calibrated intrinsics.
* **Depth.** Use the same gsplat depth renderer for all maps at 640 × 480.
  Divide raw PNG values by 5,000 to obtain metres and ignore zero values.
  Pool errors across pixels with positive
  finite rendered depth and opacity of at least 0.5. There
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
  frame support affect the result. These are reconstruction scores on observed views.
