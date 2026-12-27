# Motion prediction and Gaussian density on Freiburg 3 office

**Keep the original joint window for trajectory accuracy.** Across these
trials, its 0.229 m matched ATE was the lowest for SplatSLAM. The
last-motion predictor improved the reconstruction and speed tradeoff
for applications that can tolerate greater drift. On the same 249 views
its PSNR rose from 16.43 to 16.88 dB, closing about 55% of the gap to
MonoGS. Loop throughput rose from 4.16 to 4.50 FPS. Matched ATE increased
from 0.229 to 0.272 m.

All options are opt-in. The primary comparison uses the same sequence
that informed the choice of experiments. It does not establish a gain
on new scenes.

## Matched comparison with MonoGS

The [joint-window replay](monogs-profile.md) is the baseline. All SplatSLAM
runs use the same TensorRT UniDepthV2 model and the same camera estimated
from the first five RGB images. They start at identity, optimize only the
current pose against a frozen Gaussian map, then optimize the map with fixed
poses. They use no supplied calibration, sensor depth, reference pose,
external visual odometry, exposure fitting or bundle adjustment.

Each trajectory has one rigid alignment without scale correction at the
same 248 matched MonoGS keyframes. Pose metrics are RMSE. Relative pose
errors span adjacent keyframes. Reconstruction metrics use all 249 saved
MonoGS views, including one before the reference trajectory starts.
They are averages from the same Splatfacto renderer on mapped views.

| System | ATE m ↓ | ARE ° ↓ | Relative pose mm / ° ↓ | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MonoGS | 0.124 | 2.76 | 10.70 / 0.382 | 17.26 | 0.6754 | 0.4463 |
| Joint window | 0.229 | 6.27 | 29.73 / 1.456 | 16.43 | 0.5963 | 0.6006 |
| Last motion | 0.272 | 6.93 | 33.22 / 1.605 | 16.88 | 0.6071 | 0.5856 |
| 6 px grid | 0.490 | 25.18 | 31.34 / 2.000 | 16.78 | 0.6025 | 0.5713 |
| Smoothed motion | 0.298 | 13.82 | 35.89 / 1.984 | 16.60 | 0.5964 | 0.5968 |
| Regularized motion | 0.723 | 27.41 | 31.33 / 1.581 | 16.65 | 0.6066 | 0.5976 |
| Rotation keyframes | 0.819 | 33.14 | 45.20 / 2.266 | 15.43 | 0.5653 | 0.6431 |
| Rotation + last | 0.649 | 18.20 | 34.31 / 1.735 | 16.27 | 0.5993 | 0.6046 |

The [historical MonoGS run](monogs-comparison.md#matched-keyframes) processed
2,515 timestamp-associated images and initialized from a reference pose.
It could optimize previous poses and exposure. Its approximate 0.88 FPS
comes from telemetry with unverified hardware and timing boundaries.
The comparison shows the remaining quality gap. It cannot establish
a hardware-matched speed ratio.

![Position and orientation errors on common keyframes](monogs-optimization.png)

## Full-sequence results

The SplatSLAM replays processed every one of the 2,585 RGB images. Offline
evaluation interpolated the reference trajectory at 2,582 timestamps and
excluded three outside its range. This alignment differs from the
keyframe-only alignment. All images enter reconstruction scoring.

| Variant | ATE m ↓ | ARE ° ↓ | 1-frame RPE mm / ° ↓ | 30-frame RPE mm / ° ↓ | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint window | 0.259 | 6.69 | 7.91 / 0.406 | 56.08 / 2.914 | 16.54 | 0.5971 | 0.5927 |
| Last motion | 0.303 | 7.08 | 9.03 / 0.430 | 57.94 / 2.336 | 16.98 | 0.6083 | 0.5773 |
| 6 px grid | 0.535 | 25.10 | 7.36 / 0.485 | 82.83 / 4.720 | 16.84 | 0.6041 | 0.5645 |
| Smoothed motion | 0.324 | 13.61 | 7.89 / 0.411 | 76.47 / 3.998 | 16.82 | 0.6019 | 0.5838 |
| Regularized motion | 0.809 | 27.34 | 4.37 / 0.276 | 79.75 / 3.502 | 16.76 | 0.6085 | 0.5899 |
| Rotation keyframes | 0.924 | 33.31 | 11.03 / 0.572 | 119.66 / 5.300 | 15.75 | 0.5745 | 0.6295 |
| Rotation + last | 0.717 | 18.68 | 9.95 / 0.491 | 62.07 / 3.472 | 16.39 | 0.6009 | 0.5973 |

| Variant and run ID | Keyframes | Final Gaussians | Mean pose updates | Median tracking ms | Loop seconds | FPS | Sampled peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint window `qkc0mtgv` | 251 | 23,680 | 67.4 | 131.3 | 620.8 | 4.16 | 2,962 |
| Last motion `_6m1sw59` | 260 | 23,916 | 60.0 | 115.9 | 573.8 | 4.50 | 2,533 |
| 6 px grid `411rudd0` | 246 | 59,993 | 67.4 | 143.8 | 660.5 | 3.91 | 2,980 |
| Smoothed motion `g_t3ud2d` | 259 | 31,421 | 60.0 | 120.3 | 597.5 | 4.33 | 2,966 |
| Regularized motion `axh673_d` | 243 | 36,230 | 51.5 | 102.9 | 536.7 | 4.82 | 2,539 |
| Rotation keyframes `y5w23m4m` | 224 | 48,021 | 69.8 | 149.5 | 660.6 | 3.91 | 2,992 |
| Rotation + last `v804c_pk` | 279 | 28,475 | 62.2 | 119.0 | 595.2 | 4.34 | 2,535 |

Each run used one RTX A6000. The last-motion and regularized runs used
GPU 0, as did rotation + last. The baseline, dense grid, smoothed and rotation-only runs used GPU 1, which
also drove a display. Replays overlapped on separate GPUs. Loop time
includes input wait, bootstrap, tracking, mapping and snapshots. Sampled
device memory can include other applications and miss brief peaks.
These are single trials with seed 42 on one sequence. Run-to-run variation
and RTX 4070 laptop performance remain unmeasured for these variants.

## The difficult turn

The baseline had trouble around the desk and chair. These errors compare
the relative motion strictly between RGB rows 921 and 1,036. Both endpoints
are saved MonoGS keyframes. The reference camera rotates about 79°.

| Variant | Translation error cm ↓ | Rotation error ° ↓ |
| --- | ---: | ---: |
| MonoGS | 5.47 | 1.33 |
| Joint window | 9.07 | 16.64 |
| Last motion | 8.91 | 10.62 |
| 6 px grid | 19.10 | 31.93 |
| Smoothed motion | 7.71 | 10.62 |
| Regularized motion | 13.89 | 6.97 |
| Rotation keyframes | 7.32 | 23.34 |
| Rotation + last | 20.42 | 10.91 |

The last-motion predictor reduced the rotation error on this segment by
about 36%. Its 30-frame rotation RMSE also fell from 2.91° to 2.34°
across the sequence. The full trajectory nevertheless drifted more.
The regularized variant had the lowest one-frame relative errors, but its
translation error grew to nearly 80 mm over 30 frames.

The angular trigger was motivated by frame gaps such as 1,225–1,281 on
the regularized run, when the tracker estimated 19.9° of rotation between
keyframes. A separate test combined the trigger with the unregularized
last-motion predictor. It raised the number of keyframes from 260 to
279, and translation error on the turn rose from 8.91 to 20.42 cm.
More frequent updates can reinforce an incorrect pose because each
keyframe enters the map with its pose fixed.

## Reproduction

Run from the parent checkout using the [Docker guide](../docker/README.md#online-splatslam).
Each command processes the whole sequence. Only the first command runs checks.

```bash
git submodule update --init -- SplatSLAM UniDepth
./scripts/start-splatslam.sh --profile splatslam-window --check
./scripts/start-splatslam.sh --profile splatslam-window
./scripts/start-splatslam.sh --profile splatslam-window --motion-prior last
./scripts/start-splatslam.sh --profile splatslam-window --seed-spacing 6
./scripts/start-splatslam.sh --profile splatslam-window --motion-prior smooth
./scripts/start-splatslam.sh --profile splatslam-window --motion-prior regularized
./scripts/start-splatslam.sh --profile splatslam-window --rotation-keyframes
./scripts/start-splatslam.sh --profile splatslam-window --rotation-keyframes --motion-prior last
```

* **Last motion** extrapolates 80% of the last relative pose change
  using the original SplatSLAM motion predictor. Only the initial estimate
  changes. Rasterized RGB-D residuals still determine each accepted pose.
* **6 px grid** changes the [Gaussian insertion grid](https://github.com/jagennath-hari/SplatSLAM/blob/a60286c63c815bdad4965e3a30fb756bc24b72ef/gaussian_splatting_slam/online.py)
  from 8 pixels to 6 and leaves the pose predictor off. This initializes
  8,560 Gaussians instead of 4,800. It also scales newly inserted Gaussians
  with grid spacing. The run reached the 60,000-point budget.
* **Smoothed motion** estimates average translation and rotation from the
  endpoints of the last five accepted pose changes, using fewer during
  startup. The [predictor](../docker/splatslam/scene.py) accounts for
  timestamps, caps extrapolation at two average frame intervals and
  retains 80% of the predicted motion.
* **Regularized motion** uses the same prediction and adds
  `5 × (‖rotation vector‖² + ‖translation‖²)` to the tracking objective
  after two poses are available. The [camera correction](https://github.com/jagennath-hari/SplatSLAM/blob/a33fb5d9e6974bedc51bafff84516bb963e7cadb/gaussian_splatting_slam/raster_tracking.py)
  is measured from the predicted pose in radians and metres. The coefficient
  is an experimental choice. Logged tracking losses include this term,
  so compare pose errors across variants.
* **Rotation keyframes** add an angular trigger once the eight-view window
  is full. A rotation of more than 0.1 radians from the latest keyframe
  can trigger a new keyframe after five frames, even when translation
  is small. The translation and overlap rules still operate independently.
  **Rotation + last** uses the same policy with the last-motion predictor.

The baseline used SplatSLAM `997d207`. The first two variants used
`a60286c`. The smoothed and regularized variants used `a33fb5d`.
The rotation keyframe runs used `adeeb50`. The initial last-motion run
used the Boolean form of the flag during development. The published
launcher names that mode `last`. Use the [offline evaluation commands](monogs-profile.md#offline-evaluation)
after each run. The replay audit checks the camera, frame coverage,
iteration budgets, map counts and tracking support.
