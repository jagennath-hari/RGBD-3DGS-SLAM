# Calibrated FoundationGeo experiments

The default camera backend remains UniDepthV2. The lab branch combines the
depth calibration from PR #15 with the optional revisit logic from PR #14,
including when regional features are enabled. Tracking and mapping consume
RGB and predicted depth. Only the explicit sensor calibration step reads
registered sensor depth before evaluation. It never reads reference poses.

## Reuse a camera calibration

Measure on Desk, then run Desk2 with the same camera. The first TensorRT
build is specific to the GPU and driver and can take several minutes.

```bash
K=517.3,516.5,318.6,255.3
./scripts/start-splatslam.sh --calibrate-depth --sequence fr1-desk --stride 16 \
  --depth-backend foundationgeo-trt --intrinsics "$K"

./run.sh --headless --no-ros --sequence fr1-desk2 --motion-prior orb-xfeat \
  --depth-backend foundationgeo-trt --intrinsics "$K" --depth-scale auto
```

For the sparse test, change the sequence to `fr1-room` and add
`--stride 16 --revisit --semantics`. For PyTorch use `foundationgeo` for
both calibration and replay. The profiles are separate.

A calibration with at least three usable images writes a JSON file under
`.cache/docker/depth-profiles/`. The launcher selects the TUM camera family
from the built-in sequence. For a custom replay, set
`SPLATSLAM_CAMERA_ID` to a stable device identifier for both commands.
Automatic loading requires an exact match of camera ID, backend, fixed
intrinsics and the file pinning the model configuration. Recalibrate after
changing any of them. A numeric scale still works. Omitting the option
leaves predicted depth unscaled. Live cameras can use a numeric correction.
With a live sensor depth topic the numeric value means metres per raw unit.

## Independent replays

These are individual seed 42 runs on RTX A6000 GPUs with supplied FR1
intrinsics, ORB-XFeat, 60 tracking steps, no ROS and no viewer. ATE uses
rigid alignment with fixed scale. The named PR #15 comparisons in
[inputs.md](inputs.md#depth-scale) are the contributor's T4 results.
The full Desk runs used PR #15 directly. Desk2 and Room used the local
integration. All selected frames were processed. Desk2 had 629 reference
pose matches for 640 processed frames. Throughput and peak device readings
from overlapping jobs should not be compared.

The ten selected Desk samples yielded eight valid RGB-D pairs and median
multipliers of 1.261 for PyTorch and 1.262 for TensorRT. Both factors
were fixed before trying them on other sequences.

| Replay | Camera | Revisit | Regions | Final ATE cm | PSNR dB | Surface F1 at 10 cm |
|---|---|---|---|---:|---:|---:|
| Desk, all | UniDepthV2 PyTorch | Off | Off | 2.23 | 18.94 | 90.4% |
| Desk, all | FoundationGeo | Off | Off | 1.95 | 19.02 | 78.3% |
| Desk2, all | UniDepthV2 PyTorch | Off | Off | 4.28 | 17.97 | 85.6% |
| Desk2, all | FoundationGeo | Off | Off | 6.57 | 17.52 | 81.6% |
| Desk2, stride 8 | FoundationGeo unscaled | Off | Off | 23.15 | 18.59 | 53.8% |
| Desk2, stride 8 | FoundationGeo calibrated | Off | Off | 6.50 | 18.34 | 92.7% |
| Room, stride 16 | FoundationGeo | Off | Off | 31.84 | 15.46 | 47.8% |
| Room, stride 16 | FoundationGeo | On | Off | 10.97 | 16.24 | 72.7% |
| Room, stride 16 | FoundationGeo | On | On | 15.81 | 16.04 | 61.2% |
| Room, stride 16 | FoundationGeo TensorRT | On | On | 9.82 | 16.22 | 74.2% |

For the paired Desk2 test both runs used all 80 selected frames
covering the whole sequence. The only algorithm setting changed was the scale.
ATE improved by 72% and Chamfer L1 fell from 13.03 cm to 3.46 cm.
Rotation RMSE worsened from 3.75° to 4.45° and PSNR fell by 0.25 dB.
The 6.50 cm held-out ATE is close to the PR's 6.7 cm for this setting.

The Room comparison includes the PnP override that ships with
`--revisit`. Four graph corrections ran without semantics. The two
semantic runs each applied five. The combined run confirms compatibility.
Single stochastic runs cannot establish that a different inference backend
improves tracking.

### Geometry

On Desk, calibrated FoundationGeo gave 70.1% precision and 88.6%
completeness at 10 cm versus 88.8% and 92.1% for UniDepthV2. At 20 cm
the F1 scores were much closer, 97.1% versus 98.2%. At reference depths
up to 2 m, FoundationGeo's mean signed rendered depth error was +4.23 cm
versus +2.64 cm. Desk2 also showed lower precision (74.7% versus 85.8%)
despite higher completeness (89.9% versus 85.5%). A single global scale
does not eliminate local shape errors. These scores include pose error,
fusion, depth prediction and camera distortion.

## FoundationGeo TensorRT camera

Select `--depth-backend foundationgeo-trt` as before. The first run builds
and caches a DINOv3 encoder and a separate decoder on the selected GPU.
Both caches include the device, driver, TensorRT version, pinned model
and exporter source. No change to the default UniDepthV2 launcher is required.

* The encoder uses FP16 projections, attention inputs and MLPs with FP32
  normalization and residuals. It retains all 24 fused attention layers
  and four feature taps. The optional semantic projection still uses layer 18.
* The decoder includes feature projections, three upsampling stages, residual
  blocks and all four output branches. It shares the final spatial convolution
  and packs the pointwise projections into a block-diagonal matrix.
* If the TensorRT decoder cannot be built or loaded, the launcher reports
  the fallback to the fused CUDA decoder. This path keeps the TensorRT
  encoder. Its NVRTC kernels combine residual activation, edge padding and
  FP16 conversion, and combine bilinear resizing, UV insertion and padding.
  Unsupported model layouts and out-of-memory errors still surface.
* The fixed 640 × 480, batch-one CUDA graph includes image preprocessing,
  both model stages, ray correction, focal and shift estimation, depth
  validation and optional semantic projection. Only the corrected rays
  need a fit. The graph skips the earlier fit and unused point clouds.
  A single graph accepts both estimated and supplied focal lengths.
  It checks a real frame against eager execution on startup.
* The GPU camera fit uses up to ten Gauss-Newton steps on the same 64 × 64
  nearest-neighbor samples as the reference. Frames that fail convergence
  use the reference CPU solver on the already computed points. Across 32
  sampled frames each from FR1 Desk2, FR1 Room, FR2 Desk and FR3 Office,
  both camera modes converged on all 128 frames. For identical input points
  the maximum estimated focal difference was under 0.0001 pixels.

### Camera benchmark

Three sequential processes ran on one RTX A6000 with TensorRT 10.13.3.9.
Each processed the same 32 FR1 Desk2 RGB frames at stride 17 after five
warmups with supplied intrinsics, semantic features and unscaled depth.
Timing includes CPU copies and excludes file decoding, compilation and SLAM.

| Decoder and postprocessing | Median ms | P95 ms | Device MiB after inference | Mean absolute depth change |
|---|---:|---:|---:|---:|
| Previous PyTorch head, TensorRT encoder | 62.12 | 66.46 | 2,257 | Reference |
| Custom CUDA, single fit and graph | 52.09 | 55.75 | 2,055 | 0.00 mm |
| TensorRT, single fit and graph | 27.64 | 29.20 | 1,819 | 1.62 mm |

The TensorRT path reduced median camera time by 55.5%. The P95 depth
difference was 4.44 mm, with 0.154% mean absolute relative difference on
common valid pixels. Both candidates had identical depth validity masks and
semantic embeddings to the reference. These differences quantify numerical
agreement with the prior implementation. Ground-truth depth was excluded.
Device use is a snapshot of the entire GPU, including TensorRT and other
allocations. It is distinct from peak memory and PyTorch-only counters.

For reproduction, run these commands inside the `foundationgeo-trt` image
with `tools/benchmark_foundation.py` mounted in `/opt/inference`, the Desk2
RGB index and folder under `/data`, a writable cache at `/cache` and a
shared output mount at `/out`.

```bash
python benchmark_foundation.py encoder-only --out /out
python benchmark_foundation.py fused-cuda --out /out
python benchmark_foundation.py foundationgeo-trt --out /out
python benchmark_foundation.py compare --baseline encoder-only --candidate fused-cuda --out /out
python benchmark_foundation.py compare --baseline encoder-only --out /out
```

### End-to-end check with semantics

Two runs per implementation on FR1 Room used the same 86 frames at
stride 16, supplied FR1 intrinsics, a fixed 1.262 depth multiplier,
ORB-XFeat, 60 tracking steps, ROS 2, loop closure and semantic regions.
The comparison uses the existing encoder-only camera from the lab's
three-view refinement experiment as its starting point.

| Mean of two runs | Encoder only | TensorRT decoder and graph |
|---|---:|---:|
| Median inference inside SLAM (ms) | 70.59 | 26.88 |
| Loop FPS | 1.34 | 1.53 |
| Sampled device peak during mapping (MiB) | 2,587 | 2,240 |
| Final ATE RMSE (cm) | 10.03 | 8.31 |
| Final ARE RMSE (degrees) | 5.68 | 5.33 |
| PSNR (dB) | 16.22 | 16.32 |
| SSIM | 0.5788 | 0.5770 |
| LPIPS | 0.5425 | 0.5443 |
| Surface F1 at 10 cm | 71.52% | 66.66% |

Surface F1 fell in both optimized runs. The two controls had six loop
corrections each. Optimized runs had four and five. These sparse replays
cannot isolate the source of the change or establish accuracy on other
datasets. The memory row uses the in-mapping samples from `report.json`.
The launcher also samples GPU use during startup and evaluation. A separate
engine build overlapped startup of the first optimized run, producing a
2,876 MiB whole-device peak. The isolated repeat peaked at 2,242 MiB.

### Earlier encoder benchmark

Before decoder conversion, a separate GPU 0 comparison on the same frame
selection measured 75.72 ms for PyTorch and 60.10 ms with the TensorRT
encoder. Relative to PyTorch, the encoder-only result had 1.81 mm mean
absolute depth difference, 5.08 mm P95 and 0.99990 mean patch cosine similarity.

## Wheel odometry prototype

```bash
python3 tools/wheel_scale.py path/to/run wheels.txt --offset 0.25 0
```

Use a separate calibration run without revisits and synchronized wheel
odometry in four whitespace-separated columns (timestamp in seconds,
x and y in metres, yaw in radians). Supply the camera's planar lever arm
in the base frame. The tool compares non-overlapping one-second
displacements, rejects gaps and stationary intervals, checks the median
absolute deviation and prints a multiplier for the next run. It accounts
for any scale already applied. It assumes planar motion, a rigid camera,
synchronized clocks and reliable wheel scale. Persistent wheel slip can
bias it. It has only been tested on synthetic wheel data. TUM FR1 provides
no wheel odometry. No IMU integration or live wheel fusion is enabled.
