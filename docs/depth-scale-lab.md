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

## Camera benchmark

The optional TensorRT 10.13 backend compiles all 24 DINOv3 transformer
blocks, including rotary attention, with four output taps. It retains
FP32 normalization and residuals and uses FP16 projections, attention inputs
and MLPs. PyTorch handles the depth head, postprocessing and semantic projection.
The encoder reports 24 fused attention layers. No custom plugin was needed.

On GPU 0, two sequential processes ran the same 32 Desk2 RGB frames at
stride 17, following five warmups each. Both used supplied intrinsics,
semantic features and unscaled predictions. Camera timing includes copies
to the CPU. It excludes file decoding, engine building and mapping.

| Backend | Median ms | P95 ms | Device used after inference MiB |
|---|---:|---:|---:|
| PyTorch | 75.72 | 76.75 | 3,022 |
| TensorRT | 60.10 | 61.47 | 1,806 |

Device use is a snapshot that includes non-PyTorch allocations. It does
not measure peak VRAM during compilation or SLAM. Across common valid
pixels the mean absolute difference was 1.81 mm, P95 5.08 mm, and mean
absolute relative difference 0.164%. The validity masks agreed. The mean
patch feature cosine similarity was 0.99990. These measure agreement with
PyTorch, independent of sensor accuracy.

For reproduction, run `tools/benchmark_foundation.py` in the
`foundationgeo-trt` camera image with the script mounted in
`/opt/inference`, the Desk2 RGB index and folder under `/data` and the
model cache at `/cache`. Give it the backend name and `--out /out` on
a shared output mount, then run it with `compare --out /out`.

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
