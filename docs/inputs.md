# Camera and dataset inputs

## Datasets

`./run.sh` defaults to FR1 Desk. Use `./run.sh --sequence fr2-desk` to
replay all 2,965 RGB frames of FR2 Desk. The standalone
`./scripts/start-splatslam.sh` defaults to FR3 Office and also accepts
`--data DIR` to change the download directory from `data/`.

| Name | Folder | RGB frames |
| --- | --- | ---: |
| `fr1-360` | `rgbd_dataset_freiburg1_360` | 756 |
| `fr1-desk` | `rgbd_dataset_freiburg1_desk` | 613 |
| `fr1-desk2` | `rgbd_dataset_freiburg1_desk2` | 640 |
| `fr1-plant` | `rgbd_dataset_freiburg1_plant` | 1,141 |
| `fr1-room` | `rgbd_dataset_freiburg1_room` | 1,362 |
| `fr1-teddy` | `rgbd_dataset_freiburg1_teddy` | 1,419 |
| `fr2-coke` | `rgbd_dataset_freiburg2_coke` | 2,521 |
| `fr2-desk` | `rgbd_dataset_freiburg2_desk` | 2,965 |
| `fr2-flowerbouquet` | `rgbd_dataset_freiburg2_flowerbouquet` | 2,972 |
| `fr2-xyz` | `rgbd_dataset_freiburg2_xyz` | 3,669 |
| `fr3-large-cabinet` | `rgbd_dataset_freiburg3_large_cabinet` | 1,011 |
| `fr3-office` | `rgbd_dataset_freiburg3_long_office_household` | 2,585 |
| `fr3-teddy` | `rgbd_dataset_freiburg3_teddy` | 2,409 |
| `fr3-walking-xyz` | `rgbd_dataset_freiburg3_walking_xyz` | 859 |

For a custom sequence use `--sequence-dir DIR` with 640 × 480 images in
`DIR/rgb/` and a `DIR/rgb.txt` containing increasing timestamps in seconds
and relative image paths. Blank lines and comments beginning with # are allowed.

```text
0.000000 rgb/000000.png
0.033333 rgb/000001.png
```

Only the RGB folder and index are mounted read-only into the predictor, except
with `--calibrate-depth`, which also reads sensor depth.
The mapper receives the resulting stream over stdin. A local RGB-only copy
works even if the TUM archive also contains reference depth and poses.

## Supplied calibration

By default FoundationGeo estimates the camera of a replay. If you know the
calibration, pass it in pixels with `--intrinsics FX,FY,CX,CY`:

```bash
./run.sh --headless --no-ros --sequence fr1-desk --intrinsics 517.3,516.5,318.6,255.3
./scripts/start-splatslam.sh --profile splatslam-rgbd --sequence-dir DIR \
  --intrinsics 517.3,516.5,318.6,255.3
```

FoundationGeo uses the horizontal field of view. The tracker and mapper retain all four supplied values, as they do with
`--camera-info-topic` on a live camera. Distortion is not corrected, so use
rectified images when you have them. The TUM Freiburg 1 and 2 images below are not.

### Historical UniDepthV2 calibration results

On TUM the estimated focal length is 9 to 17% too long on Freiburg 1, 6% too
long on Freiburg 2 and 5% too short on Freiburg 3. All runs below are on a T4
with `splatslam-rgbd` and the PyTorch depth backend, three seeds per case.

The default demo, all 613 frames of FR1 Desk, mean (min to max):

| | Estimated | Supplied |
|---|---:|---:|
| ATE (cm) | 4.0 (3.8 to 4.5) | 2.5 (2.3 to 2.7) |
| ARE (°) | 2.4 (2.4 to 2.5) | 2.4 (2.2 to 2.6) |
| PSNR (dB) | 17.8 (17.7 to 18.0) | 18.8 (18.8 to 18.9) |
| Surface F1 at 10 cm (%) | 74 (73 to 76) | 87 (85 to 91) |

With skipped frames, `orb-xfeat` and 60 tracking steps, ATE in cm:

| Sequence | Stride | Estimated | Supplied |
|---|---:|---:|---:|
| fr1-room | 8 | 17.0 (15.8 to 18.0) | 12.4 (8.6 to 17.9) |
| fr1-room | 16 | 46.9 (42.5 to 51.7) | 31.8 (27.3 to 37.9) |
| fr1-360 | 8 | 21.3 (18.6 to 23.1) | 15.0 (11.3 to 21.4) |
| fr1-desk2 | 8 | 5.6 (5.6 to 5.6) | 4.1 (3.7 to 4.6) |
| fr1-desk2 | 16 | 8.4 (7.9 to 9.1) | 9.0 (7.6 to 11.5) |
| fr1-desk | 16 | 5.1 (4.8 to 5.3) | 5.0 (4.9 to 5.0) |
| fr2-desk | 16 | 3.3 (3.2 to 3.4) | 2.7 (2.6 to 2.9) |
| fr3-office | 8 | 11.5 (10.7 to 12.0) | 11.9 (11.7 to 12.1) |

Room, 360 and Desk2 are other TUM downloads, replayed with `--sequence-dir`.
Changes under 1 cm are within the noise. A second round of the last three rows
gave 4.7 and 5.0, 3.2 and 2.7, 11.9 and 12.3.

Not everything improves. Rotation error rises from 1.3° to 1.6° on FR2 Desk and
from 19.9° to 21.3° on Room at stride 16. On FR2 Desk the rendered depth also
ends up about 5 cm shorter than the sensor, so the pixels within 10 cm of it drop
from 83% to 76%. Surface F1 at 10 cm stays at 98%.

## Depth scale

**Check transfer before reuse.** The Freiburg 1 example below does not
generalize to every scene. [Alessandro’s measurements](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/pull/16)
range from 0.98 to 1.23 on Freiburg 2 with the same camera. Save the
calibration for the operating conditions in which you measured it.

See the [FoundationGeo calibration experiment](depth-scale-lab.md) for saved
profiles, the TensorRT encoder, wheel odometry and independent A6000 runs.

A depth model can be consistent and still be too short or too long. FoundationGeo
reads about 20% short on the Freiburg 1 camera, and the error barely changes
between sequences of the same camera. One factor per camera is then enough. Record
a few seconds with a depth sensor next to the RGB camera, in the TUM layout with
`depth/` and `depth.txt` (16-bit PNG, 5,000 units per metre, registered to RGB),
and measure it once:

```bash
./scripts/start-splatslam.sh --calibrate-depth --sequence fr1-desk --stride 16 \
  --depth-backend foundationgeo --intrinsics 517.3,516.5,318.6,255.3
```

It prints the factor from the first ten selected images, with its range, and
never reads the reference trajectory. Pass it to every run that predicts depth for
that camera, with the same backend and `--intrinsics`:

```bash
./run.sh --depth-backend foundationgeo --intrinsics 517.3,516.5,318.6,255.3 \
  --depth-scale 1.261 --motion-prior orb-xfeat
```

`--depth-scale` multiplies the predicted depth before tracking and mapping. It
works with any depth backend and with a live RGB camera. With `--depth-topic` the
same option keeps its old meaning, metres per raw sensor unit.

ATE in cm on a T4 with the PyTorch depth backends, mean of three seeds (min to
max), `orb-xfeat` with 60 steps:

| Sequence | Stride | UniDepthV2 | UniDepthV2, supplied camera | FoundationGeo, supplied camera and scale |
|---|---:|---:|---:|---:|
| fr1-desk2 | 8 | 5.6 (5.6 to 5.6) | 4.1 (3.7 to 4.6) | 6.7 (6.1 to 7.1) |
| fr1-desk2† | 16 | 8.4 (7.9 to 9.1) | 9.0 (7.6 to 11.5) | 9.8 (6.6 to 12.8) |
| fr1-room | 8 | 17.0 (15.8 to 18.0) | 12.4 (8.6 to 17.9) | 17.0 (11.0 to 25.3) |
| fr1-room | 16 | 46.9 (42.5 to 51.7) | 31.8 (27.3 to 37.9) | 37.9 (24.7 to 46.5) |
| fr1-360 | 8 | 21.3 (18.6 to 23.1) | 15.0 (11.3 to 21.4) | 17.5 (16.4 to 19.0) |
| fr1-desk* | 16 | 5.1 (4.8 to 5.3) | 5.0 (4.9 to 5.0) | 2.8 (2.5 to 3.0) |
| fr2-desk* | 16 | 3.3 (3.2 to 3.4) | 2.7 (2.6 to 2.9) | 7.4 (7.0 to 7.8) |
| fr3-office* | 8 | 11.5 (10.7 to 12.0) | 11.9 (11.7 to 12.1) | 6.6 (6.5 to 6.9) |

\* The factor was measured on the same sequence: 1.261, 1.199 and 1.088. The
other five rows reuse the FR1 Desk factor.

† Twelve runs for the last column, three for the others. Its first three gave
7.7 to 9.1, so three seeds understate the spread here.

Every frame, same settings:

| Sequence | Measure | UniDepthV2 | UniDepthV2, supplied camera | FoundationGeo, supplied camera and scale |
|---|---|---:|---:|---:|
| fr1-desk2 | ATE (cm) | 6.1 (5.3 to 6.5) | 5.7 (3.8 to 7.5) | 5.9 (5.5 to 6.4) |
| fr1-desk2 | ARE (°) | 3.8 (3.4 to 4.0) | 3.8 (3.2 to 4.2) | 4.0 (3.8 to 4.1) |
| fr1-desk* | ATE (cm) | 3.8 (3.7 to 4.0) | 2.7 (2.5 to 2.8) | 1.7 (1.6 to 1.7) |
| fr1-desk* | ARE (°) | 2.2 (2.1 to 2.2) | 2.5 (2.4 to 2.6) | 2.2 (2.2 to 2.3) |
| fr1-desk* | PSNR (dB) | 18.1 (18.0 to 18.1) | 18.8 (18.7 to 18.9) | 19.0 (19.0 to 19.1) |
| fr1-desk* | Surface F1 at 10 cm (%) | 73 (71 to 75) | 87 (87 to 87) | 76 (73 to 79) |

FR1 Desk2 was not used to measure the factor, and there the three are level. The
lower error on FR1 Desk should not be expected on other sequences.

UniDepthV2 with the supplied camera is more accurate in six of the eight cases
with skipped frames, so choose FoundationGeo for its license, not for accuracy.
The factor is as good as the sensor behind it. On FR2 Desk the sensor itself reads
about 4% long against the reference motion, which explains part of the error there.

## ROS 2 and camera input

Feature regions run automatically with predicted depth. Providing `--depth-topic` disables them, even when the model estimates intrinsics.

Set `ROS_DOMAIN_ID` to match your camera driver (default 0). Use a fixed
lens, rectified 640 × 480 `rgb8` or `bgr8` images and increasing RGB
timestamps. Replace the example topics with your driver's absolute names.

```bash
# RGB camera with estimated intrinsics and depth
./run.sh --rgb-topic /camera/color/image_rect_color

# Calibrated RGB-D camera with the same browser viewer
./run.sh --rgb-topic /camera/color/image_rect_color \
  --camera-info-topic /camera/color/camera_info \
  --depth-topic /camera/aligned_depth_to_color/image_raw
```

| Topics supplied | Intrinsics | Metric depth |
| --- | --- | --- |
| RGB | FoundationGeo, first five frames | FoundationGeo |
| RGB + CameraInfo | Camera | FoundationGeo using the supplied calibration |
| RGB + depth | FoundationGeo, first five frames | Camera |
| RGB + CameraInfo + depth | Camera | Camera |

- `--camera-info-topic` accepts `sensor_msgs/CameraInfo` for the RGB stream.
  The bridge uses the rectified projection matrix `P` when available and
  otherwise uses the pinhole matrix `K`. Calibration must stay fixed.
- `--depth-topic` accepts a registered `sensor_msgs/Image` with axial depth at
  the RGB resolution. Use `16UC1` in millimetres or `32FC1` in metres.
  For another unit, set `--depth-scale` to metres per raw unit. Missing or
  invalid pixels stay at zero. A frame must contain some valid depth.
- The bridge uses best-effort subscriptions and keeps only the latest
  image per topic. It pairs RGB and depth within 15 ms by header stamp,
  discards older unmatched images and waits for requested inputs. It
  never substitutes predictions for missing sensor messages.
- With both optional topics, only the SplatSLAM submodule is required.
  The CPU-only `sensor` image skips the neural model and TensorRT. The mapper
  still needs an NVIDIA GPU. No live mode subscribes to camera poses.

Press Ctrl+C once to finish the frame and save the live map, trajectory and
metrics under `output/validation/live-*/`. Live runs skip TUM downloads and
offline reference scoring. For a bounded headless test, use
`./scripts/start-splatslam.sh --rgb-topic /camera/color/image_rect_color --frames 30`.
Use `./scripts/start-splatslam.sh --ros --sequence fr3-office` to publish a
dataset replay. Dataset replay processes every frame by default.

For ROS, two containers share the host network and IPC namespace for Fast DDS.
They use the same ROS image for camera input and a separate CPU publisher
that reads the mapper's binary output. The mapper has no DDS connection.
A private per-run Unix socket returns only the frame index and stamp to the
predictor after pose publication. RGB, depth and camera information are
released for that stamp. Replay can compute one prediction ahead. The
acknowledgement confirms publication, while `validate-splatslam.sh`
independently measures receipt through DDS.

| Topic | ROS 2 type | Content |
| --- | --- | --- |
| `/splatslam/rgb` | sensor_msgs/Image | RGB8 input |
| `/splatslam/depth` | sensor_msgs/Image | Axial depth in metres, 32FC1 |
| `/splatslam/camera_info` | sensor_msgs/CameraInfo | Intrinsics used for mapping |
| `/splatslam/odom` | nav_msgs/Odometry | Camera pose, no velocity estimate |
| `/tf` | tf2_msgs/TFMessage | `map` to `splatslam_camera_optical` |
| `/tf_static` | tf2_msgs/TFMessage | `map` to `splatslam_z_up` |
| `/splatslam/path` | nav_msgs/Path | Up to 4,096 recent online poses |
| `/splatslam/points` | sensor_msgs/PointCloud2 | Colored Gaussian centers, every fifth frame and on keyframes |
| `/splatslam/trajectory_xy` | geometry_msgs/Point | Estimated map position, plotted as X vs Y in metres |
| `/splatslam/trajectory_xy/ground_truth` | geometry_msgs/Point | Time-matched reference position in the same frame, when available |
| `/splatslam/metrics/*` | std_msgs/Float64 | Frame rate, stage timings, losses, counts and device memory |

The map axes coincide with the first optical frame (right, down, forward).
During ROS replay, only the CPU output publisher gets a read-only mount of
`groundtruth.txt` if present. It aligns the reference to the first matched
estimate for the XY overlay. Neither inference nor mapping receives these poses.
The static transform provides a Z-up view. Original messages stay in `map`.
The pose published for each frame includes any adjustment made to it in
that step. Later revisions of older poses are recorded in the trajectory
log. Use the final TUM export for the revised path. Synchronize images and
poses by header stamp.
