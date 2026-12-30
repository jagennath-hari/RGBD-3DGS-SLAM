# Camera and dataset inputs

## Datasets

`./run.sh` defaults to FR1 Desk. Use `./run.sh --sequence fr2-desk` to
replay all 2,965 RGB frames of FR2 Desk. The standalone
`./scripts/start-splatslam.sh` defaults to FR3 Office and also accepts
`--data DIR` to change the download directory from `data/`.

| Name | Folder | RGB frames |
| --- | --- | ---: |
| `fr3-office` | `rgbd_dataset_freiburg3_long_office_household` | 2,585 |
| `fr1-desk` | `rgbd_dataset_freiburg1_desk` | 613 |
| `fr1-room` | `rgbd_dataset_freiburg1_room` | 1,362 |
| `fr2-desk` | `rgbd_dataset_freiburg2_desk` | 2,965 |
| `fr2-xyz` | `rgbd_dataset_freiburg2_xyz` | 3,669 |

For a custom sequence use `--sequence-dir DIR` with 640 × 480 images in
`DIR/rgb/` and a `DIR/rgb.txt` containing increasing timestamps in seconds
and relative image paths. Blank lines and comments beginning with # are allowed.

```text
0.000000 rgb/000000.png
0.033333 rgb/000001.png
```

Only the RGB folder and index are mounted read-only into the predictor.
The mapper receives the resulting stream over stdin. A local RGB-only copy
works even if the TUM archive also contains reference depth and poses.

## Supplied calibration

By default UniDepthV2 estimates the camera of a replay. If you know the
calibration, pass it in pixels with `--intrinsics FX,FY,CX,CY`:

```bash
./run.sh --headless --no-ros --sequence fr1-desk --intrinsics 517.3,516.5,318.6,255.3
./scripts/start-splatslam.sh --profile splatslam-rgbd --sequence-dir DIR \
  --intrinsics 517.3,516.5,318.6,255.3
```

UniDepthV2, tracking and mapping then share it, as they do with
`--camera-info-topic` on a live camera. Distortion is not corrected, so use
rectified images when you have them. The TUM Freiburg 1 and 2 images below are not.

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

## ROS 2 and camera input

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
| RGB | UniDepthV2, first five frames | UniDepthV2 |
| RGB + CameraInfo | Camera | UniDepthV2 using the supplied calibration |
| RGB + depth | UniDepthV2, first five frames | Camera |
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
