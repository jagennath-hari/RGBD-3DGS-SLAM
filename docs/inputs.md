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
