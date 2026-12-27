# Live Gaussian map

Run `./run.sh` on a Linux desktop. The launcher opens the local Viser URL
in the default browser using `xdg-open`. If needed, open the URL printed
after **Live Gaussian map**. The server binds to 127.0.0.1 and starts at
port 8080. Use a browser with WebGL 2 and hardware acceleration. Headless
runs skip the browser and its Docker build.

- Drag to orbit, right-drag to pan and scroll to zoom. **Reset orbit**
  returns to the overview. **Follow camera** moves with the estimated pose.
  **Camera and path** toggles the frustum and the blue 3D trajectory.
- The upper pair shows input RGB and the map rendered at the tracked pose.
  The lower pair shows UniDepthV2 predictions and rendered depth. Yellow is
  near, purple is 5 m or farther, and black means missing depth. Hover over a
  pair and click its expand icon to enlarge it.
- The XY plot uses the original map axes. Blue tracks the estimated camera
  position and green shows the time-matched reference aligned at the first
  shared pose. Reference poses are only available to the downstream viewer,
  ROS publisher and offline scoring. The 3D scene uses Z up for navigation.
- The FPS value measures mapping throughput. The browser can redraw the
  latest scene independently while the next frame is being processed.

You can close the tab and reopen the URL during replay. After the report,
keep the tab open to inspect the final map. The server exits five seconds
after the last client disconnects. If startup fails, check `viewer.log` in
the validation directory. The replay can continue without visualization.

## How it works

The mapper writes one replaceable snapshot to a private directory in
`/dev/shm` after each frame. A CPU-only Viser container mounts that directory
read-only. It transforms the centers and oriented covariances into display
coordinates and sends the splats, including opacity and degree-zero color,
to the browser. A slow viewer can skip snapshots without skipping mapping
frames. The live trajectory joins the positions in the displayed snapshots.
The exported trajectory and offline evaluation use every mapped frame.

The browser composites the interactive view with WebGL. The paired previews
use SplatSLAM's CUDA rasterizer at 320 × 240. The two renderers can differ
in projection, blending and precision. Use the offline report for scores.
Only SplatSLAM and UniDepth are needed for the default demo.

## Optional PlotJuggler dashboard

![PlotJuggler displaying the SplatSLAM Gaussian centers, tracked camera poses, RGB input and predicted depth during Freiburg 2 XYZ replay](../assets/splatslam-fr2-dashboard.png)

This screenshot shows the live ROS 2 topics during a TUM Freiburg 2 XYZ
replay. A virtual X server rendered the dashboard with software OpenGL.
The mapper and depth predictor used the GPU.

Use a Linux X11 or XWayland desktop.
Install `xauth` on the host and follow the [Docker prerequisites](../docker/README.md#online-splatslam).
The viewer uses ROS 2 Humble inside Docker and runs independently of the mapper.
Its build requires the PlotJuggler submodule for the pinned release version.

For a standalone replay without automatic scoring, use one terminal.

```bash
git submodule update --init -- PlotJuggler
./scripts/start-splatslam.sh --viewer plotjuggler --sequence fr3-office
```

The viewer stays open for inspection when mapping ends. For separate
processes, start the viewer in the first terminal.

```bash
git submodule update --init -- PlotJuggler
./scripts/start-splatslam-viewer.sh
```

In the second terminal, publish the predictions and estimates during a replay.

```bash
./scripts/start-splatslam.sh --profile splatslam-rgbd --ros
```

For a live camera, replace `--ros` with `--rgb-topic /camera/image_raw`
and supply the actual 640 × 480 RGB topic. The viewer only receives ROS
messages. It has no dataset, calibration or map file mounts. You can close
the viewer and continue mapping, or keep it open when the replay ends.

## Reading the dashboard

* **SplatSLAM map and images** shows the colored Gaussian centers from
  `/splatslam/points`, camera poses from `/splatslam/path`, RGB input
  and predicted metric depth. The default depth range is 0–5 m.
  The point cloud shows centers and colors without splat compositing.
* **Performance and mapping** shows device memory in MiB, FPS, inference,
  tracking and mapping latency, tracking and weighted depth losses,
  Gaussian count, removals per frame, frame index and keyframe count.
  These live losses are optimizer diagnostics. Use offline evaluation
  to measure trajectory error and reconstruction quality.
* **Estimated camera path** plots map X against Y in metres. Blue shows
  the online estimate from `/splatslam/trajectory_xy`. Green shows the
  time-matched reference from `/splatslam/trajectory_xy/ground_truth`.
  Live cameras and replays without `groundtruth.txt` show only blue.

![Estimated and ground-truth XY trajectories from a saved FR1 Desk replay in PlotJuggler 4.2.3](../assets/splatslam-fr1-xy.png)

The XY plot uses the original map axes (right and down in the first camera).
The CPU output publisher interpolates the TUM reference at each RGB timestamp,
skipping timestamps outside coverage or inside gaps longer than 100 ms.
It aligns the first shared camera pose once, preserving metric scale and
subsequent drift. This live overlay uses online estimates. Offline scores
can include later camera revisions and use a separate trajectory alignment.

The performance tab uses the following colors where several curves share a plot.

| Plot | Curves |
| --- | --- |
| Stage latency | Blue for inference, orange for tracking, teal for mapping |
| Losses | Purple for tracking, green for weighted depth |
| Gaussians | Gold for map size, green for removals per frame |
| Progress | Blue for frame index, orange for keyframe count |

## Navigating the map

Leave **Orbit** selected in the 3D panel and keep the fixed frame set to
`splatslam_z_up`. Drag with the left button to orbit, Shift + left drag to
pan the center of rotation, and scroll over the area you want to inspect
to zoom. Right drag zooms around the center of the view. Choose **Fly**
in the camera menu to look around from a fixed eye position.

The initial view looks down about 22° from a radius of 5.1 m. Its pivot
is 0.5 m left, 0.95 m forward and 0.1 m above the initial camera, chosen
to frame FR1 Desk and its trajectory. The viewer draws each Gaussian
center as a three-pixel RGB point so zooming in keeps its screen size
bounded. The full set of published centers is retained.

PlotJuggler uses `/tf_static` to display both the path and the cloud as
`(x, z, -y)` in the new frame. Up is relative to the first camera, so a
tilted starting camera can still make the room look tilted. The original
`map` coordinates, saved poses, exported Gaussians and scores are unchanged.
For older recordings without this transform, select `map` as the fixed frame.
Use the left-panel toggle near the top right to inspect subscriptions.

The [layout](../config/plotjuggler/splatslam.pj4.xml) uses a 120-second
rolling buffer and message arrival time. The predictor releases each image and
depth after the corresponding pose has been published. DDS can deliver
these topics in either order. Pair messages by their header stamps. The path
message contains up to 4,096 recent poses. Use `trajectory.jsonl` for
the full sequence.

![Live SplatSLAM stage times, tracking and depth losses, memory, Gaussian pruning and frame counts during Freiburg 2 XYZ replay](../assets/splatslam-fr2-metrics.png)

## Troubleshooting

The viewer joins the host network and IPC namespace for ROS discovery.
Use the same `ROS_DOMAIN_ID` and `RMW_IMPLEMENTATION` in both terminals.
Empty layers during discovery are expected until the first messages
arrive. If they stay empty, check that the mapper uses `--ros` or
`--rgb-topic` and that the Stream panel shows **ROS 2 Topic Subscriber**.

Use `./scripts/start-splatslam-viewer.sh --build-only` on machines without
a display. The viewer stores settings and plugins under
`.cache/splatslam-viewer`. Use `--cache DIR` for a separate configuration.
Run `python3 tests/test-splatslam-viewer.py` to check that all dashboard
layers and plots match the published topic contract without starting ROS.
