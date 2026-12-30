# Live Gaussian map

Run `./run.sh` on a Linux desktop. The launcher opens the local Viser URL
in the default browser using `xdg-open`. If needed, open the URL printed
after **Live Gaussian map**. The server binds to 127.0.0.1 and starts at
port 8080. Use a browser with WebGL 2 and hardware acceleration. Headless
runs skip the browser and its Docker build.

Both screenshots show frame 282 of TUM FR3 Office. Run
`./run.sh --sequence fr3-office` to follow the same scene.
The default demo uses FR1 Desk. See the [earlier FR3 Office RGB recording](../assets/splatslam-fr3-office.gif) for a walkthrough.

[![TUM FR3 Office Gaussian map with RGB, depth and camera paths](../assets/splatslam-fr3-office-gaussians.png)](../assets/splatslam-fr3-office-gaussians.png)

- **Feature regions** shows persistent IDs by default with predicted depth. Gray marks unassigned splats. Turn it off to inspect RGB without changing the saved map.
- Drag to orbit, right-drag to pan and scroll to zoom. **Reset orbit**
  returns to the overview. **Follow camera** moves with the estimated pose.
  **Camera and path** toggles the frustum and the blue 3D trajectory.
- The upper pair shows input RGB and the map rendered at the tracked pose.
  The lower pair shows input depth and rendered depth. Yellow is
  near, purple is 5 m or farther, and black means missing depth. Hover over a
  pair and click its expand icon to enlarge it.
- The XY plot uses the original map axes. Blue tracks the estimated camera
  position and green shows the time-matched reference aligned at the first
  shared pose. Reference poses are only available to the downstream viewer,
  ROS publisher and offline scoring. The 3D scene uses Z up for navigation.
- The FPS value measures mapping throughput. The browser can redraw the
  latest scene independently while the next frame is being processed.

![Follow camera view of the TUM FR3 Office reconstruction](../assets/splatslam-fr3-office-follow.png)

You can close the tab and reopen the URL during replay. After the report,
keep the tab open to inspect the final map. The server exits five seconds
after the last client disconnects. If startup fails, check `viewer.log` in
the validation directory. The replay can continue without visualization.

For a [live camera](inputs.md#ros-2-and-camera-input), the viewer
shows the input depth used by the mapper, whether measured or predicted.
The XY plot shows the estimate alone because live runs have no reference.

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
Only SplatSLAM and FoundationGeo are needed for the default demo.

## First-person recordings

Follow the estimated camera path through each final Gaussian map. Both
panels use the same camera pose. The left shows rendered RGB and the right
shows [semantic regions](semantic-regions.md). Gray marks unassigned Gaussians.

Each clip samples 60 poses from the [recorded runs](tum-comparison.md#recorded-maps)
and plays at 10 FPS. Frame numbers refer to the processed sequence.

**FR1 Desk** · Frames 436–613, every third pose

![Camera moving from the monitors toward a game controller on the desk, in RGB and semantic colors](../assets/fr1-desk-first-person.gif)

**FR1 Plant** · Frames 227–286, every pose

![Camera circling a potted plant, in RGB and semantic colors](../assets/fr1-plant-first-person.gif)

**FR3 Office** · Frames 265–324, every pose

![Camera passing a globe and objects on an office desk, in RGB and semantic colors](../assets/fr3-office-first-person.gif)

## Third-person recordings

These time-lapses render saved Gaussian snapshots from a fixed external
view. Both panels use the same pose and map at each step. Yellow shows
the estimated camera orientation and position. Cyan traces its path.
Distant surfaces and foreground obstructions are clipped for display only.
The recordings use the [FoundationGeo demo runs](tum-comparison.md#recorded-maps).

**[FR1 Desk](../assets/fr1-desk-regions.gif)** · All 613 input frames

**FR1 Plant** · Every fourth input frame

![FR1 Plant with the tracked camera moving through aligned RGB and semantic maps](../assets/fr1-plant-regions.gif)

**FR3 Office** · Every eighth input frame

![FR3 Office with the tracked camera moving through aligned RGB and semantic maps](../assets/fr3-office-regions.gif)
