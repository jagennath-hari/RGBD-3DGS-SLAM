# Revisited places

The tracker follows the map it is building, so small errors add up. When the
camera returns to a place it has already seen, `--revisit` recognizes it,
measures how far the path has drifted and corrects the cameras and the map.
It is experimental and off by default.

```bash
./run.sh --headless --no-ros --sequence fr1-room --revisit
```

This page describes the batch solver. Using `--splat-graph` or combining
`--revisit` with `--wheel-fusion joint` selects the [incremental iSAM2
solver](inputs.md#incremental-gaussian-keyframe-graph). It can correct
the map at any keyframe, including frames without a detected loop.
See the [full-frame comparison](splat-graph.md).

## How it works

1. **Remember.** Every keyframe keeps its XFeat features and their depth.
2. **Recognize.** A new keyframe is compared with those outside the mapping
   window. The three most similar go through LighterGlue and PnP, and a match
   needs at least 100 inliers.
3. **Decide.** A match that agrees with the current estimate within 10 cm and
   5° confirms the path and nothing moves. Beyond that it is drift. Between
   distant views the match itself is less exact, so the 10 cm grow to 20% of
   the distance between the two cameras. More than half of the matches have to
   see the drift.
4. **Correct.** A small pose graph spreads the error over the keyframes. Each
   Gaussian moves with the keyframe that created it, so the map follows the
   cameras without new optimization.

The option also changes one decision in the tracker. When PnP has at least 100
inliers and refinement on the map moves the pose by more than 5 cm or 3°, the
PnP pose is kept. Where the map is still thin, refinement can slide far away
from a good pose.

`trajectory.jsonl` records `revisits` for each keyframe, `corrections` when the
path moves and `tracking_rejected` when a PnP pose is kept. The online
trajectory stays as it was estimated at the time. The final one replays the
corrections, and `evaluation/audit.py` checks that it matches the saved map.

## Measurements

The [calibrated FoundationGeo experiments](depth-scale-lab.md#independent-replays)
compare FR1 Room at stride 16 with and without corrections. Check both
settings on the target sequence before enabling this option.

## Limits

- It can make a good path slightly worse, as observed on FR1 Plant.
- The solve is dense. It takes about 1 s at 300 keyframes, 5 s at 600 and 20 s
  at 1,000, on CPU.
- Features take about 0.55 MB of GPU memory per keyframe, and nothing is
  forgotten.
- A repeated texture can match the wrong place with hundreds of inliers. The
  vote and the robust loss are the only checks after PnP.
- The viewer and the ROS path keep the points they have already published, so
  the line shows a jump where a correction happened. The map and the saved
  trajectory are correct.
