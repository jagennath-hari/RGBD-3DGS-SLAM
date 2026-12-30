# Revisited places

The tracker follows the map it is building, so small errors add up. When the
camera returns to a place it has already seen, `--revisit` recognizes it,
measures how far the path has drifted and corrects the cameras and the map.
It is experimental and off by default.

```bash
./run.sh --headless --no-ros --sequence fr1-room --motion-prior orb-xfeat --revisit
```

![Camera paths on FR1 Room without and with the option](revisits.png)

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

## Results

Mean of three seeds, with the range in brackets, for `--motion-prior orb-xfeat`
without and with `--revisit`. All runs used one Tesla T4, 60 tracking steps, the
PyTorch depth backend and the camera estimated by UniDepthV2. ATE and ARE are
RMSE on the final trajectory after rigid alignment, without scale correction.

With every frame:

| Sequence | Frames | ATE off (cm) | ATE on (cm) | ARE off (°) | ARE on (°) | PSNR off (dB) | PSNR on (dB) | F1 off (%) | F1 on (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fr1-room | 1,362 | 28.4 (23.5 to 36.4) | 13.8 (11.9 to 15.1) | 14.8 | 5.5 | 16.3 | 17.4 | 56 | 65 |
| fr1-desk | 613 | 3.7 (3.7 to 3.7) | 3.9 (3.4 to 4.4) | 2.3 | 2.0 | 18.1 | 18.0 | 74 | 75 |
| fr3-office | 2,585 | 12.0 (11.7 to 12.3) | 11.5 (10.9 to 12.3) | 2.5 | 2.6 | 18.1 | 17.9 | 81 | 83 |

F1 is the surface score at 10 cm from `evaluation/export.py`. On FR1 Room the
error halves in all three seeds and the surface follows. FR1 Desk and FR3
Office drift little, and the ATE differences there are within run-to-run
variation. Repeating a seed does not repeat a run exactly.

With skipped frames:

| Sequence | Stride | ATE off (cm) | ATE on (cm) | ARE off (°) | ARE on (°) | PSNR off (dB) | PSNR on (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| fr1-room | 16 | 40.9 (38.2 to 43.4) | 13.8 (13.7 to 14.0) | 22.8 | 8.6 | 14.9 | 16.6 |
| fr1-room | 8 | 15.3 (15.0 to 15.5) | 15.2 (14.4 to 15.8) | 10.9 | 7.4 | 16.1 | 16.4 |
| fr1-360 | 8 | 20.4 (19.9 to 20.7) | 12.6 (11.8 to 13.4) | 29.0 | 17.1 | 14.3 | 15.1 |
| fr1-desk2 | 16 | 7.9 (7.3 to 8.2) | 5.5 (4.9 to 5.9) | 6.0 | 6.2 | 17.2 | 17.8 |
| fr1-desk2 | 8 | 5.4 (5.0 to 5.8) | 5.7 (5.1 to 6.3) | 2.9 | 3.8 | 18.0 | 17.8 |
| fr2-desk | 16 | 3.5 (3.4 to 3.6) | 3.2 (2.8 to 3.5) | 1.3 | 1.3 | 20.3 | 20.3 |
| fr3-office | 8 | 11.5 (11.3 to 11.7) | 9.7 (9.1 to 10.7) | 2.2 | 2.4 | 18.2 | 18.3 |
| fr1-teddy * | 8 | 28.1 (26.8 to 29.6) | 14.3 (13.4 to 15.3) | 7.3 | 5.2 | 14.8 | 14.9 |
| fr1-plant * | 8 | 4.9 (4.8 to 5.0) | 6.5 (5.9 to 6.9) | 3.9 | 3.9 | 17.0 | 16.6 |

\* Not used to choose any rule or threshold. The other sequences were.

The gain depends on how much the path has drifted. Where it is already within a
few centimetres there is little to correct, and a match between two images is
not more exact than tracking. FR1 Plant is the case to know about. All three
seeds got worse, by 1.5 cm on average.

Tracking and mapping took 4 to 6% longer per frame with every frame and 3 to
20% longer with skipped ones. The mapper's peak memory grew by up to 135 MiB.
Depth was computed beforehand in these runs.

## Limits

- It can make a good path slightly worse, as on FR1 Plant above.
- The solve is dense. It takes about 1 s at 300 keyframes, 5 s at 600 and 20 s
  at 1,000, on CPU. The runs above have at most 260.
- Features take about 0.55 MB of GPU memory per keyframe, and nothing is
  forgotten.
- A repeated texture can match the wrong place with hundreds of inliers. The
  vote and the robust loss are the only checks after PnP.
- The viewer and the ROS path keep the points they have already published, so
  the line shows a jump where a correction happened. The map and the saved
  trajectory are correct.
