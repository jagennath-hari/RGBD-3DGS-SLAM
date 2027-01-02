# Incremental Gaussian graph on TUM RGB-D

With [`--splat-graph`](inputs.md#incremental-gaussian-keyframe-graph), median
final trajectory error fell from 27.58 to 20.68 cm across 18 RGB-only runs.
Median surface F1 rose from 40.21% to 44.72%. Both metrics improved on the
same 7 of 18 sequences. On FR3 Teddy, ATE fell from 33.37 to 9.90 cm while F1 fell from 14.58% to 6.99%.

**Keep the graph optional.** In the initial wheel comparison at `768e3b5`, mean final ATE improved
by 1.20 cm but mean online ATE worsened by 8.16 cm. All four drives lost
PSNR. Pioneer SLAM3 had the largest regression in both ATE and surface F1.
The [Pioneer loop comparison](#pioneer-loop-comparison) tests two later
validation methods with the graph enabled in both runs.

## How to read the results

We ran mapper `768e3b5` once per setting on two shared NVIDIA RTX A6000s.
All 22 runs matched every RGB timestamp. The four Pioneer drives appear
twice, once with RGB alone and once with additional sensors. Each pair
reused the same cached FoundationGeo TensorRT outputs. The baselines are
historical. The comparison includes the revisit tracking guard, the new
graph and subsequent map updates together. It cannot isolate individual
factors or establish run-to-run variance. We excluded throughput because
prediction was cached and the GPUs ran concurrent jobs.

Online poses are saved before local adjustment and graph corrections.
Final poses include both. The offline evaluator uses reference poses for
rigid SE(3) alignment and reference depth for geometry. F1 uses a 10 cm
threshold. Image scores use all observed views. A loop is an accepted
edge, so multiple loops can connect to one keyframe. Region ID changes
measure consistency on assigned Gaussians. A stable ID can still represent
the wrong region. Summary statistics give each sequence equal weight.
Deltas subtract the baseline from the graph result. Rate differences
are in percentage points.

## RGB only

All 33,725 frames across 18 sequences, with 32,838 matched reference poses
and 21,722 depth views. The graph used 2,751 render factors across 2,788 keyframes.

The [RGB baseline](full-frame.md#rgb-only) used `d9af0d2` without revisits.

| Sequence | Frames | ATE cm baseline | ATE cm graph | F1 % baseline | F1 % graph | PSNR dB baseline | PSNR dB graph | Render factors | Loops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fr1-360 | 756 | 14.93 | 10.88 | 32.18 | 34.28 | 16.26 | 16.89 | 67 | 32 |
| fr1-desk | 613 | 17.17 | 17.06 | 54.81 | 55.99 | 18.66 | 17.81 | 139 | 288 |
| fr1-desk2 | 640 | 21.92 | 19.25 | 50.73 | 47.40 | 17.84 | 18.34 | 145 | 234 |
| fr1-plant | 1141 | 16.27 | 12.47 | 34.54 | 33.86 | 17.05 | 17.79 | 139 | 131 |
| fr1-room | 1362 | 26.92 | 22.10 | 27.88 | 25.74 | 16.17 | 18.29 | 202 | 242 |
| fr1-teddy | 1419 | 12.92 | 8.35 | 38.75 | 35.52 | 16.06 | 16.45 | 149 | 79 |
| fr2-coke | 2521 | 116.27 | 26.26 | 17.28 | 42.41 | 14.79 | 14.31 | 210 | 242 |
| fr2-desk | 2965 | 28.24 | 26.71 | 53.82 | 48.66 | 18.73 | 19.68 | 192 | 207 |
| fr2-flowerbouquet | 2972 | 23.36 | 6.12 | 44.28 | 60.06 | 16.49 | 17.94 | 137 | 99 |
| fr2-pioneer-360 | 1225 | 80.36 | 53.82 | 63.37 | 47.04 | 19.25 | 19.58 | 70 | 17 |
| fr2-pioneer-slam | 2921 | 94.24 | 84.67 | 41.68 | 51.79 | 16.76 | 17.79 | 259 | 83 |
| fr2-pioneer-slam2 | 2113 | 101.65 | 118.52 | 23.48 | 29.44 | 18.88 | 19.15 | 147 | 18 |
| fr2-pioneer-slam3 | 2544 | 89.29 | 88.38 | 22.32 | 39.99 | 16.02 | 16.24 | 130 | 16 |
| fr2-xyz | 3669 | 2.83 | 2.65 | 72.47 | 72.59 | 15.85 | 15.79 | 89 | 235 |
| fr3-large-cabinet | 1011 | 57.33 | 60.37 | 19.13 | 28.32 | 18.90 | 18.76 | 82 | 5 |
| fr3-office | 2585 | 30.55 | 35.19 | 53.90 | 62.79 | 17.98 | 18.32 | 251 | 368 |
| fr3-teddy | 2409 | 33.37 | 9.90 | 14.58 | 6.99 | 16.55 | 17.83 | 308 | 319 |
| fr3-walking-xyz | 859 | 11.06 | 6.05 | 55.14 | 53.97 | 14.17 | 14.84 | 35 | 61 |

| Metric | Mean baseline | Mean graph | Δ mean | Median baseline | Median graph | Δ median | Improved sequences |
|---|---:|---:|---:|---:|---:|---:|---:|
| ATE cm ↓ | 43.2607 | 33.8193 | -9.4414 | 27.5810 | 20.6791 | -6.9018 | 15/18 |
| ARE deg ↓ | 11.9725 | 5.9777 | -5.9948 | 6.2564 | 3.0790 | -3.1773 | 15/18 |
| F1 % ↑ | 40.0204 | 43.1585 | +3.1380 | 40.2127 | 44.7249 | +4.5123 | 10/18 |
| Chamfer cm ↓ | 25.8876 | 22.8075 | -3.0801 | 20.5418 | 21.2282 | +0.6865 | 10/18 |
| PSNR dB ↑ | 17.0217 | 17.5438 | +0.5221 | 16.6554 | 17.8188 | +1.1634 | 14/18 |
| SSIM ↑ | 0.6458 | 0.6566 | +0.0108 | 0.6587 | 0.6728 | +0.0141 | 11/18 |
| LPIPS ↓ | 0.5078 | 0.4813 | -0.0265 | 0.5415 | 0.4742 | -0.0673 | 14/18 |
| Online ATE cm ↓ | 43.2749 | 36.3928 | -6.8821 | 27.5868 | 22.2959 | -5.2909 | 15/18 |
| 1-frame RPE cm ↓ | 1.4422 | 1.3667 | -0.0755 | 1.0293 | 1.2019 | +0.1726 | 7/18 |
| ID changes % ↓ | 5.1783 | 2.0330 | -3.1453 | 4.3792 | 1.9723 | -2.4069 | 18/18 |
| Assigned % ↑ | 71.3133 | 73.5995 | +2.2862 | 72.5857 | 74.0040 | +1.4182 | 15/18 |
| Tracking skipped ↓ | 0.0000 | 0.0000 | +0.0000 | 0.0000 | 0.0000 | +0.0000 | 0/18 |

## Pioneer with wheel depth, gravity and mount estimation

All 8,803 frames across four drives, with 8,658 matched reference poses
and 5,564 depth views. The graph used 625 render factors across 642 keyframes.

The baseline used the local joint solver at `f1199d9` with the same wheel offset, accelerometer and automatic mounting tilt.

| Sequence | Frames | ATE cm baseline | ATE cm graph | F1 % baseline | F1 % graph | PSNR dB baseline | PSNR dB graph | Render factors | Loops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fr2-pioneer-360 | 1225 | 20.29 | 8.51 | 45.85 | 47.99 | 17.72 | 17.09 | 68 | 14 |
| fr2-pioneer-slam | 2921 | 41.09 | 32.97 | 68.66 | 59.44 | 16.94 | 15.13 | 281 | 33 |
| fr2-pioneer-slam2 | 2113 | 52.34 | 45.06 | 47.72 | 52.32 | 17.22 | 16.84 | 146 | 16 |
| fr2-pioneer-slam3 | 2544 | 37.62 | 59.98 | 63.86 | 46.12 | 14.98 | 14.26 | 130 | 9 |

| Metric | Mean baseline | Mean graph | Δ mean | Median baseline | Median graph | Δ median | Improved sequences |
|---|---:|---:|---:|---:|---:|---:|---:|
| ATE cm ↓ | 37.8338 | 36.6310 | -1.2028 | 39.3542 | 39.0155 | -0.3387 | 3/4 |
| ARE deg ↓ | 7.5059 | 8.8161 | +1.3103 | 7.5230 | 9.9260 | +2.4030 | 1/4 |
| F1 % ↑ | 56.5204 | 51.4667 | -5.0537 | 55.7868 | 50.1535 | -5.6333 | 2/4 |
| Chamfer cm ↓ | 15.9756 | 17.5846 | +1.6090 | 16.1863 | 18.0901 | +1.9039 | 2/4 |
| PSNR dB ↑ | 16.7127 | 15.8302 | -0.8825 | 17.0784 | 15.9822 | -1.0962 | 0/4 |
| SSIM ↑ | 0.6419 | 0.6215 | -0.0204 | 0.6538 | 0.6309 | -0.0229 | 0/4 |
| LPIPS ↓ | 0.6707 | 0.6978 | +0.0271 | 0.6830 | 0.7107 | +0.0277 | 0/4 |
| Online ATE cm ↓ | 37.8078 | 45.9694 | +8.1617 | 39.3301 | 55.5764 | +16.2463 | 1/4 |
| 1-frame RPE cm ↓ | 1.1525 | 1.2929 | +0.1404 | 1.1539 | 1.2926 | +0.1387 | 0/4 |
| ID changes % ↓ | 3.3628 | 1.7302 | -1.6326 | 3.6846 | 1.6409 | -2.0437 | 4/4 |
| Assigned % ↑ | 55.7253 | 54.5494 | -1.1759 | 56.4310 | 53.8247 | -2.6064 | 1/4 |
| Tracking skipped ↓ | 0.2500 | 0.2500 | +0.0000 | 0.0000 | 0.0000 | +0.0000 | 0/4 |

## Can held-out XFeat matches reject a bad correction?

**Rotation was easier to check than translation.** The experimental
[`validate-xfeat` check](inputs.md#validate-loops-with-held-out-xfeat-matches)
compares two poses by bidirectional pixel error. Predicted depth and matches
can share a systematic error. A smaller residual can still give a worse pose.

| Increase in relative error | Harmful changes rejected | Harmful changes accepted | Reverse improvements kept |
| --- | ---: | ---: | ---: |
| ≥ 2 cm | 590 / 713 (82.7%) | 123 | 622 / 713 (87.2%) |
| ≥ 5 cm | 398 / 442 (90.0%) | 44 | 403 / 442 (91.2%) |
| ≥ 1° | 811 / 829 (97.8%) | 18 | 811 / 829 (97.8%) |
| ≥ 3° | 513 / 516 (99.4%) | 3 | 513 / 516 (99.4%) |

Of the 123 missed translation regressions in the first row, 86 were along
the old camera's optical axis. Across all three axes, at least one harmful
translation passed on 35 of 49 pairs. The thresholds overlap. These are
repeated tests on the same observations, so the percentages describe this
stress test only. They do not measure false place recognition in live SLAM.

### Stress test protocol

1. Select the 72 loop edges accepted in the four full-frame Pioneer wheel
   runs at `768e3b5` above. Skip one edge whose keyframe ID is ambiguous.
   Re-extract XFeat matches for the selected pairs using mapper `137da07`,
   RTX A6000 GPU 1, cached 640 × 480 RGB and FoundationGeo depth with each
   frame's logged scale and intrinsics. Keep the original graph's selection
   separate from the new fit.
2. Use the production spatial split, refit PnP and require
   the usual cycle confidence of at least 0.55. Of 71 pairs, 49 retained
   enough support (360, SLAM, SLAM2 and SLAM3 contributed 8, 27, 9 and 5).
   They provided 5,517 held-out matches. Exclude the other 22 from the
   rejection counts.
3. Starting from each refitted old-from-current pose, add ±2, 5, 10 or 20 cm
   along each old camera axis, or rotate ±1, 3, 5 or 10° about each current
   camera axis. Change one component at a time. Run the unmodified validator
   in both directions, giving 4,704 decisions before filtering by severity.
4. Only after the decisions, interpolate TUM reference poses at both frame
   timestamps (maximum gap 0.1 s). Compare the resulting relative transform
   with each hypothesis. Classify by the change in translation error norm or
   rotation angle against the reference, independent of the injected offset.
   Each harmful change has an equally helpful reverse. The table tests the
   validator in isolation, before accounting for attenuation by iSAM2.

The [GTSAM regression test](../tests/test_keyframe_graph.py) also checks
that a rejected loop leaves no factor behind on the next update and that an
equally large helpful correction can still reduce drift.

## Combined loop validation

The experimental [combined check](inputs.md#check-depth-and-wheel-motion-alongside-xfeat)
rejected more harmful updates, with a small loss of useful ones on this
Pioneer 360 replay. The thresholds were adjusted using these same trials.

| Check | Harmful rejected | Useful retained |
| --- | ---: | ---: |
| Held-out XFeat | 62/77 | 151/155 |
| XFeat and strict depth and wheel checks | 72/77 | 138/155 |
| XFeat and adaptive depth and wheel checks | 72/77 | 149/155 |

We recorded 72 iSAM2 updates on a second full Pioneer 360 run at `137da07`
using RTX A6000 GPU 1, 1,225 frames at stride 1, cached FoundationGeo TensorRT,
640 × 480, ORB/XFeat, up to 60 pose updates, semantics, joint wheels, gravity
and automatic tilt. All seven original loop batches passed both validators.
CPU replay reproduced the original loop counts, scores and corrections
within 1e-6.

For each batch, copy the pre-update graph and apply the 48 single-axis
offsets above by right multiplication to all new loop edges together.
Test offsets around the measured PnP poses and separately around the
tracked relative poses, holding matches and weights fixed. Score each
solution offline against TUM relative poses at the loop endpoints. Compare
translation and rotation RMSE with the same graph update without new loops.
Count a change as harmful if neither error improves and at least one rises
by 2 cm or 1°. Reverse the rule for useful changes. The other 440 of 672
trials are small or mixed. These trials share seven graph states.

Four of the five remaining misses involved forward shifts at frame 1197.
The separate four-drive pair test above also exposed a trade-off without
wheel context. Adding the adaptive depth check raised harmful translation
rejections from 590 to 602 of 713, but reduced useful reversals kept from
622 to 562. This is a reason to keep the method optional.

## Pioneer loop comparison

Both configurations use wheel odometry for pose and depth scale, gravity,
automatic mount tilt and the incremental Gaussian graph. **XFeat** checks
loop corrections on matches withheld from PnP. **Fusion** adds the depth
grid and local wheel checks. These names describe the loop decision only.

We ran each pair at stride 1 on RTX A6000 GPU 1 with cached 640 × 480
FoundationGeo TensorRT predictions, inferred intrinsics, ORB with XFeat
fallback, up to 60 tracking updates, local BA, exposure and semantics.
SLAM, SLAM2 and SLAM3 used `142c12c`. The 360 pair reuses the first XFeat
run at `137da07` and a Fusion run whose mapper source matches `142c12c`.
Each drive has equal weight. Timing includes a pause on SLAM, so we omit FPS.

We verified matching RGB timestamps for all 8,803 frames per configuration.
Each scored 8,658 pose matches and 5,564 depth pairs. Each cell below shows
**XFeat / Fusion**. The table uses one run per configuration and drive.

| Pioneer | Frames | Final ATE cm ↓ | Online ATE cm ↓ | Surface F1 % ↑ | PSNR dB ↑ | Region ID changes % ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 360 | 1,225 | 7.21 / 7.77 | 14.82 / 17.19 | 55.93 / 55.06 | 17.35 / 17.32 | 2.31 / 2.25 |
| SLAM | 2,921 | 34.25 / 40.34 | 55.47 / 58.19 | 64.57 / 59.86 | 15.03 / 15.98 | 1.50 / 1.60 |
| SLAM2 | 2,113 | 29.13 / 68.66 | 65.35 / 68.61 | 52.74 / 36.22 | 17.11 / 16.14 | 1.68 / 1.56 |
| SLAM3 | 2,544 | 62.01 / 55.02 | 61.78 / 54.91 | 60.30 / 49.37 | 14.80 / 14.54 | 1.32 / 1.48 |
| Mean | | 33.15 / 42.95 | 49.35 / 49.72 | 58.39 / 50.13 | 16.07 / 15.99 | 1.70 / 1.72 |

XFeat had lower final ATE on three drives and higher F1 on all four.
Mean Chamfer distance was 15.87 / 18.00 cm. The two runs assigned regions
to 54.38 / 55.10% of final Gaussians on average. On SLAM, Fusion gained
0.95 dB and assigned more regions (53.23% versus 49.62% of Gaussians).
The small average differences in PSNR and ID stability need repeated runs.

The runs can propose different loops. On SLAM2 the XFeat run accepted
large corrections at frames 1,984 and 2,000. The Fusion run had no proposals
at those frames. Replaying the XFeat graph states through Fusion accepted
both corrections. The full-run gap cannot be attributed to vetoes alone.

In a separate CPU replay of the 55 XFeat batches from the three SLAM drives,
we injected the same offsets as in the [360 stress test](#combined-loop-validation).
Of 5,280 trials, two stopped before the validator. Fusion rejected 545 of 737
harmful changes, compared with 495 for XFeat. It retained 831 of 1,058 useful
changes, compared with 944 for XFeat. The remaining 3,483 were small or mixed.
These trials share graph states and do not estimate live failure rates.

### Fixed baseline for mapping experiments

Use the XFeat configuration below for the next Pioneer map comparisons.
Keep tracking, loop validation, inferred intrinsics and wheel settings
fixed. Substitute the matching sequence, wheel file and accelerometer file
for each drive. The launcher runs FoundationGeo during replay.

```bash
SPLAT_EXPERIMENTS=viewcolor,landmarks,transmit,pnp-guard,region-tracks,validate-xfeat \
  ./run.sh --gpu 1 --headless --no-ros --sequence fr2-pioneer-slam \
  --motion-prior orb-xfeat --tracking-steps 60 --splat-graph \
  --wheels wheels.txt --wheel-offset 0.1,-0.04 --wheel-fusion joint \
  --wheel-depth --wheel-tilt auto \
  --accelerometer data/rgbd_dataset_freiburg2_pioneer_slam/accelerometer.txt
```

Compare observed-view PSNR, SSIM and LPIPS together with surface F1 and
Chamfer distance. Pair the region ID change rate with the fraction of
final Gaussians assigned a region. The change rate only includes Gaussians
assigned at both refreshes. Check online and final ATE separately on every
drive so that loop corrections cannot conceal a tracking regression.

See [online map quality](map-quality.md) for the appearance, rasterization
and region experiments using this baseline.

## Repeat the experiment

Use the [full-frame reconstruction settings](full-frame.md#run-the-same-settings)
with ORB + XFeat, up to 60 tracking iterations and semantic regions. Normal
replay runs the predictor during mapping. For the wheel example, first
[prepare the Pioneer 360 wheel and accelerometer files](inputs.md#wheel-odometry).

```bash
export SPLAT_EXPERIMENTS=viewcolor,landmarks,transmit,pnp-guard,region-tracks
./run.sh --headless --no-ros --sequence fr1-desk --splat-graph
./run.sh --headless --no-ros --sequence fr2-pioneer-360 --splat-graph \
  --wheels wheels.txt --wheel-offset 0.1,-0.04 --wheel-fusion joint \
  --wheel-tilt auto --accelerometer data/rgbd_dataset_freiburg2_pioneer_360/accelerometer.txt
```

To compare both configurations on the same checkout, repeat the commands
without `--splat-graph`. Check `graph_counts` in the new `evaluation/report.json`
and inspect each keyframe in `trajectory.jsonl`.
