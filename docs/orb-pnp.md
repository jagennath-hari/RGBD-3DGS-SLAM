# Pose initialization with sparse RGB observations

This experiment tests an idea proposed by [Alessandro Potenza](https://github.com/alepot55).
Match ORB features between consecutive processed frames and use PnP to
initialize the existing differentiable Gaussian tracker. The default demo
keeps its original tracking settings.

For a full FR1 Desk replay with the experimental prior and an offline
`report.json`, run `./run.sh --headless --motion-prior orb-pnp`. This keeps
all 613 frames and allows up to 60 tracking steps per frame after the first.
The default tracker and raster prior keep their 100-step budgets. To override
the budget, pass `--tracking-steps N` to `./run.sh` or `scripts/start-splatslam.sh`.

For each new pair, the initializer matches ORB descriptors with a Hamming
distance ratio test. It back-projects features using the previous frame's
depth and camera intrinsics. PnP uses the current intrinsics and requires
at least 12 RANSAC inliers covering at least 25% of the matches. It refines
the pose on those inliers and composes the inverse relative transform with
the last camera pose. The Gaussian tracker always refines the result.

When PnP fails, the tracker uses a coarse raster search for gaps of at least
1/15 s and the previous pose for shorter gaps. The trajectory records
`pnp_used` and `pnp_inliers` after the first frame.

A fast turn can point the camera at surfaces the map does not cover yet. There
is nothing to refine against, so a PnP pose with at least 40 inliers is kept as
it is and the mapper adds the new view. The trajectory marks these frames with
`tracking_skipped`. Without such a pose the run still stops.

## Learned matching for large motion

`--motion-prior orb-xfeat` keeps ORB + PnP and adds a second attempt. When ORB
fails or finds fewer than 100 inliers, the same pair is matched again with
[XFeat](https://github.com/verlab/accelerated_features) and LighterGlue. PnP
then needs at least 40 inliers covering at least 10% of the matches, since
blurred frames keep a smaller share of correct ones. If that also fails, the
ORB result stands. Pairs with enough ORB inliers never run the network.

The trajectory records whether the network ran as `xfeat_used`. The tracking
budget is the same as `orb-pnp`. The mapper image includes the code and
weights from XFeat's Apache-2.0 repository. Outside Docker, install the packages
in `docker/mapper/requirements.lock` and set `XFEAT_DIR` to an XFeat checkout.

A large object that moves on its own, or a texture that repeats, can still give
a wrong pose with hundreds of inliers. This holds for ORB too.

## Tracking budget with dropped frames

To compare both budgets on FR2 Desk, run the commands below on the same GPU.
Use the same commands with `fr1-desk`, `fr2-xyz` or `fr3-office` for the other sequences.

```bash
./run.sh --headless --no-ros --sequence fr2-desk --motion-prior orb-pnp --stride 8 --tracking-steps 20
./run.sh --headless --no-ros --sequence fr2-desk --motion-prior orb-pnp --stride 8
```

Both runs take every eighth RGB frame starting at row zero and continue to the
end of the index. Omit `--stride 8` to process every frame. The second run
uses the 60-step limit. Refinement can stop early when the pose converges.

### Benchmark

One run per setting at [`ee502e9`](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/commit/ee502e9580257412a32494194ec3e7843af750bc)
on two RTX A6000s, with each pair on the same GPU. Runs used the same RGB
timestamps, UniDepthV2 TensorRT engine, fixed predicted intrinsics, mapping
settings and seed (42). ROS and the viewer were off. Both budgets used the
entire stride-8 selection. Small differences can reflect run-to-run variation.

| Sequence | Limit | Poses scored / frames mapped | ATE (cm) | ARE (°) | PSNR (dB) | Loop FPS | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| fr1-desk | 20 | 77 / 77 | 3.75 | 1.77 | 19.13 | 1.85 | 2517 |
| fr1-desk | 60 | 77 / 77 | 3.79 | 1.90 | 19.09 | 1.53 | 2517 |
| fr2-desk | 20 | 284 / 371 | 18.91 | 6.41 | 17.65 | 3.46 | 2944 |
| fr2-desk | 60 | 284 / 371 | 1.99 | 1.29 | 20.61 | 2.85 | 2944 |
| fr2-xyz | 20 | 459 / 459 | 2.15 | 1.48 | 16.12 | 5.04 | 2517 |
| fr2-xyz | 60 | 459 / 459 | 2.05 | 1.40 | 15.95 | 3.88 | 2521 |
| fr3-office | 20 | 323 / 324 | 11.10 | 2.17 | 18.56 | 2.98 | 2944 |
| fr3-office | 60 | 323 / 324 | 11.63 | 2.31 | 18.04 | 2.44 | 2936 |

ATE and ARE are RMSE on the final trajectory after rigid SE(3) alignment,
with scale fixed. The evaluator excluded 87 FR2 Desk poses spanning reference
gaps over 100 ms and one FR3 Office pose outside the reference interval.
PSNR covers every selected RGB image, including keyframes. Loop FPS includes
initialization and input wait, excluding builds and offline scoring. Peak
memory is sampled device usage during mapping, including display processes.
FR1 Desk and FR2 XYZ ran on GPU 0. FR2 Desk and FR3 Office ran on GPU 1.

On FR2 Desk, the 60-step limit reduced final ATE by **89.5%** and raised
PSNR by 2.96 dB. PnP succeeded on all 370 pairs at both limits, so match
failure alone would not have identified this case. The median number of
updates rose from 20 to 57. The higher limit reduced throughput on all
four sequences. FR1 Desk and FR3 Office had slightly higher final ATE
at 60 steps. Use the 20-step override when throughput is the priority.

For a separate check at stride 1, the 60-step configuration mapped and
scored all 613 FR1 Desk frames on GPU 0. Final ATE was 3.70 cm, ARE 2.52°,
PSNR 17.84 dB, throughput 3.63 FPS and sampled peak memory 2,523 MiB.
This was a Docker run on the A6000. The Kaggle notebook uses the same
tracking budget and still needs a T4 run at this revision.

## Earlier comparison with the raster prior

Use the same GPU for both methods on each sequence, with the `splatslam-rgbd`
profile, UniDepthV2 depth and intrinsics, and a budget of 20 tracking steps.
Keep every eighth RGB image from the first to the last available sample.
This gives 77 observations on FR1 Desk and 324 on FR3 Office. Keep the
same early keyframe policy for both methods.

Run both experiments from the repository root.

```bash
./scripts/start-splatslam.sh --sequence fr1-desk --profile splatslam-rgbd \
  --stride 8 --tracking-steps 20 --motion-prior raster
./scripts/start-splatslam.sh --sequence fr1-desk --profile splatslam-rgbd \
  --stride 8 --tracking-steps 20 --motion-prior orb-pnp
```

For FR3 Office, substitute `fr3-office`. Use the reference poses only after
mapping. Report online and revised trajectory RMSE after rigid alignment
without scale correction, and processing FPS including initialization.
Stride 8 describes sample spacing, not the measured processing speed.

For trajectory scoring, set `run` to the saved run directory on the host.
Use the corresponding reference file for FR3 Office. These commands require
NumPy and SciPy. These commands score just the trajectory. The launcher now also
supports complete reports at stride 8.

```bash
gt=data/rgbd_dataset_freiburg1_desk/groundtruth.txt
python3 -m evaluation.trajectory "$run" "$gt" --lags 8 32
python3 -m evaluation.trajectory "$run" "$gt" --lags 8 32 --final
```

### Earlier stride 8 results

Two complete trials per row on RTX A6000 GPUs, with a matched GPU for
each pair. Both methods used the TensorRT encoder and SplatSLAM
`54174c5` with ROS 2 and the viewer disabled. Each trajectory covered
the entire sampled RGB index. Reference poses covered 77/77 timestamps
on FR1 Desk and 323/324 on FR3 Office. One Office timestamp fell outside
the reference interval. The table shows individual online ATE values
and the arithmetic mean of each run-level metric.

| Sequence | Prior | Online ATE per trial (cm) | Mean online ATE (cm) | Online ARE (°) | Revised ATE (cm) | Loop FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FR1 Desk | Raster | 38.13, 55.40 | 46.77 | 31.20 | 46.68 | 1.87 |
| FR1 Desk | ORB + PnP | 3.95, 3.84 | 3.90 | 1.79 | 3.76 | 1.75 |
| FR3 Office | Raster | 182.85, 172.36 | 177.60 | 63.84 | 177.63 | 3.07 |
| FR3 Office | ORB + PnP | 11.41, 11.87 | 11.64 | 2.58 | 11.63 | 3.02 |

PnP succeeded on all 798 processed pairs across the four trials. Averaged
across trials, median tracking time fell from 86.6 to 59.7 ms on Desk and from 85.9 to
57.5 ms on Office. The mapper selected more keyframes with PnP, spending
more steps on mapping, and overall throughput fell slightly. The results
apply to these two sparse replays. The default full-frame demo is unchanged.
