# Pose initialization with sparse RGB observations

This experiment tests an idea proposed by [Alessandro Potenza](https://github.com/alepot55).
Match ORB features between consecutive processed frames and use PnP to
initialize the existing differentiable Gaussian tracker. The default demo
keeps its original tracking settings.

For a full FR1 Desk replay with the experimental prior and an offline
`report.json`, run `./run.sh --headless --motion-prior orb-pnp`. This keeps
all 613 frames and allows up to 20 tracking steps per frame after the first.
The default tracker and raster prior keep their 100-step budgets. To override
the budget, pass `--tracking-steps N` to `scripts/start-splatslam.sh`.

For each new pair, the initializer matches ORB descriptors with a Hamming
distance ratio test. It back-projects features using the previous frame's
depth and camera intrinsics. PnP uses the current intrinsics and requires
at least 12 RANSAC inliers covering at least 25% of the matches. It refines
the pose on those inliers and composes the inverse relative transform with
the last camera pose. The Gaussian tracker always refines the result.

When PnP fails, the tracker uses a coarse raster search for gaps of at least
1/15 s and the previous pose for shorter gaps. The trajectory records
`pnp_used` and `pnp_inliers` after the first frame.

## Comparison protocol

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
NumPy and SciPy. The sparse runs use trajectory scoring separately from the
full-frame validation report.

```bash
gt=data/rgbd_dataset_freiburg1_desk/groundtruth.txt
python3 -m evaluation.trajectory "$run" "$gt" --lags 8 32
python3 -m evaluation.trajectory "$run" "$gt" --lags 8 32 --final
```

## Stride 8 results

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
