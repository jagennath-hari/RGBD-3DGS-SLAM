# Pose initialization with sparse RGB observations

This experiment tests an idea proposed by [Alessandro Potenza](https://github.com/alepot55).
Match ORB features between consecutive processed frames and use PnP to
initialize the existing differentiable Gaussian tracker. The default demo
keeps its original tracking settings.

For a full FR1 Desk replay with the experimental prior and an offline
`report.json`, run `./run.sh --headless --motion-prior orb-pnp`. This keeps
all 613 frames and the standard budget of 100 tracking steps.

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
