# Pose initialization with sparse RGB observations

The default `orb-xfeat` mode uses [Alessandro Potenza’s](https://github.com/alepot55)
ORB and PnP initializer with a learned fallback. The first frame defines the
origin. Later frames start from a pose estimate and allow up to 60 updates
against the Gaussian map. Refinement can stop early.

| Command | Pose initialization | Maximum updates |
| --- | --- | ---: |
| `./run.sh` | ORB + PnP with XFeat and LighterGlue on weak matches | 60 |
| `./run.sh --motion-prior orb-pnp` | ORB + PnP only for feature matching | 60 |
| `./run.sh --motion-prior raster` | Coarse raster search for long gaps | 100 |
| `./run.sh --motion-prior none` | Previous pose, the earlier demo default | 100 |

Use `--tracking-steps N` to compare methods at the same budget. All four
commands process every frame by default. See the [measured results](tum-comparison.md).

For each new pair, the initializer matches ORB descriptors with a Hamming
distance ratio test. It back-projects features using the previous frame's
depth and camera intrinsics. PnP uses the current intrinsics and requires
at least 12 RANSAC inliers covering at least 25% of the matches. It refines
the pose on those inliers and composes the inverse relative transform with
the last camera pose. The Gaussian tracker refines the result when the map has enough coverage.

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
