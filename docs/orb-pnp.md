# Pose initialization with sparse RGB observations

This experiment tests an idea proposed by [Alessandro Potenza](https://github.com/alepot55).
Match ORB features between consecutive processed frames and use PnP to
initialize the existing differentiable Gaussian tracker. The default demo
keeps its original tracking settings.

## Comparison protocol

Use the same GPU for both methods on each sequence, with the `splatslam-rgbd`
profile, UniDepthV2 depth and intrinsics, and a budget of 20 tracking steps.
Keep every eighth RGB image from the first to the last available sample.
This gives 77 observations on FR1 Desk and 324 on FR3 Office. Keep the
same early keyframe policy for both methods.

Run the existing raster baseline from the repository root.

```bash
./scripts/start-splatslam.sh --sequence fr1-desk --profile splatslam-rgbd \
  --stride 8 --tracking-steps 20 --motion-prior raster
```

For FR3 Office, substitute `fr3-office`. Use the reference poses only after
mapping. Report online and revised trajectory RMSE after rigid alignment
without scale correction, and processing FPS including initialization.
Stride 8 describes sample spacing, not the measured processing speed.
